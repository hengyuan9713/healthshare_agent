"""Privacy-bounded lookup of fixed generic medication names in RxNorm.

Only a small allowlist of normalized generic names can be sent to RxNav. This
adapter accepts no prompts, chart rows, patient identifiers, doses, or notes.
It maps terminology concepts only and provides no medication advice.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import json
import re
import threading
import time
from typing import Literal
from urllib.parse import urlsplit


RxNormDrug = Literal["amlodipine", "albuterol", "levothyroxine"]

RXNAV_HOST = "rxnav.nlm.nih.gov"
RXNAV_BASE_URL = f"https://{RXNAV_HOST}/REST"
MAX_RXCUI_DIGITS = 16
MAX_MATCHES = 3
MAX_SEARCH_BYTES = 16 * 1024
MAX_PROPERTIES_BYTES = 8 * 1024
MAX_RESULT_BYTES = 16 * 1024
MAX_NAME_CHARS = 200
MAX_TTY_CHARS = 16
REQUEST_TIMEOUT_SECONDS = 3
SEARCH_TIMEOUT_SECONDS = 8
CACHE_TTL_SECONDS = 300
CACHE_SIZE = 64
MIN_REQUEST_INTERVAL_SECONDS = 1 / 3

_GENERIC_TERMS = {
    "amlodipine": "amlodipine",
    "albuterol": "albuterol",
    "levothyroxine": "levothyroxine",
}
_RATE_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0
_CACHE: dict[str, tuple[float, dict]] = {}


class RxNormInputError(ValueError):
    """Raised when a caller supplies anything outside the fixed drug catalog."""


class RxNormSourceError(RuntimeError):
    """Raised internally for bounded transport and source-format failures."""


def _fixed_term(drug: str) -> str:
    if type(drug) is not str or drug not in _GENERIC_TERMS:
        raise RxNormInputError("Choose one supported generic medication name.")
    return _GENERIC_TERMS[drug]


def _valid_rxcui(value: object) -> bool:
    return (
        isinstance(value, str)
        and value.isascii()
        and value.isdecimal()
        and 1 <= len(value) <= MAX_RXCUI_DIGITS
    )


def _wait_for_rate_limit(deadline: float) -> None:
    global _LAST_REQUEST_AT
    with _RATE_LOCK:
        remaining = MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _LAST_REQUEST_AT)
        if remaining > 0:
            if time.monotonic() + remaining >= deadline:
                raise RxNormSourceError("RxNorm lookup exceeded the absolute deadline.")
            time.sleep(remaining)
        _LAST_REQUEST_AT = time.monotonic()
    if time.monotonic() >= deadline:
        raise RxNormSourceError("RxNorm lookup exceeded the absolute deadline.")


def _new_http_client(httpx):
    return httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=False,
        headers={
            "User-Agent": "HealthRAG-Synthetic-Demo/1.0",
            "Accept": "application/json",
        },
    )


def _request_bytes(operation: str, params: dict[str, str], max_bytes: int, deadline: float) -> bytes:
    if operation == "search":
        url = f"{RXNAV_BASE_URL}/rxcui.json"
    elif operation == "properties":
        rxcui = params.get("rxcui", "")
        if not _valid_rxcui(rxcui):
            raise RxNormSourceError("RxNorm returned an invalid concept identifier.")
        url = f"{RXNAV_BASE_URL}/rxcui/{rxcui}/properties.json"
        params = {}
    else:
        raise RxNormSourceError("Unsupported RxNorm operation.")

    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - optional external-tool environment
        raise RxNormSourceError("HTTP client dependency is unavailable.") from exc

    _wait_for_rate_limit(deadline)

    async def read_response() -> bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RxNormSourceError("RxNorm lookup exceeded the absolute deadline.")
        async with asyncio.timeout(remaining):
            async with _new_http_client(httpx) as client:
                async with client.stream("GET", url, params=params) as response:
                    parsed_url = urlsplit(str(response.url))
                    if parsed_url.scheme != "https" or parsed_url.hostname != RXNAV_HOST:
                        raise RxNormSourceError("RxNav returned an unexpected response host.")
                    if parsed_url.path != urlsplit(url).path:
                        raise RxNormSourceError("RxNav returned an unexpected response path.")
                    response.raise_for_status()
                    content_length = response.headers.get("content-length")
                    if content_length and int(content_length) > max_bytes:
                        raise RxNormSourceError("RxNav response exceeded the configured byte limit.")
                    payload = bytearray()
                    async for chunk in response.aiter_bytes():
                        if time.monotonic() >= deadline:
                            raise RxNormSourceError("RxNorm lookup exceeded the absolute deadline.")
                        payload.extend(chunk)
                        if len(payload) > max_bytes:
                            raise RxNormSourceError("RxNav response exceeded the configured byte limit.")
                    if time.monotonic() >= deadline:
                        raise RxNormSourceError("RxNorm lookup exceeded the absolute deadline.")
                    return bytes(payload)

    try:
        return asyncio.run(read_response())
    except RxNormSourceError:
        raise
    except TimeoutError as exc:
        raise RxNormSourceError("RxNorm lookup exceeded the absolute deadline.") from exc
    except Exception as exc:
        raise RxNormSourceError("RxNav request failed.") from exc


def _unavailable_result(drug: str) -> dict:
    return {
        "ok": True,
        "data": {
            "status": "warning",
            "warning": {
                "code": "knowledge_unavailable",
                "message": "RxNorm concept information is unavailable; local chart tools remain available.",
            },
            "scope_warning": "Concept mapping only; not dosing, interaction, or clinical advice.",
            "evidence_type": "external_terminology",
            "drug": drug,
            "results": [],
        },
    }


def _serialized_size(value: dict) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _cap_result(result: dict, drug: str) -> dict:
    data = result.get("data")
    records = data.get("results") if isinstance(data, dict) else None
    while _serialized_size(result) > MAX_RESULT_BYTES:
        if isinstance(records, list) and records:
            data["truncated"] = True
            data["warning"] = {
                "code": "result_truncated",
                "message": "RxNorm results were shortened to fit the configured byte limit.",
            }
            records.pop()
        else:
            return _unavailable_result(drug)
    return result


def lookup_rxnorm_concept(drug: str) -> dict:
    """Map one allowlisted generic name to at most three RxNorm concepts."""
    term = _fixed_term(drug)
    with _CACHE_LOCK:
        cached = _CACHE.get(drug)
        if cached and time.monotonic() - cached[0] <= CACHE_TTL_SECONDS:
            return deepcopy(cached[1])

    deadline = time.monotonic() + SEARCH_TIMEOUT_SECONDS
    retrieved_on = datetime.now(timezone.utc).date().isoformat()
    try:
        search_data = json.loads(_request_bytes(
            "search",
            {"name": term, "allsrc": "0", "search": "1"},
            MAX_SEARCH_BYTES,
            deadline,
        ))
        raw_ids = (search_data.get("idGroup") or {}).get("rxnormId") or []
        ids = [raw_ids] if isinstance(raw_ids, str) else raw_ids
        if not isinstance(ids, list) or any(not _valid_rxcui(value) for value in ids):
            raise RxNormSourceError("RxNav returned invalid concept identifiers.")
        ids = list(dict.fromkeys(ids))[:MAX_MATCHES]
        records = []
        for rxcui in ids:
            properties_data = json.loads(_request_bytes(
                "properties", {"rxcui": rxcui}, MAX_PROPERTIES_BYTES, deadline,
            ))
            properties = properties_data.get("properties") or {}
            if not isinstance(properties, dict) or properties.get("rxcui") != rxcui:
                continue
            name = properties.get("name")
            tty = properties.get("tty")
            if not isinstance(name, str) or not name.strip() or not isinstance(tty, str):
                continue
            name = re.sub(r"\s+", " ", name).strip()[:MAX_NAME_CHARS]
            tty = re.sub(r"[^A-Za-z0-9]", "", tty)[:MAX_TTY_CHARS]
            records.append({
                "evidence_id": f"RxCUI:{rxcui}",
                "record_type": "rxnorm_concept",
                "source": "RxNorm",
                "rxcui": rxcui,
                "name": name,
                "tty": tty,
                "url": f"https://{RXNAV_HOST}/REST/rxcui/{rxcui}/properties.json",
                "retrieval_date": retrieved_on,
            })
        if time.monotonic() >= deadline:
            raise RxNormSourceError("RxNorm lookup exceeded the absolute deadline.")
        result = {
            "ok": True,
            "data": {
                "status": "ok",
                "evidence_type": "external_terminology",
                "scope_warning": "Concept mapping only; not dosing, interaction, or clinical advice.",
                "drug": drug,
                "retrieval_date": retrieved_on,
                "results": records,
            },
        }
    except Exception:
        result = _unavailable_result(drug)

    result = _cap_result(result, drug)
    if result["data"]["status"] == "ok":
        with _CACHE_LOCK:
            _CACHE[drug] = (time.monotonic(), deepcopy(result))
            while len(_CACHE) > CACHE_SIZE:
                _CACHE.pop(next(iter(_CACHE)))
    return result


def clear_rxnorm_cache() -> None:
    """Clear the process-local result cache for deterministic tests."""
    with _CACHE_LOCK:
        _CACHE.clear()

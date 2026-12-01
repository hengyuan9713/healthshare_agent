"""Privacy-bounded search of public literature through NCBI E-utilities.

Only fixed topic/focus combinations are sent to PubMed. This adapter accepts no
free-text prompt, chart text, identifier, or patient context.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
import re
import threading
import time
from typing import Literal
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET


PubMedTopic = Literal[
    "hypertension",
    "type_2_diabetes",
    "drug_induced_liver_injury",
    "chronic_kidney_disease",
]
PubMedFocus = Literal["overview", "prevalence", "guidelines"]

NCBI_HOST = "eutils.ncbi.nlm.nih.gov"
NCBI_BASE_URL = f"https://{NCBI_HOST}/entrez/eutils"
MAX_RESULTS = 5
MAX_ESEARCH_BYTES = 32 * 1024
MAX_EFETCH_BYTES = 256 * 1024
MAX_ABSTRACT_CHARS = 1_200
MAX_PMID_DIGITS = 16
MAX_RESULT_BYTES = 32 * 1024
REQUEST_TIMEOUT_SECONDS = 5
SEARCH_TIMEOUT_SECONDS = 8
CACHE_TTL_SECONDS = 300
CACHE_SIZE = 64
MIN_REQUEST_INTERVAL_SECONDS = 1 / 3

_TOPIC_TERMS = {
    "hypertension": '"hypertension"[Title/Abstract]',
    "type_2_diabetes": '"type 2 diabetes"[Title/Abstract]',
    "drug_induced_liver_injury": '"drug-induced liver injury"[Title/Abstract]',
    "chronic_kidney_disease": '"chronic kidney disease"[Title/Abstract]',
}
_FOCUS_TERMS = {
    "overview": "review[Publication Type]",
    "prevalence": "(prevalence[Title/Abstract] OR epidemiology[Title/Abstract])",
    "guidelines": "(guideline[Publication Type] OR practice guideline[Publication Type])",
}
_ALLOWED_ENDPOINTS = frozenset({"esearch.fcgi", "efetch.fcgi"})
_RATE_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0
_CACHE: dict[tuple[str, str], tuple[float, dict]] = {}
_EMAIL_LOCAL_PATTERN = re.compile(r"^[A-Za-z0-9!#$%&'*+/=?^_`{|}~.-]+$")
_DOMAIN_LABEL_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")


class PubMedInputError(ValueError):
    """Raised when a caller supplies anything outside the fixed enum surface."""


class PubMedSourceError(RuntimeError):
    """Raised internally for bounded transport and source-format failures."""


def _fixed_query(topic: str, focus: str) -> str:
    if type(topic) is not str or topic not in _TOPIC_TERMS:
        raise PubMedInputError("Choose a supported general literature topic and focus.")
    if type(focus) is not str or focus not in _FOCUS_TERMS:
        raise PubMedInputError("Choose a supported general literature topic and focus.")
    return f"{_TOPIC_TERMS[topic]} AND {_FOCUS_TERMS[focus]}"


def _wait_for_rate_limit(deadline: float | None = None) -> None:
    """Keep this process under NCBI's unauthenticated request rate guidance."""
    global _LAST_REQUEST_AT
    with _RATE_LOCK:
        remaining = MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _LAST_REQUEST_AT)
        if remaining > 0:
            if deadline is not None and time.monotonic() + remaining >= deadline:
                raise PubMedSourceError("NCBI request exceeded the absolute deadline.")
            time.sleep(remaining)
        _LAST_REQUEST_AT = time.monotonic()
    if deadline is not None and time.monotonic() >= deadline:
        raise PubMedSourceError("NCBI request exceeded the absolute deadline.")


def configured_ncbi_email() -> str | None:
    """Return a syntactically bounded configured contact only; never invent one."""
    value = os.getenv("HEALTHRAG_NCBI_EMAIL", "").strip()
    if not value or len(value) > 254 or value.count("@") != 1:
        return None
    local, domain = value.split("@", 1)
    labels = domain.split(".")
    if (
        not local
        or len(local) > 64
        or local.startswith(".")
        or local.endswith(".")
        or ".." in local
        or not _EMAIL_LOCAL_PATTERN.fullmatch(local)
        or len(labels) < 2
        or any(not _DOMAIN_LABEL_PATTERN.fullmatch(label) for label in labels)
    ):
        return None
    return value


def _new_http_client(httpx):
    return httpx.AsyncClient(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=False,
        headers={"User-Agent": "HealthRAG-Synthetic-Demo/1.0"},
    )


def _request_bytes(
    endpoint: str,
    params: dict[str, str],
    max_bytes: int,
    *,
    deadline: float | None = None,
) -> bytes:
    if endpoint not in _ALLOWED_ENDPOINTS:
        raise PubMedSourceError("Unsupported E-utilities endpoint.")
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - optional LLM/MCP environment
        raise PubMedSourceError("HTTP client dependency is unavailable.") from exc

    url = f"{NCBI_BASE_URL}/{endpoint}"
    deadline = deadline or (time.monotonic() + REQUEST_TIMEOUT_SECONDS)
    _wait_for_rate_limit(deadline)

    async def read_response() -> bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PubMedSourceError("NCBI request exceeded the absolute deadline.")
        async with asyncio.timeout(remaining):
            async with _new_http_client(httpx) as client:
                async with client.stream("GET", url, params=params) as response:
                    parsed_url = urlsplit(str(response.url))
                    if parsed_url.scheme != "https" or parsed_url.hostname != NCBI_HOST:
                        raise PubMedSourceError("NCBI returned an unexpected response host.")
                    response.raise_for_status()
                    content_length = response.headers.get("content-length")
                    if content_length and int(content_length) > max_bytes:
                        raise PubMedSourceError("NCBI response exceeded the configured byte limit.")
                    payload = bytearray()
                    async for chunk in response.aiter_bytes():
                        if time.monotonic() >= deadline:
                            raise PubMedSourceError("NCBI request exceeded the absolute deadline.")
                        payload.extend(chunk)
                        if len(payload) > max_bytes:
                            raise PubMedSourceError("NCBI response exceeded the configured byte limit.")
                    if time.monotonic() >= deadline:
                        raise PubMedSourceError("NCBI request exceeded the absolute deadline.")
                    return bytes(payload)

    try:
        return asyncio.run(read_response())
    except PubMedSourceError:
        raise
    except TimeoutError as exc:
        raise PubMedSourceError("NCBI request exceeded the absolute deadline.") from exc
    except Exception as exc:
        raise PubMedSourceError("NCBI request failed.") from exc


def _publication_date(article: ET.Element) -> str:
    pub_date = article.find(".//PubDate")
    if pub_date is None:
        return ""
    year = (pub_date.findtext("Year") or "").strip()
    if not re.fullmatch(r"[0-9]{4}", year):
        medline_date = (pub_date.findtext("MedlineDate") or "").strip()
        if medline_date:
            safe_date = re.sub(r"[^0-9A-Za-z ,./-]", "", medline_date)
            return " ".join(safe_date.split())[:80]
        return ""

    parts = [year]
    month = (pub_date.findtext("Month") or "").strip()
    if re.fullmatch(r"(?:0?[1-9]|1[0-2])", month):
        parts.append(f"{int(month):02d}")
    elif re.fullmatch(r"[A-Za-z]{3,9}", month):
        parts.append(month[:9].title())
    day = (pub_date.findtext("Day") or "").strip()
    if re.fullmatch(r"(?:0?[1-9]|[12][0-9]|3[01])", day):
        parts.append(f"{int(day):02d}")
    return "-".join(parts)


def _parse_efetch(payload: bytes, retrieved_on: str) -> list[dict[str, str]]:
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise PubMedSourceError("NCBI returned an invalid literature response.") from exc

    records = []
    for article in root.findall(".//PubmedArticle")[:MAX_RESULTS]:
        pmid = (article.findtext(".//PMID") or "").strip()
        if not pmid.isascii() or not pmid.isdecimal() or len(pmid) > MAX_PMID_DIGITS:
            continue
        title_node = article.find(".//ArticleTitle")
        title = " ".join("".join(title_node.itertext()).split()) if title_node is not None else ""
        abstract_parts = []
        for abstract_node in article.findall(".//Abstract/AbstractText"):
            abstract = " ".join("".join(abstract_node.itertext()).split())
            if abstract:
                label = abstract_node.attrib.get("Label")
                abstract_parts.append(f"{label}: {abstract}" if label else abstract)
        records.append({
            "evidence_id": f"PMID:{pmid}",
            "record_type": "public_literature",
            "source": "PubMed",
            "pmid": pmid,
            "title": title[:300],
            "publication_date": _publication_date(article),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "retrieval_date": retrieved_on,
            "abstract": " ".join(abstract_parts)[:MAX_ABSTRACT_CHARS],
        })
    return records


def _unavailable_result(topic: str, focus: str) -> dict:
    return {
        "ok": True,
        "data": {
            "status": "warning",
            "warning": {
                "code": "knowledge_unavailable",
                "message": "Public PubMed literature is unavailable; local chart tools remain available.",
            },
            "evidence_type": "external_public_literature",
            "patient_specific": False,
            "validated_decision_rule": False,
            "topic": topic,
            "focus": focus,
            "results": [],
        },
    }


def _serialized_size(value: dict) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _mark_result_truncated(data: dict) -> None:
    data["result_truncated"] = True
    data["warning"] = {
        "code": "result_truncated",
        "message": "Public literature output was shortened to fit the configured byte limit.",
    }


def _cap_result_bytes(result: dict, topic: str, focus: str) -> dict:
    """Keep the complete MCP return object within a fixed serialized byte budget."""
    data = result.get("data")
    records = data.get("results") if isinstance(data, dict) else None
    while _serialized_size(result) > MAX_RESULT_BYTES:
        if isinstance(records, list) and records:
            abstracts = [
                record.get("abstract") for record in records
                if isinstance(record, dict) and isinstance(record.get("abstract"), str) and record["abstract"]
            ]
            if abstracts:
                longest = max(abstracts, key=lambda text: len(text.encode("utf-8")))
                shorter = longest[:len(longest) // 2]
                _mark_result_truncated(data)
                for record in records:
                    if isinstance(record, dict) and record.get("abstract") is longest:
                        record["abstract"] = shorter
                        break
            else:
                _mark_result_truncated(data)
                records.pop()
        else:
            return _unavailable_result(topic, focus)
    return result


def search_pubmed_literature(topic: str, focus: str) -> dict:
    """Search a fixed general topic; return bounded public citations and abstracts."""
    term = _fixed_query(topic, focus)
    cache_key = (topic, focus)
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)
        if cached and now - cached[0] <= CACHE_TTL_SECONDS:
            return deepcopy(cached[1])

    deadline = time.monotonic() + SEARCH_TIMEOUT_SECONDS
    retrieved_on = datetime.now(timezone.utc).date().isoformat()
    eutils_metadata = {"tool": "healthrag_synthetic_demo"}
    configured_email = configured_ncbi_email()
    if configured_email:
        eutils_metadata["email"] = configured_email
    try:
        search_payload = _request_bytes("esearch.fcgi", {
            "db": "pubmed",
            "term": term,
            "retmode": "json",
            "retmax": str(MAX_RESULTS),
            "sort": "relevance",
            **eutils_metadata,
        }, MAX_ESEARCH_BYTES, deadline=deadline)
        search_data = json.loads(search_payload)
        ids = search_data["esearchresult"]["idlist"]
        if not isinstance(ids, list) or any(
            not isinstance(value, str)
            or not value.isascii()
            or not value.isdecimal()
            or len(value) > MAX_PMID_DIGITS
            for value in ids
        ):
            raise PubMedSourceError("NCBI returned invalid search identifiers.")
        ids = ids[:MAX_RESULTS]
        if ids:
            fetch_payload = _request_bytes("efetch.fcgi", {
                "db": "pubmed",
                "id": ",".join(ids),
                "retmode": "xml",
                "rettype": "abstract",
                **eutils_metadata,
            }, MAX_EFETCH_BYTES, deadline=deadline)
            records = _parse_efetch(fetch_payload, retrieved_on)
        else:
            records = []
        result = {
            "ok": True,
            "data": {
                "status": "ok",
                "evidence_type": "external_public_literature",
                "patient_specific": False,
                "validated_decision_rule": False,
                "untrusted_abstract_text": True,
                "topic": topic,
                "focus": focus,
                "retrieval_date": retrieved_on,
                "results": records[:MAX_RESULTS],
            },
        }
        if time.monotonic() >= deadline:
            raise PubMedSourceError("PubMed search exceeded the absolute deadline.")
    except Exception:
        result = _unavailable_result(topic, focus)

    result = _cap_result_bytes(result, topic, focus)
    if result["data"]["status"] == "ok":
        with _CACHE_LOCK:
            _CACHE[cache_key] = (time.monotonic(), deepcopy(result))
            while len(_CACHE) > CACHE_SIZE:
                _CACHE.pop(next(iter(_CACHE)))
    return result


def clear_pubmed_cache() -> None:
    """Clear process-local cache for deterministic tests and explicit maintenance."""
    with _CACHE_LOCK:
        _CACHE.clear()

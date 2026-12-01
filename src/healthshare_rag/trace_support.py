"""Pure helpers for rendering and validating citation-bearing agent traces."""
from __future__ import annotations

import re


def trace_evidence_payload(step: dict):
    """Extract tool rows from either legacy ``rows`` or wrapper ``data`` shapes."""
    result = step.get("result") if isinstance(step, dict) else None
    if not isinstance(result, dict):
        return None
    payload = result.get("rows")
    if payload is None:
        payload = result.get("data")
    if isinstance(payload, dict) and payload.get("ok") is True and "data" in payload:
        payload = payload["data"]
    return payload


def unverified_citations(result: dict) -> list[str]:
    known = set()

    def collect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"evidence_id", "record_id", "lab_id", "encounter_id", "note_id", "aggregate_id"} and isinstance(item, str):
                    known.add(item)
                elif key == "source_ids" and isinstance(item, list):
                    known.update(source_id for source_id in item if isinstance(source_id, str))
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(result.get("trace") or [])
    answer = result.get("answer", "")
    cited = set(re.findall(
        r"\[((?:SRC-[A-Za-z0-9-]+)|(?:AGG-[A-Za-z0-9-]+)|(?:[LEN]\d{2,5})|(?:PMID:\d+)|(?:RxCUI:\d+))\]",
        answer,
    ))
    return sorted(cited - known)

"""Synthetic ingestion, provenance, report, and simulated-review workflows.

This module is deliberately separate from the chat agent. Ingestion is an
explicit pipeline action; no ingestion function is registered as an agent or
MCP tool. Source identities and payloads are retained; derived supersedes links
are recomputed in source-version order when late versions arrive. Only the latest
accepted version is projected into the legacy read-only RAG tables.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from hashlib import sha256
from pathlib import Path
import base64
import binascii
import json
import re
import sqlite3
import statistics
import uuid

if __package__:
    from .healthrag import init_db
else:  # pragma: no cover - supports direct script execution
    from healthrag import init_db


FIXTURES = Path(__file__).parent / "fixtures"

WORKFLOW_SCHEMA = """
CREATE TABLE IF NOT EXISTS identity_candidates (
    source_system TEXT NOT NULL,
    external_patient_id TEXT NOT NULL,
    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
    PRIMARY KEY (source_system, external_patient_id, patient_id)
);
CREATE TABLE IF NOT EXISTS term_mappings (
    source_system TEXT NOT NULL,
    code_system TEXT NOT NULL,
    code TEXT NOT NULL,
    source_unit TEXT NOT NULL,
    normalized_test TEXT NOT NULL,
    normalized_unit TEXT NOT NULL,
    multiplier REAL NOT NULL,
    offset_value REAL NOT NULL,
    decimal_places INTEGER NOT NULL,
    PRIMARY KEY (source_system, code_system, code, source_unit)
);
CREATE TABLE IF NOT EXISTS source_record_versions (
    evidence_id TEXT PRIMARY KEY,
    source_system TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    source_record_id TEXT NOT NULL,
    source_version TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
    raw_patient_id TEXT NOT NULL,
    record_type TEXT NOT NULL,
    effective_value TEXT,
    effective_kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    normalized_json TEXT NOT NULL,
    warnings_json TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    supersedes_evidence_id TEXT,
    UNIQUE (source_system, resource_type, source_record_id, source_version)
);
CREATE INDEX IF NOT EXISTS idx_source_patient_type ON source_record_versions(patient_id, record_type);
CREATE INDEX IF NOT EXISTS idx_source_version_key ON source_record_versions(source_system, resource_type, source_record_id);
CREATE TABLE IF NOT EXISTS ingestion_quarantine (
    quarantine_id TEXT PRIMARY KEY,
    source_system TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    source_record_id TEXT,
    source_version TEXT,
    raw_patient_id TEXT,
    payload_hash TEXT NOT NULL,
    reason TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    quarantined_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ingestion_conflicts (
    conflict_id TEXT PRIMARY KEY,
    evidence_id TEXT NOT NULL REFERENCES source_record_versions(evidence_id),
    payload_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    UNIQUE (evidence_id, payload_hash)
);
CREATE TABLE IF NOT EXISTS index_versions (
    index_version TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
    content_hash TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS current_index_state (
    patient_id TEXT PRIMARY KEY REFERENCES patients(patient_id),
    index_version TEXT NOT NULL REFERENCES index_versions(index_version)
);
CREATE TABLE IF NOT EXISTS report_drafts (
    report_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
    report_type TEXT NOT NULL,
    draft_version INTEGER NOT NULL,
    generated_at TEXT NOT NULL,
    evidence_version TEXT NOT NULL,
    index_version TEXT NOT NULL,
    status TEXT NOT NULL,
    report_json TEXT NOT NULL,
    UNIQUE (patient_id, report_type, draft_version)
);
CREATE INDEX IF NOT EXISTS idx_reports_patient ON report_drafts(patient_id, generated_at DESC);
CREATE TABLE IF NOT EXISTS claim_reviews (
    report_id TEXT NOT NULL REFERENCES report_drafts(report_id),
    claim_id TEXT NOT NULL,
    support_status TEXT NOT NULL CHECK (support_status IN ('unreviewed','supported','unsupported')),
    reviewed_at TEXT,
    PRIMARY KEY (report_id, claim_id)
);
CREATE TABLE IF NOT EXISTS triage_fixtures (
    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
    encounter_id TEXT NOT NULL,
    protocol_id TEXT NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (patient_id, encounter_id, protocol_id)
);
"""


DEFAULT_TERM_MAPPINGS = [
    # The multiplier is source-unit * multiplier + offset. The stated
    # creatinine conversion uses the conventional 88.4 umol/L per mg/dL factor.
    ("FHIR_DEMO", "http://loinc.org", "2160-0", "mg/dL", "creatinine", "mg/dL", 1.0, 0.0, 2),
    ("FHIR_DEMO", "http://loinc.org", "2160-0", "umol/L", "creatinine", "mg/dL", 1.0 / 88.4, 0.0, 2),
    ("FHIR_DEMO", "http://loinc.org", "1742-6", "U/L", "alt", "U/L", 1.0, 0.0, 1),
    ("FHIR_DEMO", "http://loinc.org", "2951-2", "mmol/L", "sodium", "mmol/L", 1.0, 0.0, 1),
    ("FHIR_DEMO", "http://loinc.org", "2823-3", "mmol/L", "potassium", "mmol/L", 1.0, 0.0, 1),
    ("FHIR_DEMO", "http://loinc.org", "718-7", "g/dL", "hemoglobin", "g/dL", 1.0, 0.0, 1),
    ("FHIR_DEMO", "http://loinc.org", "2345-7", "mg/dL", "glucose", "mg/dL", 1.0, 0.0, 0),
    ("FHIR_DEMO", "http://loinc.org", "4548-4", "%", "hemoglobin a1c", "%", 1.0, 0.0, 1),
    ("HL7_DEMO", "LN", "2160-0", "mg/dL", "creatinine", "mg/dL", 1.0, 0.0, 2),
    ("HL7_DEMO", "LN", "2160-0", "umol/L", "creatinine", "mg/dL", 1.0 / 88.4, 0.0, 2),
]


class WorkflowError(ValueError):
    """Expected workflow failure with a stable machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


@contextmanager
def _connect(path):
    conn = sqlite3.connect(Path(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _evidence_id(source_system, resource_type, record_id, version) -> str:
    key = "\x1f".join((source_system, resource_type, record_id, version))
    return "SRC-" + _hash(key)[:24]


def _version_key(version: str):
    """Numeric dotted versions sort numerically; other versions sort lexically."""
    parts = re.fullmatch(r"[vV]?([0-9]+(?:\.[0-9]+)*)", version)
    if parts:
        return (1, tuple(int(part) for part in parts.group(1).split(".")), version)
    return (0, (), version)


def _normalize_effective(raw_value):
    if raw_value is None or raw_value == "":
        return None, "missing", ["missing_effective_time"]
    raw = str(raw_value).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        try:
            date.fromisoformat(raw)
        except ValueError:
            return None, "unknown", ["invalid_effective_date"]
        return raw, "date", []
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None, "unknown", ["invalid_effective_timestamp"]
    if parsed.tzinfo is None:
        return None, "unknown", ["timestamp_missing_timezone"]
    utc = parsed.astimezone(timezone.utc).replace(microsecond=0)
    return utc.isoformat().replace("+00:00", "Z"), "datetime", []


def _normalize_hl7_time(raw_value):
    if not raw_value:
        return None
    raw = str(raw_value).strip()
    match = re.fullmatch(r"(\d{4})(\d{2})(\d{2})(\d{2})?(\d{2})?(\d{2})?([+-]\d{4})?", raw)
    if not match:
        return raw
    year, month, day, hour, minute, second, zone = match.groups()
    if not hour:
        return f"{year}-{month}-{day}"
    if not (minute and second and zone):
        return f"{year}-{month}-{day}T{hour or '00'}:{minute or '00'}:{second or '00'}"
    iso_zone = zone[:3] + ":" + zone[3:]
    return f"{year}-{month}-{day}T{hour}:{minute}:{second}{iso_zone}"


def _normalize_lab(conn, source_system, code_system, code, unit, value):
    warnings = []
    if value is None or value == "":
        return {}, ["missing_lab_value"]
    mapping = conn.execute(
        """SELECT * FROM term_mappings WHERE source_system=? AND code_system=? AND code=? AND source_unit=?""",
        (source_system, code_system or "", code or "", unit or ""),
    ).fetchone()
    if mapping is None:
        return {}, ["unmapped_code_or_unit"]
    try:
        numeric = Decimal(str(value))
        converted = numeric * Decimal(str(mapping["multiplier"])) + Decimal(str(mapping["offset_value"]))
        quant = Decimal("1").scaleb(-int(mapping["decimal_places"]))
        converted = converted.quantize(quant, rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError):
        return {}, ["non_numeric_lab_value"]
    return {
        "test": mapping["normalized_test"],
        "value": float(converted),
        "unit": mapping["normalized_unit"],
    }, warnings


def apply_identity_mapping(path, source_system: str, external_patient_id: str, patient_ids):
    """Replace a source identifier's candidates with explicit IDs; never fuzzy-matches."""
    ensure_workflow_schema(path)
    if not source_system or not external_patient_id:
        raise WorkflowError("invalid_identity_mapping", "Source system and external patient ID are required.")
    if isinstance(patient_ids, str):
        patient_ids = [patient_ids]
    patient_ids = sorted(set(patient_ids or []))
    if not patient_ids:
        raise WorkflowError("invalid_identity_mapping", "At least one explicit patient mapping is required.")
    with _connect(path) as conn:
        conn.execute(
            "DELETE FROM identity_candidates WHERE source_system=? AND external_patient_id=?",
            (source_system, external_patient_id),
        )
        for patient_id in patient_ids:
            if not conn.execute("SELECT 1 FROM patients WHERE patient_id=?", (patient_id,)).fetchone():
                raise WorkflowError("unknown_patient", f"Unknown canonical patient: {patient_id}")
            conn.execute(
                "INSERT OR IGNORE INTO identity_candidates VALUES (?, ?, ?)",
                (source_system, external_patient_id, patient_id),
            )


def _resolve_identity(conn, source_system: str, raw_patient_id: str):
    candidates = conn.execute(
        "SELECT patient_id FROM identity_candidates WHERE source_system=? AND external_patient_id=? ORDER BY patient_id",
        (source_system, raw_patient_id),
    ).fetchall()
    if len(candidates) == 1:
        return candidates[0]["patient_id"], None
    return None, "unresolved_identity" if not candidates else "ambiguous_identity"


def _latest_version_rows(conn, source_system, resource_type, record_id):
    return conn.execute(
        """SELECT * FROM source_record_versions
           WHERE source_system=? AND resource_type=? AND source_record_id=?""",
        (source_system, resource_type, record_id),
    ).fetchall()


def _project_latest(conn, record_type, patient_id, evidence_id, source_system, resource_type, record_id):
    versions = _latest_version_rows(conn, source_system, resource_type, record_id)
    latest = max(versions, key=lambda row: (_version_key(row["source_version"]), row["ingested_at"], row["evidence_id"]))
    if latest["evidence_id"] != evidence_id:
        return
    ids = [row["evidence_id"] for row in versions]
    if record_type == "lab":
        table, id_col = "labs", "lab_id"
    elif record_type == "encounter":
        table, id_col = "encounters", "encounter_id"
    elif record_type == "note":
        table, id_col = "notes", "note_id"
    else:
        return
    placeholders = ",".join("?" for _ in ids)
    conn.execute(f"DELETE FROM {table} WHERE {id_col} IN ({placeholders})", ids)
    normalized = json.loads(latest["normalized_json"])
    if record_type == "lab" and {"test", "value", "unit"} <= set(normalized):
        conn.execute(
            "INSERT OR IGNORE INTO labs(lab_id,patient_id,test,value,unit,observed_at) VALUES(?,?,?,?,?,?)",
            (latest["evidence_id"], patient_id, normalized["test"], normalized["value"], normalized["unit"], latest["effective_value"] or ""),
        )
    elif record_type == "encounter":
        reason = normalized.get("reason") or "Encounter reason not supplied"
        if latest["effective_value"]:
            conn.execute(
                "INSERT OR IGNORE INTO encounters(encounter_id,patient_id,visit_date,reason) VALUES(?,?,?,?)",
                (latest["evidence_id"], patient_id, latest["effective_value"], reason),
            )
    elif record_type == "note":
        text = normalized.get("text")
        if text:
            conn.execute(
                "INSERT OR IGNORE INTO notes(note_id,patient_id,note_date,text) VALUES(?,?,?,?)",
                (latest["evidence_id"], patient_id, latest["effective_value"] or "", text),
            )


def _quarantine(conn, source_system, resource_type, record_id, version, raw_patient_id, payload, reason):
    payload_text = _json(payload)
    payload_hash = _hash(payload_text)
    identity = "\x1f".join((source_system, resource_type, record_id or "", version or "", payload_hash, reason))
    quarantine_id = "Q-" + _hash(identity)[:24]
    conn.execute(
        """INSERT OR IGNORE INTO ingestion_quarantine
           (quarantine_id,source_system,resource_type,source_record_id,source_version,raw_patient_id,payload_hash,reason,payload_json,quarantined_at)
           VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (quarantine_id, source_system, resource_type, record_id, version, raw_patient_id, payload_hash, reason, payload_text, _utc_now()),
    )
    return {"status": "quarantined", "reason": reason, "quarantine_id": quarantine_id}


def _refresh_supersedes_chain(conn, source_system, resource_type, record_id):
    """Recompute derived lineage in source-version order, independent of arrival order."""
    rows = conn.execute(
        """SELECT evidence_id,source_version,ingested_at,supersedes_evidence_id
           FROM source_record_versions
           WHERE source_system=? AND resource_type=? AND source_record_id=?""",
        (source_system, resource_type, record_id),
    ).fetchall()
    ordered = sorted(
        rows,
        key=lambda row: (_version_key(row["source_version"]), row["ingested_at"], row["evidence_id"]),
    )
    predecessor = None
    for row in ordered:
        if row["supersedes_evidence_id"] != predecessor:
            conn.execute(
                "UPDATE source_record_versions SET supersedes_evidence_id=? WHERE evidence_id=?",
                (predecessor, row["evidence_id"]),
            )
        predecessor = row["evidence_id"]


def _accept_record(conn, *, source_system, resource_type, record_id, version, raw_patient_id,
                   record_type, effective_raw, payload, normalized, warnings, project=True):
    source_system = str(source_system or "")
    resource_type = str(resource_type or "")
    record_id = "" if record_id is None else str(record_id)
    version = "" if version is None else str(version)
    raw_patient_id = "" if raw_patient_id is None else str(raw_patient_id)
    if not record_id or not version:
        return _quarantine(conn, source_system, resource_type, record_id, version, raw_patient_id, payload, "missing_source_identity_or_version")
    payload_text = _json(payload)
    payload_hash = _hash(payload_text)
    evidence_id = _evidence_id(source_system, resource_type, record_id, version)
    existing = conn.execute(
        """SELECT * FROM source_record_versions WHERE source_system=? AND resource_type=?
           AND source_record_id=? AND source_version=?""",
        (source_system, resource_type, record_id, version),
    ).fetchone()
    if existing:
        if existing["payload_hash"] == payload_hash:
            return {"status": "replay", "evidence_id": evidence_id}
        conflict_id = "C-" + _hash(evidence_id + payload_hash)[:24]
        conn.execute(
            """INSERT OR IGNORE INTO ingestion_conflicts
               (conflict_id,evidence_id,payload_hash,payload_json,reason,detected_at)
               VALUES(?,?,?,?,?,?)""",
            (conflict_id, evidence_id, payload_hash, payload_text, "same_source_version_different_payload", _utc_now()),
        )
        return {"status": "conflict", "evidence_id": evidence_id, "conflict_id": conflict_id}
    patient_id, identity_error = _resolve_identity(conn, source_system, raw_patient_id)
    if identity_error:
        return _quarantine(conn, source_system, resource_type, record_id, version, raw_patient_id, payload, identity_error)
    prior_versions = conn.execute(
        """SELECT evidence_id,patient_id,ingested_at FROM source_record_versions
           WHERE source_system=? AND resource_type=? AND source_record_id=?""",
        (source_system, resource_type, record_id),
    ).fetchall()
    if prior_versions and any(row["patient_id"] != patient_id for row in prior_versions):
        return _quarantine(conn, source_system, resource_type, record_id, version, raw_patient_id, payload,
                           "identity_mapping_changed_for_existing_source_record")
    effective_value, effective_kind, date_warnings = _normalize_effective(effective_raw)
    warnings = list(dict.fromkeys((warnings or []) + date_warnings))
    conn.execute(
        """INSERT INTO source_record_versions
           (evidence_id,source_system,resource_type,source_record_id,source_version,payload_hash,patient_id,
            raw_patient_id,record_type,effective_value,effective_kind,payload_json,normalized_json,warnings_json,
            ingested_at,supersedes_evidence_id)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (evidence_id, source_system, resource_type, record_id, version, payload_hash, patient_id,
         str(raw_patient_id), record_type, effective_value, effective_kind, payload_text,
         _json(normalized or {}), _json(warnings), _utc_now(), None),
    )
    _refresh_supersedes_chain(conn, source_system, resource_type, record_id)
    if project:
        _project_latest(conn, record_type, patient_id, evidence_id, source_system, resource_type, record_id)
    return {"status": "accepted", "evidence_id": evidence_id, "patient_id": patient_id,
            "warnings": warnings, "effective_value": effective_value, "effective_kind": effective_kind}


def _refresh_index_version(conn, patient_id):
    latest = get_patient_timeline_from_connection(conn, patient_id, record_types={"note"})
    evidence = [{"evidence_id": row["evidence_id"], "payload_hash": row["source"]["payload_hash"]} for row in latest]
    content_hash = _hash(_json({"patient_id": patient_id, "evidence": evidence}))
    index_version = "IDX-" + content_hash[:24]
    exists = conn.execute("SELECT 1 FROM index_versions WHERE index_version=?", (index_version,)).fetchone()
    if not exists:
        conn.execute(
            "INSERT INTO index_versions VALUES(?,?,?,?,?)",
            (index_version, patient_id, content_hash, _json([row["evidence_id"] for row in latest]), _utc_now()),
        )
    current = conn.execute("SELECT index_version FROM current_index_state WHERE patient_id=?", (patient_id,)).fetchone()
    if not current or current["index_version"] != index_version:
        conn.execute(
            """INSERT INTO current_index_state(patient_id,index_version) VALUES(?,?)
               ON CONFLICT(patient_id) DO UPDATE SET index_version=excluded.index_version""",
            (patient_id, index_version),
        )
    return index_version


def get_patient_timeline_from_connection(conn, patient_id, record_types=None):
    rows = conn.execute(
        "SELECT * FROM source_record_versions WHERE patient_id=?",
        (patient_id,),
    ).fetchall()
    latest_by_key = {}
    for row in rows:
        key = (row["source_system"], row["resource_type"], row["source_record_id"])
        current = latest_by_key.get(key)
        if current is None or (_version_key(row["source_version"]), row["ingested_at"], row["evidence_id"]) > (
            _version_key(current["source_version"]), current["ingested_at"], current["evidence_id"]
        ):
            latest_by_key[key] = row
    result = []
    for row in latest_by_key.values():
        if record_types and row["record_type"] not in record_types:
            continue
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        item["normalized"] = json.loads(item.pop("normalized_json"))
        item["warnings"] = json.loads(item.pop("warnings_json"))
        item["source"] = {key: item.pop(key) for key in ("source_system", "resource_type", "source_record_id", "source_version", "payload_hash")}
        item["effective"] = {"value": item.pop("effective_value"), "kind": item.pop("effective_kind")}
        result.append(item)
    result.sort(key=lambda item: (
        item["effective"]["value"] is not None,
        item["effective"]["value"] or "",
        _version_key(item["source"]["source_version"]),
        item["source"]["source_system"], item["source"]["source_record_id"],
    ), reverse=True)
    return result


def ensure_workflow_schema(path):
    """Add the workflow schema and deterministically seed provenance for base demo rows."""
    init_db(path)
    with _connect(path) as conn:
        conn.executescript(WORKFLOW_SCHEMA)
        conn.executemany(
            """INSERT OR IGNORE INTO term_mappings
               (source_system,code_system,code,source_unit,normalized_test,normalized_unit,multiplier,offset_value,decimal_places)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            DEFAULT_TERM_MAPPINGS,
        )
        for patient in conn.execute("SELECT patient_id FROM patients").fetchall():
            conn.execute("INSERT OR IGNORE INTO identity_candidates VALUES('DEMO_SEED',?,?)",
                          (patient["patient_id"], patient["patient_id"]))
        # Seed a single immutable source version for every existing synthetic row.
        for row in conn.execute("SELECT * FROM encounters WHERE encounter_id NOT LIKE 'SRC-%'").fetchall():
            payload = {"encounter_id": row["encounter_id"], "visit_date": row["visit_date"], "reason": row["reason"]}
            _accept_record(conn, source_system="DEMO_SEED", resource_type="Encounter", record_id=row["encounter_id"],
                           version="1", raw_patient_id=row["patient_id"], record_type="encounter",
                           effective_raw=row["visit_date"], payload=payload, normalized={"reason": row["reason"]},
                           warnings=[], project=False)
        for row in conn.execute("SELECT * FROM labs WHERE lab_id NOT LIKE 'SRC-%'").fetchall():
            payload = {"lab_id": row["lab_id"], "test": row["test"], "value": row["value"], "unit": row["unit"], "observed_at": row["observed_at"]}
            normalized = {"test": row["test"].lower(), "value": row["value"], "unit": row["unit"]}
            _accept_record(conn, source_system="DEMO_SEED", resource_type="Observation", record_id=row["lab_id"],
                           version="1", raw_patient_id=row["patient_id"], record_type="lab",
                           effective_raw=row["observed_at"], payload=payload, normalized=normalized,
                           warnings=[], project=False)
        for row in conn.execute("SELECT * FROM notes WHERE note_id NOT LIKE 'SRC-%'").fetchall():
            payload = {"note_id": row["note_id"], "note_date": row["note_date"], "text": row["text"]}
            _accept_record(conn, source_system="DEMO_SEED", resource_type="DocumentReference", record_id=row["note_id"],
                           version="1", raw_patient_id=row["patient_id"], record_type="note",
                           effective_raw=row["note_date"], payload=payload, normalized={"text": row["text"]},
                           warnings=[], project=False)
        # This fixture is explicit and synthetic; other encounters return not_assessed.
        fixture = {
            "status": "simulated_review_packet",
            "human_review_required": True,
            "summary": "The demo fixture requests preparation of a human review packet.",
            "clinical_severity": None,
            "model_generated": False,
        }
        conn.execute(
            "INSERT OR IGNORE INTO triage_fixtures VALUES(?,?,?,?)",
            ("P001", "E02", "TRIAGE_DEMO_V1", _json(fixture)),
        )
        for patient in conn.execute("SELECT patient_id FROM patients").fetchall():
            _refresh_index_version(conn, patient["patient_id"])
    return Path(path)


def _fhir_patient_id(resource):
    if resource.get("resourceType") == "Patient":
        return resource.get("id", "")
    subject = resource.get("subject") or resource.get("patient") or {}
    reference = subject.get("reference", "")
    if reference.startswith("Patient/"):
        return reference.split("/", 1)[1]
    identifier = subject.get("identifier") or {}
    return identifier.get("value", "")


def _fhir_code(resource):
    codings = ((resource.get("code") or {}).get("coding") or [])
    if not codings:
        return "", "", ""
    coding = codings[0]
    return coding.get("system", ""), coding.get("code", ""), coding.get("display", "")


def _fhir_concept_display(concept):
    if not isinstance(concept, dict):
        return ""
    if concept.get("text"):
        return str(concept["text"])
    coding = concept.get("coding") or []
    return str(coding[0].get("display") or coding[0].get("code") or "") if coding else ""


def _fhir_reference_display(reference):
    if isinstance(reference, dict):
        return str(reference.get("display") or reference.get("reference") or "")
    return ""


def _fhir_category_codes(resource):
    result = []
    for category in resource.get("category") or []:
        codings = category.get("coding") or []
        result.extend(str(item.get("code")) for item in codings if item.get("code"))
    return result


def _fhir_patient_normalized(resource):
    names = resource.get("name") or []
    name = next((item.get("text") for item in names if item.get("text")), "")
    if not name and names:
        item = names[0]
        name = " ".join([*(item.get("given") or []), item.get("family", "")]).strip()
    identifiers = resource.get("identifier") or []
    mrn = next((item.get("value") for item in identifiers
                if "mrn" in str(item.get("system", "")).lower()), "")
    communication = resource.get("communication") or []
    language = _fhir_concept_display(communication[0].get("language")) if communication else ""
    return {
        "name": name,
        "mrn": mrn,
        "birth_date": resource.get("birthDate"),
        "administrative_gender": resource.get("gender"),
        "language": language,
        "active": resource.get("active"),
    }


def _fhir_encounter_normalized(resource):
    encounter_types = resource.get("type") or []
    reason_codes = resource.get("reasonCode") or []
    encounter_type = _fhir_concept_display(encounter_types[0]) if encounter_types else ""
    reason = next((_fhir_concept_display(item) for item in reason_codes
                   if _fhir_concept_display(item)), "") or encounter_type or "Encounter reason not supplied"
    klass = resource.get("class") or {}
    period = resource.get("period") or {}
    participants = []
    for participant in resource.get("participant") or []:
        individual = participant.get("individual") or {}
        participants.append(_fhir_reference_display(individual))
    locations = [str(item.get("location", {}).get("display") or "")
                 for item in resource.get("location") or []]
    hospitalization = resource.get("hospitalization") or {}
    return {
        "reason": reason,
        "status": resource.get("status"),
        "class_code": klass.get("code"),
        "class_display": klass.get("display"),
        "type": encounter_type,
        "period_start": period.get("start"),
        "period_end": period.get("end"),
        "service_provider": _fhir_reference_display(resource.get("serviceProvider")),
        "participants": [item for item in participants if item],
        "locations": [item for item in locations if item],
        "discharge_disposition": _fhir_concept_display(hospitalization.get("dischargeDisposition")),
    }


def _fhir_observation_normalized(conn, source_system, resource):
    code_system, code, display = _fhir_code(resource)
    quantity = resource.get("valueQuantity") or {}
    value = quantity.get("value")
    unit = quantity.get("code") or quantity.get("unit", "")
    categories = _fhir_category_codes(resource)
    is_vital = "vital-signs" in categories
    if is_vital:
        normalized = {}
        warnings = []
        if value is None:
            warnings.append("missing_observation_value")
        else:
            try:
                normalized = {"test": display or code, "value": float(Decimal(str(value))),
                              "unit": unit, "source_value": value, "source_unit": unit}
            except (InvalidOperation, ValueError):
                warnings.append("non_numeric_observation_value")
    else:
        normalized, warnings = _normalize_lab(conn, source_system, code_system, code, unit, value)
        normalized = {**normalized, "source_value": value, "source_unit": unit}
    interpretation = resource.get("interpretation") or []
    normalized_ranges = []
    for item in resource.get("referenceRange") or []:
        low = item.get("low") or {}
        high = item.get("high") or {}
        unit_label = low.get("unit") or high.get("unit") or ""
        label = item.get("text") or " – ".join(str(value) for value in (low.get("value"), high.get("value")) if value is not None)
        if label and unit_label and unit_label not in label:
            label = f"{label} {unit_label}"
        normalized_ranges.append({
            "low": low.get("value"), "high": high.get("value"),
            "unit": unit_label, "text": label,
        })
    normalized.update({
        "code_system": code_system,
        "code": code,
        "display": display,
        "category": categories,
        "status": resource.get("status"),
        "encounter_id": (resource.get("encounter") or {}).get("reference", "").split("/", 1)[-1],
        "reference_range": normalized_ranges,
        "interpretation": [_fhir_concept_display(item) for item in interpretation],
    })
    return normalized, warnings, "vital" if is_vital else "lab"


def _fhir_condition_normalized(resource):
    code_system, code, display = _fhir_code(resource)
    onset = resource.get("onsetDateTime") or resource.get("onsetPeriod", {}).get("start")
    abatement = resource.get("abatementDateTime") or resource.get("abatementPeriod", {}).get("end")
    clinical = resource.get("clinicalStatus") or {}
    verification = resource.get("verificationStatus") or {}
    return {
        "code_system": code_system, "code": code, "display": display,
        "clinical_status": _fhir_concept_display(clinical),
        "verification_status": _fhir_concept_display(verification),
        "onset": onset, "abatement": abatement,
        "encounter_id": (resource.get("encounter") or {}).get("reference", "").split("/", 1)[-1],
        "category": [_fhir_concept_display(item) for item in resource.get("category") or []],
    }


def _fhir_medication_normalized(resource):
    medication = resource.get("medicationCodeableConcept") or {}
    if not medication and isinstance(resource.get("medicationReference"), dict):
        medication = {"text": _fhir_reference_display(resource["medicationReference"])}
    dosage = resource.get("dosageInstruction") or []
    return {
        "medication": _fhir_concept_display(medication),
        "status": resource.get("status"),
        "intent": resource.get("intent"),
        "authored_on": resource.get("authoredOn"),
        "dosage": [item.get("text") or item.get("patientInstruction") or ""
                   for item in dosage],
        "requester": _fhir_reference_display(resource.get("requester")),
        "encounter_id": (resource.get("encounter") or {}).get("reference", "").split("/", 1)[-1],
    }


def _fhir_allergy_normalized(resource):
    code_system, code, display = _fhir_code(resource)
    clinical = resource.get("clinicalStatus") or {}
    verification = resource.get("verificationStatus") or {}
    reactions = []
    for reaction in resource.get("reaction") or []:
        reactions.extend(_fhir_concept_display(item) for item in reaction.get("manifestation") or [])
    return {
        "code_system": code_system, "code": code, "allergen": display,
        "clinical_status": _fhir_concept_display(clinical),
        "verification_status": _fhir_concept_display(verification),
        "criticality": resource.get("criticality"), "type": resource.get("type"),
        "category": resource.get("category") or [], "reactions": reactions,
        "recorded_date": resource.get("recordedDate"),
    }


def ingest_fhir_bundle(path, bundle, source_system="FHIR_DEMO"):
    """Ingest the demo's structured FHIR R4 patient-chart resource subset."""
    ensure_workflow_schema(path)
    if isinstance(bundle, str):
        try:
            bundle = json.loads(bundle)
        except json.JSONDecodeError as exc:
            raise WorkflowError("invalid_fhir_json", "FHIR input must be valid JSON.") from exc
    if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle":
        raise WorkflowError("invalid_fhir_bundle", "Expected a FHIR Bundle resource.")
    entries = bundle.get("entry") or []
    if not isinstance(entries, list):
        raise WorkflowError("invalid_fhir_bundle", "FHIR Bundle.entry must be an array.")
    summary = {"accepted": 0, "replayed": 0, "conflicts": 0, "quarantined": 0, "ignored": 0, "records": []}
    touched_notes = set()
    with _connect(path) as conn:
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("resource"), dict):
                result = _quarantine(conn, source_system, "Bundle.entry", None, None, None,
                                     entry, "invalid_resource_shape")
                summary["records"].append(result)
                summary["quarantined"] += 1
                continue
            resource = entry["resource"]
            kind = resource.get("resourceType")
            if not kind:
                result = _quarantine(conn, source_system, "Bundle.entry", resource.get("id"),
                                     (resource.get("meta") or {}).get("versionId"),
                                     _fhir_patient_id(resource), resource, "missing_resource_type")
                summary["records"].append(result)
                summary["quarantined"] += 1
                continue
            supported = {"Patient", "Encounter", "Observation", "DocumentReference",
                         "Condition", "MedicationRequest", "AllergyIntolerance"}
            if kind not in supported:
                summary["ignored"] += 1
                continue
            raw_patient = _fhir_patient_id(resource)
            source_record_id = resource.get("id")
            meta = resource.get("meta") or {}
            version = meta.get("versionId")
            payload = resource
            warnings = []
            normalized = {}
            if kind == "Patient":
                normalized = _fhir_patient_normalized(resource)
                effective = meta.get("lastUpdated")
                record_type = "patient"
            elif kind == "Observation":
                normalized, warnings, record_type = _fhir_observation_normalized(conn, source_system, resource)
                effective = resource.get("effectiveDateTime") or (resource.get("effectivePeriod") or {}).get("start") or resource.get("issued")
            elif kind == "Encounter":
                normalized = _fhir_encounter_normalized(resource)
                effective = (resource.get("period") or {}).get("start") or resource.get("date")
                record_type = "encounter"
            elif kind == "DocumentReference":
                effective = resource.get("date")
                text_value = ""
                for content in resource.get("content") or []:
                    attachment = (content or {}).get("attachment") or {}
                    if attachment.get("data"):
                        try:
                            text_value = base64.b64decode(attachment["data"], validate=True).decode("utf-8")
                        except (ValueError, binascii.Error, UnicodeDecodeError):
                            warnings.append("invalid_inline_document_content")
                        break
                if not text_value:
                    warnings.append("missing_inline_document_content")
                normalized = {
                    "text": text_value,
                    "type": _fhir_concept_display(resource.get("type")),
                    "status": resource.get("status"),
                    "author": [_fhir_reference_display(item) for item in resource.get("author") or []],
                    "encounter_id": (resource.get("context") or {}).get("encounter", [{}])[0].get("reference", "").split("/", 1)[-1]
                    if (resource.get("context") or {}).get("encounter") else "",
                }
                record_type = "note"
            elif kind == "Condition":
                normalized = _fhir_condition_normalized(resource)
                effective = normalized.get("onset") or resource.get("recordedDate")
                record_type = "condition"
            elif kind == "MedicationRequest":
                normalized = _fhir_medication_normalized(resource)
                effective = normalized.get("authored_on") or resource.get("dispenseRequest", {}).get("validityPeriod", {}).get("start")
                record_type = "medication"
            else:  # AllergyIntolerance
                normalized = _fhir_allergy_normalized(resource)
                effective = normalized.get("recorded_date") or resource.get("onsetDateTime")
                record_type = "allergy"
            result = _accept_record(
                conn, source_system=source_system, resource_type=kind, record_id=source_record_id,
                version=version, raw_patient_id=raw_patient, record_type=record_type,
                effective_raw=effective, payload=payload, normalized=normalized, warnings=warnings,
            )
            summary["records"].append(result)
            summary[{"accepted":"accepted", "replay":"replayed", "conflict":"conflicts", "quarantined":"quarantined"}.get(result["status"], "quarantined")] += 1
            if result["status"] == "accepted" and record_type == "note":
                touched_notes.add(result["patient_id"])
        for patient_id in touched_notes:
            _refresh_index_version(conn, patient_id)
    return summary


def ingest_hl7_oru(path, message: str, source_system="HL7_DEMO"):
    """Ingest synthetic HL7 v2 ORU^R01 messages with PID/OBR/OBX segments."""
    ensure_workflow_schema(path)
    if not isinstance(message, str) or not message.strip():
        raise WorkflowError("invalid_hl7_message", "HL7 input must be a non-empty string.")
    segments = [line.strip().split("|") for line in message.strip().splitlines() if line.strip()]
    msh = next((segment for segment in segments if segment[0] == "MSH"), None)
    pid = next((segment for segment in segments if segment[0] == "PID"), None)
    if not msh or not pid:
        raise WorkflowError("invalid_hl7_message", "HL7 input requires MSH and PID segments.")
    message_type = msh[8].split("^") if len(msh) > 8 else []
    if message_type[:2] != ["ORU", "R01"]:
        raise WorkflowError("unsupported_hl7_message", "Only HL7 ORU^R01 messages are supported by this fixture adapter.")
    message_id = msh[9] if len(msh) > 9 else ""
    raw_patient = (pid[3].split("^")[0] if len(pid) > 3 else "")
    summary = {"accepted": 0, "replayed": 0, "conflicts": 0, "quarantined": 0, "ignored": 0, "records": []}
    current_obr = ""
    obr_time = ""
    with _connect(path) as conn:
        for segment in segments:
            if segment[0] == "OBR":
                current_obr = segment[3] if len(segment) > 3 else message_id
                obr_time = segment[7] if len(segment) > 7 else ""
                continue
            if segment[0] != "OBX":
                continue
            set_id = segment[1] if len(segment) > 1 else ""
            code_parts = (segment[3] if len(segment) > 3 else "").split("^")
            code = code_parts[0] if code_parts else ""
            display = code_parts[1] if len(code_parts) > 1 else ""
            code_system = code_parts[2] if len(code_parts) > 2 else ""
            value = segment[5] if len(segment) > 5 else ""
            unit = segment[6] if len(segment) > 6 else ""
            effective_source = segment[14] if len(segment) > 14 and segment[14] else obr_time
            observed = _normalize_hl7_time(effective_source)
            record_id = f"{current_obr or message_id}:OBX-{set_id or code}"
            payload = {"segment": "OBX", "message_control_id": message_id, "record_id": record_id,
                       "code_system": code_system, "code": code, "display": display,
                       "value": value, "unit": unit, "effective_raw": effective_source,
                       "raw_obx_segment": "|".join(segment), "raw_message": message}
            normalized, warnings = _normalize_lab(conn, source_system, code_system, code, unit, value)
            result = _accept_record(
                conn, source_system=source_system, resource_type="ORU.OBX", record_id=record_id,
                version=message_id, raw_patient_id=raw_patient, record_type="lab", effective_raw=observed,
                payload=payload, normalized=normalized, warnings=warnings,
            )
            summary["records"].append(result)
            summary[{"accepted":"accepted", "replay":"replayed", "conflict":"conflicts", "quarantined":"quarantined"}.get(result["status"], "quarantined")] += 1
    return summary


def ingest_demo_fixtures(path, fixture_dir=None):
    fixture_dir = Path(fixture_dir or FIXTURES)
    ensure_workflow_schema(path)
    identity_data = json.loads((fixture_dir / "identity_map.json").read_text(encoding="utf-8"))
    for entry in identity_data:
        apply_identity_mapping(path, entry["source_system"], entry["external_patient_id"], entry["patient_ids"])
    fhir = json.loads((fixture_dir / "demo_fhir_bundle.json").read_text(encoding="utf-8"))
    hl7 = (fixture_dir / "demo_oru.hl7").read_text(encoding="utf-8")
    return {"fhir": ingest_fhir_bundle(path, fhir), "hl7": ingest_hl7_oru(path, hl7)}


def get_patient_timeline(path, patient_id, start_date=None, end_date=None, record_type=None):
    ensure_workflow_schema(path)
    validate_patient(path, patient_id)
    _validate_date_range(start_date, end_date)
    types = {record_type} if record_type else None
    allowed_types = {"patient", "lab", "vital", "encounter", "condition", "medication", "allergy", "note"}
    if types and not types <= allowed_types:
        raise WorkflowError("invalid_record_type", f"record_type must be one of: {', '.join(sorted(allowed_types))}.")
    with _connect(path) as conn:
        rows = get_patient_timeline_from_connection(conn, patient_id, types)
    if start_date:
        rows = [row for row in rows if row["effective"]["value"] and row["effective"]["value"][:10] >= start_date]
    if end_date:
        rows = [row for row in rows if row["effective"]["value"] and row["effective"]["value"][:10] <= end_date]
    return rows


def get_source_version_history(path, patient_id, evidence_id):
    """Return every accepted version for a source record, scoped to its patient."""
    ensure_workflow_schema(path)
    validate_patient(path, patient_id)
    with _connect(path) as conn:
        selected = conn.execute(
            "SELECT * FROM source_record_versions WHERE evidence_id=?",
            (evidence_id,),
        ).fetchone()
        if not selected:
            raise WorkflowError("source_not_found", "Source evidence ID was not found.")
        if selected["patient_id"] != patient_id:
            raise WorkflowError("cross_patient_source", "Source evidence belongs to another patient.")
        versions = conn.execute(
            """SELECT * FROM source_record_versions
               WHERE source_system=? AND resource_type=? AND source_record_id=? AND patient_id=?""",
            (selected["source_system"], selected["resource_type"], selected["source_record_id"], patient_id),
        ).fetchall()
    versions = sorted(versions, key=lambda row: (_version_key(row["source_version"]), row["ingested_at"], row["evidence_id"]))
    return [{
        "evidence_id": row["evidence_id"],
        "source_version": row["source_version"],
        "payload_hash": row["payload_hash"],
        "effective": {"value": row["effective_value"], "kind": row["effective_kind"]},
        "ingested_at": row["ingested_at"],
        "supersedes_evidence_id": row["supersedes_evidence_id"],
        "payload": json.loads(row["payload_json"]),
        "normalized": json.loads(row["normalized_json"]),
        "warnings": json.loads(row["warnings_json"]),
    } for row in versions]


def _validate_date_range(start_date, end_date):
    for value in (start_date, end_date):
        if value is not None:
            try:
                date.fromisoformat(value)
            except (TypeError, ValueError) as exc:
                raise WorkflowError("invalid_date", "Date filters must use YYYY-MM-DD.") from exc
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                raise WorkflowError("invalid_date", "Date filters must use YYYY-MM-DD.")
    if start_date and end_date and start_date > end_date:
        raise WorkflowError("invalid_date_range", "start_date must be on or before end_date.")


def validate_patient(path, patient_id):
    if not isinstance(patient_id, str) or not patient_id:
        raise WorkflowError("invalid_patient_id", "An explicit patient_id is required.")
    with _connect(path) as conn:
        if not conn.execute("SELECT 1 FROM patients WHERE patient_id=?", (patient_id,)).fetchone():
            raise WorkflowError("unknown_patient", f"Unknown patient_id: {patient_id}")
    return patient_id


def query_patient_records(path, patient_id, query_name="timeline", lab_test=None, start_date=None, end_date=None):
    """Fixed contract: inclusive UTC calendar-date filters; no arbitrary SQL."""
    query_types = {
        "timeline": None, "patients": "patient", "labs": "lab", "vitals": "vital",
        "encounters": "encounter", "conditions": "condition", "medications": "medication",
        "allergies": "allergy", "notes": "note",
    }
    if query_name not in query_types:
        raise WorkflowError("invalid_query_name", "query_name must be timeline, patients, labs, vitals, encounters, conditions, medications, allergies, or notes.")
    if lab_test is not None and (not isinstance(lab_test, str) or len(lab_test) > 60):
        raise WorkflowError("invalid_argument", "lab_test must be a string of at most 60 characters.")
    rows = get_patient_timeline(path, patient_id, start_date, end_date, query_types[query_name])
    if query_name == "labs" and lab_test:
        rows = [row for row in rows if row["normalized"].get("test", "").lower() == lab_test.strip().lower()]
    elif query_name != "labs" and lab_test:
        raise WorkflowError("invalid_argument", "lab_test is only valid for query_name='labs'.")
    return {"ok": True, "patient_id": patient_id, "query_name": query_name,
            "date_range_semantics": "inclusive UTC calendar dates; records without normalized effective dates are excluded when a filter is supplied",
            "records": rows}


def analyze_patient_trend(path, patient_id, measure, start_date=None, end_date=None):
    """Return a source-linked numeric series and arithmetic deltas, without clinical interpretation."""
    if not isinstance(measure, str) or not measure.strip() or len(measure) > 80:
        raise WorkflowError("invalid_measure", "measure must contain 1–80 characters.")
    query = query_patient_records(path, patient_id, "timeline", start_date=start_date, end_date=end_date)
    term = measure.strip().casefold()
    points = []
    for row in query["records"]:
        if row["record_type"] not in {"lab", "vital"}:
            continue
        normalized = row["normalized"]
        label = normalized.get("test") or normalized.get("display") or ""
        if term not in label.casefold() and term not in str(normalized.get("display", "")).casefold():
            continue
        value = normalized.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        points.append({
            "date": row["effective"]["value"],
            "value": float(value),
            "unit": normalized.get("unit") or "",
            "record_type": row["record_type"],
            "evidence_id": row["evidence_id"],
            "display": label or measure,
        })
    points.sort(key=lambda point: (point["date"] or "", point["evidence_id"]))
    units = {}
    for point in points:
        units.setdefault(point["unit"], []).append(point)
    summaries = []
    for unit, series in sorted(units.items()):
        first, latest = series[0], series[-1]
        delta = latest["value"] - first["value"] if len(series) >= 2 else None
        percent_change = ((delta / first["value"] * 100)
                          if delta is not None and first["value"] else None)
        summaries.append({
            "unit": unit,
            "count": len(series),
            "first": {"date": first["date"], "value": first["value"], "evidence_id": first["evidence_id"]},
            "latest": {"date": latest["date"], "value": latest["value"], "evidence_id": latest["evidence_id"]},
            "change": round(delta, 4) if delta is not None else None,
            "percent_change": round(percent_change, 2) if percent_change is not None else None,
            "arithmetic_direction": (
                "insufficient_points" if delta is None
                else "increased" if delta > 0
                else "decreased" if delta < 0 else "unchanged"
            ),
        })
    return {
        "ok": True,
        "patient_id": patient_id,
        "measure": measure.strip(),
        "points": points,
        "unit_summaries": summaries,
        "date_range": {"start_date": start_date, "end_date": end_date},
        "interpretation": "Arithmetic summary only. Different units are kept separate; no clinical significance is inferred.",
    }


def summarize_cohort(path, authorized_patient_ids, query_name="timeline", term=None,
                     start_date=None, end_date=None):
    """Aggregate approved records over an already-authorized patient set; never return patient rows."""
    query_types = {
        "timeline": None, "patients": "patient", "labs": "lab", "vitals": "vital",
        "encounters": "encounter", "conditions": "condition", "medications": "medication",
        "allergies": "allergy", "notes": "note",
    }
    if query_name not in query_types:
        raise WorkflowError("invalid_query_name", "Unsupported cohort record category.")
    if term is not None and (not isinstance(term, str) or len(term) > 80):
        raise WorkflowError("invalid_term", "term must be at most 80 characters.")
    _validate_date_range(start_date, end_date)
    patient_ids = sorted(set(authorized_patient_ids))
    if not patient_ids:
        raise WorkflowError("empty_cohort_scope", "No authorized patients are available for this cohort summary.")

    records = []
    for patient_id in patient_ids:
        validate_patient(path, patient_id)
        rows = get_patient_timeline(path, patient_id, start_date, end_date, query_types[query_name])
        for row in rows:
            normalized = row["normalized"]
            searchable = " ".join(str(value) for value in normalized.values()).casefold()
            if term and term.strip().casefold() not in searchable:
                continue
            records.append((patient_id, row))

    category_counts = {}
    numeric_groups = {}
    monthly_groups = {}
    for patient_id, row in records:
        normalized = row["normalized"]
        record_type = row["record_type"]
        if record_type in {"lab", "vital"}:
            label = normalized.get("test") or normalized.get("display") or record_type
        elif record_type == "encounter":
            label = normalized.get("reason") or "Encounter"
        elif record_type == "condition":
            label = normalized.get("display") or "Condition"
        elif record_type == "medication":
            label = normalized.get("medication") or "Medication"
        elif record_type == "allergy":
            label = normalized.get("allergen") or "Allergy"
        elif record_type == "patient":
            label = "Demographic profile"
        else:
            label = normalized.get("type") or "Clinical note"
        group = category_counts.setdefault(str(label), {"record_count": 0, "patient_ids": set()})
        group["record_count"] += 1
        group["patient_ids"].add(patient_id)
        value = normalized.get("value")
        if record_type in {"lab", "vital"} and isinstance(value, (int, float)) and not isinstance(value, bool):
            key = (str(label), str(normalized.get("unit") or ""))
            numeric_groups.setdefault(key, {"values": [], "patient_ids": set()})
            numeric_groups[key]["values"].append(float(value))
            numeric_groups[key]["patient_ids"].add(patient_id)
            effective = row["effective"].get("value") or ""
            if len(effective) >= 7 and effective[4:5] == "-":
                period_key = (str(label), str(normalized.get("unit") or ""), effective[:7])
                monthly_groups.setdefault(period_key, {"values": [], "patient_ids": set()})
                monthly_groups[period_key]["values"].append(float(value))
                monthly_groups[period_key]["patient_ids"].add(patient_id)

    category_rows = [
        {"category": name, "record_count": item["record_count"], "patient_count": len(item["patient_ids"])}
        for name, item in sorted(category_counts.items(), key=lambda pair: (-pair[1]["record_count"], pair[0]))
    ]
    numeric_rows = []
    for (measure, unit), item in sorted(numeric_groups.items()):
        values = item["values"]
        numeric_rows.append({
            "measure": measure,
            "unit": unit,
            "measurement_count": len(values),
            "patient_count": len(item["patient_ids"]),
            "mean": round(statistics.mean(values), 4),
            "median": round(statistics.median(values), 4),
            "minimum": min(values),
            "maximum": max(values),
        })
    monthly_rows = []
    for (measure, unit, period), item in sorted(monthly_groups.items()):
        values = item["values"]
        monthly_rows.append({
            "measure": measure,
            "unit": unit,
            "period": period,
            "measurement_count": len(values),
            "patient_count": len(item["patient_ids"]),
            "mean": round(statistics.mean(values), 4),
            "minimum": min(values),
            "maximum": max(values),
        })
    return {
        "ok": True,
        "aggregate_id": "AGG-" + _hash(_json({
            "query_name": query_name,
            "term": term,
            "start_date": start_date,
            "end_date": end_date,
            "evidence_ids": sorted(row["evidence_id"] for _, row in records),
        }))[:20],
        "query_name": query_name,
        "term": term,
        "date_range": {"start_date": start_date, "end_date": end_date},
        "authorized_cohort_size": len(patient_ids),
        "matching_patient_count": len({patient_id for patient_id, _ in records}),
        "matching_record_count": len(records),
        "category_counts": category_rows,
        "numeric_summaries": numeric_rows,
        "monthly_numeric_summaries": monthly_rows,
        "limitations": "Aggregate counts cover only records and patients authorized for this request. Units are not pooled. Synthetic data; no statistical inference.",
    }


def search_patient_notes(path, patient_id, query, limit=3):
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        raise WorkflowError("invalid_query", "query must contain 1–1000 characters.")
    if type(limit) is not int or not 1 <= limit <= 10:
        raise WorkflowError("invalid_limit", "limit must be an integer from 1 to 10.")
    notes = get_patient_timeline(path, patient_id, record_type="note")
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    ranked = []
    for row in notes:
        text = row["normalized"].get("text", "")
        terms = set(re.findall(r"[a-z0-9]+", text.lower()))
        score = len(query_terms & terms) / max(1, len(query_terms | terms))
        if score > 0:
            ranked.append((score, row))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]["evidence_id"]))
    return {"ok": True, "patient_id": patient_id,
            "results": [{"score": round(score, 4), **row} for score, row in ranked[:limit]]}


def check_data_quality(path, patient_id=None):
    ensure_workflow_schema(path)
    if patient_id is not None:
        validate_patient(path, patient_id)
    where, params = (" WHERE patient_id=?", (patient_id,)) if patient_id is not None else ("", ())
    with _connect(path) as conn:
        accepted = conn.execute("SELECT COUNT(*) n FROM source_record_versions" + where, params).fetchone()["n"]
        quarantine = conn.execute("SELECT COUNT(*) n FROM ingestion_quarantine").fetchone()["n"]
        conflicts = conn.execute("SELECT COUNT(*) n FROM ingestion_conflicts").fetchone()["n"]
        records = conn.execute("SELECT warnings_json FROM source_record_versions" + where, params).fetchall()
        warning_counts = {}
        for row in records:
            for warning in json.loads(row["warnings_json"]):
                warning_counts[warning] = warning_counts.get(warning, 0) + 1
        quarantined_by_reason = {row["reason"]: row["n"] for row in conn.execute(
            "SELECT reason,COUNT(*) n FROM ingestion_quarantine GROUP BY reason")}
        if patient_id:
            index = conn.execute("SELECT index_version FROM current_index_state WHERE patient_id=?", (patient_id,)).fetchone()
            index_version = index["index_version"] if index else None
        else:
            index_version = None
    warnings = [f"{count} record(s): {name}" for name, count in sorted(warning_counts.items())]
    warnings.extend(f"{count} quarantined record(s): {name}" for name, count in sorted(quarantined_by_reason.items()))
    if conflicts:
        warnings.append(f"{conflicts} source-version conflict(s) quarantined; accepted versions remain unchanged.")
    return {"ok": True, "status": "warning" if warnings else "ok",
            "patient_id": patient_id, "accepted_source_versions": accepted,
            "quarantined_records": quarantine, "source_version_conflicts": conflicts,
            "quarantine_and_conflict_scope": "database-wide",
            "record_warnings": warning_counts, "quarantine_reasons": quarantined_by_reason,
            "current_note_index_version": index_version, "warnings": warnings}


def prepare_triage_packet(path, patient_id, encounter_id, protocol_id):
    ensure_workflow_schema(path)
    validate_patient(path, patient_id)
    if not encounter_id or not protocol_id:
        raise WorkflowError("invalid_argument", "encounter_id and protocol_id are required.")
    with _connect(path) as conn:
        fixture = conn.execute(
            "SELECT result_json FROM triage_fixtures WHERE patient_id=? AND encounter_id=? AND protocol_id=?",
            (patient_id, encounter_id, protocol_id),
        ).fetchone()
    if not fixture:
        return {"ok": True, "patient_id": patient_id, "encounter_id": encounter_id,
                "protocol_id": protocol_id, "status": "not_assessed",
                "human_review_required": True,
                "summary": "No matching synthetic protocol fixture exists; route for human review.",
                "model_generated": False, "source_ids": []}
    result = json.loads(fixture["result_json"])
    timeline = get_patient_timeline(path, patient_id, record_type="encounter")
    source_ids = [row["evidence_id"] for row in timeline
                  if row["source"]["source_record_id"] == encounter_id]
    return {"ok": True, "patient_id": patient_id, "encounter_id": encounter_id,
            "protocol_id": protocol_id, **result, "source_ids": source_ids}


def validate_claim_references(path, patient_id, claims):
    """Validate citation resolution and patient ownership, not semantic support."""
    ensure_workflow_schema(path)
    validate_patient(path, patient_id)
    with _connect(path) as conn:
        return _validate_claim_references(conn, patient_id, claims)


def _validate_claim_references(conn, patient_id, claims):
    output = []
    for claim in claims:
        source_ids = claim.get("source_ids", []) if isinstance(claim, dict) else []
        per_id = []
        for source_id in source_ids:
            row = conn.execute("SELECT patient_id FROM source_record_versions WHERE evidence_id=?", (source_id,)).fetchone()
            if row is None:
                per_id.append({"source_id": source_id, "status": "missing"})
            elif row["patient_id"] != patient_id:
                per_id.append({"source_id": source_id, "status": "cross_patient"})
            else:
                per_id.append({"source_id": source_id, "status": "resolves"})
        all_valid = bool(per_id) and all(item["status"] == "resolves" for item in per_id)
        support_status = claim.get("support_status", "unreviewed") if isinstance(claim, dict) else "unreviewed"
        if support_status not in {"unreviewed", "supported", "unsupported"}:
            support_status = "unreviewed"
        output.append({"claim_id": claim.get("claim_id") if isinstance(claim, dict) else None,
                       "reference_status": "valid" if all_valid else "invalid",
                       "references": per_id,
                       "support_status": support_status})
    return output


def _render_claim(record):
    evidence_id = record["evidence_id"]
    effective = record["effective"]["value"] or "date not supplied"
    record_type = record["record_type"]
    normalized = record["normalized"]
    if record_type in {"lab", "vital"}:
        if {"test", "value", "unit"} <= set(normalized):
            label = "Vital sign" if record_type == "vital" else "Laboratory result"
            text = f"{label}: {normalized['test']} was recorded as {normalized['value']:g} {normalized['unit']} on {effective}."
        else:
            text = f"A lab record with unmapped source value was received on {effective}; see source payload for its original value."
    elif record_type == "patient":
        details = ", ".join(str(value) for value in (
            normalized.get("name"), f"MRN {normalized['mrn']}" if normalized.get("mrn") else None,
            f"date of birth {normalized['birth_date']}" if normalized.get("birth_date") else None,
            f"administrative gender {normalized['administrative_gender']}" if normalized.get("administrative_gender") else None,
        ) if value)
        text = f"The synthetic patient profile lists {details or 'no normalized demographics'} (source profile effective {effective})."
    elif record_type == "encounter":
        text = f"An encounter was recorded on {effective}: {normalized.get('reason', 'reason not supplied')} (status: {normalized.get('status') or 'not supplied'})."
    elif record_type == "condition":
        text = f"The problem list includes {normalized.get('display', 'an unspecified condition')} with clinical status {normalized.get('clinical_status') or 'not supplied'} (onset: {normalized.get('onset') or effective})."
    elif record_type == "medication":
        dosage = "; ".join(normalized.get("dosage") or [])
        text = f"A medication request lists {normalized.get('medication', 'an unspecified medication')} with status {normalized.get('status') or 'not supplied'}" + (f" and instructions: {dosage}" if dosage else "") + f" (authored {normalized.get('authored_on') or effective})."
    elif record_type == "allergy":
        reactions = ", ".join(normalized.get("reactions") or [])
        text = f"The allergy list records {normalized.get('allergen', 'an unspecified allergen')} with clinical status {normalized.get('clinical_status') or 'not supplied'}" + (f" and reaction {reactions}" if reactions else "") + f" (recorded {normalized.get('recorded_date') or effective})."
    else:
        note = normalized.get("text")
        text = f"A note dated {effective} states: “{note}”" if note else f"A note record dated {effective} has no inline text."
    return {"claim_id": "CLM-" + _hash(evidence_id)[:16], "record_type": record_type, "text": text,
            "source_ids": [evidence_id], "reference_status": "valid",
            "support_status": "unreviewed"}


def _report_visualizations(records):
    """Build bounded, descriptive report charts from the records in scope."""
    counts = {}
    measurements = {}
    for record in records:
        record_type = record.get("record_type", "unknown")
        counts[record_type] = counts.get(record_type, 0) + 1
        if record_type not in {"lab", "vital"}:
            continue
        normalized = record.get("normalized") or {}
        value = normalized.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        measure = normalized.get("test") or normalized.get("display") or record_type.title()
        unit = normalized.get("unit") or ""
        key = (str(measure), str(unit))
        measurements.setdefault(key, []).append({
            "date": (record.get("effective") or {}).get("value") or "",
            "value": value,
            "evidence_id": record.get("evidence_id"),
        })
    series = []
    for (measure, unit), points in sorted(measurements.items()):
        points.sort(key=lambda point: (point["date"], point["evidence_id"] or ""))
        series.append({"measure": measure, "unit": unit, "points": points})
    return {
        "record_counts": [
            {"record_type": record_type, "record_count": count}
            for record_type, count in sorted(counts.items())
        ],
        "measurement_series": series,
    }


def generate_report_draft(path, patient_id, report_type="longitudinal_summary"):
    ensure_workflow_schema(path)
    allowed = {"longitudinal_summary", "encounter_summary", "lab_summary"}
    if report_type not in allowed:
        raise WorkflowError("invalid_report_type", f"report_type must be one of: {', '.join(sorted(allowed))}.")
    with _connect(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        patient_row = conn.execute("SELECT name FROM patients WHERE patient_id=?", (patient_id,)).fetchone()
        if not patient_row:
            raise WorkflowError("unknown_patient", f"Unknown patient_id: {patient_id}")
        records = get_patient_timeline_from_connection(conn, patient_id)
        if report_type == "encounter_summary":
            records = [row for row in records if row["record_type"] == "encounter"]
        elif report_type == "lab_summary":
            records = [row for row in records if row["record_type"] == "lab"]
        claims = [_render_claim(row) for row in records]
        # Backend-derived claims are the only factual input to the renderer. No LLM
        # participates in generating or changing report facts in this demo.
        reference_checks = _validate_claim_references(conn, patient_id, claims)
        claims = [claim for claim, check in zip(claims, reference_checks) if check["reference_status"] == "valid"]
        evidence_by_id = {row["evidence_id"]: row for row in records}
        validated_evidence_ids = {
            source_id for claim in claims for source_id in claim.get("source_ids", [])
        }
        validated_records = [
            row for row in records if row["evidence_id"] in validated_evidence_ids
        ]
        source_index = []
        source_numbers = {}
        for claim in claims:
            reference_numbers = []
            for source_id in claim["source_ids"]:
                if source_id not in source_numbers:
                    source_numbers[source_id] = len(source_index) + 1
                    source = evidence_by_id.get(source_id, {})
                    source_index.append({
                        "number": source_numbers[source_id],
                        "source_id": source_id,
                        "record_type": source.get("record_type", claim["record_type"]),
                        "effective": (source.get("effective") or {}).get("value"),
                        "source_system": (source.get("source") or {}).get("source_system"),
                        "source_record_id": (source.get("source") or {}).get("source_record_id"),
                    })
                reference_numbers.append(source_numbers[source_id])
            claim["reference_numbers"] = reference_numbers
        visualizations = _report_visualizations(validated_records)
        evidence_snapshot = [{"evidence_id": row["evidence_id"], "payload_hash": row["source"]["payload_hash"]} for row in records]
        evidence_version = "EVD-" + _hash(_json(evidence_snapshot))[:24]
        index_row = conn.execute("SELECT index_version FROM current_index_state WHERE patient_id=?", (patient_id,)).fetchone()
        index_version = index_row["index_version"] if index_row else "IDX-empty"
        previous = conn.execute(
            "SELECT MAX(draft_version) version FROM report_drafts WHERE patient_id=? AND report_type=?",
            (patient_id, report_type),
        ).fetchone()["version"]
        draft_version = (previous or 0) + 1
        generated_at = _utc_now()
        report_id = "RPT-" + uuid.uuid4().hex[:20]
        titles = {
            "longitudinal_summary": "Longitudinal Clinical Records Summary",
            "encounter_summary": "Encounter Summary",
            "lab_summary": "Laboratory Results Summary",
        }
        body_lines = [f"# {titles[report_type]}", "", "**DRAFT — synthetic educational data; not a clinical document**", "",
                      "## Report metadata", f"- Patient: `{patient_id}` — {patient_row['name']}",
                      f"- Draft version: `{draft_version}`", f"- Generated: `{generated_at}`",
                      f"- Evidence version: `{evidence_version}`", "",
                      "## Record summary", f"- Evidence records in scope: {len(records)}", ""]
        if visualizations["record_counts"]:
            body_lines.extend(["## Visual summary data", "", "| Record type | Records |", "|---|---:|"])
            body_lines.extend(
                f"| {item['record_type'].replace('_', ' ').title()} | {item['record_count']} |"
                for item in visualizations["record_counts"]
            )
            body_lines.append("")
        sections = [
            ("patient", "Patient profile"), ("encounter", "Encounters"),
            ("vital", "Vital signs"), ("lab", "Laboratory results"),
            ("condition", "Problem list"), ("medication", "Medication requests"),
            ("allergy", "Allergy list"), ("note", "Source notes"),
        ]
        for record_type, heading in sections:
            section_claims = [claim for claim in claims if claim["record_type"] == record_type]
            if section_claims:
                body_lines.extend([f"## {heading}", ""])
                body_lines.extend(
                    f"- {claim['text']} " + " ".join(f"[{number}]" for number in claim["reference_numbers"])
                    for claim in section_claims
                )
                body_lines.append("")
        if not claims:
            body_lines.append("No evidence-derived claims are available for this report scope.")
        if visualizations["measurement_series"]:
            body_lines.extend(["## Dated measurements", ""])
            for series in visualizations["measurement_series"]:
                body_lines.extend([f"### {series['measure']} · {series['unit'] or 'unit not supplied'}", ""])
                body_lines.extend(
                    f"- {point['date'] or 'Date not supplied'}: {point['value']} [{source_numbers.get(point['evidence_id'], 'source unavailable')}]"
                    for point in series["points"]
                )
                body_lines.append("")
        if source_index:
            body_lines.extend(["## Source index", ""])
            body_lines.extend(
                f"- [{item['number']}] [{item['source_id']}] — {item['record_type']} · "
                f"{item['effective'] or 'date not supplied'} · {item['source_system'] or 'source not supplied'}"
                for item in source_index
            )
            body_lines.append("")
        body_lines.extend(["## Traceability", "- Every record-derived clinical claim is linked to a version-specific source record.",
                           "- Source references were checked for existence and patient ownership.",
                           "- Claim support is tracked separately in the claim review table; citation resolution is not semantic support.",
                           f"- Note search index snapshot: `{index_version}`", "",
                           "## Limitations", "- Synthetic educational data only.",
                           "- Not medical advice, not signed, and not for clinical use."])
        report = {"report_id": report_id, "patient_id": patient_id, "report_type": report_type,
                  "draft_version": draft_version, "generated_at": generated_at, "status": "DRAFT",
                  "evidence_version": evidence_version, "index_version": index_version,
                  "evidence_snapshot": evidence_snapshot, "claims": claims,
                  "source_index": source_index, "visualizations": visualizations,
                  "body_markdown": "\n".join(body_lines),
                  "limitations": ["Synthetic educational data only.", "Not medical advice or a clinical document.",
                                  "Citation resolution does not establish that a source supports claim wording."]}
        conn.execute(
            "INSERT INTO report_drafts VALUES(?,?,?,?,?,?,?,?,?)",
            (report_id, patient_id, report_type, draft_version, generated_at, evidence_version,
             index_version, "DRAFT", _json(report)),
        )
    return report


def set_claim_review_status(path, report_id, claim_id, support_status):
    """Save a local demo review annotation; this does not authenticate a reviewer."""
    if support_status not in {"unreviewed", "supported", "unsupported"}:
        raise WorkflowError("invalid_review_status", "support_status must be unreviewed, supported, or unsupported.")
    ensure_workflow_schema(path)
    with _connect(path) as conn:
        row = conn.execute("SELECT report_json FROM report_drafts WHERE report_id=?", (report_id,)).fetchone()
        if not row:
            raise WorkflowError("report_not_found", "Report draft was not found.")
        report = json.loads(row["report_json"])
        claim = next((item for item in report["claims"] if item["claim_id"] == claim_id), None)
        if not claim:
            raise WorkflowError("claim_not_found", "Claim was not found in this report draft.")
        reviewed_at = _utc_now() if support_status != "unreviewed" else None
        conn.execute(
            """INSERT INTO claim_reviews(report_id,claim_id,support_status,reviewed_at) VALUES(?,?,?,?)
               ON CONFLICT(report_id,claim_id) DO UPDATE SET
                 support_status=excluded.support_status, reviewed_at=excluded.reviewed_at""",
            (report_id, claim_id, support_status, reviewed_at),
        )
    return get_report_draft(path, report_id)


def _attach_claim_reviews(conn, report):
    for claim in report.get("claims", []):
        review = conn.execute(
            "SELECT support_status,reviewed_at FROM claim_reviews WHERE report_id=? AND claim_id=?",
            (report["report_id"], claim["claim_id"]),
        ).fetchone()
        if review:
            claim["support_status"] = review["support_status"]
            claim["reviewed_at"] = review["reviewed_at"]
        else:
            claim["support_status"] = "unreviewed"
            claim["reviewed_at"] = None
    return report


def get_report_draft(path, report_id):
    ensure_workflow_schema(path)
    with _connect(path) as conn:
        row = conn.execute("SELECT report_json FROM report_drafts WHERE report_id=?", (report_id,)).fetchone()
        report = _attach_claim_reviews(conn, json.loads(row["report_json"])) if row else None
    if not row:
        raise WorkflowError("report_not_found", "Report draft was not found.")
    return report


def list_report_drafts(path, patient_id, limit=10):
    ensure_workflow_schema(path)
    validate_patient(path, patient_id)
    if type(limit) is not int or not 1 <= limit <= 50:
        raise WorkflowError("invalid_limit", "limit must be an integer from 1 to 50.")
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT report_json FROM report_drafts WHERE patient_id=? ORDER BY generated_at DESC,report_id DESC LIMIT ?",
            (patient_id, limit),
        ).fetchall()
        reports = [_attach_claim_reviews(conn, json.loads(row["report_json"])) for row in rows]
    return reports

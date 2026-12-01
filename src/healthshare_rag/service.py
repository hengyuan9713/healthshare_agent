"""Headless HealthRAG application service.

The CLI and MCP adapters call this service. The service exposes named workflows and
registered tools; it does not expose SQL, shell commands, or an LLM by default.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, Callable
import os
import re
import sqlite3
import uuid
from collections.abc import Mapping
from urllib.parse import quote_plus

import yaml

if __package__:
    from .workflows import (
        WorkflowError,
        check_data_quality,
        ensure_workflow_schema,
        generate_report_draft,
        get_patient_timeline,
        get_report_draft,
        get_source_version_history,
        ingest_demo_fixtures,
        list_report_drafts,
        analyze_patient_trend,
        prepare_triage_packet,
        query_patient_records,
        search_patient_notes,
        set_claim_review_status,
        summarize_cohort,
    )
else:  # pragma: no cover - supports direct execution from this package directory
    from workflows import (
        WorkflowError,
        check_data_quality,
        ensure_workflow_schema,
        generate_report_draft,
        get_patient_timeline,
        get_report_draft,
        get_source_version_history,
        ingest_demo_fixtures,
        list_report_drafts,
        analyze_patient_trend,
        prepare_triage_packet,
        query_patient_records,
        search_patient_notes,
        set_claim_review_status,
        summarize_cohort,
    )


class HealthRAGError(ValueError):
    """Expected service failure with a stable code safe to return to callers."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ExecutionContext:
    """Authorization and tracing data established by an access adapter."""

    principal_id: str
    authorized_patient_ids: frozenset[str]
    permissions: frozenset[str]
    interface: str
    request_id: str

    @classmethod
    def local_demo(cls, patient_ids, interface: str) -> "ExecutionContext":
        """Local synthetic-data profile; this is not production authentication."""
        return cls(
            principal_id="local-synthetic-demo",
            authorized_patient_ids=frozenset(patient_ids),
            permissions=frozenset({
                "records:read", "quality:read", "triage:prepare", "reports:read",
                "reports:write", "data:ingest", "cohort:read",
            }),
            interface=interface,
            request_id=uuid.uuid4().hex,
        )


@dataclass(frozen=True)
class ToolDefinition:
    tool_id: str
    name: str
    description: str
    input_schema: dict[str, Any]
    permission: str
    read_only: bool
    handler: Callable[[ExecutionContext, dict[str, Any]], Any]
    tags: tuple[str, ...] = ()

    def metadata(self, include_schema: bool = False) -> dict[str, Any]:
        item = {
            "id": self.tool_id,
            "name": self.name,
            "description": self.description,
            "permission": self.permission,
            "read_only": self.read_only,
            "tags": list(self.tags),
        }
        if include_schema:
            item["input_schema"] = self.input_schema
        return item


@dataclass(frozen=True)
class SkillDefinition:
    name: str
    description: str
    path: Path
    metadata: dict[str, Any]
    body: str

    def summary(self) -> dict[str, Any]:
        result = {"name": self.name, "description": self.description}
        tags = self.metadata.get("tags")
        if isinstance(tags, list):
            result["tags"] = tags
        return result


def default_database_path() -> Path:
    configured = os.getenv("HEALTHSHARE_DB")
    if configured:
        return Path(configured).expanduser()
    checkout_db = Path(__file__).resolve().parents[2] / "data" / "demo.sqlite"
    if checkout_db.exists():
        return checkout_db
    return Path.home() / ".healthrag" / "demo.sqlite"


def configured_data_backend(value: str | None = None) -> str:
    """Select Mongo when this checkout has its local Mongo config, else SQLite."""
    configured = os.getenv("HEALTHRAG_DATA_BACKEND") if value is None else value
    if isinstance(configured, str) and configured.strip():
        backend = configured.strip().lower()
    else:
        project_root = Path(__file__).resolve().parents[2]
        env_file = Path(os.getenv("MONGO_ENV_FILE", project_root / ".env.mongo")).expanduser()
        if not env_file.is_absolute():
            env_file = project_root / env_file
        backend = "mongo" if env_file.is_file() else "sqlite"
    if backend not in {"sqlite", "mongo"}:
        raise ValueError("HEALTHRAG_DATA_BACKEND must be 'sqlite' or 'mongo'.")
    return backend


def backend_child_environment() -> dict[str, str]:
    """Return only the backend settings a local MCP child needs."""
    backend = configured_data_backend()
    values = {"HEALTHRAG_DATA_BACKEND": backend}
    if backend == "mongo":
        project_root = Path(__file__).resolve().parents[2]
        configured_file = Path(os.getenv("MONGO_ENV_FILE", project_root / ".env.mongo")).expanduser()
        if not configured_file.is_absolute():
            configured_file = project_root / configured_file
        values["MONGO_ENV_FILE"] = str(configured_file.resolve())
        for key in (
            "HEALTHRAG_MONGO_URI", "HEALTHRAG_MONGO_DATABASE", "HEALTHRAG_MONGO_COLLECTION",
            "MONGO_DATABASE", "MONGO_COLLECTION", "MONGO_INITDB_ROOT_USERNAME",
            "MONGO_INITDB_ROOT_PASSWORD",
        ):
            if key in os.environ:
                values[key] = os.environ[key]
    return values


class HealthRAGService:
    """Application operations shared by user-facing and agent-facing adapters."""

    MAX_RESOURCE_BYTES = 100_000

    def __init__(self, database_path: str | Path | None = None, skill_dirs=None):
        self.database_path = Path(database_path).expanduser() if database_path else default_database_path()
        self.data_backend = configured_data_backend()
        self._builtin_skill_dir = Path(__file__).parent / "skills"
        self._skill_dirs = [Path(p).expanduser() for p in (skill_dirs or self._configured_skill_dirs())]
        self._skills: dict[str, SkillDefinition] = {}
        self._tools: dict[str, ToolDefinition] = {}
        self._register_tools()
        self.refresh_skills()

    @property
    def database_ready(self) -> bool:
        if self.data_backend == "mongo":
            try:
                capabilities = self._run_mongo(lambda backend: backend.capabilities())
                return capabilities.status == "ok" and any(
                    item.resource_type == "Patient" for item in capabilities.resources
                )
            except Exception:
                return False
        if not self.database_path.is_file():
            return False
        try:
            uri = self.database_path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                tables = {row[0] for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()}
            return {"patients", "source_record_versions"} <= tables
        except sqlite3.Error:
            return False

    def initialize_demo_data(self):
        """Explicitly create/migrate and seed this local synthetic demo database."""
        if self.data_backend == "mongo":
            try:
                patients = self.list_patients()
            except HealthRAGError as exc:
                raise HealthRAGError(
                    "mongo_not_ready",
                    "The configured Mongo database is unavailable or has no verified patient population.",
                ) from exc
            if not patients:
                raise HealthRAGError(
                    "mongo_not_ready",
                    "The configured Mongo database is unavailable or has no verified patient population.",
                )
            return {"ok": True, "backend": "mongo", "database_ready": True,
                    "patient_count": len(patients), "initialized": False,
                    "message": "Using the imported synthetic Mongo population."}
        was_ready = self.database_ready
        try:
            ensure_workflow_schema(self.database_path)
        except WorkflowError as exc:
            raise HealthRAGError(exc.code, exc.message) from exc
        return {"ok": True, "database": str(self.database_path),
                "already_initialized": was_ready, "database_ready": True}

    def _require_database_ready(self):
        if not self.database_ready:
            if self.data_backend == "mongo":
                raise HealthRAGError(
                    "mongo_not_ready",
                    "The configured Mongo database is unavailable or has no verified patient population.",
                )
            raise HealthRAGError(
                "database_not_initialized",
                "The demo database is not initialized. Run `healthrag init` first.",
            )

    @staticmethod
    def _new_mongo_backend():
        if __package__:
            from .fhir_mongo import MongoFHIRBackend
        else:  # pragma: no cover - supports direct Streamlit script execution
            from fhir_mongo import MongoFHIRBackend

        uri = os.getenv("HEALTHRAG_MONGO_URI", "").strip()
        if not uri:
            project_root = Path(__file__).resolve().parents[2]
            env_file = Path(os.getenv("MONGO_ENV_FILE", project_root / ".env.mongo")).expanduser()
            if not env_file.is_absolute():
                env_file = project_root / env_file
            if __package__:
                from .synthea import _mongo_credentials
            else:  # pragma: no cover - supports direct Streamlit script execution
                from synthea import _mongo_credentials

            username, password = _mongo_credentials(env_file)
            uri = (
                f"mongodb://{quote_plus(username)}:{quote_plus(password)}"
                "@127.0.0.1:27018/?authSource=admin"
            )
        database_name = (
            os.getenv("HEALTHRAG_MONGO_DATABASE")
            or os.getenv("MONGO_DATABASE")
            or "healthrag_synthea"
        )
        collection_name = (
            os.getenv("HEALTHRAG_MONGO_COLLECTION")
            or os.getenv("MONGO_COLLECTION")
            or "fhir_resources"
        )
        return MongoFHIRBackend(
            uri,
            database_name=database_name,
            collection_name=collection_name,
        )

    @classmethod
    def _run_mongo(cls, operation):
        """Run one async Mongo operation safely from the synchronous service API."""
        def run():
            async def invoke():
                backend = cls._new_mongo_backend()
                try:
                    return await operation(backend)
                finally:
                    await backend.close()

            return asyncio.run(invoke())

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return run()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="healthrag-mongo") as pool:
            return pool.submit(run).result()

    @staticmethod
    def _configured_skill_dirs():
        configured = os.getenv("HEALTHRAG_SKILL_DIRS", "")
        return [p for p in configured.split(os.pathsep) if p.strip()]

    def demo_context(self, interface: str, patient_id: str | None = None) -> ExecutionContext:
        """Create a local synthetic-data context for this demo deployment only."""
        if self.data_backend == "mongo":
            patient_ids = {row["patient_id"] for row in self.list_patients()}
            if patient_id is not None:
                if patient_id not in patient_ids:
                    raise HealthRAGError("unknown_patient", "Unknown patient_id.")
                patient_ids = {patient_id}
            return ExecutionContext.local_demo(patient_ids, interface)
        self._require_database_ready()
        with closing(sqlite3.connect(self.database_path)) as conn:
            rows = conn.execute("SELECT patient_id FROM patients ORDER BY patient_id").fetchall()
        patient_ids = {row[0] for row in rows}
        if patient_id is not None:
            if patient_id not in patient_ids:
                raise HealthRAGError("unknown_patient", "Unknown patient_id.")
            patient_ids = {patient_id}
        return ExecutionContext.local_demo(patient_ids, interface)

    def _register_tools(self):
        patient = {"type": "string", "minLength": 1, "maxLength": 64}
        date = {"type": ["string", "null"], "pattern": "^\\d{4}-\\d{2}-\\d{2}$"}

        def add(name, description, properties, required, permission, read_only, handler, tags=()):
            self._tools[f"healthrag.{name}"] = ToolDefinition(
                tool_id=f"healthrag.{name}", name=name, description=description,
                input_schema={
                    "type": "object", "properties": properties,
                    "required": required, "additionalProperties": False,
                }, permission=permission, read_only=read_only, handler=handler, tags=tuple(tags),
            )

        add("query_patient_records", "Read a fixed record category for one authorized synthetic patient.", {
            "patient_id": patient,
            "query_name": {"type": "string", "enum": [
                "timeline", "patients", "labs", "vitals", "encounters", "conditions",
                "medications", "allergies", "notes",
            ], "default": "timeline"},
            "lab_test": {"type": ["string", "null"], "maxLength": 60},
            "start_date": date, "end_date": date,
        }, ["patient_id"], "records:read", True,
            lambda ctx, args: query_patient_records(self.database_path, **args),
            tags=("records", "patient", "demographics", "labs", "laboratory", "vitals", "conditions",
                  "medications", "allergies", "encounters", "notes", "timeline"))
        add("search_notes", "Search narrative notes for one authorized synthetic patient.", {
            "patient_id": patient, "query": {"type": "string", "minLength": 1, "maxLength": 1000},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 3},
        }, ["patient_id", "query"], "records:read", True,
            lambda ctx, args: search_patient_notes(self.database_path, **args),
            tags=("notes", "narrative", "search", "clinical context"))
        add("analyze_patient_trends", "Return chronological numeric lab or vital measurements with source IDs and arithmetic deltas; it does not infer clinical significance.", {
            "patient_id": patient,
            "measure": {"type": "string", "minLength": 1, "maxLength": 80},
            "start_date": date, "end_date": date,
        }, ["patient_id", "measure"], "records:read", True,
            lambda ctx, args: analyze_patient_trend(self.database_path, **args),
            tags=("trend", "time series", "laboratory", "vitals", "change", "analytics"))
        add("summarize_cohort", "Return aggregate counts and unit-separated numeric summaries over only this caller's authorized patient cohort; never returns patient-level rows.", {
            "query_name": {"type": "string", "enum": [
                "timeline", "patients", "labs", "vitals", "encounters", "conditions",
                "medications", "allergies", "notes",
            ]},
            "term": {"type": ["string", "null"], "maxLength": 80},
            "start_date": date, "end_date": date,
        }, ["query_name"], "cohort:read", True,
            lambda ctx, args: summarize_cohort(
                self.database_path, ctx.authorized_patient_ids, **args
            ),
            tags=("cohort", "population", "aggregate", "analytics", "measures", "trends"))
        add("replay_demo_fixtures", "Replay the bundled synthetic FHIR R4 and HL7 v2 ORU fixtures. Exact replays are idempotent; conflicting versions are quarantined.", {}, [],
            "data:ingest", False,
            lambda ctx, args: ingest_demo_fixtures(self.database_path),
            tags=("pipeline", "ingestion", "FHIR", "HL7", "replay", "interoperability"))
        add("check_data_quality", "Summarize provenance and data-quality state for one patient.", {
            "patient_id": patient,
        }, ["patient_id"], "quality:read", True,
            lambda ctx, args: check_data_quality(self.database_path, **args),
            tags=("quality", "provenance", "ingestion", "index"))
        add("get_patient_timeline", "Read the latest accepted record versions and their provenance.", {
            "patient_id": patient, "start_date": date, "end_date": date,
        }, ["patient_id"], "records:read", True,
            lambda ctx, args: {"ok": True, "patient_id": args["patient_id"],
                               "records": get_patient_timeline(self.database_path, **args)},
            tags=("timeline", "provenance", "records", "patient"))
        add("get_source_version_history", "Read accepted versions for a patient-scoped evidence ID.", {
            "patient_id": patient, "evidence_id": {"type": "string", "minLength": 1, "maxLength": 128},
        }, ["patient_id", "evidence_id"], "records:read", True,
            lambda ctx, args: {"ok": True, "patient_id": args["patient_id"],
                               "versions": get_source_version_history(self.database_path, **args)},
            tags=("source", "evidence", "citation", "version history", "provenance"))
        add("prepare_triage_packet", "Return the fixed synthetic review fixture or a not-assessed result.", {
            "patient_id": patient, "encounter_id": {"type": "string", "minLength": 1, "maxLength": 64},
            "protocol_id": {"type": "string", "minLength": 1, "maxLength": 64},
        }, ["patient_id", "encounter_id", "protocol_id"], "triage:prepare", True,
            lambda ctx, args: prepare_triage_packet(self.database_path, **args),
            tags=("triage", "encounter", "review", "human review"))
        add("generate_report_draft", "Persist a deterministic, source-linked synthetic report draft.", {
            "patient_id": patient,
            "report_type": {"type": "string", "enum": ["longitudinal_summary", "encounter_summary", "lab_summary"], "default": "longitudinal_summary"},
        }, ["patient_id"], "reports:write", False,
            lambda ctx, args: generate_report_draft(self.database_path, **args),
            tags=("report", "draft", "summary", "citation", "provenance"))

    def _validate_arguments(self, tool: ToolDefinition, arguments: Any) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise HealthRAGError("invalid_arguments", "Tool arguments must be a JSON object.")
        schema = tool.input_schema
        properties = schema["properties"]
        unknown = sorted(set(arguments) - set(properties))
        if unknown:
            raise HealthRAGError("invalid_arguments", f"Unknown argument(s): {', '.join(unknown)}.")
        missing = [key for key in schema["required"] if key not in arguments]
        if missing:
            raise HealthRAGError("invalid_arguments", f"Missing required argument(s): {', '.join(missing)}.")
        normalized = dict(arguments)
        for key, spec in properties.items():
            if key not in normalized:
                if "default" in spec:
                    normalized[key] = spec["default"]
                continue
            value = normalized[key]
            types = spec["type"] if isinstance(spec["type"], list) else [spec["type"]]
            actual = "null" if value is None else "boolean" if isinstance(value, bool) else "integer" if isinstance(value, int) else "number" if isinstance(value, float) else "string" if isinstance(value, str) else "object" if isinstance(value, dict) else "array" if isinstance(value, list) else "unknown"
            type_matches = actual in types or (actual == "integer" and "number" in types)
            if not type_matches:
                raise HealthRAGError("invalid_arguments", f"Argument '{key}' has the wrong type.")
            if value is None:
                continue
            if "enum" in spec and value not in spec["enum"]:
                raise HealthRAGError("invalid_arguments", f"Argument '{key}' must be one of: {', '.join(spec['enum'])}.")
            if isinstance(value, (str, list, dict)) and "minLength" in spec and len(value) < spec["minLength"]:
                raise HealthRAGError("invalid_arguments", f"Argument '{key}' is too short.")
            if isinstance(value, (str, list, dict)) and "maxLength" in spec and len(value) > spec["maxLength"]:
                raise HealthRAGError("invalid_arguments", f"Argument '{key}' is too long.")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if "minimum" in spec and value < spec["minimum"]:
                    raise HealthRAGError("invalid_arguments", f"Argument '{key}' is below its minimum.")
                if "maximum" in spec and value > spec["maximum"]:
                    raise HealthRAGError("invalid_arguments", f"Argument '{key}' is above its maximum.")
        return normalized

    @staticmethod
    def _check_patient_scope(context: ExecutionContext, arguments: dict[str, Any]):
        patient_id = arguments.get("patient_id")
        if not patient_id:
            raise HealthRAGError("invalid_patient_id", "An explicit patient_id is required.")
        if patient_id not in context.authorized_patient_ids:
            raise HealthRAGError("patient_forbidden", "The request is outside this context's patient scope.")

    @staticmethod
    def _compact_rows(rows):
        compact = []
        for row in rows:
            if not isinstance(row, dict):
                compact.append(row)
                continue
            item = {key: row[key] for key in (
                "evidence_id", "patient_id", "record_type", "effective", "ingested_at",
                "supersedes_evidence_id", "normalized", "warnings",
            ) if key in row}
            source = row.get("source")
            if isinstance(source, dict):
                item["source"] = {key: source[key] for key in (
                    "source_system", "resource_type", "source_record_id", "source_version",
                ) if key in source}
            if "score" in row:
                item["score"] = row["score"]
            compact.append(item)
        return compact

    @staticmethod
    def _fhir_display(value):
        if not isinstance(value, dict):
            return ""
        direct_display = value.get("display")
        if isinstance(direct_display, str) and direct_display.strip():
            return " ".join(direct_display.split())[:300]
        text = value.get("text")
        if isinstance(text, str) and text.strip():
            return " ".join(text.split())[:300]
        codings = value.get("coding")
        if isinstance(codings, list):
            for coding in codings[:5]:
                if not isinstance(coding, dict):
                    continue
                for key in ("display", "code"):
                    item = coding.get(key)
                    if isinstance(item, str) and item.strip():
                        return " ".join(item.split())[:300]
        return ""

    @staticmethod
    def _fhir_effective(resource: dict, resource_type: str):
        candidates = {
            "Observation": (
                resource.get("effectiveDateTime"),
                (resource.get("effectivePeriod") or {}).get("start") if isinstance(resource.get("effectivePeriod"), dict) else None,
                resource.get("effectiveInstant"), resource.get("issued"),
            ),
            "Encounter": (
                (resource.get("period") or {}).get("start") if isinstance(resource.get("period"), dict) else None,
                resource.get("date"),
            ),
            "Condition": (
                resource.get("onsetDateTime"),
                (resource.get("onsetPeriod") or {}).get("start") if isinstance(resource.get("onsetPeriod"), dict) else None,
                resource.get("recordedDate"),
            ),
            "MedicationRequest": (resource.get("authoredOn"),),
            "AllergyIntolerance": (resource.get("onsetDateTime"), resource.get("recordedDate")),
            "DocumentReference": (resource.get("date"),),
            "Patient": (resource.get("birthDate"),),
        }.get(resource_type, ())
        return next((item.strip() for item in candidates if isinstance(item, str) and item.strip()), None)

    @classmethod
    def _mongo_record_row(cls, record, patient_id: str):
        resource = record.resource
        resource_type = record.resource_type
        resource_id = record.resource_id
        source = {
            "source_system": "Synthea MongoDB",
            "resource_type": resource_type,
            "source_record_id": resource_id,
            "source_version": (
                (resource.get("meta") or {}).get("versionId")
                if isinstance(resource.get("meta"), dict) else None
            ) or record.evidence.get("resource_sha256", "")[:16],
            "payload_hash": record.evidence.get("resource_sha256", ""),
            "bundle_hash": record.evidence.get("bundle_sha256", ""),
        }
        record_type = "note" if resource_type == "DocumentReference" else resource_type.casefold()
        normalized: dict[str, Any] = {}

        if resource_type == "Patient":
            names = resource.get("name")
            name = ""
            if isinstance(names, list) and names and isinstance(names[0], dict):
                item = names[0]
                name = item.get("text", "") if isinstance(item.get("text"), str) else ""
                if not name:
                    given = item.get("given")
                    parts = [value.strip() for value in given[:5] if isinstance(value, str) and value.strip()] if isinstance(given, list) else []
                    family = item.get("family")
                    if isinstance(family, str) and family.strip():
                        parts.append(family.strip())
                    name = " ".join(parts)
            identifiers = resource.get("identifier")
            mrn = ""
            if isinstance(identifiers, list):
                mrn = next((item.get("value", "") for item in identifiers[:5]
                            if isinstance(item, dict) and isinstance(item.get("value"), str)), "")
            normalized = {
                "name": " ".join(name.split())[:200] or patient_id,
                "mrn": mrn,
                "birth_date": resource.get("birthDate"),
                "administrative_gender": resource.get("gender"),
                "language": cls._fhir_display(resource.get("communication", [{}])[0].get("language"))
                if isinstance(resource.get("communication"), list) and resource.get("communication")
                and isinstance(resource.get("communication")[0], dict) else "",
                "active": resource.get("active"),
            }
            record_type = "patient"
        elif resource_type == "Observation":
            code = cls._fhir_display(resource.get("code")) or "Observation"
            categories = resource.get("category") if isinstance(resource.get("category"), list) else []
            category_values = [
                cls._fhir_display(item) for item in categories[:5] if isinstance(item, dict)
            ]
            category_text = " ".join(category_values).casefold()
            category_codes = []
            for item in categories[:5]:
                if isinstance(item, dict) and isinstance(item.get("coding"), list):
                    category_codes.extend(
                        str(coding.get("code", "")).casefold()
                        for coding in item["coding"][:5] if isinstance(coding, dict)
                    )
            if "vital-signs" in category_codes or "vital" in category_text:
                record_type = "vital"
            elif "laboratory" in category_text or "lab" in category_codes:
                record_type = "lab"
            else:
                record_type = "observation"
            quantity = resource.get("valueQuantity") if isinstance(resource.get("valueQuantity"), dict) else {}
            value = quantity.get("value")
            unit = quantity.get("unit") or quantity.get("code") or ""
            if value is None:
                for field in ("valueString", "valueInteger", "valueBoolean", "valueCodeableConcept"):
                    candidate = resource.get(field)
                    if candidate is not None:
                        value = cls._fhir_display(candidate) if field == "valueCodeableConcept" else candidate
                        break
            components = []
            for component in resource.get("component", [])[:5] if isinstance(resource.get("component"), list) else []:
                if not isinstance(component, dict):
                    continue
                component_quantity = component.get("valueQuantity")
                component_quantity = component_quantity if isinstance(component_quantity, dict) else {}
                component_value = component_quantity.get("value")
                component_unit = component_quantity.get("unit") or component_quantity.get("code") or ""
                if component_value is None:
                    component_value = component.get("valueString")
                components.append({
                    "test": cls._fhir_display(component.get("code")) or "Component",
                    "value": component_value,
                    "unit": component_unit,
                })
            ref_ranges = []
            for item in resource.get("referenceRange", [])[:3] if isinstance(resource.get("referenceRange"), list) else []:
                if not isinstance(item, dict):
                    continue
                low = item.get("low") if isinstance(item.get("low"), dict) else {}
                high = item.get("high") if isinstance(item.get("high"), dict) else {}
                ref_ranges.append({
                    "low": low.get("value"), "high": high.get("value"),
                    "text": item.get("text", ""),
                })
            normalized = {
                "test": code, "display": code, "value": value, "unit": unit,
                "status": resource.get("status"), "category": category_values,
                "interpretation": cls._fhir_display(resource.get("interpretation", [{}])[0])
                if isinstance(resource.get("interpretation"), list) and resource.get("interpretation")
                and isinstance(resource.get("interpretation")[0], dict) else "",
                "components": components, "reference_range": ref_ranges,
                "encounter_id": ((resource.get("encounter") or {}).get("reference", "").rsplit("/", 1)[-1]
                                 if isinstance(resource.get("encounter"), dict) else ""),
            }
        elif resource_type == "Encounter":
            encounter_class = resource.get("class") if isinstance(resource.get("class"), dict) else {}
            types = resource.get("type") if isinstance(resource.get("type"), list) else []
            reasons = resource.get("reasonCode") if isinstance(resource.get("reasonCode"), list) else []
            locations = resource.get("location") if isinstance(resource.get("location"), list) else []
            normalized = {
                "status": resource.get("status"),
                "class_code": encounter_class.get("code", ""),
                "class_display": encounter_class.get("display", ""),
                "type": next((cls._fhir_display(item) for item in types[:5] if isinstance(item, dict)), ""),
                "reason": next((cls._fhir_display(item) for item in reasons[:5] if isinstance(item, dict)), ""),
                "locations": [item.get("location", {}).get("display", "") for item in locations[:3]
                              if isinstance(item, dict) and isinstance(item.get("location"), dict)],
                "service_provider": (resource.get("serviceProvider") or {}).get("display", "")
                if isinstance(resource.get("serviceProvider"), dict) else "",
            }
            record_type = "encounter"
        elif resource_type == "Condition":
            normalized = {
                "display": cls._fhir_display(resource.get("code")) or "Condition",
                "clinical_status": cls._fhir_display(resource.get("clinicalStatus")),
                "verification_status": cls._fhir_display(resource.get("verificationStatus")),
                "category": [cls._fhir_display(item) for item in resource.get("category", [])[:4]
                             if isinstance(item, dict)] if isinstance(resource.get("category"), list) else [],
                "onset": cls._fhir_effective(resource, resource_type),
                "encounter_id": ((resource.get("encounter") or {}).get("reference", "").rsplit("/", 1)[-1]
                                 if isinstance(resource.get("encounter"), dict) else ""),
            }
            record_type = "condition"
        elif resource_type == "MedicationRequest":
            medication = resource.get("medicationCodeableConcept")
            if not isinstance(medication, dict):
                medication = resource.get("medicationReference") if isinstance(resource.get("medicationReference"), dict) else {}
            dosage = []
            for item in resource.get("dosageInstruction", [])[:3] if isinstance(resource.get("dosageInstruction"), list) else []:
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    dosage.append(" ".join(text.split())[:160])
                else:
                    dose_rates = item.get("doseAndRate")
                    if isinstance(dose_rates, list) and dose_rates and isinstance(dose_rates[0], dict):
                        dose = dose_rates[0].get("doseQuantity")
                        if isinstance(dose, dict):
                            dosage.append(f"{dose.get('value', '')} {dose.get('unit', '')}".strip())
            normalized = {
                "medication": cls._fhir_display(medication) or "Medication request",
                "status": resource.get("status"), "intent": resource.get("intent"),
                "authored_on": resource.get("authoredOn"),
                "dosage": "; ".join(dosage),
                "requester": (resource.get("requester") or {}).get("display", "")
                if isinstance(resource.get("requester"), dict) else "",
                "encounter_id": ((resource.get("encounter") or {}).get("reference", "").rsplit("/", 1)[-1]
                                 if isinstance(resource.get("encounter"), dict) else ""),
            }
            record_type = "medication"
        elif resource_type == "AllergyIntolerance":
            reactions = []
            for reaction in resource.get("reaction", [])[:3] if isinstance(resource.get("reaction"), list) else []:
                if not isinstance(reaction, dict):
                    continue
                reactions.extend(
                    cls._fhir_display(item.get("manifestation"))
                    for item in reaction.get("manifestation", [])[:3] if isinstance(item, dict)
                )
            normalized = {
                "allergen": cls._fhir_display(resource.get("code")) or "Allergy",
                "clinical_status": cls._fhir_display(resource.get("clinicalStatus")),
                "verification_status": cls._fhir_display(resource.get("verificationStatus")),
                "criticality": resource.get("criticality"),
                "category": resource.get("category", []),
                "recorded_date": resource.get("recordedDate"),
                "reactions": reactions,
            }
            record_type = "allergy"
        elif resource_type == "DocumentReference":
            content = resource.get("content") if isinstance(resource.get("content"), list) else []
            titles = []
            for item in content[:3]:
                attachment = item.get("attachment") if isinstance(item, dict) else None
                if isinstance(attachment, dict) and isinstance(attachment.get("title"), str):
                    titles.append(attachment["title"][:160])
            normalized = {
                "type": cls._fhir_display(resource.get("type")) or "Document reference",
                "text": resource.get("description") or "; ".join(titles),
                "status": resource.get("status"),
                "content_types": [item.get("attachment", {}).get("contentType", "")
                                  for item in content[:3] if isinstance(item, dict)
                                  and isinstance(item.get("attachment"), dict)],
            }
            record_type = "note"

        effective = cls._fhir_effective(resource, resource_type)
        warnings = [] if effective else ["missing_effective_time"]
        evidence_id = f"Synthea:{resource_type}/{resource_id}"
        return {
            "evidence_id": evidence_id,
            "patient_id": patient_id,
            "record_type": record_type,
            "effective": {"value": effective, "kind": "date" if effective and len(effective) == 10 else "datetime"},
            "ingested_at": None,
            "supersedes_evidence_id": None,
            "normalized": normalized,
            "warnings": warnings,
            "source": source,
            "payload_hash": source["payload_hash"],
            "payload": {"resource_type": resource_type, "resource_id": resource_id},
        }

    def _mongo_records(self, patient_id: str, context: ExecutionContext,
                       resource_limits: Mapping[str, int],
                       resource_categories: Mapping[str, str] | None = None):
        async def read(backend):
            rows = []
            warnings = []
            truncated_types = []
            for resource_type, limit in resource_limits.items():
                result = await backend.search(
                    resource_type,
                    fhir_patient_id=patient_id,
                    authorized_fhir_patient_ids=tuple(context.authorized_patient_ids),
                    limit=limit,
                    category=(resource_categories or {}).get(resource_type),
                )
                if result.status not in {"ok", "empty", "truncated"}:
                    raise HealthRAGError(
                        result.error_code or "mongo_query_failed",
                        result.message or "Mongo could not read the requested synthetic chart records.",
                    )
                rows.extend(self._mongo_record_row(record, patient_id) for record in result.resources)
                if result.truncated or result.incomplete:
                    truncated_types.append(resource_type)
            rows.sort(key=lambda row: (
                row["effective"]["value"] or "", row["record_type"], row["evidence_id"]
            ))
            if truncated_types:
                warnings.append(
                    "Results reached the bounded Mongo read limit for: " + ", ".join(truncated_types) + "."
                )
            return rows, warnings, truncated_types

        return self._run_mongo(read)

    @staticmethod
    def _validate_mongo_dates(start_date: str | None, end_date: str | None):
        for value in (start_date, end_date):
            if value is not None:
                try:
                    date.fromisoformat(value)
                except (TypeError, ValueError) as exc:
                    raise HealthRAGError("invalid_date", "Date filters must use YYYY-MM-DD.") from exc
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                    raise HealthRAGError("invalid_date", "Date filters must use YYYY-MM-DD.")
        if start_date and end_date and start_date > end_date:
            raise HealthRAGError("invalid_date_range", "start_date must be on or before end_date.")

    def _mongo_query_patient_records(self, arguments: dict[str, Any], context: ExecutionContext):
        patient_id = arguments["patient_id"]
        query_name = arguments.get("query_name", "timeline")
        lab_test = arguments.get("lab_test")
        start_date, end_date = arguments.get("start_date"), arguments.get("end_date")
        self._validate_mongo_dates(start_date, end_date)
        if lab_test and query_name != "labs":
            raise HealthRAGError("invalid_argument", "lab_test is only valid for query_name='labs'.")
        if query_name == "timeline":
            limits = {
                "Patient": 1, "Observation": 8, "Encounter": 8, "Condition": 8,
                "MedicationRequest": 8, "AllergyIntolerance": 8, "DocumentReference": 5,
            }
        else:
            resource_type = {
                "patients": "Patient", "labs": "Observation", "vitals": "Observation",
                "encounters": "Encounter", "conditions": "Condition", "medications": "MedicationRequest",
                "allergies": "AllergyIntolerance", "notes": "DocumentReference",
            }.get(query_name)
            if resource_type is None:
                raise HealthRAGError("invalid_query_name", "Unknown patient record category.")
            limits = {resource_type: 1 if query_name == "patients" else 100 if query_name in {"labs", "vitals"} else 50}
        categories = (
            {"Observation": "laboratory"} if query_name == "labs"
            else {"Observation": "vital-signs"} if query_name == "vitals"
            else None
        )
        rows, warnings, truncated_types = self._mongo_records(
            patient_id, context, limits, categories
        )
        if query_name == "labs":
            rows = [row for row in rows if row["record_type"] == "lab"]
            if lab_test:
                rows = [row for row in rows if row["normalized"].get("test", "").casefold() == lab_test.strip().casefold()]
        elif query_name == "vitals":
            rows = [row for row in rows if row["record_type"] == "vital"]
        elif query_name == "patients":
            rows = [row for row in rows if row["record_type"] == "patient"]
        elif query_name != "timeline":
            expected_type = {
                "encounters": "encounter", "conditions": "condition", "medications": "medication",
                "allergies": "allergy", "notes": "note",
            }[query_name]
            rows = [row for row in rows if row["record_type"] == expected_type]
        if start_date or end_date:
            rows = [row for row in rows if row["effective"]["value"] and
                    (not start_date or row["effective"]["value"][:10] >= start_date) and
                    (not end_date or row["effective"]["value"][:10] <= end_date)]
        return {
            "ok": True,
            "patient_id": patient_id,
            "query_name": query_name,
            "date_range_semantics": "inclusive UTC calendar dates; filters are applied to the bounded Mongo result set",
            "records": rows,
            "truncated": bool(truncated_types),
            "warnings": warnings,
        }

    def _mongo_patient_timeline(self, patient_id: str, context: ExecutionContext,
                                start_date=None, end_date=None, record_type=None):
        self._validate_mongo_dates(start_date, end_date)
        type_limits = {
            "patient": {"Patient": 1},
            "lab": {"Observation": 50},
            "vital": {"Observation": 50},
            "encounter": {"Encounter": 50},
            "condition": {"Condition": 50},
            "medication": {"MedicationRequest": 50},
            "allergy": {"AllergyIntolerance": 50},
            "note": {"DocumentReference": 50},
            None: {
                "Patient": 1, "Observation": 50, "Encounter": 50, "Condition": 50,
                "MedicationRequest": 50, "AllergyIntolerance": 50, "DocumentReference": 50,
            },
        }
        if record_type not in type_limits:
            allowed = ", ".join(key for key in type_limits if key is not None)
            raise HealthRAGError("invalid_record_type", f"record_type must be one of: {allowed}.")
        categories = (
            {"Observation": "laboratory"} if record_type == "lab"
            else {"Observation": "vital-signs"} if record_type == "vital"
            else None
        )
        rows, warnings, truncated_types = self._mongo_records(
            patient_id, context, type_limits[record_type], categories
        )
        if record_type == "lab":
            rows = [row for row in rows if row["record_type"] == "lab"]
        elif record_type == "vital":
            rows = [row for row in rows if row["record_type"] == "vital"]
        elif record_type:
            rows = [row for row in rows if row["record_type"] == record_type]
        if start_date or end_date:
            rows = [row for row in rows if row["effective"]["value"] and
                    (not start_date or row["effective"]["value"][:10] >= start_date) and
                    (not end_date or row["effective"]["value"][:10] <= end_date)]
        if truncated_types:
            warning = "Mongo returned a bounded subset; additional records may be available for: " + ", ".join(truncated_types) + "."
            for row in rows:
                row["warnings"] = [*row["warnings"], warning]
        return rows

    def _find_tool(self, identifier: str) -> ToolDefinition:
        if identifier in self._tools:
            return self._tools[identifier]
        matches = [tool for tool in self._tools.values() if tool.name == identifier]
        if len(matches) == 1:
            return matches[0]
        raise HealthRAGError("tool_not_found", f"Unknown tool: {identifier}.")

    def call_tool(self, identifier: str, arguments: dict[str, Any], context: ExecutionContext):
        if self.data_backend == "sqlite":
            self._require_database_ready()
        tool = self._find_tool(identifier)
        if tool.permission not in context.permissions:
            raise HealthRAGError("permission_denied", "This context cannot use the requested tool.")
        if self.data_backend == "mongo" and tool.name not in {
            "query_patient_records", "get_patient_timeline",
        }:
            raise HealthRAGError(
                "unsupported_backend",
                "This workflow is not available with the Mongo data backend.",
            )
        args = self._validate_arguments(tool, arguments)
        if "patient_id" in args:
            self._check_patient_scope(context, args)
        elif tool.name not in {"summarize_cohort", "replay_demo_fixtures"}:
            raise HealthRAGError("invalid_patient_id", "An explicit patient_id is required.")
        try:
            if self.data_backend == "mongo" and tool.name == "query_patient_records":
                result = self._mongo_query_patient_records(args, context)
            elif self.data_backend == "mongo" and tool.name == "get_patient_timeline":
                timeline = self._mongo_query_patient_records({
                    "patient_id": args["patient_id"], "query_name": "timeline",
                    "start_date": args.get("start_date"), "end_date": args.get("end_date"),
                }, context)
                result = {**timeline, "records": timeline["records"]}
            else:
                result = tool.handler(context, args)
            if tool.name in {"query_patient_records", "get_patient_timeline"} and isinstance(result, dict):
                result = {**result, "records": self._compact_rows(result.get("records", []))}
            elif tool.name == "search_notes" and isinstance(result, dict):
                result = {**result, "results": self._compact_rows(result.get("results", []))}
            if isinstance(result, dict):
                return {**result, "request_id": context.request_id}
            return {"ok": True, "data": result, "request_id": context.request_id}
        except WorkflowError as exc:
            raise HealthRAGError(exc.code, exc.message) from exc
        except sqlite3.Error as exc:
            raise HealthRAGError("storage_error", "The workflow could not read or update the demo store.") from exc

    def list_tools(self, query: str = "", context: ExecutionContext | None = None):
        terms = query.lower().split()
        tools = []
        for tool in self._tools.values():
            if self.data_backend == "mongo" and tool.name not in {
                "query_patient_records", "get_patient_timeline",
            }:
                continue
            if context is not None and tool.permission not in context.permissions:
                continue
            searchable = f"{tool.tool_id} {tool.description} {' '.join(tool.tags)}".lower()
            if all(term in searchable for term in terms):
                tools.append(tool.metadata())
        return tools

    def describe_tool(self, identifier: str, context: ExecutionContext | None = None):
        tool = self._find_tool(identifier)
        if self.data_backend == "mongo" and tool.name not in {
            "query_patient_records", "get_patient_timeline",
        }:
            raise HealthRAGError(
                "unsupported_backend",
                "This workflow is not available with the Mongo data backend.",
            )
        if context is not None and tool.permission not in context.permissions:
            raise HealthRAGError("permission_denied", "This context cannot inspect the requested tool.")
        return tool.metadata(include_schema=True)

    def refresh_skills(self):
        skills: dict[str, SkillDefinition] = {}
        roots = [self._builtin_skill_dir, *self._skill_dirs]
        for root in roots:
            if not root.is_dir():
                continue
            for skill_file in sorted(root.glob("*/SKILL.md")):
                if not skill_file.resolve().is_relative_to(root.resolve()):
                    raise HealthRAGError("invalid_skill", "A Skill path resolves outside its configured directory.")
                try:
                    text = skill_file.read_text(encoding="utf-8")
                except OSError as exc:
                    raise HealthRAGError("skill_read_error", "A Skill file could not be read.") from exc
                if not text.startswith("---\n"):
                    raise HealthRAGError("invalid_skill", f"Skill file lacks YAML frontmatter: {skill_file.name}.")
                parts = text.split("---", 2)
                if len(parts) != 3:
                    raise HealthRAGError("invalid_skill", f"Skill file has invalid frontmatter: {skill_file.name}.")
                try:
                    metadata = yaml.safe_load(parts[1]) or {}
                except yaml.YAMLError as exc:
                    raise HealthRAGError("invalid_skill", f"Skill metadata is invalid: {skill_file.name}.") from exc
                if not isinstance(metadata, Mapping):
                    raise HealthRAGError("invalid_skill", f"Skill metadata must be a YAML mapping: {skill_file.name}.")
                name, description = metadata.get("name"), metadata.get("description")
                if not isinstance(name, str) or not isinstance(description, str) or not description.strip():
                    raise HealthRAGError("invalid_skill", f"Skill requires a name and description: {skill_file.name}.")
                skill = SkillDefinition(name, description.strip(), skill_file.parent, metadata, parts[2].lstrip())
                if name in skills:
                    raise HealthRAGError("duplicate_skill", f"Duplicate Skill name: {name}.")
                skills[name] = skill
        self._skills = skills
        return len(skills)

    def list_skills(self, query: str = ""):
        terms = query.lower().split()
        result = []
        for skill in self._skills.values():
            tags = skill.metadata.get("tags", [])
            tags = tags if isinstance(tags, list) else []
            searchable = f"{skill.name} {skill.description} {' '.join(map(str, tags))}".lower()
            if all(term in searchable for term in terms):
                result.append(skill.summary())
        return result

    def describe_skill(self, name: str):
        skill = self._skills.get(name)
        if skill is None:
            raise HealthRAGError("skill_not_found", f"Unknown Skill: {name}.")
        resources = self._skill_resource_files(skill)
        return {**skill.summary(), "instructions": skill.body, "resources": resources}

    @staticmethod
    def _skill_resource_files(skill: SkillDefinition):
        allowed = {".md", ".txt", ".json", ".yaml", ".yml", ".csv"}
        root = skill.path.resolve()
        return sorted(
            path.relative_to(skill.path).as_posix()
            for path in skill.path.rglob("*")
            if path.is_file() and path.name != "SKILL.md"
            and path.suffix.lower() in allowed
            and path.resolve().is_relative_to(root)
        )

    def read_skill_resource(self, name: str, relative_path: str):
        skill = self._skills.get(name)
        if skill is None:
            raise HealthRAGError("skill_not_found", f"Unknown Skill: {name}.")
        requested = (skill.path / relative_path).resolve()
        root = skill.path.resolve()
        allowed = {".md", ".txt", ".json", ".yaml", ".yml", ".csv"}
        if (not requested.is_relative_to(root) or requested.name == "SKILL.md"
                or requested.suffix.lower() not in allowed or not requested.is_file()):
            raise HealthRAGError("resource_not_found", "The requested Skill resource is unavailable.")
        try:
            if requested.stat().st_size > self.MAX_RESOURCE_BYTES:
                raise HealthRAGError("resource_too_large", "Skill resource exceeds the 100 KB read limit.")
            return {"skill": name, "path": relative_path, "content": requested.read_text(encoding="utf-8")}
        except UnicodeDecodeError as exc:
            raise HealthRAGError("resource_not_text", "Only UTF-8 text resources can be loaded.") from exc

    def run_skill(self, name: str, patient_id: str, question: str, context: ExecutionContext):
        if patient_id not in context.authorized_patient_ids:
            raise HealthRAGError("patient_forbidden", "The request is outside this context's patient scope.")
        if name not in self._skills:
            raise HealthRAGError("skill_not_found", f"Unknown Skill: {name}.")
        # Runners are explicit application workflows. Skill Markdown is never executed.
        if name == "lab-review":
            labs = self.call_tool("healthrag.query_patient_records", {
                "patient_id": patient_id, "query_name": "labs",
            }, context)
            notes = self.call_tool("healthrag.search_notes", {
                "patient_id": patient_id, "query": question or "laboratory results", "limit": 5,
            }, context)
            return {"ok": True, "skill": name, "patient_id": patient_id, "labs": labs["records"], "notes": notes["results"]}
        if name == "patient-summary":
            result = self.call_tool("healthrag.query_patient_records", {
                "patient_id": patient_id, "query_name": "timeline",
            }, context)
            return {"ok": True, "skill": name, "patient_id": patient_id, "records": result["records"]}
        if name == "encounter-review":
            encounters = self.call_tool("healthrag.query_patient_records", {
                "patient_id": patient_id, "query_name": "encounters",
            }, context)
            notes = self.call_tool("healthrag.search_notes", {
                "patient_id": patient_id, "query": question or "encounter hospitalization visit", "limit": 5,
            }, context)
            return {"ok": True, "skill": name, "patient_id": patient_id,
                    "encounters": encounters["records"], "notes": notes["results"]}
        raise HealthRAGError("skill_not_runnable", "This Skill provides instructions but has no registered workflow runner.")

    def query_data(self, patient_id: str, context: ExecutionContext, **filters):
        query_name = filters.pop("query_name", "timeline")
        lab_test = filters.pop("lab_test", None)
        start_date = filters.pop("start_date", None)
        end_date = filters.pop("end_date", None)
        if filters:
            raise HealthRAGError("invalid_arguments", "Unsupported data filter field.")
        return self.call_tool("healthrag.query_patient_records", {
            "patient_id": patient_id, "query_name": query_name, "lab_test": lab_test,
            "start_date": start_date, "end_date": end_date,
        }, context)

    def summarize_data(self, patient_id: str, context: ExecutionContext, group_by: str = "record_type"):
        if group_by not in {"record_type", "lab_test", "source_system"}:
            raise HealthRAGError("invalid_group_by", "group_by must be record_type, lab_test, or source_system.")
        records = self.query_data(patient_id, context)["records"]
        groups: dict[str, int] = {}
        for record in records:
            if group_by == "record_type":
                key = record["record_type"]
            elif group_by == "lab_test":
                key = record["normalized"].get("test", "not_applicable")
            else:
                key = record["source"].get("source_system", "unknown")
            groups[key] = groups.get(key, 0) + 1
        return {"ok": True, "patient_id": patient_id, "record_count": len(records),
                "group_by": group_by, "groups": dict(sorted(groups.items()))}

    def inspect_data(self, patient_id: str, context: ExecutionContext, evidence_id: str | None = None):
        if evidence_id:
            return self.call_tool("healthrag.get_source_version_history", {
                "patient_id": patient_id, "evidence_id": evidence_id,
            }, context)
        records = self.query_data(patient_id, context)["records"]
        field_sets = sorted({key for record in records for key in record})
        return {"ok": True, "patient_id": patient_id, "record_count": len(records),
                "record_types": sorted({record["record_type"] for record in records}),
                "fields": field_sets,
                "note": "This describes the canonical timeline response shape; it does not expose a database schema."}

    def list_report_drafts(self, patient_id: str, context: ExecutionContext, limit: int = 10):
        self._require_database_ready()
        self._check_patient_scope(context, {"patient_id": patient_id})
        if "reports:read" not in context.permissions:
            raise HealthRAGError("permission_denied", "This context cannot inspect report drafts.")
        try:
            return list_report_drafts(self.database_path, patient_id, limit)
        except WorkflowError as exc:
            raise HealthRAGError(exc.code, exc.message) from exc

    def list_patients(self):
        """List synthetic demo identities for the local user interface."""
        if self.data_backend == "mongo":
            try:
                return self._run_mongo(lambda backend: backend.list_patients())
            except HealthRAGError:
                raise
            except Exception as exc:
                raise HealthRAGError(
                    "mongo_patient_list_failed",
                    "The verified Mongo patient list could not be read.",
                ) from exc
        self._require_database_ready()
        with closing(sqlite3.connect(self.database_path)) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute(
                "SELECT patient_id, name FROM patients ORDER BY patient_id"
            ).fetchall()]

    def patient_timeline(self, patient_id: str, context: ExecutionContext,
                         start_date=None, end_date=None, record_type=None):
        self._check_patient_scope(context, {"patient_id": patient_id})
        if "records:read" not in context.permissions:
            raise HealthRAGError("permission_denied", "This context cannot read patient records.")
        if self.data_backend == "mongo":
            return self._mongo_patient_timeline(
                patient_id, context, start_date, end_date, record_type
            )
        self._require_database_ready()
        try:
            return get_patient_timeline(self.database_path, patient_id, start_date, end_date, record_type)
        except WorkflowError as exc:
            raise HealthRAGError(exc.code, exc.message) from exc

    def source_version_history(self, patient_id: str, evidence_id: str, context: ExecutionContext):
        return self.call_tool("healthrag.get_source_version_history", {
            "patient_id": patient_id, "evidence_id": evidence_id,
        }, context)["versions"]

    def data_quality(self, patient_id: str, context: ExecutionContext):
        return self.call_tool("healthrag.check_data_quality", {"patient_id": patient_id}, context)

    def analyze_patient_trends(self, patient_id: str, measure: str,
                               context: ExecutionContext, start_date=None, end_date=None):
        return self.call_tool("healthrag.analyze_patient_trends", {
            "patient_id": patient_id, "measure": measure,
            "start_date": start_date, "end_date": end_date,
        }, context)

    def summarize_cohort(self, context: ExecutionContext, query_name="timeline", term=None,
                         start_date=None, end_date=None):
        return self.call_tool("healthrag.summarize_cohort", {
            "query_name": query_name, "term": term,
            "start_date": start_date, "end_date": end_date,
        }, context)

    def generate_report(self, patient_id: str, report_type: str, context: ExecutionContext):
        return self.call_tool("healthrag.generate_report_draft", {
            "patient_id": patient_id, "report_type": report_type,
        }, context)

    def prepare_triage(self, patient_id: str, encounter_id: str,
                       protocol_id: str, context: ExecutionContext):
        return self.call_tool("healthrag.prepare_triage_packet", {
            "patient_id": patient_id, "encounter_id": encounter_id, "protocol_id": protocol_id,
        }, context)

    def ingest_demo_fixtures(self, context: ExecutionContext):
        self._require_database_ready()
        if "data:ingest" not in context.permissions:
            raise HealthRAGError("permission_denied", "This context cannot ingest data.")
        try:
            return ingest_demo_fixtures(self.database_path)
        except WorkflowError as exc:
            raise HealthRAGError(exc.code, exc.message) from exc

    def set_claim_review_status(self, report_id: str, claim_id: str,
                                support_status: str, context: ExecutionContext):
        self._require_database_ready()
        if "reports:write" not in context.permissions:
            raise HealthRAGError("permission_denied", "This context cannot update report review state.")
        try:
            report = get_report_draft(self.database_path, report_id)
            if report["patient_id"] not in context.authorized_patient_ids:
                raise HealthRAGError("patient_forbidden", "The report is outside this context's patient scope.")
            return set_claim_review_status(self.database_path, report_id, claim_id, support_status)
        except WorkflowError as exc:
            raise HealthRAGError(exc.code, exc.message) from exc

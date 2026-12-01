"""Headless HealthRAG application service.

The CLI and MCP adapters call this service. The service exposes named workflows and
registered tools; it does not expose SQL, shell commands, or an LLM by default.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import closing
from pathlib import Path
from typing import Any, Callable
import os
import sqlite3
import uuid
from collections.abc import Mapping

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


class HealthRAGService:
    """Application operations shared by user-facing and agent-facing adapters."""

    MAX_RESOURCE_BYTES = 100_000

    def __init__(self, database_path: str | Path | None = None, skill_dirs=None):
        self.database_path = Path(database_path).expanduser() if database_path else default_database_path()
        self._builtin_skill_dir = Path(__file__).parent / "skills"
        self._skill_dirs = [Path(p).expanduser() for p in (skill_dirs or self._configured_skill_dirs())]
        self._skills: dict[str, SkillDefinition] = {}
        self._tools: dict[str, ToolDefinition] = {}
        self._register_tools()
        self.refresh_skills()

    @property
    def database_ready(self) -> bool:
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
        was_ready = self.database_ready
        try:
            ensure_workflow_schema(self.database_path)
        except WorkflowError as exc:
            raise HealthRAGError(exc.code, exc.message) from exc
        return {"ok": True, "database": str(self.database_path),
                "already_initialized": was_ready, "database_ready": True}

    def _require_database_ready(self):
        if not self.database_ready:
            raise HealthRAGError(
                "database_not_initialized",
                "The demo database is not initialized. Run `healthrag init` first.",
            )

    @staticmethod
    def _configured_skill_dirs():
        configured = os.getenv("HEALTHRAG_SKILL_DIRS", "")
        return [p for p in configured.split(os.pathsep) if p.strip()]

    def demo_context(self, interface: str, patient_id: str | None = None) -> ExecutionContext:
        """Create a local synthetic-data context for this demo deployment only."""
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

    def _find_tool(self, identifier: str) -> ToolDefinition:
        if identifier in self._tools:
            return self._tools[identifier]
        matches = [tool for tool in self._tools.values() if tool.name == identifier]
        if len(matches) == 1:
            return matches[0]
        raise HealthRAGError("tool_not_found", f"Unknown tool: {identifier}.")

    def call_tool(self, identifier: str, arguments: dict[str, Any], context: ExecutionContext):
        self._require_database_ready()
        tool = self._find_tool(identifier)
        if tool.permission not in context.permissions:
            raise HealthRAGError("permission_denied", "This context cannot use the requested tool.")
        args = self._validate_arguments(tool, arguments)
        if "patient_id" in args:
            self._check_patient_scope(context, args)
        elif tool.name not in {"summarize_cohort", "replay_demo_fixtures"}:
            raise HealthRAGError("invalid_patient_id", "An explicit patient_id is required.")
        try:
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
            if context is not None and tool.permission not in context.permissions:
                continue
            searchable = f"{tool.tool_id} {tool.description} {' '.join(tool.tags)}".lower()
            if all(term in searchable for term in terms):
                tools.append(tool.metadata())
        return tools

    def describe_tool(self, identifier: str, context: ExecutionContext | None = None):
        tool = self._find_tool(identifier)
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
        self._require_database_ready()
        with closing(sqlite3.connect(self.database_path)) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute(
                "SELECT patient_id, name FROM patients ORDER BY patient_id"
            ).fetchall()]

    def patient_timeline(self, patient_id: str, context: ExecutionContext,
                         start_date=None, end_date=None, record_type=None):
        self._require_database_ready()
        self._check_patient_scope(context, {"patient_id": patient_id})
        if "records:read" not in context.permissions:
            raise HealthRAGError("permission_denied", "This context cannot read patient records.")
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

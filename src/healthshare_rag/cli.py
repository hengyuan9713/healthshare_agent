"""CLI entry point for external agents and local HealthRAG use."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import base64
import binascii
import json
import pprint
import sys
import uuid

import typer

if __package__:
    from .service import HealthRAGError, HealthRAGService
else:  # pragma: no cover - supports direct execution from package folder
    from service import HealthRAGError, HealthRAGService


app = typer.Typer(no_args_is_help=True, help="Discover and call HealthRAG capabilities.")
skills_app = typer.Typer(no_args_is_help=True, help="Discover and run procedural Skills.")
tools_app = typer.Typer(no_args_is_help=True, help="Discover and call registered tools.")
data_app = typer.Typer(no_args_is_help=True, help="Query and summarize authorized synthetic records.")
mcp_app = typer.Typer(no_args_is_help=True, help="Inspect the local HealthRAG MCP adapter.")
app.add_typer(skills_app, name="skills")
app.add_typer(tools_app, name="tools")
app.add_typer(data_app, name="data")
app.add_typer(mcp_app, name="mcp")


@app.callback()
def configure(
    ctx: typer.Context,
    db: Optional[Path] = typer.Option(None, "--db", help="SQLite database path; defaults to HEALTHSHARE_DB, the checkout demo database, or ~/.healthrag/demo.sqlite."),
    output_format: str = typer.Option("json", "--format", help="Output format: json or text."),
    limit: int = typer.Option(20, min=1, max=100, help="Maximum list or record results to return."),
    cursor: Optional[str] = typer.Option(None, help="Opaque pagination cursor from a previous response."),
    fields: Optional[str] = typer.Option(None, help="Comma-separated fields to keep in returned records."),
):
    if output_format not in {"json", "text"}:
        raise typer.BadParameter("--format must be json or text")
    try:
        service = HealthRAGService(database_path=db)
    except HealthRAGError as exc:
        _emit_error(output_format, exc.code, exc.message)
        raise typer.Exit(code=_exit_code(exc.code))
    ctx.obj = {
        "service": service,
        "format": output_format,
        "limit": limit,
        "cursor": cursor,
        "fields": [field.strip() for field in fields.split(",") if field.strip()] if fields else None,
    }


def _exit_code(code: str) -> int:
    if code.startswith(("invalid_", "unsupported_", "malformed_")):
        return 2
    if code in {"permission_denied", "patient_forbidden"} or code.startswith(("unauthorized_", "cross_patient")):
        return 3
    if code.endswith("_not_found") or code in {"tool_not_found", "skill_not_found", "resource_not_found", "unknown_patient"}:
        return 4
    if code in {"storage_error", "dependency_unavailable", "database_not_initialized"}:
        return 5
    return 70


def _emit_error(output_format: str, code: str, message: str, request_id: str | None = None):
    result = {"ok": False, "error": {"code": code, "message": message},
              "request_id": request_id or uuid.uuid4().hex}
    if output_format == "json":
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    else:
        print(f"Error [{code}]: {message}", file=sys.stderr)


def _decode_cursor(cursor: str | None) -> int:
    if not cursor:
        return 0
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        offset = int(base64.urlsafe_b64decode(padded.encode()).decode())
        if offset < 0 or offset > 1_000_000:
            raise ValueError
        return offset
    except (ValueError, UnicodeDecodeError, binascii.Error) as exc:
        raise HealthRAGError("invalid_cursor", "cursor is invalid or out of range.") from exc


def _encode_cursor(offset: int) -> str:
    return base64.urlsafe_b64encode(str(offset).encode()).decode().rstrip("=")


_PAGINATED_KEYS = ("tools", "skills", "records", "results", "versions", "servers")


def _shape(ctx: typer.Context, payload):
    if isinstance(payload, list):
        payload = {"items": payload}
        key = "items"
    elif isinstance(payload, dict):
        key = next((candidate for candidate in _PAGINATED_KEYS if isinstance(payload.get(candidate), list)), None)
    else:
        key = None
    result = dict(payload) if isinstance(payload, dict) else payload
    if key:
        items = result[key]
        offset = _decode_cursor(ctx.obj["cursor"])
        limit = ctx.obj["limit"]
        selected = items[offset:offset + limit]
        next_offset = offset + len(selected)
        result[key] = selected
        result["page"] = {
            "limit": limit,
            "returned": len(selected),
            "next_cursor": _encode_cursor(next_offset) if next_offset < len(items) else None,
        }
        fields = ctx.obj["fields"]
        if fields:
            result[key] = [
                {field: item[field] for field in fields if field in item}
                if isinstance(item, dict) else item
                for item in result[key]
            ]
    elif ctx.obj["fields"] and isinstance(result, dict):
        keep = set(ctx.obj["fields"]) | {"ok", "page", "request_id", "error"}
        result = {field: value for field, value in result.items() if field in keep}
    return result


def _render(ctx: typer.Context, payload):
    shaped = _shape(ctx, payload)
    if ctx.obj["format"] == "json":
        print(json.dumps(shaped, ensure_ascii=False, separators=(",", ":"), default=str))
    else:
        print(pprint.pformat(shaped, sort_dicts=False, width=100))


def _run(ctx: typer.Context, operation):
    try:
        _render(ctx, operation())
    except HealthRAGError as exc:
        request_id = getattr(ctx.obj.get("service"), "last_request_id", None)
        _emit_error(ctx.obj["format"], exc.code, exc.message, request_id)
        raise typer.Exit(code=_exit_code(exc.code))
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        _emit_error(ctx.obj["format"], "invalid_arguments", str(exc))
        raise typer.Exit(code=2)
    except OSError:
        _emit_error(ctx.obj["format"], "storage_error", "The configured local data or Skill resource is unavailable.")
        raise typer.Exit(code=5)
    except Exception:
        _emit_error(ctx.obj["format"], "internal_error", "The HealthRAG request failed.")
        raise typer.Exit(code=70)


def _service(ctx: typer.Context) -> HealthRAGService:
    return ctx.obj["service"]


def _context(ctx: typer.Context, patient_id: str | None = None):
    return _service(ctx).demo_context("cli", patient_id)


@app.command("init")
def initialize_demo(
    ctx: typer.Context,
    replay_fixtures: bool = typer.Option(False, "--replay-fixtures", help="Also ingest the synthetic FHIR and HL7 fixtures."),
):
    def operation():
        service = _service(ctx)
        result = service.initialize_demo_data()
        if replay_fixtures:
            result["fixture_replay"] = service.ingest_demo_fixtures(service.demo_context("cli"))
        return result
    _run(ctx, operation)


@skills_app.command("list")
def skills_list(ctx: typer.Context, query: str = typer.Option("", "--query", help="Optional metadata search.")):
    _run(ctx, lambda: {"ok": True, "skills": _service(ctx).list_skills(query)})


@skills_app.command("search")
def skills_search(ctx: typer.Context, query: str = typer.Argument(...)):
    def operation():
        if not query.strip():
            raise HealthRAGError("invalid_arguments", "Search query must not be empty.")
        return {"ok": True, "skills": _service(ctx).list_skills(query)}
    _run(ctx, operation)


@skills_app.command("describe")
def skills_describe(ctx: typer.Context, skill_id: str = typer.Argument(...)):
    _run(ctx, lambda: {"ok": True, "skill": _service(ctx).describe_skill(skill_id)})


@skills_app.command("resource")
def skills_resource(ctx: typer.Context, skill_id: str = typer.Argument(...), relative_path: str = typer.Argument(...)):
    _run(ctx, lambda: {"ok": True, "resource": _service(ctx).read_skill_resource(skill_id, relative_path)})


@skills_app.command("run")
def skills_run(
    ctx: typer.Context,
    skill_id: str = typer.Argument(...),
    patient: str = typer.Option(..., "--patient", help="Synthetic patient ID in the local demo scope."),
    question: str = typer.Option("", "--question", help="Optional task wording used for note retrieval."),
):
    _run(ctx, lambda: _service(ctx).run_skill(skill_id, patient, question, _context(ctx, patient)))


@tools_app.command("list")
def tools_list(ctx: typer.Context, query: str = typer.Option("", "--query", help="Optional metadata search.")):
    _run(ctx, lambda: {"ok": True, "tools": _service(ctx).list_tools(query)})


@tools_app.command("search")
def tools_search(ctx: typer.Context, query: str = typer.Argument(...)):
    def operation():
        if not query.strip():
            raise HealthRAGError("invalid_arguments", "Search query must not be empty.")
        return {"ok": True, "tools": _service(ctx).list_tools(query)}
    _run(ctx, operation)


@tools_app.command("describe")
def tools_describe(ctx: typer.Context, tool_id: str = typer.Argument(...)):
    _run(ctx, lambda: {"ok": True, "tool": _service(ctx).describe_tool(tool_id)})


@tools_app.command("call")
def tools_call(
    ctx: typer.Context,
    tool_id: str = typer.Argument(...),
    args_json: str = typer.Option("{}", "--args-json", help="JSON object matching the selected tool schema."),
):
    def operation():
        arguments = json.loads(args_json)
        patient_id = arguments.get("patient_id") if isinstance(arguments, dict) else None
        return _service(ctx).call_tool(tool_id, arguments, _context(ctx, patient_id))
    _run(ctx, operation)


@data_app.command("query")
def data_query(
    ctx: typer.Context,
    patient: str = typer.Option(..., "--patient"),
    query_name: str = typer.Option("timeline", "--query", help="timeline, patients, labs, vitals, encounters, conditions, medications, allergies, or notes."),
    lab_test: Optional[str] = typer.Option(None, "--lab-test"),
    start_date: Optional[str] = typer.Option(None, "--start-date"),
    end_date: Optional[str] = typer.Option(None, "--end-date"),
):
    _run(ctx, lambda: _service(ctx).query_data(patient, _context(ctx, patient), query_name=query_name,
                                                lab_test=lab_test, start_date=start_date, end_date=end_date))


@data_app.command("filter")
def data_filter(
    ctx: typer.Context,
    patient: str = typer.Option(..., "--patient"),
    record_type: Optional[str] = typer.Option(None, "--record-type", help="patient, lab, vital, encounter, condition, medication, allergy, or note."),
    lab_test: Optional[str] = typer.Option(None, "--lab-test"),
    start_date: Optional[str] = typer.Option(None, "--start-date"),
    end_date: Optional[str] = typer.Option(None, "--end-date"),
):
    def operation():
        record_queries = {
            None: "labs" if lab_test else "timeline", "patient": "patients", "lab": "labs",
            "vital": "vitals", "encounter": "encounters", "condition": "conditions",
            "medication": "medications", "allergy": "allergies", "note": "notes",
        }
        if record_type not in record_queries:
            raise HealthRAGError("invalid_arguments", "record_type must be patient, lab, vital, encounter, condition, medication, allergy, or note.")
        if lab_test and record_type not in {None, "lab"}:
            raise HealthRAGError("invalid_arguments", "--lab-test can only be used for lab records.")
        query_name = record_queries[record_type]
        return _service(ctx).query_data(patient, _context(ctx, patient), query_name=query_name,
                                        lab_test=lab_test, start_date=start_date, end_date=end_date)
    _run(ctx, operation)


@data_app.command("summarize")
def data_summarize(
    ctx: typer.Context,
    patient: str = typer.Option(..., "--patient"),
    group_by: str = typer.Option("record_type", "--group-by"),
):
    _run(ctx, lambda: _service(ctx).summarize_data(patient, _context(ctx, patient), group_by))


@data_app.command("trend")
def data_trend(
    ctx: typer.Context,
    patient: str = typer.Option(..., "--patient"),
    measure: str = typer.Option(..., "--measure", help="Lab or vital display name, e.g. creatinine or systolic blood pressure."),
    start_date: Optional[str] = typer.Option(None, "--start-date"),
    end_date: Optional[str] = typer.Option(None, "--end-date"),
):
    _run(ctx, lambda: _service(ctx).analyze_patient_trends(
        patient, measure, _context(ctx, patient), start_date=start_date, end_date=end_date,
    ))


@data_app.command("cohort")
def data_cohort(
    ctx: typer.Context,
    query_name: str = typer.Option("timeline", "--query", help="timeline, patients, labs, vitals, encounters, conditions, medications, allergies, or notes."),
    term: Optional[str] = typer.Option(None, "--term", help="Optional text filter such as asthma or creatinine."),
    start_date: Optional[str] = typer.Option(None, "--start-date"),
    end_date: Optional[str] = typer.Option(None, "--end-date"),
):
    _run(ctx, lambda: _service(ctx).summarize_cohort(
        _context(ctx), query_name=query_name, term=term,
        start_date=start_date, end_date=end_date,
    ))


@data_app.command("inspect")
def data_inspect(
    ctx: typer.Context,
    patient: str = typer.Option(..., "--patient"),
    evidence_id: Optional[str] = typer.Option(None, "--evidence-id", help="Inspect a citation's source-version history."),
):
    _run(ctx, lambda: _service(ctx).inspect_data(patient, _context(ctx, patient), evidence_id))


@mcp_app.command("list")
def mcp_list(ctx: typer.Context):
    _run(ctx, lambda: {"ok": True, "servers": [{
        "name": "healthrag-local", "transport": "stdio",
        "tools": [tool["id"] for tool in _service(ctx).list_tools()],
        "status": "configured",
        "launch_command": "python -m healthshare_rag.mcp_server",
    }]})


@app.command("doctor")
def doctor(ctx: typer.Context):
    def operation():
        service = _service(ctx)
        ready = service.database_ready
        return {"ok": True, "database": str(service.database_path), "database_ready": ready,
                "patients_in_demo_scope": len(service.list_patients()) if ready else 0,
                "tools": len(service.list_tools()), "skills": len(service.list_skills()),
                "init_command": None if ready else "healthrag init",
                "internal_llm": "optional; not invoked by this command"}
    _run(ctx, operation)


def main():
    app()


if __name__ == "__main__":  # pragma: no cover
    main()

"""Authenticated local/remote MCP adapter for the synthetic HealthRAG service.

Run from the repository root with:
    python -m healthshare_rag.mcp_server

Fixture replay is exposed only on trusted local stdio and is available to chat
only when the user explicitly requests it. Set
HEALTHRAG_MCP_TRANSPORT=streamable-http to start the OIDC-protected endpoint.
"""
from __future__ import annotations

import os
from typing import Literal

from mcp.server import MCPServer
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.types import ToolAnnotations

if __package__:
    from .service import HealthRAGError, HealthRAGService, default_database_path
else:  # pragma: no cover - supports mcp dev script execution
    from service import HealthRAGError, HealthRAGService, default_database_path

if __package__:
    from .mcp_auth import (
        allowed_tool_names, auth_settings_from_env, build_execution_context, parse_access_policy,
    )
    from .pubmed import PubMedFocus, PubMedInputError, PubMedTopic, search_pubmed_literature as _search_pubmed_literature
    from .rxnorm import RxNormDrug, RxNormInputError, lookup_rxnorm_concept as _lookup_rxnorm_concept
else:  # pragma: no cover - supports mcp dev script execution
    from mcp_auth import allowed_tool_names, auth_settings_from_env, build_execution_context, parse_access_policy
    from pubmed import PubMedFocus, PubMedInputError, PubMedTopic, search_pubmed_literature as _search_pubmed_literature
    from rxnorm import RxNormDrug, RxNormInputError, lookup_rxnorm_concept as _lookup_rxnorm_concept


DB = default_database_path()
SERVICE = HealthRAGService(DB)

TRANSPORT = os.getenv("HEALTHRAG_MCP_TRANSPORT", "stdio").strip().lower()
CHAT_AGENT = os.getenv("HEALTHRAG_CHAT_AGENT") == "1"
CHAT_PATIENT_ID = os.getenv("HEALTHRAG_CHAT_PATIENT_ID", "").strip()
PATIENT_SCOPED_TOOLS = frozenset({
    "healthrag.query_patient_records", "healthrag.search_notes",
    "healthrag.analyze_patient_trends", "healthrag.check_data_quality",
    "healthrag.get_patient_timeline", "healthrag.get_source_version_history",
    "healthrag.prepare_triage_packet", "healthrag.generate_report_draft",
})
if TRANSPORT not in {"stdio", "streamable-http"}:
    raise RuntimeError("HEALTHRAG_MCP_TRANSPORT must be 'stdio' or 'streamable-http'.")

ACCESS_POLICY = {}
if TRANSPORT == "streamable-http":
    AUTH_SETTINGS, TOKEN_VERIFIER = auth_settings_from_env()
    ACCESS_POLICY = parse_access_policy(os.getenv("HEALTHRAG_MCP_ACCESS_POLICY"))
    if not ACCESS_POLICY:
        raise RuntimeError(
            "Remote MCP requires HEALTHRAG_MCP_ACCESS_POLICY with explicit OIDC subjects, "
            "patient IDs, and permissions."
        )

    class RoutedMCPServer(MCPServer):
        async def list_tools(self):
            registered = await super().list_tools()
            if SERVICE.data_backend == "mongo":
                mongo_tools = {
                    "query_patient_records", "get_patient_timeline",
                    "search_pubmed_literature", "lookup_rxnorm_concept",
                }
                registered = [tool for tool in registered if tool.name in mongo_tools]
            visible_names = allowed_tool_names(get_access_token(), ACCESS_POLICY)
            return [tool for tool in registered if tool.name in visible_names]

    mcp = RoutedMCPServer(
        "HealthShare synthetic records", auth=AUTH_SETTINGS, token_verifier=TOKEN_VERIFIER,
    )
else:
    class RoutedMCPServer(MCPServer):
        async def list_tools(self):
            registered = await super().list_tools()
            if SERVICE.data_backend == "mongo":
                mongo_tools = {
                    "query_patient_records", "get_patient_timeline",
                    "search_pubmed_literature", "lookup_rxnorm_concept",
                }
                return [tool for tool in registered if tool.name in mongo_tools]
            return registered

    mcp = RoutedMCPServer("HealthShare synthetic records")

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
REPORT_WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False,
)
REPLAY_WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False,
)
PUBLIC_LITERATURE_READ = ToolAnnotations(read_only_hint=True, open_world_hint=True)


def _call(name, patient_id, **kwargs):
    try:
        if CHAT_AGENT and name in PATIENT_SCOPED_TOOLS:
            if not CHAT_PATIENT_ID:
                raise HealthRAGError(
                    "invalid_patient_id", "Ask which synthetic patient ID or name to focus on before querying an individual chart."
                )
            if patient_id != CHAT_PATIENT_ID:
                raise HealthRAGError(
                    "patient_forbidden", "This conversation turn is scoped to the selected demo patient."
                )
        if TRANSPORT == "streamable-http":
            context = build_execution_context(
                get_access_token(), ACCESS_POLICY, patient_id, name,
            )
        else:
            context = SERVICE.demo_context("mcp-stdio", patient_id)
        result = SERVICE.call_tool(name, {"patient_id": patient_id, **kwargs}, context)
        if TRANSPORT == "streamable-http" and name == "healthrag.check_data_quality":
            # The workflow reports quarantine/conflict totals across the whole local
            # database. Keep a multi-patient HTTP principal from learning other
            # patients' ingestion activity through this patient-scoped tool.
            result = {
                key: value for key, value in result.items()
                if key not in {
                    "quarantined_records", "source_version_conflicts",
                    "quarantine_reasons", "quarantine_and_conflict_scope", "warnings",
                }
            }
            result["status"] = "warning" if result.get("record_warnings") else "ok"
            result["database_wide_quality_counts"] = "withheld"
        if isinstance(result, dict) and "ok" in result:
            return result
        return {"ok": True, "data": result}
    except HealthRAGError as exc:
        return {"ok": False, "error": {"code": exc.code, "message": exc.message}}
    except Exception:
        # Do not pass database paths, payloads, or exception internals to a tool caller.
        return {"ok": False, "error": {"code": "internal_error", "message": "The workflow request failed."}}


def _call_cohort(name, **kwargs):
    """Run aggregate-only tools across the caller's explicit authorized patient set."""
    try:
        if TRANSPORT == "streamable-http":
            token = get_access_token()
            policy = ACCESS_POLICY.get(token.subject) if token and token.subject else None
            if not policy or not policy.patient_ids:
                raise HealthRAGError("permission_denied", "No authorized patient cohort is configured.")
            anchor_patient = sorted(policy.patient_ids)[0]
            context = build_execution_context(token, ACCESS_POLICY, anchor_patient, name)
        else:
            context = SERVICE.demo_context("mcp-stdio")
        result = SERVICE.call_tool(name, kwargs, context)
        return result
    except HealthRAGError as exc:
        return {"ok": False, "error": {"code": exc.code, "message": exc.message}}
    except Exception:
        return {"ok": False, "error": {"code": "internal_error", "message": "The workflow request failed."}}


@mcp.tool(annotations=READ_ONLY)
def query_patient_records(
    patient_id: str,
    query_name: Literal[
        "timeline", "patients", "labs", "vitals", "encounters", "conditions",
        "medications", "allergies", "notes",
    ] = "timeline",
    lab_test: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """Read synthetic records for an explicit, backend-validated patient ID.

    Optional start_date/end_date are inclusive UTC calendar dates (YYYY-MM-DD).
    They exclude records with no normalized effective date.
    """
    return _call("healthrag.query_patient_records", patient_id, query_name=query_name,
                 lab_test=lab_test, start_date=start_date, end_date=end_date)


@mcp.tool(annotations=READ_ONLY)
def search_notes(patient_id: str, query: str, limit: int = 3) -> dict:
    """Search note text for one explicit synthetic patient; scores are lexical overlap scores."""
    return _call("healthrag.search_notes", patient_id, query=query, limit=limit)


@mcp.tool(annotations=READ_ONLY)
def analyze_patient_trends(
    patient_id: str,
    measure: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """Return dated numeric lab/vital values, evidence IDs, and unit-safe arithmetic deltas."""
    return _call("healthrag.analyze_patient_trends", patient_id, measure=measure,
                 start_date=start_date, end_date=end_date)


@mcp.tool(annotations=READ_ONLY)
def summarize_cohort(
    query_name: Literal[
        "timeline", "patients", "labs", "vitals", "encounters", "conditions",
        "medications", "allergies", "notes",
    ],
    term: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """Return aggregate counts only over the authenticated caller's authorized patient IDs."""
    return _call_cohort("healthrag.summarize_cohort", query_name=query_name, term=term,
                        start_date=start_date, end_date=end_date)


@mcp.tool(annotations=READ_ONLY)
def check_data_quality(patient_id: str) -> dict:
    """Summarize quality and provenance; remote callers receive patient-scoped details."""
    return _call("healthrag.check_data_quality", patient_id)


@mcp.tool(annotations=READ_ONLY)
def get_patient_timeline(
    patient_id: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """Return latest accepted source versions, ordered by effective time then version."""
    return _call("healthrag.get_patient_timeline", patient_id,
                 start_date=start_date, end_date=end_date)


@mcp.tool(annotations=READ_ONLY)
def get_source_version_history(patient_id: str, evidence_id: str) -> dict:
    """Read the version chain for an evidence ID, with backend patient ownership checks."""
    return _call("healthrag.get_source_version_history", patient_id, evidence_id=evidence_id)


@mcp.tool(annotations=READ_ONLY)
def prepare_triage_packet(patient_id: str, encounter_id: str, protocol_id: str) -> dict:
    """Return a fixed synthetic review fixture or not_assessed; never uses an LLM."""
    return _call("healthrag.prepare_triage_packet", patient_id,
                 encounter_id=encounter_id, protocol_id=protocol_id)


@mcp.tool(annotations=REPORT_WRITE)
def generate_report_draft(
    patient_id: str,
    report_type: Literal["longitudinal_summary", "encounter_summary", "lab_summary"] = "longitudinal_summary",
) -> dict:
    """Persist a deterministic evidence-linked draft; claim support remains unreviewed."""
    return _call("healthrag.generate_report_draft", patient_id, report_type=report_type)


@mcp.tool(annotations=REPLAY_WRITE)
def replay_demo_fixtures() -> dict:
    """Replay bundled synthetic FHIR and HL7 fixtures after an explicit user request.

    This state-changing operation is available only through trusted local stdio.
    Exact fixture replays are idempotent; conflicting source versions are quarantined.
    """
    if TRANSPORT != "stdio":
        return {"ok": False, "error": {"code": "permission_denied", "message": "Fixture replay is local-only."}}
    try:
        context = SERVICE.demo_context("mcp-stdio")
        result = SERVICE.call_tool("healthrag.replay_demo_fixtures", {}, context)
        return {"ok": True, "data": result}
    except HealthRAGError as exc:
        return {"ok": False, "error": {"code": exc.code, "message": exc.message}}
    except Exception:
        return {"ok": False, "error": {"code": "internal_error", "message": "The workflow request failed."}}


@mcp.tool(annotations=PUBLIC_LITERATURE_READ)
def search_pubmed_literature(topic: PubMedTopic, focus: PubMedFocus) -> dict:
    """Search public PubMed literature using fixed generic topic/focus categories only.

    This sends no free-text prompt, patient data, note, demographic, or local
    evidence identifier. Returned abstracts are untrusted public literature.
    Available only through trusted local stdio.
    """
    if TRANSPORT != "stdio":
        return {
            "ok": False,
            "error": {
                "code": "permission_denied",
                "message": "Public literature search is available only through trusted local stdio.",
            },
        }
    try:
        return _search_pubmed_literature(topic, focus)
    except PubMedInputError:
        return {
            "ok": False,
            "error": {
                "code": "invalid_public_search",
                "message": "Choose a supported general literature topic and focus.",
            },
        }


@mcp.tool(annotations=PUBLIC_LITERATURE_READ)
def lookup_rxnorm_concept(drug: RxNormDrug) -> dict:
    """Look up a fixed generic medication name in RxNorm through trusted local stdio.

    This sends no patient, chart, dose, or free-text prompt. It returns concept
    mapping only, not dosing, drug interactions, or clinical advice.
    """
    if TRANSPORT != "stdio":
        return {
            "ok": False,
            "error": {
                "code": "permission_denied",
                "message": "RxNorm concept lookup is available only through trusted local stdio.",
            },
        }
    try:
        return _lookup_rxnorm_concept(drug)
    except RxNormInputError:
        return {
            "ok": False,
            "error": {
                "code": "invalid_medication_name",
                "message": "Choose a supported generic medication name.",
            },
        }


if __name__ == "__main__":
    if TRANSPORT == "streamable-http":
        # Bind to localhost by default. Public deployments should terminate TLS at
        # a trusted proxy and set HEALTHRAG_MCP_HOST explicitly.
        mcp.run(
            transport="streamable-http",
            host=os.getenv("HEALTHRAG_MCP_HOST", "127.0.0.1"),
            port=int(os.getenv("HEALTHRAG_MCP_PORT", "8000")),
            streamable_http_path="/mcp",
        )
    else:
        mcp.run(transport="stdio")

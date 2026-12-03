"""Optional Agno runtime for OpenAI chat over the local HealthRAG MCP server.

Agno and its model/MCP integrations are imported only when this runtime handles
an OpenAI turn. Runtime instances carry no key, conversation, model, or MCP
session; each provider turn creates and closes those objects locally.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

if __package__:
    from .service import backend_child_environment
else:  # pragma: no cover - supports direct module imports from package folder
    from service import backend_child_environment


_PATIENT_SCOPED_TOOLS = frozenset({
    "query_patient_records",
    "search_notes",
    "analyze_patient_trends",
    "check_data_quality",
    "get_patient_timeline",
    "get_source_version_history",
    "prepare_triage_packet",
    "generate_report_draft",
})
_MCP_TOOL_ALLOWLIST = (
    "query_patient_records",
    "search_notes",
    "analyze_patient_trends",
    "summarize_cohort",
    "check_data_quality",
    "get_patient_timeline",
    "get_source_version_history",
    "prepare_triage_packet",
    "generate_report_draft",
    "replay_demo_fixtures",
    "search_pubmed_literature",
    "lookup_rxnorm_concept",
)
_CALCULATOR_TOOL_ALLOWLIST = (
    "add",
    "subtract",
    "multiply",
    "divide",
    "exponentiate",
    "square_root",
)
_CALCULATOR_INSTRUCTIONS = (
    "Calculator tools are for local arithmetic only, using values specified by the user "
    "or already retrieved as evidence. Retrieve chart facts through MCP before calculating "
    "with them. Never use calculator results for dosing, diagnosis, risk scoring, or "
    "recommendations."
)
_MAX_TOOL_CALLS = 7
_MCP_CALL_TIMEOUT_SECONDS = 10
_PROVIDER_TIMEOUT_SECONDS = 30
_OVERALL_TIMEOUT_SECONDS = 60
_MCP_RESULT_MAX_BYTES = 48 * 1024


def _local_mcp_server_params(database_path: str | Path | None, patient_id: str | None,
                            data_backend: str | None = None):
    """Build a minimal child environment that cannot inherit provider credentials."""
    try:
        from mcp import StdioServerParameters
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError('Install the "agno" extra to use the Agno runtime.') from exc

    project_root = Path(__file__).resolve().parent.parent
    child_env = {
        key: os.environ[key]
        for key in ("PATH", "HOME", "TMPDIR", "TEMP", "SYSTEMROOT", "WINDIR", "LANG", "LC_ALL")
        if key in os.environ
    }
    child_env.update({
        "HEALTHSHARE_DB": str(Path(database_path).expanduser().resolve()) if database_path else "",
        "HEALTHRAG_MCP_TRANSPORT": "stdio",
        "HEALTHRAG_CHAT_AGENT": "1",
        "HEALTHRAG_CHAT_PATIENT_ID": patient_id or "",
        "PYTHONPATH": str(project_root),
    })
    child_env.update(backend_child_environment(data_backend))
    if __package__:
        from .pubmed import configured_ncbi_email
    else:  # pragma: no cover - supports direct module imports from package folder
        from pubmed import configured_ncbi_email
    configured_email = configured_ncbi_email()
    if configured_email:
        child_env["HEALTHRAG_NCBI_EMAIL"] = configured_email
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "healthshare_rag.mcp_server"],
        env=child_env,
    )


def _bind_trusted_patient_focus(mcp_tools, patient_id: str | None, tool_result_type) -> None:
    """Hide patient_id from model schemas and add it at the local MCP boundary.

    The MCP server independently checks the same focus from its child-process
    environment. This adapter keeps the trusted focus out of function arguments
    produced by the model while retaining the server-side patient guard.
    """
    for name in _MCP_TOOL_ALLOWLIST:
        function = mcp_tools.functions.get(name)
        if function is None:
            continue
        properties = function.parameters.get("properties")
        original_entrypoint = function.entrypoint
        if original_entrypoint is None:
            continue
        has_patient_argument = (
            name in _PATIENT_SCOPED_TOOLS
            and isinstance(properties, dict)
            and "patient_id" in properties
        )
        if has_patient_argument:
            function.parameters = deepcopy(function.parameters)
            function.parameters["properties"].pop("patient_id", None)
            function.parameters["required"] = [
                parameter for parameter in function.parameters.get("required", [])
                if parameter != "patient_id"
            ]

        async def invoke_scoped(
            _agno_run_context=None,
            _agno_agent=None,
            _agno_team=None,
            *,
            _original=original_entrypoint,
            _inject_patient=has_patient_argument,
            **arguments,
        ):
            if _inject_patient and not patient_id:
                return tool_result_type(
                    content=(
                        "No individual patient is selected. Ask the user to choose one of the synthetic patient IDs or names listed in the conversation instructions."
                    )
                )
            if _inject_patient:
                arguments["patient_id"] = patient_id
            result = await _original(
                _agno_run_context=_agno_run_context,
                _agno_agent=_agno_agent,
                _agno_team=_agno_team,
                **arguments,
            )
            return _cap_mcp_tool_result(result, tool_result_type)

        function.entrypoint = invoke_scoped


def _result_json_size(value) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8"))


def _longest_list(value):
    candidates = []

    def visit(item):
        if isinstance(item, list):
            if item:
                candidates.append(item)
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)

    visit(value)
    return max(candidates, key=len, default=None)


def _bounded_result_content(content: str) -> str:
    """Cap MCP result bytes while retaining as many structured rows as fit."""
    warning = "MCP result exceeded the 48 KB limit; some result content was omitted."
    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return json.dumps({"warning": warning, "truncated": True})

    bounded = payload if isinstance(payload, dict) else {"data": payload}
    bounded["warning"] = warning
    bounded["truncated"] = True
    while _result_json_size(bounded) > _MCP_RESULT_MAX_BYTES:
        largest = _longest_list(bounded)
        if largest is None:
            return json.dumps({"warning": warning, "truncated": True})
        del largest[(len(largest) + 1) // 2:]
    return json.dumps(bounded, ensure_ascii=False, separators=(",", ":"), default=str)


def _cap_mcp_tool_result(result, tool_result_type):
    """Bound serialized MCP content plus metadata before Agno sends it to a model."""
    if not isinstance(result, tool_result_type):
        result = tool_result_type(content=str(result))
    if _result_json_size({"content": result.content, "metadata": result.metadata}) <= _MCP_RESULT_MAX_BYTES:
        return result

    result.content = _bounded_result_content(result.content)
    # Structured metadata often duplicates the text payload. The bounded text
    # still carries evidence; omitting metadata keeps the total result bounded.
    result.metadata = None
    if _result_json_size({"content": result.content, "metadata": None}) > _MCP_RESULT_MAX_BYTES:
        result.content = json.dumps({
            "warning": "MCP result exceeded the 48 KB limit; result content was omitted.",
            "truncated": True,
        })
    return result


def _trace_from_run(run_output) -> list[dict[str, Any]]:
    trace = []
    for execution in getattr(run_output, "tools", None) or []:
        raw_result = getattr(execution, "result", None)
        if isinstance(raw_result, str):
            try:
                payload: Any = json.loads(raw_result)
            except (json.JSONDecodeError, TypeError):
                payload = {"text": raw_result} if raw_result else {}
        else:
            payload = raw_result

        if isinstance(payload, dict) and payload.get("ok") is True and "data" in payload:
            payload = payload["data"]
        elif isinstance(payload, dict) and payload.get("ok") is False:
            payload = {"error": payload.get("error", "MCP tool call failed.")}

        tool_name = getattr(execution, "tool_name", None) or "unknown_tool"
        if tool_name.startswith("healthrag."):
            tool_name = tool_name.removeprefix("healthrag.")
        trace.append({
            "tool": tool_name,
            "arguments": getattr(execution, "tool_args", None) or {},
            "result": {"rows": payload},
        })
    return trace


class AgnoRuntime:
    """Use Agno for OpenAI turns, preserving the legacy offline and Gemini paths."""

    async def run(self, question, context, options, *, api_key=None):
        if options.mode != "openai":
            # Agno's OpenAI Responses adapter does not replace Gemini in this
            # milestone. Keep that established provider behavior unchanged.
            if __package__:
                from .runtime import LegacyRuntime
            else:  # pragma: no cover - supports direct module imports from package folder
                from runtime import LegacyRuntime

            return await LegacyRuntime().run(question, context, options, api_key=api_key)
        if not api_key:
            raise ValueError("Set OPENAI_API_KEY or enter a key for this session.")

        try:
            from agno.agent import Agent
            from agno.models.openai import OpenAIResponses
            from agno.tools.calculator import CalculatorTools
            from agno.tools.function import ToolResult
            from agno.tools.mcp import MCPTools
        except ImportError as exc:  # pragma: no cover - optional dependency boundary
            raise RuntimeError('Install the "agno" extra to use the Agno runtime.') from exc

        if __package__:
            from .healthrag import UNIFIED_SYSTEM
        else:  # pragma: no cover - supports direct module imports from package folder
            from healthrag import UNIFIED_SYSTEM

        model = OpenAIResponses(
            id=options.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            api_key=api_key,
            timeout=_PROVIDER_TIMEOUT_SECONDS,
            max_retries=1,
            retries=0,
            store=False,
            use_previous_response_id=False,
            max_output_tokens=1200,
            max_tool_calls=_MAX_TOOL_CALLS,
            parallel_tool_calls=False,
        )
        history = [
            {"role": item["role"], "content": item["content"]}
            for item in context.history
            if item.get("role") in {"user", "assistant"}
            and isinstance(item.get("content"), str)
            and item["content"].strip()
        ]
        additional_input = history or None
        server_params = _local_mcp_server_params(
            options.database_path, context.patient_id, options.data_backend
        )
        calculator_tools = CalculatorTools(include_tools=list(_CALCULATOR_TOOL_ALLOWLIST))
        mcp_tool_names = list(_MCP_TOOL_ALLOWLIST)
        if backend_child_environment(options.data_backend)["HEALTHRAG_DATA_BACKEND"] == "mongo":
            mcp_tool_names = [
                "query_patient_records", "get_patient_timeline",
                "search_pubmed_literature", "lookup_rxnorm_concept",
            ]
        agent_instructions = "\n\n".join((
            options.system_prompt or UNIFIED_SYSTEM,
            _CALCULATOR_INSTRUCTIONS,
        ))

        async with asyncio.timeout(_OVERALL_TIMEOUT_SECONDS):
            async with MCPTools(
                server_params=server_params,
                transport="stdio",
                timeout_seconds=_MCP_CALL_TIMEOUT_SECONDS,
                include_tools=mcp_tool_names,
            ) as mcp_tools:
                _bind_trusted_patient_focus(mcp_tools, context.patient_id, ToolResult)
                agent = Agent(
                    name="HealthShare synthetic clinical assistant",
                    model=model,
                    tools=[mcp_tools, calculator_tools],
                    description=(
                        "Answers questions about synthetic records using local MCP workflows "
                        "and bounded local arithmetic."
                    ),
                    instructions=agent_instructions,
                    additional_input=additional_input,
                    tool_call_limit=_MAX_TOOL_CALLS,
                    db=None,
                    session_id=None,
                    user_id=None,
                    session_state=None,
                    add_history_to_context=False,
                    store_history_messages=False,
                    store_tool_messages=False,
                    read_chat_history=False,
                    search_past_sessions=False,
                    enable_agentic_memory=False,
                    enable_session_summaries=False,
                    telemetry=False,
                    debug_mode=False,
                )
                run_output = await agent.arun(question)

        status = getattr(getattr(run_output, "status", None), "value", None)
        answer = getattr(run_output, "content", None)
        if status in {"ERROR", "CANCELLED"}:
            answer = "The model did not finish. Please retry."
        elif status == "PAUSED" and not answer:
            answer = "Tool-step limit reached; ask a narrower question."
        if not isinstance(answer, str):
            answer = str(answer) if answer is not None else "No answer returned."

        if __package__:
            from .runtime import AgentAnswer
        else:  # pragma: no cover - supports direct module imports from package folder
            from runtime import AgentAnswer

        return AgentAnswer(
            answer=answer,
            trace=_trace_from_run(run_output),
            mode="llm",
            provider="openai",
            extra={
                "trace_id": getattr(run_output, "run_id", None),
                "completion_status": status,
            },
        )

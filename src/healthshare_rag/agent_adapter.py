"""Adapter from the legacy optional agent loop to the shared service tools."""
from __future__ import annotations

import json
import os
import sys
import asyncio
from copy import deepcopy
from pathlib import Path

if __package__:
    from .service import HealthRAGError, HealthRAGService, backend_child_environment
else:  # pragma: no cover - supports running app.py from package folder
    from service import HealthRAGError, HealthRAGService, backend_child_environment


def safe_provider_error_message(provider, error):
    """Summarize provider failures without rendering exception text or secrets."""
    name = "Gemini" if provider == "gemini" else "OpenAI"
    if isinstance(error, RuntimeError) and any(
        f'Install the "{extra}" extra' in str(error) for extra in ("mcp", "llm", "agno")
    ):
        return 'Chat dependencies are missing. Install with `python -m pip install -e ".[web,llm,mcp,agno]"`, then restart the app.'
    messages = {
        400: f"{name} rejected the request (HTTP 400). Check the model and tool-call request format.",
        401: f"{name} rejected the API key (HTTP 401). Re-enter the key for this provider.",
        403: f"{name} denied access (HTTP 403). Check API access, project restrictions, and billing settings.",
        404: f"{name} could not find the requested model or endpoint (HTTP 404). Check the configured model name.",
        429: f"{name} rate or quota limit reached (HTTP 429). Check provider quota and retry later.",
        500: f"{name} returned a server error (HTTP 500). Retry in a little while.",
        502: f"{name} is temporarily unavailable (HTTP 502). Retry in a little while.",
        503: f"{name} is temporarily unavailable (HTTP 503). Retry in a little while.",
    }

    # MCP/AnyIO can wrap a concrete error in nested ExceptionGroups while
    # cleaning up stdio task groups. Inspect a bounded number of nested
    # exceptions, and use only their classes/status codes so provider text,
    # request details, and secrets are never rendered.
    pending = [error]
    leaves = []
    inspected = 0
    while pending and inspected < 32:
        current = pending.pop()
        inspected += 1
        if isinstance(current, BaseExceptionGroup):
            pending.extend(reversed(current.exceptions))
        else:
            leaves.append(current)

    for item in leaves:
        if isinstance(item, RuntimeError) and any(
            f'Install the "{extra}" extra' in str(item) for extra in ("mcp", "llm", "agno")
        ):
            return 'Chat dependencies are missing. Install with `python -m pip install -e ".[web,llm,mcp,agno]"`, then restart the app.'

    for item in leaves:
        status = getattr(item, "status_code", None)
        if status in messages:
            return messages[status]

    error_types = list(dict.fromkeys(type(item).__name__ for item in leaves)) or [type(error).__name__]
    if any("Timeout" in error_type for error_type in error_types):
        error_type = next(value for value in error_types if "Timeout" in value)
        return f"The {name} request timed out. Check the connection and retry. ({error_type})"
    if any("Connection" in error_type for error_type in error_types):
        error_type = next(value for value in error_types if "Connection" in value)
        return f"Could not connect to {name}. Check the network connection and retry. ({error_type})"

    # Exception class names are safe diagnostics, but cap both their count
    # and length in case a group contains many unusual nested errors.
    shown_types = [value[:80] for value in error_types[:3]]
    if len(error_types) > len(shown_types):
        shown_types.append("…")
    if len(error_types) > 1 or isinstance(error, BaseExceptionGroup):
        error_type = f"{type(error).__name__} containing {', '.join(shown_types)}"
    else:
        error_type = shown_types[0] if shown_types else type(error).__name__
    return f"{name} request failed ({error_type}). The API key and request contents are hidden."


class ServiceAgentTools:
    """Expose all chat-safe service tools also published through the MCP adapter."""

    ASSISTANT_TOOLS = (
        "query_patient_records", "search_notes", "analyze_patient_trends",
        "summarize_cohort", "check_data_quality", "get_patient_timeline",
        "get_source_version_history", "prepare_triage_packet",
        "generate_report_draft", "replay_demo_fixtures",
    )
    PATIENT_SCOPED_TOOLS = frozenset({
        "query_patient_records", "search_notes", "analyze_patient_trends",
        "check_data_quality", "get_patient_timeline", "get_source_version_history",
        "prepare_triage_packet", "generate_report_draft",
    })

    def __init__(self, service: HealthRAGService, patient_id: str | None = None,
                 interface: str = "internal-agent", tool_names=None):
        self.service = service
        self.patient_id = patient_id
        self.context = service.demo_context(interface, patient_id)
        self.cohort_context = (
            self.context if patient_id is None else service.demo_context(interface)
        )
        self.available_tools = tuple(self.ASSISTANT_TOOLS if tool_names is None else tool_names)
        if not set(self.available_tools) <= set(self.ASSISTANT_TOOLS):
            raise ValueError("Requested agent tool is not in the chat allowlist.")
        self.tool_specs, self.gemini_tool_specs = self._build_tool_specs()

    @staticmethod
    def _strict_schema(schema):
        """Normalize service schemas for strict function calling without widening validation."""
        normalized = deepcopy(schema)
        properties = normalized.get("properties", {})
        required = set(normalized.get("required", []))
        for name, spec in properties.items():
            if name in required or "default" in spec:
                continue
            types = spec.get("type")
            if isinstance(types, list):
                if "null" not in types:
                    spec["type"] = [*types, "null"]
            elif types:
                spec["type"] = [types, "null"]
        normalized["required"] = list(properties)
        normalized["additionalProperties"] = False
        for spec in properties.values():
            spec.pop("default", None)
        return normalized

    @staticmethod
    def _gemini_schema(schema):
        """Keep Gemini's OpenAI-compatible function schema to its supported subset."""
        supported = {"type", "properties", "required", "enum", "description", "items", "format"}

        def simplify(value):
            if isinstance(value, dict):
                normalized = {
                    key: simplify(item)
                    for key, item in value.items()
                    if key in supported
                }
                types = normalized.get("type")
                if isinstance(types, list):
                    non_null = [item for item in types if item != "null"]
                    if len(non_null) == 1:
                        normalized["type"] = non_null[0]
                return normalized
            if isinstance(value, list):
                return [simplify(item) for item in value]
            return value

        return simplify(deepcopy(schema))

    def _build_tool_specs(self):
        openai_specs = []
        gemini_specs = []
        for name in self.available_tools:
            metadata = self.service.describe_tool(f"healthrag.{name}", self.context)
            schema = metadata["input_schema"]
            openai_specs.append({
                "type": "function",
                "name": name,
                "description": metadata["description"],
                "strict": True,
                "parameters": self._strict_schema(schema),
            })
            gemini_specs.append({
                "type": "function",
                "name": name,
                "description": metadata["description"],
                "parameters": self._gemini_schema(schema),
            })
        return openai_specs, gemini_specs

    def dispatch(self, name, arguments):
        if not isinstance(arguments, dict):
            raise HealthRAGError("invalid_tool_request", "Tool arguments must be an object.")
        if name in self.available_tools:
            if name in self.PATIENT_SCOPED_TOOLS:
                if not self.patient_id:
                    raise HealthRAGError(
                        "invalid_patient_id", "Ask which synthetic demo patient ID or name to focus on before querying an individual chart."
                    )
                if arguments.get("patient_id") != self.patient_id:
                    raise HealthRAGError(
                        "patient_forbidden", "This turn is scoped to the selected demo patient."
                    )
            context = self.cohort_context if name == "summarize_cohort" else self.context
            return self.service.call_tool(f"healthrag.{name}", arguments, context)
        if name == "generate_patient_report" and set(arguments) == {"report_type"}:
            if not self.patient_id:
                raise HealthRAGError("invalid_patient_id", "Name a patient before generating an individual report.")
            if arguments["report_type"] not in {"longitudinal_summary", "encounter_summary", "lab_summary"}:
                raise HealthRAGError("invalid_report_type", "Unsupported patient report type.")
            return self.service.generate_report(self.patient_id, arguments["report_type"], self.context)
        if name == "query_records" and set(arguments) == {"query_name", "lab_test"}:
            if not self.patient_id:
                raise HealthRAGError("invalid_patient_id", "Name a patient before querying an individual chart.")
            query_name = arguments["query_name"]
            query_map = {
                "latest_lab": "labs", "lab_history": "labs",
                "encounters": "encounters", "all_latest_labs": "labs",
                "patient_profile": "patients", "vitals": "vitals",
                "conditions": "conditions", "medications": "medications", "allergies": "allergies",
            }
            if query_name not in query_map:
                raise HealthRAGError("invalid_query_name", "Unknown record query.")
            rows = self.service.query_data(
                self.patient_id, self.context, query_name=query_map[query_name],
                lab_test=arguments["lab_test"] or None,
            )["records"]
            rows.sort(key=lambda row: (row["effective"]["value"] or "", row["evidence_id"]), reverse=True)
            if query_name == "latest_lab":
                rows = rows[:1]
            elif query_name == "all_latest_labs":
                latest = {}
                for row in rows:
                    latest.setdefault(row["normalized"].get("test", ""), row)
                rows = list(latest.values())
            results = []
            for row in rows:
                normalized = row["normalized"]
                if row["record_type"] == "lab":
                    results.append({"lab_id": row["evidence_id"], "test": normalized.get("test", ""),
                                    "value": normalized.get("value", 0), "unit": normalized.get("unit", ""),
                                    "observed_at": row["effective"]["value"]})
                elif row["record_type"] == "encounter":
                    results.append({"encounter_id": row["evidence_id"],
                                    "visit_date": row["effective"]["value"],
                                    "reason": normalized.get("reason", "")})
                else:
                    results.append({"record_id": row["evidence_id"],
                                    "record_type": row["record_type"],
                                    "effective": row["effective"]["value"],
                                    "data": normalized})
            return results
        if name == "search_notes" and set(arguments) == {"query", "k"}:
            if not self.patient_id:
                raise HealthRAGError("invalid_patient_id", "Name a patient before searching individual notes.")
            result = self.service.call_tool("healthrag.search_notes", {
                "patient_id": self.patient_id,
                "query": arguments["query"],
                "limit": arguments["k"],
            }, self.context)
            return [{"note_id": row["evidence_id"],
                     "note_date": row["effective"]["value"],
                     "text": row["normalized"].get("text", ""),
                     "score": row["score"]}
                    for row in result["results"]]
        raise HealthRAGError("invalid_tool_request", "Unknown tool or invalid arguments.")


class GeminiAgentAdapter:
    """Run the shared agent tools through Gemini's OpenAI-compatible chat API.

    The API key is read from ``GEMINI_API_KEY`` at runtime and is never stored in
    application source, tool arguments, or traces. The OpenAI SDK is reused, but
    Gemini's compatibility endpoint uses Chat Completions rather than Responses.
    """

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
    DEFAULT_MODEL = "gemini-3.8-flash"

    def __init__(self, *, api_key=None, model=None, client=None):
        if client is None:
            key = api_key or os.getenv("GEMINI_API_KEY")
            if not key:
                raise ValueError("Set GEMINI_API_KEY before selecting the Gemini provider.")
            from openai import OpenAI
            client = OpenAI(api_key=key, base_url=self.BASE_URL, timeout=30, max_retries=1)
        self.client = client
        self.model = model or os.getenv("GEMINI_MODEL", self.DEFAULT_MODEL)

    @staticmethod
    def _gemini_schema(schema):
        """Keep the JSON Schema subset accepted by Gemini function declarations."""
        supported = {
            "type", "properties", "required", "enum", "description", "items", "format",
            "minimum", "maximum", "minItems", "maxItems", "minLength", "maxLength", "pattern",
        }

        def simplify(value):
            if isinstance(value, dict):
                variants = value.get("anyOf") or value.get("oneOf")
                if isinstance(variants, list):
                    selected = next(
                        (item for item in variants if item.get("type") != "null"),
                        variants[0] if variants else {},
                    )
                    result = simplify(selected)
                    if value.get("description"):
                        result["description"] = value["description"]
                    return result
                normalized = {
                    key: simplify(item)
                    for key, item in value.items()
                    if key in supported
                }
                types = normalized.get("type")
                if isinstance(types, list):
                    non_null = [item for item in types if item != "null"]
                    if len(non_null) == 1:
                        normalized["type"] = non_null[0]
                return normalized
            if isinstance(value, list):
                return [simplify(item) for item in value]
            return value

        return simplify(schema)

    @classmethod
    def chat_tools(cls, tool_specs):
        """Convert Responses-style function definitions to Gemini Chat Completions form."""
        result = []
        for spec in tool_specs:
            if spec.get("type") != "function":
                continue
            result.append({
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": cls._gemini_schema(spec["parameters"]),
                },
            })
        return result

    def run(self, question, system, tool_specs, execute, trace, max_steps=7, history=None):
        messages = [{"role": "system", "content": system}]
        messages.extend(
            {"role": item["role"], "content": item["content"]}
            for item in (history or [])
            if isinstance(item, dict) and item.get("role") in {"user", "assistant"}
            and isinstance(item.get("content"), str) and item["content"].strip()
        )
        messages.append({"role": "user", "content": question})
        chat_tools = self.chat_tools(tool_specs)

        for _step in range(max_steps):
            request = {"model": self.model, "messages": messages}
            if chat_tools:
                request.update(tools=chat_tools, tool_choice="auto")
            response = self.client.chat.completions.create(**request)
            choice = response.choices[0]
            message = choice.message
            calls = getattr(message, "tool_calls", None) or []
            if not calls:
                if chat_tools and not any(item["result"].get("rows") for item in trace):
                    answer = "No matching evidence was retrieved."
                else:
                    answer = getattr(message, "content", None) or "No answer returned."
                return {"answer": answer, "trace": trace, "mode": "llm", "provider": "gemini"}

            assistant_tool_calls = []
            for call in calls:
                function = call.function
                arguments = getattr(function, "arguments", "") or "{}"
                assistant_tool_calls.append({
                    "id": call.id,
                    "type": "function",
                    "function": {"name": function.name, "arguments": arguments},
                })
            messages.append({
                "role": "assistant",
                "content": getattr(message, "content", None),
                "tool_calls": assistant_tool_calls,
            })

            for call in calls:
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                except (TypeError, json.JSONDecodeError):
                    arguments = None
                if not isinstance(arguments, dict):
                    result = {"error": "Malformed tool arguments"}
                    trace.append({"tool": call.function.name, "arguments": arguments, "result": result})
                else:
                    result = execute(call.function.name, arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result),
                })

        return {
            "answer": "Tool-step limit reached; inspect retrieved evidence or ask a narrower question.",
            "trace": trace,
            "mode": "llm",
            "provider": "gemini",
        }


def _mcp_tool_specs(tools):
    """Convert discovered MCP tool declarations to OpenAI Responses function tools."""
    specs = []
    for tool in tools:
        # MCP's Python SDK uses snake_case model attributes, while some SDK
        # versions and wire-shaped test doubles expose the JSON alias.
        schema = getattr(tool, "input_schema", None)
        if schema is None:
            schema = getattr(tool, "inputSchema", None)
        specs.append({
            "type": "function",
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema or {"type": "object", "properties": {}},
        })
    return specs


def _mcp_result_payload(result):
    missing = object()
    structured = getattr(result, "structured_content", missing)
    if structured is missing:
        structured = getattr(result, "structuredContent", None)
    if structured is not None:
        payload = structured
    else:
        text_blocks = [
            item.text for item in (getattr(result, "content", None) or [])
            if getattr(item, "text", None) is not None
        ]
        is_error = getattr(result, "is_error", missing)
        if is_error is missing:
            is_error = getattr(result, "isError", False)
        if is_error:
            return {"error": True, "details": text_blocks or ["MCP tool call failed."]}
        if len(text_blocks) == 1:
            try:
                payload = json.loads(text_blocks[0])
            except json.JSONDecodeError:
                payload = {"text": text_blocks[0]}
        else:
            payload = {"content": text_blocks}

    if isinstance(payload, dict) and payload.get("ok") is False:
        return {"error": payload.get("error", "MCP tool call failed.")}
    if isinstance(payload, dict) and payload.get("ok") is True and "data" in payload:
        return payload["data"]
    return payload


def run_mcp_agent(*, question, provider, api_key, model=None, system_prompt=None,
                  history=None, database_path=None, patient_id=None, data_backend=None,
                  max_steps=7):
    """Ask the LLM to choose tools, executing its calls through the local MCP server."""
    return asyncio.run(_run_mcp_agent(
        question=question, provider=provider, api_key=api_key, model=model,
        system_prompt=system_prompt, history=history, database_path=database_path,
        patient_id=patient_id, data_backend=data_backend, max_steps=max_steps,
    ))


async def _run_mcp_agent(*, question, provider, api_key, model=None, system_prompt=None,
                         history=None, database_path=None, patient_id=None, data_backend=None,
                         max_steps=7):
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as exc:  # pragma: no cover - depends on optional MCP extra
        raise RuntimeError('Install the "mcp" extra to use MCP-backed chat tools.') from exc

    if not api_key:
        raise ValueError(f"Set {provider.upper()}_API_KEY or enter a key for this session.")
    if __package__:
        from .healthrag import UNIFIED_SYSTEM as unified_system
    else:  # pragma: no cover - supports running app.py from package folder
        from healthrag import UNIFIED_SYSTEM as unified_system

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
    else:  # pragma: no cover - supports running app.py from package folder
        from pubmed import configured_ncbi_email
    configured_email = configured_ncbi_email()
    if configured_email:
        child_env["HEALTHRAG_NCBI_EMAIL"] = configured_email
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "healthshare_rag.mcp_server"],
        env=child_env,
    )
    trace = []

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            openai_tools = _mcp_tool_specs(listed.tools)

            async def execute(name, arguments):
                try:
                    result = await session.call_tool(name, arguments=arguments)
                    payload = _mcp_result_payload(result)
                except Exception as exc:
                    payload = {"error": "MCP tool call failed.", "type": type(exc).__name__}
                trace.append({
                    "tool": name,
                    "arguments": arguments,
                    "result": {"rows": payload},
                })
                return payload

            history_messages = [
                {"role": item["role"], "content": item["content"]}
                for item in (history or [])
                if isinstance(item, dict) and item.get("role") in {"user", "assistant"}
                and isinstance(item.get("content"), str) and item["content"].strip()
            ]

            if provider == "openai":
                try:
                    from openai import OpenAI
                except ImportError as exc:  # pragma: no cover - depends on optional LLM extra
                    raise RuntimeError('Install the "llm" extra to use OpenAI chat.') from exc
                client = OpenAI(api_key=api_key, timeout=30, max_retries=1)
                model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
                conversation = [*history_messages, {"role": "user", "content": question}]
                for _step in range(max_steps):
                    response = client.responses.create(
                        model=model,
                        instructions=system_prompt or unified_system,
                        input=conversation,
                        tools=openai_tools,
                        tool_choice="auto",
                        parallel_tool_calls=False,
                        store=False,
                        max_output_tokens=1200,
                    )
                    conversation.extend(response.output)
                    calls = [item for item in response.output if item.type == "function_call"]
                    if not calls:
                        if response.status != "completed":
                            return {"answer": "The model did not finish. Please retry.", "trace": trace,
                                    "mode": "llm", "provider": provider}
                        return {"answer": response.output_text or "No answer returned.", "trace": trace,
                                "mode": "llm", "provider": provider}
                    for call in calls:
                        try:
                            arguments = json.loads(call.arguments)
                            if not isinstance(arguments, dict):
                                raise ValueError("Tool arguments must be an object.")
                            result = await execute(call.name, arguments)
                        except (ValueError, TypeError, json.JSONDecodeError):
                            result = {"error": "Malformed tool arguments."}
                        conversation.append({
                            "type": "function_call_output",
                            "call_id": call.call_id,
                            "output": json.dumps(result, default=str),
                        })
                return {"answer": "Tool-step limit reached; ask a narrower question.", "trace": trace,
                        "mode": "llm", "provider": provider}

            if provider == "gemini":
                from openai import OpenAI

                client = OpenAI(
                    api_key=api_key,
                    base_url=GeminiAgentAdapter.BASE_URL,
                    timeout=30,
                    max_retries=1,
                )
                adapter = GeminiAgentAdapter(api_key=api_key, model=model, client=client)
                model = model or os.getenv("GEMINI_MODEL", adapter.DEFAULT_MODEL)
                messages = [{"role": "system", "content": system_prompt or unified_system}]
                messages.extend(history_messages)
                messages.append({"role": "user", "content": question})
                chat_tools = adapter.chat_tools(openai_tools)
                for _step in range(max_steps):
                    request = {"model": model, "messages": messages}
                    if chat_tools:
                        request.update(tools=chat_tools, tool_choice="auto")
                    response = client.chat.completions.create(**request)
                    message = response.choices[0].message
                    calls = getattr(message, "tool_calls", None) or []
                    if not calls:
                        return {
                            "answer": getattr(message, "content", None) or "No answer returned.",
                            "trace": trace, "mode": "llm", "provider": provider,
                        }
                    messages.append({
                        "role": "assistant",
                        "content": getattr(message, "content", None),
                        "tool_calls": [{
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments or "{}",
                            },
                        } for call in calls],
                    })
                    for call in calls:
                        try:
                            arguments = json.loads(call.function.arguments or "{}")
                            if not isinstance(arguments, dict):
                                raise ValueError("Tool arguments must be an object.")
                            result = await execute(call.function.name, arguments)
                        except (ValueError, TypeError, json.JSONDecodeError):
                            result = {"error": "Malformed tool arguments."}
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": json.dumps(result, default=str),
                        })
                return {"answer": "Tool-step limit reached; ask a narrower question.", "trace": trace,
                        "mode": "llm", "provider": provider}

            raise ValueError("Provider must be 'openai' or 'gemini'.")

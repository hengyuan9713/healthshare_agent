"""Adapter from the legacy optional agent loop to the shared service tools."""
from __future__ import annotations

import json
import os

try:
    from .service import HealthRAGError, HealthRAGService
except ImportError:  # pragma: no cover - supports running app.py from package folder
    from service import HealthRAGError, HealthRAGService


def safe_provider_error_message(provider, error):
    """Summarize provider failures without rendering exception text or secrets."""
    name = "Gemini" if provider == "gemini" else "OpenAI"
    status = getattr(error, "status_code", None)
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
    if status in messages:
        return messages[status]
    error_type = type(error).__name__
    if "Timeout" in error_type:
        return f"The {name} request timed out. Check the connection and retry. ({error_type})"
    if "Connection" in error_type:
        return f"Could not connect to {name}. Check the network connection and retry. ({error_type})"
    return f"{name} request failed ({error_type}). The API key and request contents are hidden."


class ServiceAgentTools:
    """Preserve the existing agent tool contract while routing to HealthRAGService."""

    def __init__(self, service: HealthRAGService, patient_id: str, interface: str = "internal-agent"):
        self.service = service
        self.patient_id = patient_id
        self.context = service.demo_context(interface, patient_id)

    def dispatch(self, name, arguments):
        if not isinstance(arguments, dict):
            raise HealthRAGError("invalid_tool_request", "Tool arguments must be an object.")
        if name == "generate_patient_report" and set(arguments) == {"report_type"}:
            if arguments["report_type"] not in {"longitudinal_summary", "encounter_summary", "lab_summary"}:
                raise HealthRAGError("invalid_report_type", "Unsupported patient report type.")
            return self.service.generate_report(self.patient_id, arguments["report_type"], self.context)
        if name == "query_records" and set(arguments) == {"query_name", "lab_test"}:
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
        if isinstance(schema, dict):
            return {
                key: GeminiAgentAdapter._gemini_schema(value)
                for key, value in schema.items()
                if key != "additionalProperties"
            }
        if isinstance(schema, list):
            return [GeminiAgentAdapter._gemini_schema(value) for value in schema]
        return schema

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

    def run(self, question, system, tool_specs, execute, trace, max_steps=5):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]
        chat_tools = self.chat_tools(tool_specs)

        for _step in range(max_steps):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=chat_tools,
                tool_choice="auto",
            )
            choice = response.choices[0]
            message = choice.message
            calls = getattr(message, "tool_calls", None) or []
            if not calls:
                if not any(item["result"].get("rows") for item in trace):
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

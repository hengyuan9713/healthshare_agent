from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from healthshare_rag import runtime
from healthshare_rag.agent_adapter import _mcp_result_payload
from healthshare_rag.service import HealthRAGError, HealthRAGService


class MCPResultPayloadTests(unittest.TestCase):
    def test_modern_snake_case_result_avoids_legacy_aliases(self):
        class ModernResult:
            structured_content = {"ok": True, "data": {"value": "modern"}}
            is_error = False
            content = []

            @property
            def structuredContent(self):
                raise AssertionError("deprecated structuredContent alias was accessed")

            @property
            def isError(self):
                raise AssertionError("deprecated isError alias was accessed")

        self.assertEqual(_mcp_result_payload(ModernResult()), {"value": "modern"})

    def test_legacy_camel_case_result_is_used_when_snake_case_is_absent(self):
        legacy_result = SimpleNamespace(
            structuredContent={"ok": True, "data": {"value": "legacy"}},
            isError=False,
            content=[],
        )

        self.assertEqual(_mcp_result_payload(legacy_result), {"value": "legacy"})

    def test_legacy_is_error_flag_is_used_when_snake_case_is_absent(self):
        legacy_error_result = SimpleNamespace(
            structuredContent=None,
            isError=True,
            content=[SimpleNamespace(text="legacy tool failure")],
        )

        self.assertEqual(
            _mcp_result_payload(legacy_error_result),
            {"error": True, "details": ["legacy tool failure"]},
        )

    def test_modern_is_error_flag_is_used_without_legacy_alias(self):
        class ModernErrorResult:
            structured_content = None
            is_error = True
            content = [SimpleNamespace(text="tool unavailable")]

            @property
            def isError(self):
                raise AssertionError("deprecated isError alias was accessed")

        self.assertEqual(
            _mcp_result_payload(ModernErrorResult()),
            {"error": True, "details": ["tool unavailable"]},
        )


class RuntimeConfigurationTests(unittest.TestCase):
    def test_runtime_defaults_to_legacy(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(runtime.configured_agent_runtime_name(), "legacy")
            self.assertIsInstance(runtime.create_agent_runtime(), runtime.LegacyRuntime)

    def test_runtime_name_is_validated_without_silent_fallback(self):
        self.assertEqual(runtime.configured_agent_runtime_name(" LEGACY "), "legacy")
        self.assertEqual(runtime.configured_agent_runtime_name("AgNo"), "agno")
        with self.assertRaisesRegex(ValueError, "HEALTHRAG_AGENT_RUNTIME"):
            runtime.configured_agent_runtime_name("unknown")
        selected = runtime.create_agent_runtime("agno")
        self.assertEqual(type(selected).__name__, "AgnoRuntime")


class RuntimeDelegationTests(unittest.TestCase):
    def test_legacy_offline_delegates_and_preserves_response_fields(self):
        service = MagicMock()
        tools = object()
        context = runtime.RequestContext(patient_id="P002")
        options = runtime.RuntimeOptions(
            mode="offline", service=service, interface="streamlit-assistant",
            tool_names=("query_patient_records",),
        )
        raw_response = {
            "answer": "Draft created.", "trace": [], "mode": "report",
            "report_id": "RPT-1",
        }
        with patch.object(runtime, "ServiceAgentTools", return_value=tools) as tool_factory, \
             patch.object(runtime, "run_agent", return_value=raw_response) as legacy_agent:
            answer = asyncio.run(runtime.LegacyRuntime().run("Draft a report", context, options))

        tool_factory.assert_called_once_with(
            service, "P002", "streamlit-assistant", tool_names=("query_patient_records",)
        )
        legacy_agent.assert_called_once_with("Draft a report", tools, mode="offline")
        self.assertEqual(answer.to_response(), {
            "answer": "Draft created.", "trace": [], "mode": "report",
            "provider": "offline", "report_id": "RPT-1",
        })

    def test_legacy_provider_delegates_full_history_and_ephemeral_key(self):
        with self.assertRaises(TypeError):
            runtime.RequestContext(patient_id="P001", api_key="ephemeral-test-key")
        context = runtime.RequestContext(
            patient_id="P001",
            history=(
                {"role": "user", "content": "Earlier question"},
                {"role": "assistant", "content": "Earlier answer"},
            ),
        )
        options = runtime.RuntimeOptions(
            mode="openai", database_path="/tmp/healthrag.sqlite",
            system_prompt="Use current tools.", model="test-model",
        )
        raw_response = {
            "answer": "Answered by provider.", "trace": [],
            "mode": "llm", "provider": "openai",
        }
        runtime_instance = runtime.LegacyRuntime()
        with patch.object(runtime, "_run_mcp_agent", new_callable=AsyncMock,
                          return_value=raw_response) as provider_agent:
            answer = asyncio.run(runtime_instance.run(
                "Current question", context, options, api_key="ephemeral-test-key"
            ))

        provider_agent.assert_called_once_with(
            question="Current question", provider="openai", api_key="ephemeral-test-key",
            model="test-model", system_prompt="Use current tools.",
            history=[
                {"role": "user", "content": "Earlier question"},
                {"role": "assistant", "content": "Earlier answer"},
            ],
            database_path="/tmp/healthrag.sqlite", patient_id="P001",
        )
        self.assertEqual(answer.to_response(), raw_response)
        self.assertNotIn("ephemeral-test-key", repr(context))
        self.assertNotIn("ephemeral-test-key", repr(runtime_instance))
        self.assertFalse(hasattr(runtime_instance, "api_key"))

    def test_model_tool_arguments_cannot_change_trusted_patient_focus(self):
        class StubService:
            def demo_context(self, interface, patient_id=None):
                return {"interface": interface, "patient_id": patient_id}

            def describe_tool(self, identifier, context):
                return {
                    "description": "Read one patient chart.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "patient_id": {"type": "string"},
                            "query_name": {"type": "string"},
                        },
                        "required": ["patient_id", "query_name"],
                    },
                }

        observed_errors = []

        def fake_legacy_agent(question, tools, mode):
            self.assertEqual(question, "Summarize my chart")
            self.assertEqual(mode, "offline")
            self.assertEqual(tools.patient_id, "P001")
            with self.assertRaises(HealthRAGError) as caught:
                tools.dispatch("query_patient_records", {
                    "patient_id": "P002", "query_name": "timeline",
                })
            observed_errors.append(caught.exception.code)
            return {"answer": "Denied by patient scope.", "trace": [], "mode": "offline"}

        context = runtime.RequestContext(patient_id="P001")
        options = runtime.RuntimeOptions(
            mode="offline", service=StubService(), tool_names=("query_patient_records",)
        )
        with patch.object(runtime, "run_agent", side_effect=fake_legacy_agent):
            answer = asyncio.run(runtime.LegacyRuntime().run(
                "Summarize my chart", context, options
            ))

        self.assertEqual(observed_errors, ["patient_forbidden"])
        self.assertEqual(answer.answer, "Denied by patient scope.")

    def test_sync_bridge_works_when_called_from_running_event_loop(self):
        class FakeRuntime:
            async def run(self, question, context, options, *, api_key=None):
                return runtime.AgentAnswer(answer=f"{question}:{context.patient_id}")

        async def call_from_loop():
            return runtime.run_agent_runtime_sync(
                FakeRuntime(), "question", runtime.RequestContext(patient_id="P003"),
                runtime.RuntimeOptions(mode="offline"),
            )

        answer = asyncio.run(call_from_loop())
        self.assertEqual(answer.answer, "question:P003")

    def test_provider_mcp_call_enforces_server_patient_focus(self):
        from healthshare_rag import mcp_server

        with patch.object(mcp_server, "CHAT_AGENT", True), \
             patch.object(mcp_server, "CHAT_PATIENT_ID", "P001"):
            result = mcp_server._call(
                "healthrag.query_patient_records", "P002", query_name="timeline"
            )

        self.assertEqual(result["ok"], False)
        self.assertEqual(result["error"]["code"], "patient_forbidden")

    def test_runtime_openai_provider_sends_history_executes_mcp_and_returns_answer(self):
        from openai.resources.responses.responses import Responses

        responses = iter([
            SimpleNamespace(
                output=[SimpleNamespace(
                    type="function_call", name="query_patient_records",
                    arguments=json.dumps({"patient_id": "P001", "query_name": "timeline"}),
                    call_id="call-1",
                )],
                status="completed", output_text="",
            ),
            SimpleNamespace(
                output=[SimpleNamespace(type="message")],
                status="completed", output_text="Summary grounded in MCP evidence.",
            ),
        ])
        requests = []

        def fake_create(_client, **kwargs):
            # Snapshot the mutable conversation before the adapter extends it.
            requests.append({**kwargs, "input": list(kwargs["input"])})
            return next(responses)

        with TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "healthrag.sqlite"
            service = HealthRAGService(database_path)
            service.initialize_demo_data()
            service.ingest_demo_fixtures(service.demo_context("runtime-test"))
            request_context = runtime.RequestContext(
                patient_id="P001",
                history=(
                    {"role": "user", "content": "Earlier user turn"},
                    {"role": "assistant", "content": "Earlier assistant turn"},
                ),
            )
            runtime_options = runtime.RuntimeOptions(
                mode="openai", database_path=database_path, model="mock-model",
                system_prompt="Use only the local tool result.",
            )

            with patch.object(Responses, "create", fake_create):
                answer = runtime.run_agent_runtime_sync(
                    runtime.LegacyRuntime(),
                    "Summarize P001",
                    request_context,
                    runtime_options,
                    api_key="mock-only-key",
                )
                result = answer.to_response()

        self.assertEqual(len(requests), 2)
        self.assertEqual([item["role"] for item in requests[0]["input"]], [
            "user", "assistant", "user",
        ])
        self.assertEqual(len(requests[0]["tools"]), 12)
        self.assertIn("search_pubmed_literature", [tool["name"] for tool in requests[0]["tools"]])
        self.assertIn("lookup_rxnorm_concept", [tool["name"] for tool in requests[0]["tools"]])
        self.assertEqual(result["answer"], "Summary grounded in MCP evidence.")
        self.assertEqual(result["provider"], "openai")
        self.assertEqual([step["tool"] for step in result["trace"]], [
            "query_patient_records",
        ])
        self.assertTrue(result["trace"][0]["result"]["rows"])
        final_input = requests[1]["input"]
        self.assertEqual(final_input[-1]["type"], "function_call_output")
        self.assertIn("P001", final_input[-1]["output"])

    def test_runtime_gemini_provider_routes_through_mcp_with_history(self):
        tool_call = SimpleNamespace(
            id="gemini-call-1",
            function=SimpleNamespace(
                name="query_patient_records",
                arguments=json.dumps({"patient_id": "P002", "query_name": "timeline"}),
            ),
        )
        responses = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=None, tool_calls=[tool_call],
            ))]),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content="Gemini summary grounded in MCP evidence.", tool_calls=[],
            ))]),
        ]
        requests = []

        def fake_create(**kwargs):
            requests.append({**kwargs, "messages": list(kwargs["messages"])})
            return responses.pop(0)

        with TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "healthrag-gemini.sqlite"
            service = HealthRAGService(database_path)
            service.initialize_demo_data()
            service.ingest_demo_fixtures(service.demo_context("runtime-test"))
            request_context = runtime.RequestContext(
                patient_id="P002",
                history=(
                    {"role": "user", "content": "Earlier question"},
                    {"role": "assistant", "content": "Earlier answer"},
                ),
            )
            runtime_options = runtime.RuntimeOptions(
                mode="gemini", database_path=database_path, model="mock-gemini",
                system_prompt="Use only the local tool result.",
            )
            fake_client = MagicMock()
            fake_client.chat.completions.create.side_effect = fake_create

            with patch("openai.OpenAI", return_value=fake_client) as openai_factory:
                answer = runtime.run_agent_runtime_sync(
                    runtime.LegacyRuntime(),
                    "Summarize P002",
                    request_context,
                    runtime_options,
                    api_key="mock-gemini-key",
                )

        openai_factory.assert_called_once()
        self.assertEqual(len(requests), 2)
        self.assertEqual([item["role"] for item in requests[0]["messages"]], [
            "system", "user", "assistant", "user",
        ])
        response = answer.to_response()
        self.assertEqual(response["provider"], "gemini")
        self.assertEqual(response["answer"], "Gemini summary grounded in MCP evidence.")
        self.assertEqual([step["tool"] for step in response["trace"]], [
            "query_patient_records",
        ])
        self.assertEqual(requests[1]["messages"][-1]["role"], "tool")
        self.assertIn("P002", requests[1]["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()

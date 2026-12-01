from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

try:
    import httpx
    from agno.models.openai import OpenAIResponses
    from agno.tools.function import ToolResult
    from openai.types.responses import Response
except ImportError:  # Optional [agno] extra; the core suite can still run alone.
    AGNO_AVAILABLE = False
else:
    AGNO_AVAILABLE = True

from healthshare_rag import runtime
from healthshare_rag.agno_runtime import (
    _MCP_RESULT_MAX_BYTES,
    _bind_trusted_patient_focus,
    _cap_mcp_tool_result,
    _local_mcp_server_params,
)
from healthshare_rag.service import HealthRAGService


class AgnoResultBoundTests(unittest.TestCase):
    @unittest.skipUnless(AGNO_AVAILABLE, "install the [agno] extra to run Agno-specific tests")
    def test_local_mcp_child_receives_only_validated_ncbi_contact(self):
        with patch.dict("os.environ", {
            "HEALTHRAG_NCBI_EMAIL": "contact@example.org",
            "OPENAI_API_KEY": "must-not-enter-child",
        }, clear=True):
            params = _local_mcp_server_params(None, None)
        self.assertEqual(params.env["HEALTHRAG_NCBI_EMAIL"], "contact@example.org")
        self.assertNotIn("OPENAI_API_KEY", params.env)

        with patch.dict("os.environ", {"HEALTHRAG_NCBI_EMAIL": "invalid value"}, clear=True):
            params = _local_mcp_server_params(None, None)
        self.assertNotIn("HEALTHRAG_NCBI_EMAIL", params.env)

    @unittest.skipUnless(AGNO_AVAILABLE, "install the [agno] extra to run Agno-specific tests")
    def test_large_mcp_result_is_bounded_with_warning_and_some_rows_retained(self):
        result = ToolResult(content=json.dumps({
            "ok": True,
            "data": {"records": [{"evidence_id": f"E{i}", "text": "x" * 2500} for i in range(80)]},
        }))

        bounded = _cap_mcp_tool_result(result, ToolResult)
        serialized = json.dumps({"content": bounded.content, "metadata": bounded.metadata})
        payload = json.loads(bounded.content)

        self.assertLessEqual(len(serialized.encode("utf-8")), _MCP_RESULT_MAX_BYTES)
        self.assertTrue(payload["truncated"])
        self.assertIn("48 KB limit", payload["warning"])
        self.assertTrue(payload["data"]["records"])
        self.assertLess(len(payload["data"]["records"]), 80)

    @unittest.skipUnless(AGNO_AVAILABLE, "install the [agno] extra to run Agno-specific tests")
    def test_cohort_mcp_tool_is_also_bounded(self):
        async def oversized_cohort_tool(_agno_run_context=None, _agno_agent=None,
                                        _agno_team=None, **arguments):
            self.assertEqual(arguments, {"query_name": "labs"})
            return ToolResult(content=json.dumps({
                "records": [{"count": index, "text": "y" * 2500} for index in range(80)],
            }))

        cohort_function = SimpleNamespace(
            parameters={"type": "object", "properties": {"query_name": {"type": "string"}}},
            entrypoint=oversized_cohort_tool,
        )
        fake_tools = SimpleNamespace(functions={"summarize_cohort": cohort_function})
        _bind_trusted_patient_focus(fake_tools, "P001", ToolResult)

        bounded = asyncio.run(cohort_function.entrypoint(query_name="labs"))
        payload = json.loads(bounded.content)
        self.assertTrue(payload["truncated"])
        self.assertLess(len(bounded.content.encode("utf-8")), _MCP_RESULT_MAX_BYTES)


@unittest.skipUnless(AGNO_AVAILABLE, "install the [agno] extra to run Agno-specific tests")
class AgnoRuntimeIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_agno_agent_calls_local_mcp_with_mocked_openai_and_full_history(self):
        from agno.tools.mcp import MCPTools as RealMCPTools

        fake_key = "mock-only-agno-key"
        requests = []
        child_params = {}
        response_number = 0

        def response_body(request_body):
            nonlocal response_number
            response_number += 1
            if response_number == 1:
                functions = [tool for tool in request_body["tools"] if tool["type"] == "function"]
                function = next(tool for tool in functions if "query_patient_records" in tool["name"])
                self.assertNotIn("patient_id", function["parameters"].get("properties", {}))
                self.assertNotIn("patient_id", function["parameters"].get("required", []))
                pubmed_function = next(
                    tool for tool in functions if "search_pubmed_literature" in tool["name"]
                )
                self.assertEqual(
                    set(pubmed_function["parameters"]["properties"]["topic"]["enum"]),
                    {"hypertension", "type_2_diabetes", "drug_induced_liver_injury", "chronic_kidney_disease"},
                )
                self.assertEqual(
                    set(pubmed_function["parameters"]["properties"]["focus"]["enum"]),
                    {"overview", "prevalence", "guidelines"},
                )
                rxnorm_function = next(
                    tool for tool in functions if "lookup_rxnorm_concept" in tool["name"]
                )
                self.assertEqual(
                    set(rxnorm_function["parameters"]["properties"]["drug"]["enum"]),
                    {"amlodipine", "albuterol", "levothyroxine"},
                )
                arguments = json.dumps({"query_name": "timeline"})
                output = [{
                    "id": "fc_local_1",
                    "type": "function_call",
                    "call_id": "call_local_1",
                    "name": function["name"],
                    "arguments": arguments,
                    "status": "completed",
                }]
            else:
                output = [{
                    "id": "msg_local_2",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{
                        "type": "output_text",
                        "text": "The local chart confirms a dated synthetic history.",
                        "annotations": [],
                    }],
                }]
            return {
                "id": f"resp_local_{response_number}",
                "created_at": 1_790_000_000.0,
                "model": "gpt-4.1-mini",
                "object": "response",
                "output": output,
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": request_body["tools"],
                "status": "completed",
                "store": False,
            }

        def http_handler(request):
            body = json.loads(request.content)
            self.assertEqual(request.headers.get("Authorization"), f"Bearer {fake_key}")
            requests.append(body)
            return httpx.Response(200, json=response_body(body))

        def capture_mcp_tools(*args, **kwargs):
            child_params["server_params"] = kwargs["server_params"]
            return RealMCPTools(*args, **kwargs)

        async with httpx.AsyncClient(transport=httpx.MockTransport(http_handler)) as fake_http_client:
            def build_openai_model(**kwargs):
                return OpenAIResponses(**kwargs, http_client=fake_http_client)

            with TemporaryDirectory() as temp_dir:
                database_path = Path(temp_dir) / "healthrag-agno.sqlite"
                service = HealthRAGService(database_path)
                service.initialize_demo_data()
                service.ingest_demo_fixtures(service.demo_context("agno-runtime-test"))
                context = runtime.RequestContext(
                    patient_id="P001",
                    history=(
                        {"role": "user", "content": "Earlier user turn"},
                        {"role": "assistant", "content": "Earlier assistant turn"},
                    ),
                )
                options = runtime.RuntimeOptions(
                    mode="openai",
                    database_path=database_path,
                    model="gpt-4.1-mini",
                    system_prompt="Use local tools to answer the current question.",
                )
                selected_runtime = runtime.create_agent_runtime("agno")
                with patch("agno.models.openai.OpenAIResponses", side_effect=build_openai_model), \
                     patch("agno.tools.mcp.MCPTools", side_effect=capture_mcp_tools):
                    answer = await selected_runtime.run(
                        "Summarize the current chart",
                        context,
                        options,
                        api_key=fake_key,
                    )

        self.assertEqual(response_number, 2)
        self.assertEqual(answer.answer, "The local chart confirms a dated synthetic history.")
        self.assertEqual(answer.provider, "openai")
        self.assertTrue(answer.to_response()["trace_id"])
        self.assertEqual(answer.to_response()["completion_status"], "COMPLETED")
        self.assertEqual([step["tool"] for step in answer.trace], ["query_patient_records"])
        rows = answer.trace[0]["result"]["rows"]
        self.assertTrue(rows)
        self.assertEqual(answer.trace[0]["arguments"].get("patient_id"), None)

        first_request = requests[0]
        self.assertEqual(first_request.get("store"), False)
        serialized_requests = json.dumps(requests, ensure_ascii=False)
        self.assertIn("Earlier user turn", serialized_requests)
        self.assertIn("Earlier assistant turn", serialized_requests)
        self.assertIn("Summarize the current chart", serialized_requests)
        self.assertNotIn(fake_key, serialized_requests)
        self.assertNotIn('"patient_id":"P001"', serialized_requests)
        self.assertTrue(any(
            item.get("type") == "function_call_output"
            and "evidence_id" in item.get("output", "")
            for item in requests[1]["input"]
        ))

        server_params = child_params["server_params"]
        self.assertEqual(server_params.env["HEALTHRAG_CHAT_PATIENT_ID"], "P001")
        self.assertNotIn("OPENAI_API_KEY", server_params.env)
        self.assertNotIn(fake_key, json.dumps(server_params.env))
        self.assertNotIn(fake_key, repr(context))
        self.assertNotIn(fake_key, repr(selected_runtime))


if __name__ == "__main__":
    unittest.main()

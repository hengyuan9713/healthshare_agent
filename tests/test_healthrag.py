from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Namespace
from unittest.mock import patch

from healthshare_rag.healthrag import (
    NoteIndex,
    PatientTools,
    init_db,
    query_patient,
    read_sql,
    run_agent,
)


class HealthRAGAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = init_db(Path(self.temp_dir.name) / "demo.db")
        self.tools = PatientTools(self.database, "P001")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_seed_and_fixed_queries(self):
        init_db(self.database)
        self.assertEqual(len(read_sql(self.database, "SELECT * FROM patients")), 3)
        self.assertEqual(
            query_patient(self.database, "P001", "latest_lab", "creatinine")[0]["lab_id"],
            "L03",
        )
        self.assertEqual(
            query_patient(self.database, "P002", "latest_lab", "creatinine")[0]["lab_id"],
            "L05",
        )

    def test_sql_helper_is_read_only(self):
        with self.assertRaises(sqlite3.OperationalError):
            read_sql(self.database, "DELETE FROM labs")

    def test_patient_scope_and_injection_resistance(self):
        with self.assertRaises(ValueError):
            self.tools.dispatch(
                "query_records",
                {
                    "query_name": "latest_lab",
                    "lab_test": "creatinine",
                    "patient_id": "P002",
                },
            )
        self.assertEqual(
            query_patient(self.database, "P001", "latest_lab", "x' OR 1=1 --"), []
        )
        self.assertEqual(NoteIndex(self.database, "P001").search("asthma"), [])
        self.assertEqual(
            NoteIndex(self.database, "P002").search("asthma")[0]["note_id"], "N04"
        )

    def test_offline_agent_answers_with_patient_scoped_evidence(self):
        result = run_agent("Latest creatinine?", self.tools)
        self.assertIn("[L03]", result["answer"])
        self.assertNotIn("[L05]", result["answer"])

        result = run_agent(
            "Why was the patient hospitalized and what was the creatinine history?",
            self.tools,
        )
        self.assertEqual(
            {step["tool"] for step in result["trace"]},
            {"query_records", "search_notes"},
        )
        self.assertIn("[N02]", result["answer"])

    def test_mocked_openai_tool_call_loop(self):
        class MockResponses:
            def __init__(self):
                self.calls = 0

            def create(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return Namespace(output=[Namespace(
                        type="function_call",
                        name="query_records",
                        arguments='{"query_name":"latest_lab","lab_test":"creatinine"}',
                        call_id="call1",
                    )])
                assert kwargs["input"][-1]["call_id"] == "call1"
                assert "L03" in kwargs["input"][-1]["output"]
                return Namespace(
                    output=[],
                    status="completed",
                    output_text="Latest creatinine: 1 mg/dL [L03].",
                )

        result = run_agent(
            "Latest creatinine?",
            self.tools,
            mode="llm",
            client=Namespace(responses=MockResponses()),
        )
        self.assertIn("[L03]", result["answer"])

    def test_mocked_gemini_tool_call_loop(self):
        class MockChatCompletions:
            def __init__(self):
                self.calls = []

            def create(self, **kwargs):
                self.calls.append(kwargs)
                if len(self.calls) == 1:
                    return Namespace(choices=[Namespace(message=Namespace(
                        content=None,
                        tool_calls=[Namespace(
                            id="gemini-call-1",
                            function=Namespace(
                                name="query_records",
                                arguments=(
                                    '{"query_name":"latest_lab",'
                                    '"lab_test":"creatinine"}'
                                ),
                            ),
                        )],
                    ))])

                self.tool_result = kwargs["messages"][-1]["content"]
                return Namespace(choices=[Namespace(message=Namespace(
                    content="Latest creatinine is 1.0 mg/dL [L03].",
                    tool_calls=None,
                ))])

        completions = MockChatCompletions()
        client = Namespace(chat=Namespace(completions=completions))
        result = run_agent(
            "Latest creatinine?",
            self.tools,
            mode="llm",
            provider="gemini",
            client=client,
        )

        self.assertIn("[L03]", result["answer"])
        self.assertEqual(result["provider"], "gemini")
        self.assertEqual(result["trace"][0]["tool"], "query_records")
        self.assertEqual(completions.calls[0]["tools"][0]["type"], "function")
        self.assertEqual(
            completions.calls[0]["tools"][0]["function"]["name"], "query_records"
        )
        self.assertNotIn(
            "additionalProperties",
            completions.calls[0]["tools"][0]["function"]["parameters"],
        )
        self.assertIn("L03", completions.tool_result)
        self.assertEqual(completions.calls[1]["messages"][-1]["role"], "tool")

    def test_gemini_provider_requires_its_environment_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                run_agent("Latest creatinine?", self.tools, mode="llm", provider="gemini")

    def test_gemini_runtime_key_is_not_retained_on_adapter(self):
        from healthshare_rag.agent_adapter import GeminiAgentAdapter

        with patch("openai.OpenAI") as openai_client:
            adapter = GeminiAgentAdapter(api_key="test-runtime-key", model="gemini-test")

        openai_client.assert_called_once_with(
            api_key="test-runtime-key",
            base_url=GeminiAgentAdapter.BASE_URL,
            timeout=30,
            max_retries=1,
        )
        self.assertEqual(adapter.model, "gemini-test")
        self.assertFalse(hasattr(adapter, "api_key"))

    def test_provider_error_is_actionable_and_redacts_exception_text(self):
        from healthshare_rag.agent_adapter import safe_provider_error_message

        class ProviderError(Exception):
            status_code = 401

        message = safe_provider_error_message(
            "gemini", ProviderError("sensitive-key-value")
        )
        self.assertIn("HTTP 401", message)
        self.assertIn("Gemini rejected the API key", message)
        self.assertNotIn("sensitive-key-value", message)

    def test_nested_missing_agno_dependency_hint_has_valid_install_command(self):
        from healthshare_rag.agent_adapter import safe_provider_error_message

        error = ExceptionGroup(
            "cleanup",
            [RuntimeError('Install the "agno" extra to use the Agno runtime.')],
        )
        message = safe_provider_error_message("openai", error)

        self.assertIn('python -m pip install -e ".[web,llm,mcp,agno]"', message)
        self.assertNotIn("Install the \"agno\" extra", message)


if __name__ == "__main__":
    unittest.main()

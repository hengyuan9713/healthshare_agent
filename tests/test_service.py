"""Contract checks for the shared service and agent-facing CLI."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from typer.testing import CliRunner

from healthshare_rag.cli import app
from healthshare_rag.agent_adapter import ServiceAgentTools
from healthshare_rag.healthrag import run_agent
from healthshare_rag.service import HealthRAGError, HealthRAGService


class HealthRAGServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "demo.sqlite"
        self.service = HealthRAGService(self.database)
        self.service.initialize_demo_data()
        self.context = self.service.demo_context("test", "P001")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_tool_discovery_is_metadata_first(self):
        summaries = self.service.list_tools("laboratory", self.context)
        self.assertTrue(summaries)
        self.assertNotIn("input_schema", summaries[0])
        detail = self.service.describe_tool("healthrag.query_patient_records", self.context)
        self.assertIn("input_schema", detail)
        self.assertIn("query_name", detail["input_schema"]["properties"])

    def test_patient_scope_and_fixed_query_validation(self):
        other_patient = self.service.demo_context("test", "P002")
        with self.assertRaisesRegex(HealthRAGError, "patient scope"):
            self.service.call_tool("healthrag.query_patient_records", {
                "patient_id": "P001", "query_name": "timeline",
            }, other_patient)
        with self.assertRaisesRegex(HealthRAGError, "Unknown argument"):
            self.service.call_tool("healthrag.query_patient_records", {
                "patient_id": "P001", "sql": "SELECT * FROM patients",
            }, self.context)

    def test_results_keep_provenance_and_request_id(self):
        result = self.service.call_tool("healthrag.query_patient_records", {
            "patient_id": "P001", "query_name": "labs", "lab_test": "creatinine",
        }, self.context)
        self.assertTrue(result["records"])
        self.assertTrue(result["request_id"])
        self.assertTrue(result["records"][0]["evidence_id"].startswith("SRC-"))
        self.assertNotIn("payload", result["records"][0])
        self.assertIn("source", result["records"][0])

    def test_skill_listing_does_not_eagerly_include_instructions(self):
        skills = self.service.list_skills("laboratory")
        self.assertEqual([skill["name"] for skill in skills], ["lab-review", "trend-analysis"])
        self.assertTrue(all("instructions" not in skill for skill in skills))
        detail = self.service.describe_skill("lab-review")
        self.assertIn("instructions", detail)

    def test_skill_runner_executes_registered_workflow(self):
        result = self.service.run_skill("lab-review", "P001", "creatinine", self.context)
        self.assertEqual(result["skill"], "lab-review")
        self.assertTrue(result["labs"])
        self.assertTrue(all(row["evidence_id"].startswith("SRC-") for row in result["labs"]))

    def test_chat_report_request_uses_one_deterministic_cited_tool(self):
        context = self.service.demo_context("test")
        self.service.ingest_demo_fixtures(context)
        agent_tools = ServiceAgentTools(self.service, "P001", "test-agent")
        result = run_agent("Can you generate a patient report for this patient?", agent_tools,
                           mode="offline")
        self.assertEqual(result["mode"], "report")
        self.assertEqual(len(result["trace"]), 1)
        self.assertEqual(result["trace"][0]["tool"], "generate_patient_report")
        self.assertIn("DRAFT — synthetic educational data", result["answer"])
        self.assertIn("[SRC-", result["answer"])

    def test_cli_returns_machine_readable_result(self):
        runner = CliRunner()
        result = runner.invoke(app, ["--db", str(self.database), "--format", "json",
                                     "data", "query", "--patient", "P001", "--query", "labs"])
        self.assertEqual(result.exit_code, 0, result.output)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["ok"])
        self.assertIn("page", payload)
        self.assertTrue(payload["records"])

    def test_cli_bounds_projects_and_paginates_results(self):
        runner = CliRunner()
        base = ["--db", str(self.database), "--format", "json", "--limit", "2",
                "--fields", "evidence_id,normalized", "data", "query", "--patient", "P001", "--query", "labs"]
        first = runner.invoke(app, base)
        self.assertEqual(first.exit_code, 0, first.output)
        first_page = json.loads(first.stdout)
        self.assertEqual(first_page["page"]["returned"], 2)
        self.assertIsNotNone(first_page["page"]["next_cursor"])
        self.assertNotIn("payload", first_page["records"][0])
        self.assertEqual(set(first_page["records"][0]), {"evidence_id", "normalized"})
        second = runner.invoke(app, base[:6] + ["--cursor", first_page["page"]["next_cursor"]] + base[6:])
        self.assertEqual(second.exit_code, 0, second.output)
        second_page = json.loads(second.stdout)
        self.assertTrue(set(row["evidence_id"] for row in first_page["records"]).isdisjoint(
            row["evidence_id"] for row in second_page["records"]
        ))

    def test_cli_error_has_stable_code_and_exit_status(self):
        runner = CliRunner()
        result = runner.invoke(app, ["--db", str(self.database), "--format", "json",
                                     "tools", "call", "missing-tool", "--args-json", "{}"])
        self.assertEqual(result.exit_code, 4, result.output)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["error"]["code"], "tool_not_found")

    def test_cli_validation_errors_use_client_error_exit(self):
        runner = CliRunner()
        result = runner.invoke(app, ["--db", str(self.database), "--format", "json",
                                     "tools", "call", "healthrag.search_notes", "--args-json",
                                     '{"patient_id":"P001","query":" "}'])
        self.assertEqual(result.exit_code, 2, result.output)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["error"]["code"], "invalid_query")

    def test_service_construction_is_read_only_and_init_is_explicit(self):
        fresh_db = Path(self.temp_dir.name) / "uninitialized.sqlite"
        service = HealthRAGService(fresh_db)
        self.assertFalse(fresh_db.exists())
        self.assertFalse(service.database_ready)
        runner = CliRunner()
        doctor = runner.invoke(app, ["--db", str(fresh_db), "--format", "json", "doctor"])
        self.assertEqual(doctor.exit_code, 0, doctor.output)
        self.assertFalse(json.loads(doctor.stdout)["database_ready"])
        initialized = runner.invoke(app, ["--db", str(fresh_db), "--format", "json", "init"])
        self.assertEqual(initialized.exit_code, 0, initialized.output)
        self.assertTrue(fresh_db.exists())
        self.assertTrue(service.database_ready)


class MCPRegistryContractTests(unittest.TestCase):
    def test_mcp_signature_fields_match_service_registry(self):
        from inspect import signature
        from healthshare_rag import mcp_server

        service = HealthRAGService(Path(tempfile.gettempdir()) / "healthrag-schema-only.sqlite")
        for name in (
            "query_patient_records", "search_notes", "check_data_quality",
            "get_patient_timeline", "get_source_version_history",
            "prepare_triage_packet", "generate_report_draft",
        ):
            function = getattr(mcp_server, name)
            schema = service.describe_tool(f"healthrag.{name}")["input_schema"]
            self.assertEqual(set(signature(function).parameters), set(schema["properties"]), name)

    def test_mcp_record_query_categories_match_service_registry(self):
        from typing import get_args, get_type_hints
        from healthshare_rag import mcp_server

        service = HealthRAGService(Path(tempfile.gettempdir()) / "healthrag-schema-only.sqlite")
        service_schema = service.describe_tool("healthrag.query_patient_records")["input_schema"]
        service_categories = set(service_schema["properties"]["query_name"]["enum"])
        mcp_categories = set(get_args(get_type_hints(mcp_server.query_patient_records)["query_name"]))
        self.assertEqual(mcp_categories, service_categories)

    def test_report_draft_mcp_metadata_marks_write_operation(self):
        from healthshare_rag import mcp_server

        self.assertFalse(mcp_server.REPORT_WRITE.read_only_hint)
        self.assertFalse(mcp_server.REPORT_WRITE.idempotent_hint)


if __name__ == "__main__":
    unittest.main()

"""Data-driven known-answer cases for the small synthetic FHIR demo."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from healthshare_rag.fhir_backend import SQLiteFHIRBackend
from healthshare_rag.workflows import ensure_workflow_schema, ingest_demo_fixtures


CASES_PATH = Path(__file__).parent / "fixtures/fhir_golden_query_cases.json"


def _field(resource: dict, dotted_path: str):
    value = resource
    for segment in dotted_path.split("."):
        value = value[int(segment)] if isinstance(value, list) else value[segment]
    return value


class FHIRGoldenQueryCaseTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "demo.sqlite"
        ensure_workflow_schema(self.database)
        ingest_demo_fixtures(self.database)
        self.backend = SQLiteFHIRBackend(self.database)
        self.cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]

    def tearDown(self):
        self.temp_dir.cleanup()

    async def test_hand_authored_query_cases_match_exact_fixture_answers(self):
        self.assertEqual(len(self.cases), 12)
        self.assertEqual({case["patient_id"] for case in self.cases}, {"fhir-p001", "fhir-p002", "fhir-p003"})
        self.assertEqual(len({case["case_id"] for case in self.cases}), 12)
        self.assertTrue(all(case.get("prompt") for case in self.cases))

        for case in self.cases:
            with self.subTest(case_id=case["case_id"], prompt=case["prompt"]):
                result = await self.backend.search(
                    case["resource_type"],
                    fhir_patient_id=case["patient_id"],
                    authorized_fhir_patient_ids=(case["patient_id"],),
                    resource_id=case["resource_id"],
                )
                self.assertEqual(result.status, case["expected_status"])
                if case["expected_status"] == "empty":
                    self.assertEqual(result.resources, ())
                    continue

                self.assertEqual(len(result.resources), 1)
                record = result.resources[0]
                self.assertEqual(record.resource_id, case["resource_id"])
                self.assertEqual(record.resource["resourceType"], case["resource_type"])
                if "expected_source_version" in case:
                    self.assertEqual(record.evidence["source_version"], case["expected_source_version"])
                for field_path, expected in case["expected_fields"].items():
                    self.assertEqual(_field(record.resource, field_path), expected, field_path)


if __name__ == "__main__":
    unittest.main()

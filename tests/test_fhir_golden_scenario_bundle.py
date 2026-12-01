"""Direct known-answer lookups for a separate 12-patient test fixture."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from healthshare_rag.fhir_backend import SQLiteFHIRBackend
from healthshare_rag.workflows import (
    apply_identity_mapping,
    ensure_workflow_schema,
    ingest_fhir_bundle,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures"
BUNDLE_PATH = FIXTURE_DIR / "fhir_golden_scenario_bundle.json"
CASES_PATH = FIXTURE_DIR / "fhir_golden_scenario_cases.json"


def _field(resource: dict, dotted_path: str):
    value = resource
    for segment in dotted_path.split("."):
        value = value[int(segment)] if isinstance(value, list) else value[segment]
    return value


class FHIRGoldenScenarioBundleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "golden-scenarios.sqlite"
        ensure_workflow_schema(self.database)
        self.bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
        self.cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]

        patient_ids = sorted(
            entry["resource"]["id"]
            for entry in self.bundle["entry"]
            if entry["resource"]["resourceType"] == "Patient"
        )
        with sqlite3.connect(self.database) as connection:
            connection.executemany(
                "INSERT INTO patients(patient_id, name) VALUES (?, ?)",
                [(patient_id, f"Synthetic scenario {patient_id}") for patient_id in patient_ids],
            )
        for patient_id in patient_ids:
            apply_identity_mapping(self.database, "FHIR_DEMO", patient_id, patient_id)

        ingestion = ingest_fhir_bundle(self.database, self.bundle)
        self.assertEqual(ingestion["accepted"], len(self.bundle["entry"]))
        self.backend = SQLiteFHIRBackend(self.database)

    def tearDown(self):
        self.temp_dir.cleanup()

    async def test_twelve_patient_resource_lookups_match_independent_answers(self):
        self.assertEqual(len(self.cases), 12)
        patient_ids = {case["patient_id"] for case in self.cases}
        self.assertEqual(len(patient_ids), 12)
        self.assertEqual(
            patient_ids,
            {
                entry["resource"]["id"]
                for entry in self.bundle["entry"]
                if entry["resource"]["resourceType"] == "Patient"
            },
        )
        self.assertEqual(len({case["case_id"] for case in self.cases}), 12)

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

                self.assertEqual(result.canonical_patient_id, case["patient_id"])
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

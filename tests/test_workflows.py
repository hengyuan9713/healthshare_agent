"""Regression coverage for the supported synthetic FHIR/HL7 ingestion subset."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from healthshare_rag.workflows import (
    apply_identity_mapping,
    check_data_quality,
    ensure_workflow_schema,
    get_patient_timeline,
    get_source_version_history,
    ingest_demo_fixtures,
    ingest_fhir_bundle,
    query_patient_records,
)


class WorkflowIngestionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "ingestion.sqlite"
        ensure_workflow_schema(self.database)

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def observation_bundle(version: str, value: float, external_patient_id="fhir-test-p001"):
        return {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [{"resource": {
                "resourceType": "Observation",
                "id": "late-creatinine",
                "meta": {"versionId": version},
                "status": "final",
                "code": {"coding": [{"system": "http://loinc.org", "code": "2160-0"}]},
                "subject": {"reference": f"Patient/{external_patient_id}"},
                "effectiveDateTime": "2026-05-01T10:00:00Z",
                "valueQuantity": {"value": value, "unit": "mg/dL", "system": "http://unitsofmeasure.org", "code": "mg/dL"},
            }}],
        }

    def test_fhir_and_hl7_fixture_replay_is_idempotent(self):
        first = ingest_demo_fixtures(self.database)
        index_version = check_data_quality(self.database, "P001")["current_note_index_version"]
        second = ingest_demo_fixtures(self.database)
        self.assertGreater(first["fhir"]["accepted"], 0)
        self.assertGreater(first["hl7"]["accepted"], 0)
        self.assertEqual(second["fhir"]["accepted"], 0)
        self.assertEqual(second["hl7"]["accepted"], 0)
        self.assertGreater(second["fhir"]["replayed"], 0)
        self.assertGreater(second["hl7"]["replayed"], 0)
        self.assertEqual(check_data_quality(self.database, "P001")["current_note_index_version"], index_version)

    def test_demo_chart_has_multiple_visits_and_ehr_record_categories(self):
        ingest_demo_fixtures(self.database)
        for patient_id in ("P001", "P002", "P003"):
            timeline = get_patient_timeline(self.database, patient_id)
            visit_count = sum(row["record_type"] == "encounter" for row in timeline)
            record_types = {row["record_type"] for row in timeline}
            self.assertGreaterEqual(visit_count, 3, patient_id)
            self.assertTrue({"patient", "vital", "lab", "condition", "medication", "allergy", "note"} <= record_types)

        p001_profile = next(row for row in get_patient_timeline(self.database, "P001")
                            if row["record_type"] == "patient")
        self.assertEqual(p001_profile["normalized"]["mrn"], "MRN-1001")
        p001_vital = next(row for row in get_patient_timeline(self.database, "P001")
                          if row["record_type"] == "vital")
        self.assertIn("code_system", p001_vital["normalized"])
        self.assertIn("reference_range", p001_vital["normalized"])

    def test_new_chart_categories_are_queryable_with_patient_scope(self):
        ingest_demo_fixtures(self.database)
        for query_name, record_type in (
            ("patients", "patient"), ("vitals", "vital"), ("conditions", "condition"),
            ("medications", "medication"), ("allergies", "allergy"),
        ):
            result = query_patient_records(self.database, "P002", query_name=query_name)
            self.assertTrue(result["records"], query_name)
            self.assertTrue(all(row["record_type"] == record_type for row in result["records"]))

    def test_ambiguous_identity_is_quarantined(self):
        apply_identity_mapping(self.database, "FHIR_DEMO", "fhir-ambiguous", ["P001", "P002"])
        result = ingest_fhir_bundle(self.database, self.observation_bundle("1", 1.2, "fhir-ambiguous"))
        self.assertEqual(result["quarantined"], 1)
        self.assertEqual(result["records"][0]["reason"], "ambiguous_identity")

    def test_changed_payload_for_same_source_version_is_conflict(self):
        apply_identity_mapping(self.database, "FHIR_DEMO", "fhir-test-p001", "P001")
        accepted = ingest_fhir_bundle(self.database, self.observation_bundle("1", 1.1))
        conflicting = ingest_fhir_bundle(self.database, self.observation_bundle("1", 1.3))
        self.assertEqual(accepted["accepted"], 1)
        self.assertEqual(conflicting["conflicts"], 1)
        history = get_source_version_history(self.database, "P001", accepted["records"][0]["evidence_id"])
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["normalized"]["value"], 1.1)
        self.assertEqual(check_data_quality(self.database, "P001")["source_version_conflicts"], 1)

    def test_late_older_version_recomputes_source_order_lineage(self):
        apply_identity_mapping(self.database, "FHIR_DEMO", "fhir-test-p001", "P001")
        newer = ingest_fhir_bundle(self.database, self.observation_bundle("2", 1.2))
        older = ingest_fhir_bundle(self.database, self.observation_bundle("1", 1.1))
        newer_id = newer["records"][0]["evidence_id"]
        older_id = older["records"][0]["evidence_id"]
        history = get_source_version_history(self.database, "P001", newer_id)
        self.assertEqual([row["evidence_id"] for row in history], [older_id, newer_id])
        self.assertIsNone(history[0]["supersedes_evidence_id"])
        self.assertEqual(history[1]["supersedes_evidence_id"], older_id)
        current = [row for row in get_patient_timeline(self.database, "P001")
                   if row["source"]["source_record_id"] == "late-creatinine"]
        self.assertEqual(len(current), 1)
        self.assertEqual(current[0]["source"]["source_version"], "2")


if __name__ == "__main__":
    unittest.main()

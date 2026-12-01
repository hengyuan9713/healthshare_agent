"""Tests for the standalone read-only SQLite FHIR backend contract."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest

from healthshare_rag.fhir_backend import FHIRSearchResult, SQLiteFHIRBackend
from healthshare_rag.workflows import (
    apply_identity_mapping,
    ensure_workflow_schema,
    ingest_demo_fixtures,
    ingest_fhir_bundle,
)


class SQLiteFHIRBackendTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "demo.sqlite"
        ensure_workflow_schema(self.database)
        ingest_demo_fixtures(self.database)
        self.backend = SQLiteFHIRBackend(self.database)

    def tearDown(self):
        self.temp_dir.cleanup()

    async def test_patient_observation_condition_and_medication_searches(self):
        for resource_type in ("Patient", "Observation", "Condition", "MedicationRequest"):
            with self.subTest(resource_type=resource_type):
                result = await self.backend.search(
                    resource_type,
                    fhir_patient_id="fhir-p001",
                    authorized_fhir_patient_ids=("fhir-p001",),
                )
                self.assertEqual(result.status, "ok")
                self.assertTrue(result.resources)
                self.assertTrue(all(row.resource_type == resource_type for row in result.resources))
                self.assertTrue(all(row.evidence["evidence_id"].startswith("SRC-") for row in result.resources))

    async def test_patient_outside_explicit_scope_is_denied_before_database_access(self):
        def fail_if_opened():
            raise AssertionError("database should not be queried for an unauthorized patient")

        self.backend._open_readonly = fail_if_opened
        result = await self.backend.search(
            "Observation",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p002",),
        )
        self.assertEqual(result.status, "forbidden")
        self.assertEqual(result.error_code, "patient_scope_denied")

    async def test_unknown_logical_patient_has_explicit_status(self):
        result = await self.backend.search(
            "Observation",
            fhir_patient_id="fhir-missing",
            authorized_fhir_patient_ids=("fhir-missing",),
        )
        self.assertEqual(result.status, "unknown_patient")

    async def test_empty_search_for_mapped_logical_patient(self):
        apply_identity_mapping(self.database, "FHIR_DEMO", "fhir-empty", "P001")
        result = await self.backend.search(
            "Observation",
            fhir_patient_id="fhir-empty",
            authorized_fhir_patient_ids=("fhir-empty",),
        )
        self.assertEqual(result.status, "empty")
        self.assertEqual(result.resources, ())

    async def test_unsupported_resource_type_is_explicit(self):
        result = await self.backend.search(
            "MedicationStatement",  # type: ignore[arg-type]
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(result.status, "unsupported_resource")

    async def test_sqlite_read_and_reference_resolution_are_patient_scoped(self):
        result = await self.backend.read(
            "Observation", "fhir-p001-creatinine",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(len(result.resources), 1)

        resolved = await self.backend.resolve_reference(
            "Observation/fhir-p001-creatinine",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(resolved.status, "ok")

        other_patient = await self.backend.read(
            "Observation", "fhir-p002-creatinine",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(other_patient.status, "not_found")

        unsafe = await self.backend.resolve_reference(
            "https://fhir.example.test/Observation/fhir-p001-creatinine",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(unsafe.status, "invalid_request")

    async def test_latest_accepted_version_is_returned(self):
        fixture_path = Path(__file__).parents[1] / "src/healthshare_rag/fixtures/demo_fhir_bundle.json"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        observation = next(
            entry["resource"]
            for entry in fixture["entry"]
            if entry.get("resource", {}).get("resourceType") == "Observation"
            and entry["resource"].get("subject", {}).get("reference") == "Patient/fhir-p001"
        )
        updated = json.loads(json.dumps(observation))
        updated["meta"]["versionId"] = "3"
        bundle = {"resourceType": "Bundle", "type": "collection", "entry": [{"resource": updated}]}
        accepted = ingest_fhir_bundle(self.database, bundle)
        self.assertEqual(accepted["accepted"], 1)

        result = await self.backend.search(
            "Observation",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        selected = next(row for row in result.resources if row.resource_id == updated["id"])
        self.assertEqual(selected.evidence["source_version"], "3")
        self.assertEqual(selected.resource["meta"]["versionId"], "3")

    async def test_record_and_serialized_byte_limits_are_explicit(self):
        class CountingBackend(SQLiteFHIRBackend):
            payload_loads = 0

            def _fetch_payload(self, connection, evidence_id):
                self.payload_loads += 1
                return super()._fetch_payload(connection, evidence_id)

        record_limited = CountingBackend(self.database, max_records=1)
        result = await record_limited.search(
            "Observation",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(result.status, "truncated")
        self.assertTrue(result.truncated)
        self.assertEqual(len(result.resources), 1)
        self.assertEqual(record_limited.payload_loads, 1)

        byte_limited = SQLiteFHIRBackend(self.database, max_result_bytes=256)
        byte_result = await byte_limited.search(
            "Observation",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(byte_result.status, "truncated")
        self.assertTrue(byte_result.truncated)
        self.assertEqual(byte_result.resources, ())
        self.assertEqual(byte_result.error_code, "result_limit")

    async def test_oversized_payload_is_not_loaded_or_parsed(self):
        class CountingBackend(SQLiteFHIRBackend):
            payload_loads = 0

            def _fetch_payload(self, connection, evidence_id):
                self.payload_loads += 1
                return super()._fetch_payload(connection, evidence_id)

        with sqlite3.connect(self.database) as connection:
            connection.execute(
                """UPDATE source_record_versions
                   SET payload_json=?, ingested_at='9999-01-01T00:00:00Z'
                   WHERE evidence_id=(
                     SELECT evidence_id FROM source_record_versions
                     WHERE source_system='FHIR_DEMO' AND resource_type='Observation'
                       AND source_record_id='fhir-p001-creatinine' AND source_version='2'
                   )""",
                ('"' + ("x" * 2_000) + '"',),
            )
        backend = CountingBackend(self.database, max_result_bytes=256)
        result = await backend.search(
            "Observation",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(result.status, "truncated")
        self.assertEqual(result.resources, ())
        self.assertEqual(backend.payload_loads, 0)

    async def test_minimum_response_cap_fits_compact_fallback(self):
        backend = SQLiteFHIRBackend(
            self.database,
            max_result_bytes=SQLiteFHIRBackend.MIN_RESULT_BYTES,
        )
        self.assertEqual(backend.max_result_bytes, 256)
        compact = backend._bounded_result(
            FHIRSearchResult(
                "unavailable",
                fhir_patient_id="p" * 64,
                canonical_patient_id="canonical-" * 100,
                error_code="error-" * 100,
                message="details-" * 100,
            )
        )
        self.assertLessEqual(compact.serialized_size_bytes, backend.max_result_bytes)
        with self.assertRaises(ValueError):
            SQLiteFHIRBackend(self.database, max_result_bytes=255)

    async def test_complete_response_envelope_is_included_in_byte_cap(self):
        probe = await self.backend.search(
            "Patient",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(len(probe.resources), 1)
        record = probe.resources[0]
        resource_fragment_bytes = len(
            json.dumps(
                {"resource": record.resource, "evidence": record.evidence},
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        response_cap = resource_fragment_bytes + 1
        self.assertLess(response_cap, probe.serialized_size_bytes)

        bounded = SQLiteFHIRBackend(self.database, max_result_bytes=response_cap)
        result = await bounded.search(
            "Patient",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(result.status, "truncated")
        self.assertEqual(result.resources, ())
        self.assertLessEqual(result.serialized_size_bytes, response_cap)

    async def test_metadata_and_payload_reads_share_one_read_transaction(self):
        class TrackingBackend(SQLiteFHIRBackend):
            opened_connections = 0
            payload_reads = 0
            payload_reads_in_transaction = True

            def _open_readonly(self):
                self.opened_connections += 1
                return super()._open_readonly()

            def _fetch_payload(self, connection, evidence_id):
                self.payload_reads += 1
                self.payload_reads_in_transaction &= connection.in_transaction
                return super()._fetch_payload(connection, evidence_id)

        backend = TrackingBackend(self.database)
        result = await backend.search(
            "Observation",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(backend.opened_connections, 1)
        self.assertGreater(backend.payload_reads, 0)
        self.assertTrue(backend.payload_reads_in_transaction)

    async def test_authorized_patient_scope_rejects_text_and_invalid_ids_before_query(self):
        def fail_if_opened():
            raise AssertionError("database should not be queried for invalid authorization input")

        self.backend._open_readonly = fail_if_opened
        for authorization in ("fhir-p001", b"fhir-p001", ["fhir-p001", "invalid/id"], [None]):
            with self.subTest(authorization=authorization):
                result = await self.backend.search(
                    "Observation",
                    fhir_patient_id="fhir-p001",
                    authorized_fhir_patient_ids=authorization,  # type: ignore[arg-type]
                )
                self.assertEqual(result.status, "invalid_request")
                self.assertEqual(result.error_code, "invalid_authorized_patient_scope")

    async def test_latest_version_is_selected_before_raw_fhir_id_scope(self):
        apply_identity_mapping(self.database, "FHIR_DEMO", "fhir-alias", "P001")
        fixture_path = Path(__file__).parents[1] / "src/healthshare_rag/fixtures/demo_fhir_bundle.json"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        observation = next(
            entry["resource"]
            for entry in fixture["entry"]
            if entry.get("resource", {}).get("resourceType") == "Observation"
            and entry["resource"].get("id") == "fhir-p001-creatinine"
        )
        updated = json.loads(json.dumps(observation))
        updated["meta"]["versionId"] = "4"
        updated["subject"]["reference"] = "Patient/fhir-alias"
        accepted = ingest_fhir_bundle(
            self.database,
            {"resourceType": "Bundle", "type": "collection", "entry": [{"resource": updated}]},
        )
        self.assertEqual(accepted["accepted"], 1)

        original_scope = await self.backend.search(
            "Observation",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertNotIn("fhir-p001-creatinine", {row.resource_id for row in original_scope.resources})

        alias_scope = await self.backend.search(
            "Observation",
            fhir_patient_id="fhir-alias",
            authorized_fhir_patient_ids=("fhir-alias",),
        )
        selected = next(row for row in alias_scope.resources if row.resource_id == "fhir-p001-creatinine")
        self.assertEqual(selected.evidence["source_version"], "4")

    async def test_payload_hash_is_verified_before_return(self):
        with sqlite3.connect(self.database) as connection:
            row = connection.execute(
                """SELECT evidence_id, payload_json FROM source_record_versions
                   WHERE source_system='FHIR_DEMO' AND resource_type='Observation'
                     AND source_record_id='fhir-p001-creatinine' AND source_version='2'"""
            ).fetchone()
            resource = json.loads(row[1])
            resource["status"] = "amended"
            payload_json = json.dumps(resource, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            connection.execute(
                """UPDATE source_record_versions
                   SET payload_json=?, ingested_at='9999-01-01T00:00:00Z'
                   WHERE evidence_id=?""",
                (payload_json, row[0]),
            )
        result = await self.backend.search(
            "Observation",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(result.status, "malformed")
        self.assertEqual(result.error_code, "payload_hash_mismatch")

    async def test_database_vm_work_limit_is_enforced(self):
        with sqlite3.connect(self.database) as connection:
            for index in range(1_200):
                resource_id = f"bounded-test-{index:04d}"
                resource = {"resourceType": "Observation", "id": resource_id}
                payload_json = json.dumps(resource, sort_keys=True, separators=(",", ":"))
                evidence_id = f"BOUND-{index:04d}"
                connection.execute(
                    """INSERT INTO source_record_versions
                       (evidence_id,source_system,resource_type,source_record_id,source_version,
                        payload_hash,patient_id,raw_patient_id,record_type,effective_value,
                        effective_kind,payload_json,normalized_json,warnings_json,ingested_at,
                        supersedes_evidence_id)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)""",
                    (
                        evidence_id,
                        "FHIR_DEMO",
                        "Observation",
                        resource_id,
                        "1",
                        hashlib.sha256(payload_json.encode("utf-8")).hexdigest(),
                        "P001",
                        "fhir-p001",
                        "lab",
                        None,
                        "missing",
                        payload_json,
                        "{}",
                        "[]",
                        "2026-12-01T00:00:00Z",
                    ),
                )
        bounded = SQLiteFHIRBackend(self.database, max_sqlite_vm_steps=1_000)
        result = await bounded.search(
            "Observation",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.error_code, "sqlite_work_limit")

    async def test_embedded_patient_reference_is_verified(self):
        with sqlite3.connect(self.database) as connection:
            row = connection.execute(
                """SELECT evidence_id, payload_json FROM source_record_versions
                   WHERE source_system='FHIR_DEMO' AND resource_type='Observation'
                     AND source_record_id='fhir-p001-creatinine' AND source_version='2'"""
            ).fetchone()
            resource = json.loads(row[1])
            resource["subject"]["reference"] = "Patient/fhir-p002"
            payload_json = json.dumps(resource, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            payload_hash = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
            connection.execute(
                """UPDATE source_record_versions
                   SET payload_json=?, payload_hash=?, ingested_at='9999-01-01T00:00:00Z'
                   WHERE evidence_id=?""",
                (payload_json, payload_hash, row[0]),
            )
        result = await self.backend.search(
            "Observation",
            fhir_patient_id="fhir-p001",
            authorized_fhir_patient_ids=("fhir-p001",),
        )
        self.assertEqual(result.status, "malformed")
        self.assertEqual(result.error_code, "patient_identity_mismatch")

    async def test_capabilities_only_advertise_resource_types_in_store(self):
        capabilities = await self.backend.capabilities()
        self.assertEqual(capabilities.fhir_version, "4.0.1")
        types = {resource.resource_type for resource in capabilities.resources}
        self.assertTrue({"Patient", "Observation", "Condition", "MedicationRequest"} <= types)
        self.assertTrue(all("read" in resource.interactions for resource in capabilities.resources))
        observation_capability = next(item for item in capabilities.resources if item.resource_type == "Observation")
        self.assertIn(
            ("patient", "reference"),
            {(item.name, item.type) for item in observation_capability.search_parameters},
        )

    async def test_capabilities_marks_missing_database_unavailable(self):
        missing = Path(self.temp_dir.name) / "missing.sqlite"
        capabilities = await SQLiteFHIRBackend(missing).capabilities()
        self.assertEqual(capabilities.status, "unavailable")
        self.assertEqual(capabilities.error_code, "sqlite_unavailable")
        self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()

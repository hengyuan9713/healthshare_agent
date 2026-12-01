"""MockTransport-only tests for the local HAPI fixture workflow."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

import healthshare_rag.fhir_sandbox as sandbox_module
from healthshare_rag.fhir_sandbox import FHIRSandbox, SandboxError


BASE = "http://127.0.0.1:8080/fhir"


def patient():
    return {
        "resourceType": "Patient",
        "id": "fhir-p001",
        "name": [{"text": "Demo Patient A"}],
    }


def capability(*, version="4.0.1"):
    return {"resourceType": "CapabilityStatement", "status": "active", "fhirVersion": version}


def outcome(severity="information", code="informational"):
    return {
        "resourceType": "OperationOutcome",
        "issue": [{"severity": severity, "code": code}],
    }


def fixture_bundle():
    return {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [
            {"resource": patient()},
            {"resource": {
                "resourceType": "Observation",
                "id": "creatinine-1",
                "meta": {"versionId": "1"},
                "status": "final",
                "subject": {"reference": "Patient/fhir-p001"},
                "effectiveDateTime": "2026-03-01",
            }},
            {"resource": {
                "resourceType": "Observation",
                "id": "creatinine-1",
                "meta": {"versionId": "2", "lastUpdated": "2026-03-02T00:00:00Z"},
                "status": "final",
                "subject": {"reference": "Patient/fhir-p001"},
                "effectiveDateTime": "2026-03-02",
            }},
        ],
    }


class FHIRSandboxTests(unittest.TestCase):
    def setUp(self):
        self.calls: list[httpx.Request] = []
        self.validation_failure = False
        self.validation_outcome = outcome()
        self.version = "4.0.1"
        self.transaction: dict | None = None
        self.client = httpx.Client(
            transport=httpx.MockTransport(self._dispatch),
            follow_redirects=True,
        )
        self.sandbox = FHIRSandbox(BASE, client=self.client)

    def tearDown(self):
        self.sandbox.close()
        self.client.close()

    def _dispatch(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if request.url.path.endswith("/metadata"):
            return httpx.Response(200, json=capability(version=self.version))
        if request.url.path.endswith("/$validate"):
            issue = outcome("error", "invalid") if self.validation_failure else self.validation_outcome
            return httpx.Response(200, json=issue)
        if request.url.path == "/fhir":
            self.transaction = json.loads(request.content)
            entries = self.transaction.get("entry", [])
            return httpx.Response(200, json={
                "resourceType": "Bundle",
                "type": "transaction-response",
                "entry": [{"response": {"status": "200 OK"}} for _ in entries],
            })
        if request.url.path.endswith("/Patient"):
            if request.url.params.get("_id") == "fhir-p001":
                return httpx.Response(200, json={
                    "resourceType": "Bundle",
                    "type": "searchset",
                    "entry": [{"resource": patient()}],
                })
            return httpx.Response(200, json={"resourceType": "Bundle", "type": "searchset", "entry": []})
        return httpx.Response(404, json=outcome("error", "not-found"))

    def test_seed_validates_every_fixture_entry_and_puts_latest_unique_resources(self):
        result = self.sandbox.seed(fixture_bundle())
        self.assertEqual(result, {
            "validated_fixture_resources": 3,
            "seeded_unique_resources": 2,
            "verified_patient_id": "fhir-p001",
        })
        validation_calls = [call for call in self.calls if call.url.path.endswith("/$validate")]
        self.assertEqual(len(validation_calls), 3)
        self.assertEqual(validation_calls[0].url.path, "/fhir/Patient/$validate")
        self.assertEqual(self.calls[0].url.path, "/fhir/metadata")
        assert self.transaction is not None
        self.assertEqual(self.transaction["type"], "transaction")
        entries = self.transaction["entry"]
        self.assertEqual([entry["request"] for entry in entries], [
            {"method": "PUT", "url": "Patient/fhir-p001"},
            {"method": "PUT", "url": "Observation/creatinine-1"},
        ])
        latest_observation = entries[1]["resource"]
        self.assertEqual(latest_observation["effectiveDateTime"], "2026-03-02")
        self.assertEqual(latest_observation["subject"]["reference"], "Patient/fhir-p001")
        self.assertNotIn("versionId", latest_observation.get("meta", {}))
        self.assertTrue(self.calls[-1].url.path.endswith("/Patient"))
        self.assertEqual(self.calls[-1].url.params.get("_id"), "fhir-p001")

    def test_optional_profile_is_sent_to_each_validation(self):
        self.sandbox.close()
        self.sandbox = FHIRSandbox(
            BASE,
            validate_profile="https://example.org/fhir/StructureDefinition/demo-profile",
            client=self.client,
        )
        self.sandbox.seed(fixture_bundle())
        validation_calls = [call for call in self.calls if call.url.path.endswith("/$validate")]
        self.assertTrue(validation_calls)
        self.assertTrue(all(call.url.params.get("profile") == "https://example.org/fhir/StructureDefinition/demo-profile" for call in validation_calls))

    def test_error_validation_issue_aborts_before_transaction(self):
        self.validation_failure = True
        with self.assertRaisesRegex(SandboxError, "FHIR validation failed"):
            self.sandbox.seed(fixture_bundle())
        self.assertFalse(any(call.method == "POST" and call.url.path == "/fhir" for call in self.calls))

    def test_missing_empty_wrong_type_and_malformed_validation_issues_fail_closed(self):
        invalid_outcomes = [
            {"resourceType": "OperationOutcome"},
            {"resourceType": "OperationOutcome", "issue": []},
            {"resourceType": "OperationOutcome", "issue": "information"},
            {"resourceType": "OperationOutcome", "issue": [None]},
            {"resourceType": "OperationOutcome", "issue": [{"severity": "information"}]},
            {"resourceType": "OperationOutcome", "issue": [{"severity": "unknown", "code": "informational"}]},
        ]
        for invalid in invalid_outcomes:
            with self.subTest(outcome=invalid):
                self.calls.clear()
                self.validation_outcome = invalid
                with self.assertRaisesRegex(SandboxError, "usable issues|malformed issues"):
                    self.sandbox.seed(fixture_bundle())
                self.assertFalse(any(call.method == "POST" and call.url.path == "/fhir" for call in self.calls))
        self.validation_outcome = outcome()

    def test_effective_password_rejects_quoted_example_and_process_override_without_echo(self):
        password = "replace-with-a-local-random-password"
        with tempfile.TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            for assignment in (
                f'FHIR_SANDBOX_POSTGRES_PASSWORD="{password}" # note\n',
                f"FHIR_SANDBOX_POSTGRES_PASSWORD={password} # note\n",
            ):
                env_file.write_text(assignment, encoding="utf-8")
                with patch.dict(os.environ, {}, clear=True):
                    sandbox_module.load_env_file(env_file)
                    with self.assertRaises(SandboxError) as caught:
                        sandbox_module.validate_sandbox_configuration()
                self.assertNotIn(password, str(caught.exception))

            env_file.write_text("FHIR_SANDBOX_POSTGRES_PASSWORD=valid-local-random-password-123\n", encoding="utf-8")
            with patch.dict(os.environ, {"FHIR_SANDBOX_POSTGRES_PASSWORD": password}, clear=True):
                sandbox_module.load_env_file(env_file)
                with self.assertRaises(SandboxError) as caught:
                    sandbox_module.validate_sandbox_configuration()
            self.assertNotIn(password, str(caught.exception))

    def test_password_rejects_duplicate_env_keys_and_compose_interpolation(self):
        first = "first-local-random-password"
        second = "second-local-random-password"
        with tempfile.TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            env_file.write_text(
                f"FHIR_SANDBOX_POSTGRES_PASSWORD={first}\nFHIR_SANDBOX_POSTGRES_PASSWORD={second}\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(SandboxError) as caught:
                    sandbox_module.load_env_file(env_file)
            self.assertNotIn(first, str(caught.exception))
            self.assertNotIn(second, str(caught.exception))

            env_file.write_text("FHIR_SANDBOX_POSTGRES_PASSWORD=valid-local-random-password-123\n", encoding="utf-8")
            with patch.dict(os.environ, {"FHIR_SANDBOX_POSTGRES_PASSWORD": "${LEAKED_PASSWORD}-long-value"}, clear=True):
                sandbox_module.load_env_file(env_file)
                with self.assertRaises(SandboxError) as caught:
                    sandbox_module.validate_sandbox_configuration()
            self.assertNotIn("LEAKED_PASSWORD", str(caught.exception))

    def test_fixture_file_and_direct_bundle_byte_limits_fail_before_network(self):
        self.assertTrue(sandbox_module.DEFAULT_FIXTURE.is_file())
        default_bundle = sandbox_module._load_fixture(sandbox_module.DEFAULT_FIXTURE)
        self.assertEqual(default_bundle.get("resourceType"), "Bundle")

        with tempfile.TemporaryDirectory() as temp_dir:
            fixture_path = Path(temp_dir) / "large.json"
            fixture_path.write_bytes(b"x" * 65)
            with patch.object(sandbox_module, "MAX_FIXTURE_BYTES", 64):
                with self.assertRaisesRegex(SandboxError, "fixture file.*byte limit"):
                    sandbox_module._load_fixture(fixture_path)

        with patch.object(sandbox_module, "MAX_FIXTURE_BYTES", 256):
            with self.assertRaisesRegex(SandboxError, "FHIR fixture exceeded"):
                self.sandbox.seed({
                    "resourceType": "Bundle", "type": "collection", "entry": [],
                    "extension": [{"url": "urn:test", "valueString": "x" * 300}],
                })
        self.assertEqual(self.calls, [])

    def test_validation_post_body_is_bounded_before_request(self):
        resource = {
            "resourceType": "Observation", "id": "oversized",
            "extension": [{"url": "urn:test", "valueString": "x" * 1_000}],
        }
        with patch.object(sandbox_module, "MAX_REQUEST_BODY_BYTES", 256):
            with self.assertRaisesRegex(SandboxError, "FHIR request body exceeded"):
                self.sandbox.validate_resource(resource)
        self.assertEqual(self.calls, [])

    def test_transaction_post_body_is_bounded_after_individual_validation(self):
        with patch.object(sandbox_module, "MAX_REQUEST_BODY_BYTES", 250):
            with self.assertRaisesRegex(SandboxError, "FHIR request body exceeded"):
                self.sandbox.seed(fixture_bundle())
        validation_calls = [call for call in self.calls if call.url.path.endswith("/$validate")]
        self.assertEqual(len(validation_calls), 3)
        self.assertFalse(any(call.method == "POST" and call.url.path == "/fhir" for call in self.calls))

    def test_verify_requires_r4_and_known_synthetic_patient(self):
        self.version = "5.0.0"
        with self.assertRaisesRegex(SandboxError, "requires R4 4.0.1"):
            self.sandbox.verify()
        self.assertEqual(len(self.calls), 1)

    def test_remote_base_url_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "localhost or a loopback"):
            FHIRSandbox("https://fhir.example.org/fhir")

    def test_redirect_is_not_followed(self):
        self.client.close()
        def redirect(request):
            self.calls.append(request)
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:8080/fhir/metadata"})

        self.client = httpx.Client(transport=httpx.MockTransport(redirect), follow_redirects=True)
        self.sandbox.close()
        self.sandbox = FHIRSandbox(BASE, client=self.client)
        with self.assertRaisesRegex(SandboxError, "redirects are disabled"):
            self.sandbox.verify_metadata()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0].url.host, "127.0.0.1")


if __name__ == "__main__":
    unittest.main()

"""MockTransport-only coverage for the portable HTTP FHIR R4 adapter."""
from __future__ import annotations

import asyncio
import json
import unittest

import httpx

from healthshare_rag.fhir_http import HTTPFHIRBackend


BASE = "https://fhir.example.test/fhir/r4"
PATIENT_ID = "fhir-p001"


def capability_statement(*, version="4.0.1", resources=None):
    if resources is None:
        resources = [
            {
                "type": "Patient",
                "interaction": [{"code": "read"}, {"code": "search-type"}],
                "searchParam": [{"name": "_id", "type": "token"}],
            },
            {
                "type": "Observation",
                "interaction": [{"code": "read"}, {"code": "search-type"}],
                "searchParam": [
                    {"name": "_id", "type": "token"},
                    {"name": "patient", "type": "reference"},
                    {"name": "date", "type": "date"},
                    {"name": "code", "type": "token"},
                ],
            },
            {
                "type": "Condition",
                "interaction": [{"code": "read"}, {"code": "search-type"}],
                "searchParam": [
                    {"name": "patient", "type": "reference"},
                    {"name": "onset-date", "type": "date"},
                    {"name": "code", "type": "token"},
                ],
            },
            {
                "type": "MedicationRequest",
                "interaction": [{"code": "read"}, {"code": "search-type"}],
                "searchParam": [
                    {"name": "patient", "type": "reference"},
                    {"name": "authoredon", "type": "date"},
                    {"name": "medication", "type": "token"},
                ],
            },
            {
                "type": "Encounter",
                "interaction": [{"code": "read"}, {"code": "search-type"}],
                "searchParam": [
                    {"name": "patient", "type": "reference"},
                    {"name": "date", "type": "date"},
                    {"name": "type", "type": "token"},
                ],
            },
            {
                "type": "AllergyIntolerance",
                "interaction": [{"code": "read"}, {"code": "search-type"}],
                "searchParam": [
                    {"name": "patient", "type": "reference"},
                    {"name": "date", "type": "date"},
                    {"name": "code", "type": "token"},
                ],
            },
            {
                "type": "DocumentReference",
                "interaction": [{"code": "read"}, {"code": "search-type"}],
                "searchParam": [
                    {"name": "subject", "type": "reference"},
                    {"name": "date", "type": "date"},
                    {"name": "type", "type": "token"},
                ],
            },
        ]
    return {
        "resourceType": "CapabilityStatement",
        "status": "active",
        "fhirVersion": version,
        "rest": [{"mode": "server", "resource": resources}],
    }


def observation(resource_id="obs-1", patient_id=PATIENT_ID):
    return {
        "resourceType": "Observation",
        "id": resource_id,
        "status": "final",
        "subject": {"reference": f"Patient/{patient_id}"},
        "code": {"coding": [{"system": "http://loinc.org", "code": "2160-0"}]},
        "effectiveDateTime": "2026-05-20T10:00:00Z",
    }


def search_bundle(resources=(), *, links=(), total=None):
    bundle = {
        "resourceType": "Bundle",
        "type": "searchset",
        "entry": [{"resource": resource} for resource in resources],
        "link": list(links),
    }
    if total is not None:
        bundle["total"] = total
    return bundle


class HTTPFHIRBackendTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls: list[httpx.Request] = []
        self.handler = self.default_handler
        self.client = httpx.AsyncClient(
            transport=httpx.MockTransport(self._dispatch),
            follow_redirects=True,
        )
        self.token_calls = 0
        self.backend = HTTPFHIRBackend(
            BASE,
            token_provider=self._token,
            client=self.client,
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    def _token(self):
        self.token_calls += 1
        return "test-secret-token"

    async def _dispatch(self, request):
        self.calls.append(request)
        return await self.handler(request)

    async def default_handler(self, request):
        if request.url.path.endswith("/metadata"):
            return httpx.Response(200, json=capability_statement())
        if request.url.path.endswith("/Observation"):
            return httpx.Response(200, json=search_bundle([observation()], total=1))
        if request.url.path.endswith("/Observation/obs-1"):
            return httpx.Response(200, json=observation())
        if request.url.path.endswith("/Patient/fhir-p001"):
            return httpx.Response(200, json={"resourceType": "Patient", "id": PATIENT_ID})
        return httpx.Response(404, json={"resourceType": "OperationOutcome", "issue": [{"severity": "error", "code": "not-found"}]})

    async def test_base_url_requires_https_or_loopback_and_rejects_userinfo_query_fragment(self):
        for invalid in (
            "http://fhir.example.test/fhir/r4",
            "https://user:pass@fhir.example.test/fhir/r4",
            "https://fhir.example.test/fhir/r4?tenant=a",
            "https://fhir.example.test/fhir/r4#fragment",
            "https://fhir.example.test/fhir/r4/%252e%252e/private",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                HTTPFHIRBackend(invalid)
        self.assertEqual(HTTPFHIRBackend("http://127.0.0.1:8080/fhir/r4").base_url,
                         "http://127.0.0.1:8080/fhir/r4")
        self.assertEqual(HTTPFHIRBackend("http://[::1]:8080/fhir/r4").base_url,
                         "http://[::1]:8080/fhir/r4")

    async def test_capability_discovery_requires_r4_and_records_search_parameters(self):
        capabilities = await self.backend.capabilities()
        self.assertEqual(capabilities.status, "ok")
        self.assertEqual(capabilities.fhir_version, "4.0.1")
        observation_capability = next(item for item in capabilities.resources if item.resource_type == "Observation")
        self.assertIn("search-type", observation_capability.interactions)
        self.assertIn(("patient", "reference"), {(item.name, item.type) for item in observation_capability.search_parameters})

        async def wrong_version(request):
            return httpx.Response(200, json=capability_statement(version="5.0.0"))

        self.handler = wrong_version
        result = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "unsupported_resource")
        self.assertEqual(result.error_code, "unsupported_fhir_version")

    async def test_search_uses_only_advertised_patient_date_and_code_parameters(self):
        result = await self.backend.search(
            "Observation",
            fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
            date_from="2026-05-01",
            date_to="2026-05-31",
            code="http://loinc.org|2160-0",
        )
        self.assertEqual(result.status, "ok")
        request = self.calls[-1]
        self.assertEqual(request.url.path, "/fhir/r4/Observation")
        self.assertEqual(request.url.params.get("patient"), f"Patient/{PATIENT_ID}")
        self.assertEqual(request.url.params.get_list("date"), ["ge2026-05-01", "le2026-05-31"])
        self.assertEqual(request.url.params.get("code"), "http://loinc.org|2160-0")
        self.assertEqual(request.headers.get("authorization"), "Bearer test-secret-token")

    async def test_unadvertised_optional_filter_is_rejected_before_search_request(self):
        reduced = capability_statement(resources=[
            {
                "type": "Observation",
                "interaction": [{"code": "search-type"}],
                "searchParam": [{"name": "patient", "type": "reference"}],
            }
        ])

        async def reduced_handler(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=reduced)
            self.fail("unadvertised filter must prevent search")

        self.handler = reduced_handler
        result = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,), code="2160-0",
        )
        self.assertEqual(result.status, "unsupported_parameter")
        self.assertEqual(result.error_code, "code_search_unavailable")
        self.assertEqual(len(self.calls), 1)

    async def test_unadvertised_resource_search_is_rejected_before_request(self):
        patient_only = capability_statement(resources=[
            {
                "type": "Patient",
                "interaction": [{"code": "read"}, {"code": "search-type"}],
                "searchParam": [{"name": "_id", "type": "token"}],
            }
        ])

        async def patient_only_handler(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=patient_only)
            self.fail("unsupported resource search must be rejected")

        self.handler = patient_only_handler
        result = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "unsupported_resource")
        self.assertEqual(result.error_code, "unsupported_search")
        self.assertEqual(len(self.calls), 1)

    async def test_search_rejects_resources_with_other_patient_reference(self):
        async def wrong_patient(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=capability_statement())
            return httpx.Response(200, json=search_bundle([observation(patient_id="fhir-p002")], total=1))

        self.handler = wrong_patient
        result = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "malformed")
        self.assertEqual(result.error_code, "patient_identity_mismatch")

    async def test_same_server_absolute_patient_reference_is_checked_against_origin(self):
        resource = observation()
        resource["subject"]["reference"] = f"{BASE}/Patient/{PATIENT_ID}"

        async def absolute_reference(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=capability_statement())
            return httpx.Response(200, json=search_bundle([resource], total=1))

        self.handler = absolute_reference
        accepted = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(accepted.status, "ok")
        resource["subject"]["reference"] = "https://evil.example/fhir/r4/Patient/fhir-p001"
        rejected = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(rejected.status, "malformed")
        self.assertEqual(rejected.error_code, "patient_identity_mismatch")

    async def test_same_origin_pagination_collects_resources(self):
        async def paged(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=capability_statement())
            if request.url.params.get("page") == "2":
                return httpx.Response(200, json=search_bundle([observation("obs-2")], total=2))
            return httpx.Response(200, json=search_bundle(
                [observation("obs-1")],
                links=[{"relation": "next", "url": "?page=2"}],
                total=2,
            ))

        self.handler = paged
        result = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual({item.resource_id for item in result.resources}, {"obs-1", "obs-2"})
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(all(call.url.host == "fhir.example.test" for call in self.calls))
        self.assertTrue(all(call.headers.get("authorization") == "Bearer test-secret-token" for call in self.calls))

    async def test_off_origin_next_link_is_blocked_before_token_or_request(self):
        async def off_origin(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=capability_statement())
            return httpx.Response(200, json=search_bundle(
                [observation()],
                links=[{"relation": "next", "url": "https://evil.example/fhir/r4/Observation?page=2"}],
                total=2,
            ))

        self.handler = off_origin
        result = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "partial")
        self.assertTrue(result.incomplete)
        self.assertEqual(result.error_code, "unsafe_next_link")
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.token_calls, 2)
        self.assertTrue(all(call.url.host == "fhir.example.test" for call in self.calls))

    async def test_double_encoded_traversal_next_link_is_blocked_before_token_or_request(self):
        async def double_encoded_traversal(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=capability_statement())
            return httpx.Response(200, json=search_bundle(
                [observation()],
                links=[{
                    "relation": "next",
                    "url": f"{BASE}/%252e%252e/Observation?page=2",
                }],
                total=2,
            ))

        self.handler = double_encoded_traversal
        result = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.error_code, "unsafe_next_link")
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.token_calls, 2)
        self.assertTrue(all("%252e%252e" not in str(call.url) for call in self.calls))

    async def test_redirect_is_not_followed_and_credentials_stay_on_origin(self):
        async def redirect(request):
            return httpx.Response(302, headers={"Location": "https://evil.example/fhir/r4/metadata"})

        self.handler = redirect
        result = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "redirect_blocked")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0].url.host, "fhir.example.test")
        self.assertEqual(self.token_calls, 1)

    async def test_http_statuses_map_to_distinct_results(self):
        for status_code, expected in (
            (401, "unauthorized"), (403, "forbidden"), (404, "not_found"),
            (429, "rate_limited"), (503, "server_error"),
        ):
            with self.subTest(status=status_code):
                async def status_handler(request, status_code=status_code):
                    if request.url.path.endswith("/metadata"):
                        return httpx.Response(200, json=capability_statement())
                    return httpx.Response(status_code)

                self.handler = status_handler
                self.calls.clear()
                result = await self.backend.search(
                    "Observation", fhir_patient_id=PATIENT_ID,
                    authorized_fhir_patient_ids=(PATIENT_ID,),
                )
                self.assertEqual(result.status, expected)

    async def test_operation_outcome_is_preserved(self):
        outcome = {"resourceType": "OperationOutcome", "issue": [{"severity": "error", "code": "processing"}]}

        async def outcome_handler(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=capability_statement())
            return httpx.Response(200, json=outcome)

        self.handler = outcome_handler
        result = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "operation_outcome")
        self.assertEqual(result.operation_outcome, outcome)

    async def test_oversized_operation_outcome_keeps_status_without_returning_raw_body(self):
        reduced = capability_statement(resources=capability_statement()["rest"][0]["resource"][:2])
        outcome = {
            "resourceType": "OperationOutcome",
            "issue": [{"severity": "error", "code": "processing", "diagnostics": "secret-detail-" * 1_000}],
        }

        async def oversized_outcome(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=reduced)
            return httpx.Response(200, json=outcome)

        self.handler = oversized_outcome
        bounded = HTTPFHIRBackend(
            BASE, client=self.client, max_response_bytes=1_000,
            max_total_response_bytes=10_000, max_result_bytes=256,
        )
        result = await bounded.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "operation_outcome")
        self.assertEqual(result.error_code, "operation_outcome_byte_limit")
        self.assertIsNone(result.operation_outcome)
        self.assertLessEqual(result.serialized_size_bytes, 256)
        self.assertNotIn("secret-detail", result.to_json())

    async def test_in_cap_operation_outcome_is_compacted_when_result_cap_is_small(self):
        reduced = capability_statement(resources=capability_statement()["rest"][0]["resource"][:2])
        outcome = {
            "resourceType": "OperationOutcome",
            "issue": [{"severity": "error", "code": "processing", "diagnostics": "long-diagnostic-" * 80}],
        }

        async def outcome_handler(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=reduced)
            return httpx.Response(200, json=outcome)

        self.handler = outcome_handler
        bounded = HTTPFHIRBackend(
            BASE, client=self.client, max_response_bytes=20_000,
            max_total_response_bytes=20_000, max_result_bytes=256,
        )
        result = await bounded.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "operation_outcome")
        self.assertEqual(result.error_code, "operation_outcome_byte_limit")
        self.assertIsNone(result.operation_outcome)
        self.assertLessEqual(result.serialized_size_bytes, 256)

    async def test_timeout_and_network_failure_are_distinct(self):
        async def slow(request):
            await asyncio.sleep(0.1)
            return httpx.Response(200, json=capability_statement())

        self.handler = slow
        short = HTTPFHIRBackend(
            BASE, token_provider=self._token, client=self.client,
            request_timeout_seconds=0.01, deadline_seconds=1,
        )
        timed_out = await short.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(timed_out.status, "timeout")

        async def disconnected(request):
            raise httpx.ConnectError("private transport detail", request=request)

        self.handler = disconnected
        failed = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(failed.status, "network_error")
        self.assertNotIn("private transport detail", failed.message or "")

        async def slow_pages(request):
            if request.url.path.endswith("/metadata"):
                await asyncio.sleep(0.035)
                return httpx.Response(200, json=capability_statement())
            await asyncio.sleep(0.035)
            return httpx.Response(200, json=search_bundle([observation()], total=1))

        self.handler = slow_pages
        deadline_limited = HTTPFHIRBackend(
            BASE, client=self.client,
            request_timeout_seconds=0.1, deadline_seconds=0.05,
        )
        overall_timeout = await deadline_limited.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(overall_timeout.status, "timeout")
        self.assertEqual(overall_timeout.error_code, "search_deadline")

    async def test_partial_paging_failure_preserves_first_page_and_error(self):
        async def failure_on_second_page(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=capability_statement())
            if request.url.params.get("page") == "2":
                return httpx.Response(403)
            return httpx.Response(200, json=search_bundle(
                [observation()], links=[{"relation": "next", "url": "?page=2"}], total=2,
            ))

        self.handler = failure_on_second_page
        result = await self.backend.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "partial")
        self.assertTrue(result.incomplete)
        self.assertEqual(result.error_code, "http_403")
        self.assertEqual([item.resource_id for item in result.resources], ["obs-1"])

    async def test_record_page_response_and_serialized_byte_limits(self):
        async def too_many_entries(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=capability_statement())
            return httpx.Response(200, json=search_bundle([observation("obs-1"), observation("obs-2")], total=2))

        self.handler = too_many_entries
        limited = HTTPFHIRBackend(
            BASE, client=self.client, max_records=1,
        )
        by_record = await limited.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(by_record.status, "truncated")
        self.assertEqual(len(by_record.resources), 1)

        self.handler = self.default_handler
        byte_limited = HTTPFHIRBackend(
            BASE, client=self.client, max_result_bytes=256,
        )
        by_bytes = await byte_limited.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(by_bytes.status, "truncated")
        self.assertEqual(by_bytes.resources, ())
        self.assertLessEqual(by_bytes.serialized_size_bytes, 256)

        async def next_page(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=capability_statement())
            return httpx.Response(200, json=search_bundle(
                [observation()], links=[{"relation": "next", "url": "?page=2"}], total=2,
            ))

        self.handler = next_page
        one_page = HTTPFHIRBackend(BASE, client=self.client, max_pages=1)
        page_result = await one_page.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(page_result.status, "truncated")
        self.assertEqual(page_result.error_code, "page_limit")

    async def test_single_and_cumulative_http_response_byte_limits(self):
        reduced_resources = capability_statement()["rest"][0]["resource"][:2]
        reduced = capability_statement(resources=reduced_resources)
        large = observation()
        large["extension"] = [{"url": "urn:test:bounded", "valueString": "x" * 800}]

        async def oversized_page(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=reduced)
            return httpx.Response(200, json=search_bundle([large], total=1))

        self.handler = oversized_page
        page_limited = HTTPFHIRBackend(
            BASE, client=self.client, max_response_bytes=500, max_total_response_bytes=10_000,
        )
        single_page = await page_limited.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(single_page.status, "truncated")
        self.assertTrue(single_page.truncated)
        self.assertTrue(single_page.incomplete)
        self.assertEqual(single_page.error_code, "response_byte_limit")

        small = observation()
        small["extension"] = [{"url": "urn:test:bounded", "valueString": "x" * 500}]

        async def cumulative_pages(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=reduced)
            if request.url.params.get("page") == "2":
                return httpx.Response(200, json=search_bundle([observation("obs-2")], total=2))
            return httpx.Response(200, json=search_bundle(
                [small], links=[{"relation": "next", "url": "?page=2"}], total=2,
            ))

        self.handler = cumulative_pages
        total_limited = HTTPFHIRBackend(
            BASE, client=self.client, max_response_bytes=1_000,
            max_total_response_bytes=1_000,
        )
        cumulative = await total_limited.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(cumulative.status, "truncated")
        self.assertEqual(cumulative.error_code, "total_response_byte_limit")

    async def test_oversized_final_page_obeys_aggregate_response_limit(self):
        metadata = capability_statement(resources=capability_statement()["rest"][0]["resource"][:2])
        metadata_body = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        first_page = search_bundle(
            [observation("obs-1")],
            links=[{"relation": "next", "url": "?page=2"}],
            total=2,
        )
        first_body = json.dumps(first_page, separators=(",", ":")).encode("utf-8")
        oversized = observation("obs-2")
        oversized["extension"] = [{"url": "urn:test:bounded", "valueString": "x" * 2_000}]
        second_body = json.dumps(search_bundle([oversized], total=2), separators=(",", ":")).encode("utf-8")
        response_cap = max(len(metadata_body), len(first_body)) + 8
        aggregate_cap = len(metadata_body) + len(first_body) + 8
        self.assertLessEqual(len(metadata_body), response_cap)
        self.assertLessEqual(len(first_body), response_cap)
        self.assertGreater(len(second_body), response_cap)
        self.assertLessEqual(aggregate_cap, 2_000_000)

        async def paged_with_oversized_last(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, content=metadata_body, headers={"content-type": "application/fhir+json"})
            if request.url.params.get("page") == "2":
                return httpx.Response(200, content=second_body, headers={"content-type": "application/fhir+json"})
            return httpx.Response(200, content=first_body, headers={"content-type": "application/fhir+json"})

        self.handler = paged_with_oversized_last
        bounded = HTTPFHIRBackend(
            BASE, client=self.client,
            max_response_bytes=response_cap,
            max_total_response_bytes=aggregate_cap,
        )
        result = await bounded.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "truncated")
        self.assertEqual(result.error_code, "total_response_byte_limit")
        self.assertTrue(result.truncated)
        self.assertTrue(result.incomplete)
        self.assertEqual([record.resource_id for record in result.resources], ["obs-1"])

    async def test_oversized_read_obeys_aggregate_response_limit(self):
        metadata = capability_statement()
        metadata_body = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        oversized = observation("obs-1")
        oversized["extension"] = [{"url": "urn:test:bounded", "valueString": "x" * 2_000}]
        resource_body = json.dumps(oversized, separators=(",", ":")).encode("utf-8")
        response_cap = len(metadata_body) + 8
        aggregate_cap = response_cap + 100
        self.assertGreater(len(resource_body), response_cap)
        self.assertLessEqual(response_cap, aggregate_cap)

        async def metadata_then_oversized_read(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, content=metadata_body, headers={"content-type": "application/fhir+json"})
            return httpx.Response(200, content=resource_body, headers={"content-type": "application/fhir+json"})

        self.handler = metadata_then_oversized_read
        bounded = HTTPFHIRBackend(
            BASE, client=self.client,
            max_response_bytes=response_cap,
            max_total_response_bytes=aggregate_cap,
        )
        result = await bounded.read(
            "Observation", "obs-1", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "truncated")
        self.assertEqual(result.error_code, "total_response_byte_limit")
        self.assertTrue(result.truncated)
        self.assertTrue(result.incomplete)

    async def test_total_response_limit_includes_metadata_bytes(self):
        metadata = capability_statement(resources=capability_statement()["rest"][0]["resource"][:2])
        metadata["implementation"] = {"description": "metadata-budget-" * 40}
        bundle = search_bundle([observation()], total=1)
        metadata_size = len(json.dumps(metadata, separators=(",", ":")).encode("utf-8"))
        page_size = len(json.dumps(bundle, separators=(",", ":")).encode("utf-8"))
        response_cap = max(metadata_size, page_size) + 64
        self.assertGreater(metadata_size + page_size, response_cap)

        async def metadata_budget(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=metadata)
            return httpx.Response(200, json=bundle)

        self.handler = metadata_budget
        bounded = HTTPFHIRBackend(
            BASE, client=self.client,
            max_response_bytes=response_cap,
            max_total_response_bytes=response_cap,
        )
        result = await bounded.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "truncated")
        self.assertEqual(result.error_code, "total_response_byte_limit")
        self.assertTrue(result.incomplete)

    async def test_total_response_limit_includes_search_error_body(self):
        metadata = capability_statement(resources=capability_statement()["rest"][0]["resource"][:2])
        metadata["implementation"] = {"description": "metadata-budget-" * 60}
        metadata_body = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        error_body = json.dumps({
            "resourceType": "OperationOutcome",
            "issue": [{"severity": "error", "code": "forbidden"}],
        }, separators=(",", ":")).encode("utf-8")
        response_cap = max(len(metadata_body), len(error_body))
        self.assertLessEqual(len(error_body), response_cap)
        self.assertGreater(len(metadata_body) + len(error_body), response_cap)

        async def metadata_then_forbidden(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, content=metadata_body, headers={"content-type": "application/fhir+json"})
            return httpx.Response(403, content=error_body, headers={"content-type": "application/fhir+json"})

        self.handler = metadata_then_forbidden
        bounded = HTTPFHIRBackend(
            BASE, client=self.client,
            max_response_bytes=response_cap,
            max_total_response_bytes=response_cap,
        )
        result = await bounded.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "truncated")
        self.assertEqual(result.error_code, "total_response_byte_limit")
        self.assertTrue(result.truncated)
        self.assertTrue(result.incomplete)

    async def test_total_response_limit_includes_read_error_body(self):
        metadata = capability_statement()
        metadata["implementation"] = {"description": "metadata-budget-" * 60}
        metadata_body = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        error_body = json.dumps({
            "resourceType": "OperationOutcome",
            "issue": [{"severity": "error", "code": "not-found"}],
        }, separators=(",", ":")).encode("utf-8")
        response_cap = max(len(metadata_body), len(error_body))
        self.assertGreater(len(metadata_body) + len(error_body), response_cap)

        async def metadata_then_not_found(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, content=metadata_body, headers={"content-type": "application/fhir+json"})
            return httpx.Response(404, content=error_body, headers={"content-type": "application/fhir+json"})

        self.handler = metadata_then_not_found
        bounded = HTTPFHIRBackend(
            BASE, client=self.client,
            max_response_bytes=response_cap,
            max_total_response_bytes=response_cap,
        )
        result = await bounded.read(
            "Observation", "obs-1", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "truncated")
        self.assertEqual(result.error_code, "total_response_byte_limit")
        self.assertTrue(result.truncated)
        self.assertTrue(result.incomplete)

    async def test_read_and_safe_relative_reference_are_patient_scoped(self):
        read = await self.backend.read(
            "Observation", "obs-1", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(read.status, "ok")
        self.assertEqual(read.resources[0].resource_id, "obs-1")
        resolved = await self.backend.resolve_reference(
            "Observation/obs-1", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(resolved.status, "ok")

        before = len(self.calls)
        denied = await self.backend.resolve_reference(
            "https://evil.example/Observation/obs-1", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(denied.status, "invalid_request")
        self.assertEqual(len(self.calls), before)

        async def wrong_read(request):
            if request.url.path.endswith("/metadata"):
                return httpx.Response(200, json=capability_statement())
            return httpx.Response(200, json=observation("obs-1", "fhir-p002"))

        self.handler = wrong_read
        mismatch = await self.backend.read(
            "Observation", "obs-1", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(mismatch.status, "forbidden")
        self.assertEqual(mismatch.error_code, "patient_identity_mismatch")


if __name__ == "__main__":
    unittest.main()

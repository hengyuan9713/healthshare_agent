"""Shared synthetic-resource contract checks for the SQLite and HTTP FHIR adapters."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import httpx

from healthshare_rag.fhir_backend import (
    FHIR_RESOURCE_TYPES,
    SQLiteFHIRBackend,
)
from healthshare_rag.fhir_http import HTTPFHIRBackend
from healthshare_rag.workflows import apply_identity_mapping, ensure_workflow_schema, ingest_demo_fixtures


BASE = "http://127.0.0.1:8080/fhir"
PATIENT_ID = "fhir-p001"


def _capability_statement():
    resources = []
    for resource_type in FHIR_RESOURCE_TYPES:
        if resource_type == "Patient":
            params = [{"name": "_id", "type": "token"}]
        else:
            scope_name = "subject" if resource_type == "DocumentReference" else "patient"
            params = [
                {"name": scope_name, "type": "reference"},
                {"name": "_id", "type": "token"},
            ]
        resources.append({
            "type": resource_type,
            "interaction": [{"code": "read"}, {"code": "search-type"}],
            "searchParam": params,
        })
    return {
        "resourceType": "CapabilityStatement",
        "status": "active",
        "fhirVersion": "4.0.1",
        "rest": [{"mode": "server", "resource": resources}],
    }


def _bundle(resources, *, links=(), total=None):
    data = {
        "resourceType": "Bundle",
        "type": "searchset",
        "entry": [{"resource": resource} for resource in resources],
        "link": list(links),
    }
    if total is not None:
        data["total"] = total
    return data


class FHIRBackendSemanticContractTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "demo.sqlite"
        ensure_workflow_schema(self.database)
        ingest_demo_fixtures(self.database)
        self.sqlite = SQLiteFHIRBackend(self.database)
        self.accepted: dict[str, list[dict]] = {}
        for resource_type in FHIR_RESOURCE_TYPES:
            result = await self.sqlite.search(
                resource_type,
                fhir_patient_id=PATIENT_ID,
                authorized_fhir_patient_ids=(PATIENT_ID,),
            )
            self.accepted[resource_type] = [record.resource for record in result.resources]

        self.requests: list[httpx.Request] = []
        self.fail_page_two = False
        self.client = httpx.AsyncClient(
            transport=httpx.MockTransport(self._dispatch),
            follow_redirects=True,
        )
        self.http = HTTPFHIRBackend(BASE, client=self.client, max_records=100)

    async def asyncTearDown(self):
        await self.client.aclose()
        self.temp_dir.cleanup()

    async def _dispatch(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/metadata"):
            return httpx.Response(200, json=_capability_statement())

        relative_path = request.url.path.removeprefix("/fhir/")
        segments = [part for part in relative_path.split("/") if part]
        if len(segments) == 2 and segments[1] == "$validate":
            return httpx.Response(404, json={"resourceType": "OperationOutcome", "issue": []})
        if len(segments) == 1 and segments[0] in FHIR_RESOURCE_TYPES:
            resource_type = segments[0]
            resources = list(self.accepted.get(resource_type, []))
            if resource_type == "Patient":
                logical_id = request.url.params.get("_id")
                resources = [resource for resource in resources if resource.get("id") == logical_id]
            else:
                patient_reference = request.url.params.get("patient") or request.url.params.get("subject")
                resources = [
                    resource for resource in resources
                    if (resource.get("subject") or resource.get("patient") or {}).get("reference") == patient_reference
                ]
            resource_id = request.url.params.get("_id")
            if resource_id:
                resources = [resource for resource in resources if resource.get("id") == resource_id]
            page = request.url.params.get("page")
            if self.fail_page_two and resource_type == "Observation":
                if page == "2":
                    return httpx.Response(503, json={
                        "resourceType": "OperationOutcome",
                        "issue": [{"severity": "error", "code": "transient"}],
                    })
                return httpx.Response(200, json=_bundle(
                    resources[:1],
                    links=[{"relation": "next", "url": "?page=2"}],
                    total=len(resources),
                ))
            return httpx.Response(200, json=_bundle(resources, total=len(resources)))
        if len(segments) == 2 and segments[0] in FHIR_RESOURCE_TYPES:
            resource_type, resource_id = segments
            resource = next((
                item for item in self.accepted.get(resource_type, [])
                if item.get("id") == resource_id
            ), None)
            if resource is not None:
                return httpx.Response(200, json=resource)
        return httpx.Response(404, json={
            "resourceType": "OperationOutcome",
            "issue": [{"severity": "error", "code": "not-found"}],
        })

    @staticmethod
    def _resources_by_id(result) -> dict[str, dict]:
        return {record.resource_id: record.resource for record in result.resources}

    async def test_patient_scoped_searches_are_semantically_equal_for_accepted_demo_resources(self):
        for resource_type in FHIR_RESOURCE_TYPES:
            with self.subTest(resource_type=resource_type):
                expected = self.accepted[resource_type]
                self.assertTrue(expected, f"expected accepted synthetic {resource_type} data")
                sqlite_result = await self.sqlite.search(
                    resource_type,
                    fhir_patient_id=PATIENT_ID,
                    authorized_fhir_patient_ids=(PATIENT_ID,),
                )
                http_result = await self.http.search(
                    resource_type,
                    fhir_patient_id=PATIENT_ID,
                    authorized_fhir_patient_ids=(PATIENT_ID,),
                )
                self.assertEqual(sqlite_result.status, "ok")
                self.assertEqual(http_result.status, "ok")
                self.assertEqual(
                    self._resources_by_id(sqlite_result),
                    self._resources_by_id(http_result),
                )

    async def test_read_and_relative_reference_preserve_the_same_fhir_resource(self):
        resource = self.accepted["Observation"][0]
        resource_id = resource["id"]
        sqlite_read = await self.sqlite.read(
            "Observation", resource_id,
            fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        http_read = await self.http.read(
            "Observation", resource_id,
            fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        sqlite_resolved = await self.sqlite.resolve_reference(
            f"Observation/{resource_id}",
            fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        http_resolved = await self.http.resolve_reference(
            f"Observation/{resource_id}",
            fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        for result in (sqlite_read, http_read, sqlite_resolved, http_resolved):
            self.assertEqual(result.status, "ok")
            self.assertEqual(len(result.resources), 1)
        self.assertEqual(sqlite_read.resources[0].resource, http_read.resources[0].resource)
        self.assertEqual(sqlite_resolved.resources[0].resource, http_resolved.resources[0].resource)

    async def test_empty_search_and_scope_denial_match(self):
        apply_identity_mapping(self.database, "FHIR_DEMO", "fhir-empty", "P001")
        sqlite_empty = await self.sqlite.search(
            "Observation", fhir_patient_id="fhir-empty",
            authorized_fhir_patient_ids=("fhir-empty",),
        )
        http_empty = await self.http.search(
            "Observation", fhir_patient_id="fhir-empty",
            authorized_fhir_patient_ids=("fhir-empty",),
        )
        self.assertEqual(sqlite_empty.status, "empty")
        self.assertEqual(http_empty.status, "empty")
        self.assertEqual(sqlite_empty.resources, ())
        self.assertEqual(http_empty.resources, ())

        before = len(self.requests)
        sqlite_denied = await self.sqlite.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=("fhir-p002",),
        )
        http_denied = await self.http.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=("fhir-p002",),
        )
        self.assertEqual(sqlite_denied.status, "forbidden")
        self.assertEqual(http_denied.status, "forbidden")
        self.assertEqual(len(self.requests), before)

    async def test_http_pagination_failure_is_explicitly_incomplete_after_prior_resources(self):
        self.fail_page_two = True
        result = await self.http.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(result.status, "partial")
        self.assertTrue(result.incomplete)
        self.assertFalse(result.truncated)
        self.assertEqual(result.error_code, "http_503")
        self.assertEqual(len(result.resources), 1)
        sqlite_complete = await self.sqlite.search(
            "Observation", fhir_patient_id=PATIENT_ID,
            authorized_fhir_patient_ids=(PATIENT_ID,),
        )
        self.assertEqual(sqlite_complete.status, "ok")
        self.assertGreater(len(sqlite_complete.resources), len(result.resources))


if __name__ == "__main__":
    unittest.main()

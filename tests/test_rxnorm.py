from __future__ import annotations

import asyncio
import json
import re
import time
import unittest
from unittest.mock import MagicMock, patch

import httpx

from healthshare_rag import mcp_server, rxnorm


class RxNormAdapterTests(unittest.TestCase):
    def setUp(self):
        rxnorm.clear_rxnorm_cache()
        self.calls = []

    def tearDown(self):
        rxnorm.clear_rxnorm_cache()

    def _client_factory(self, handler):
        return lambda _httpx: httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            timeout=rxnorm.REQUEST_TIMEOUT_SECONDS,
            follow_redirects=False,
            headers={
                "User-Agent": "HealthRAG-Synthetic-Demo/1.0",
                "Accept": "application/json",
            },
        )

    def test_fixed_name_normalized_search_fetches_at_most_three_properties(self):
        def handler(request):
            self.calls.append(request)
            self.assertEqual(request.url.scheme, "https")
            self.assertEqual(request.url.host, rxnorm.RXNAV_HOST)
            self.assertIn("HealthRAG-Synthetic-Demo", request.headers["user-agent"])
            if request.url.path == "/REST/rxcui.json":
                self.assertEqual(request.url.params["name"], "amlodipine")
                self.assertEqual(request.url.params["allsrc"], "0")
                self.assertEqual(request.url.params["search"], "1")
                return httpx.Response(200, json={
                    "idGroup": {"rxnormId": ["12345", "23456", "34567", "45678"]},
                })
            match = re.fullmatch(r"/REST/rxcui/(\d+)/properties\.json", request.url.path)
            self.assertIsNotNone(match)
            rxcui = match.group(1)
            return httpx.Response(200, json={
                "properties": {"rxcui": rxcui, "name": f"Amlodipine concept {rxcui}", "tty": "IN"},
            })

        with patch.object(rxnorm, "_new_http_client", side_effect=self._client_factory(handler)), \
             patch.object(rxnorm, "_wait_for_rate_limit"):
            first = rxnorm.lookup_rxnorm_concept("amlodipine")
            second = rxnorm.lookup_rxnorm_concept("amlodipine")

        self.assertEqual(len(self.calls), 4, "search plus at most three properties should be cached")
        data = first["data"]
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["evidence_type"], "external_terminology")
        self.assertIn("not dosing, interaction, or clinical advice", data["scope_warning"])
        self.assertEqual(len(data["results"]), 3)
        record = data["results"][0]
        self.assertEqual(record["evidence_id"], "RxCUI:12345")
        self.assertEqual(record["record_type"], "rxnorm_concept")
        self.assertEqual(record["source"], "RxNorm")
        self.assertEqual(record["rxcui"], "12345")
        self.assertEqual(record["name"], "Amlodipine concept 12345")
        self.assertEqual(record["tty"], "IN")
        self.assertEqual(record["url"], "https://rxnav.nlm.nih.gov/REST/rxcui/12345/properties.json")
        self.assertRegex(record["retrieval_date"], r"^\d{4}-\d{2}-\d{2}$")
        first["data"]["results"][0]["name"] = "mutated"
        self.assertEqual(second["data"]["results"][0]["name"], "Amlodipine concept 12345")

    def test_invalid_generic_and_extra_private_fields_are_denied_before_egress(self):
        with patch.object(rxnorm, "_request_bytes") as request, \
             patch.object(mcp_server, "TRANSPORT", "stdio"):
            with self.assertRaises(rxnorm.RxNormInputError):
                rxnorm.lookup_rxnorm_concept("P001")
            invalid = mcp_server.lookup_rxnorm_concept(drug="patient P001")
            self.assertEqual(invalid["error"]["code"], "invalid_medication_name")
            with self.assertRaises(TypeError):
                mcp_server.lookup_rxnorm_concept(drug="amlodipine", patient_id="P001")
            invalid_dose_text = mcp_server.lookup_rxnorm_concept(drug="amlodipine 5 mg")
            self.assertEqual(invalid_dose_text["error"]["code"], "invalid_medication_name")
        request.assert_not_called()

    def test_lookup_is_registered_for_local_mcp_route(self):
        expected = {"ok": True, "data": {"status": "ok", "results": []}}
        with patch.object(mcp_server, "TRANSPORT", "stdio"), \
             patch.object(mcp_server, "_lookup_rxnorm_concept", return_value=expected) as lookup:
            result = mcp_server.lookup_rxnorm_concept(drug="albuterol")
        self.assertEqual(result, expected)
        lookup.assert_called_once_with("albuterol")

    def test_invocation_is_denied_on_streamable_http(self):
        with patch.object(mcp_server, "TRANSPORT", "streamable-http"), \
             patch.object(mcp_server, "_lookup_rxnorm_concept") as lookup:
            result = mcp_server.lookup_rxnorm_concept(drug="amlodipine")
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "permission_denied")
        lookup.assert_not_called()

    def test_source_failure_returns_warning_and_local_chart_tool_still_works(self):
        def fail_request(*_args, **_kwargs):
            raise rxnorm.RxNormSourceError("mock 503")

        fake_service = MagicMock()
        fake_service.demo_context.return_value = object()
        fake_service.call_tool.return_value = {"records": []}
        with patch.object(rxnorm, "_request_bytes", side_effect=fail_request), \
             patch.object(mcp_server, "TRANSPORT", "stdio"), \
             patch.object(mcp_server, "SERVICE", fake_service):
            result = rxnorm.lookup_rxnorm_concept("levothyroxine")
            local_result = mcp_server.query_patient_records("P001", query_name="timeline")

        self.assertEqual(result["data"]["status"], "warning")
        self.assertEqual(result["data"]["warning"]["code"], "knowledge_unavailable")
        self.assertIn("local chart tools remain available", result["data"]["warning"]["message"])
        self.assertIn("not dosing, interaction, or clinical advice", result["data"]["scope_warning"])
        self.assertTrue(local_result["ok"])
        fake_service.call_tool.assert_called_once()

    def test_response_byte_cap_is_enforced(self):
        with patch.object(rxnorm, "_new_http_client", side_effect=self._client_factory(
                lambda _request: httpx.Response(200, content=b"x" * 100))), \
             patch.object(rxnorm, "_wait_for_rate_limit"):
            with self.assertRaisesRegex(rxnorm.RxNormSourceError, "byte limit"):
                rxnorm._request_bytes("search", {}, 32, time.monotonic() + 1)

    def test_slow_drip_obeys_absolute_lookup_deadline(self):
        class SlowDrip(httpx.AsyncByteStream):
            async def __aiter__(self):
                for chunk in (b'{"idGroup":', b'{"rxnormId":', b'["12345"]}}'):
                    await asyncio.sleep(0.02)
                    yield chunk

            async def aclose(self):
                return None

        with patch.object(rxnorm, "_new_http_client", side_effect=self._client_factory(
                lambda _request: httpx.Response(200, stream=SlowDrip()))), \
             patch.object(rxnorm, "_wait_for_rate_limit"), \
             patch.object(rxnorm, "SEARCH_TIMEOUT_SECONDS", 0.035):
            started = time.monotonic()
            result = rxnorm.lookup_rxnorm_concept("albuterol")
            elapsed = time.monotonic() - started

        self.assertLess(elapsed, 0.5)
        self.assertEqual(result["data"]["status"], "warning")
        self.assertEqual(result["data"]["warning"]["code"], "knowledge_unavailable")


if __name__ == "__main__":
    unittest.main()

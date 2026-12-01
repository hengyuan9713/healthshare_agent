from __future__ import annotations

import asyncio
import json
import os
import unittest
from unittest.mock import MagicMock, patch

import httpx

from healthshare_rag import mcp_server, pubmed


def _article(pmid: int, abstract_text: str) -> str:
    return f"""
    <PubmedArticle>
      <MedlineCitation>
        <PMID>{pmid}</PMID>
        <Article>
          <ArticleTitle>Fixed topic article <i>{pmid}</i></ArticleTitle>
          <Journal><JournalIssue><PubDate><Year>2024</Year><Month>02</Month><Day>03</Day></PubDate></JournalIssue></Journal>
          <Abstract><AbstractText Label="SUMMARY">{abstract_text}</AbstractText></Abstract>
        </Article>
      </MedlineCitation>
    </PubmedArticle>
    """


class PubMedAdapterTests(unittest.TestCase):
    def setUp(self):
        pubmed.clear_pubmed_cache()
        self.calls = []

    def tearDown(self):
        pubmed.clear_pubmed_cache()

    def _client_factory(self, handler):
        return lambda _httpx: httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            timeout=pubmed.REQUEST_TIMEOUT_SECONDS,
            follow_redirects=False,
            headers={"User-Agent": "HealthRAG-Synthetic-Demo/1.0"},
        )

    def test_fixed_topic_search_fetch_is_bounded_and_returns_cited_public_records(self):
        search_ids = [str(value) for value in range(800001, 800009)]
        fetch_xml = "<PubmedArticleSet>" + "".join(
            _article(pmid, "A" * 1400) for pmid in range(800001, 800008)
        ) + "</PubmedArticleSet>"

        def handler(request):
            self.calls.append(request)
            self.assertEqual(request.url.scheme, "https")
            self.assertEqual(request.url.host, pubmed.NCBI_HOST)
            self.assertIn("HealthRAG-Synthetic-Demo", request.headers["user-agent"])
            if request.url.path.endswith("esearch.fcgi"):
                return httpx.Response(200, json={"esearchresult": {"idlist": search_ids}})
            if request.url.path.endswith("efetch.fcgi"):
                return httpx.Response(200, content=fetch_xml)
            self.fail(f"Unexpected E-utilities path: {request.url.path}")

        with patch.object(pubmed, "_new_http_client", side_effect=self._client_factory(handler)), \
             patch.object(pubmed, "_wait_for_rate_limit"), \
             patch.dict(os.environ, {"HEALTHRAG_NCBI_EMAIL": "research@example.org"}, clear=True):
            first = pubmed.search_pubmed_literature("drug_induced_liver_injury", "guidelines")
            second = pubmed.search_pubmed_literature("drug_induced_liver_injury", "guidelines")

        self.assertEqual(len(self.calls), 2, "successful results should use the process-local cache")
        search_params = dict(self.calls[0].url.params)
        fetch_params = dict(self.calls[1].url.params)
        self.assertEqual(search_params["db"], "pubmed")
        self.assertEqual(search_params["retmax"], "5")
        self.assertEqual(search_params["tool"], "healthrag_synthetic_demo")
        self.assertEqual(search_params["email"], "research@example.org")
        self.assertIn('"drug-induced liver injury"[Title/Abstract]', search_params["term"])
        self.assertIn("guideline[Publication Type]", search_params["term"])
        self.assertEqual(fetch_params["id"], ",".join(search_ids[:5]))
        self.assertEqual(fetch_params["tool"], "healthrag_synthetic_demo")
        self.assertEqual(first["ok"], True)
        data = first["data"]
        self.assertEqual(data["evidence_type"], "external_public_literature")
        self.assertFalse(data["patient_specific"])
        self.assertFalse(data["validated_decision_rule"])
        self.assertTrue(data["untrusted_abstract_text"])
        self.assertEqual(len(data["results"]), 5)
        record = data["results"][0]
        self.assertEqual(record["evidence_id"], "PMID:800001")
        self.assertEqual(record["record_type"], "public_literature")
        self.assertEqual(record["source"], "PubMed")
        self.assertEqual(record["pmid"], "800001")
        self.assertEqual(record["title"], "Fixed topic article 800001")
        self.assertEqual(record["publication_date"], "2024-02-03")
        self.assertEqual(record["url"], "https://pubmed.ncbi.nlm.nih.gov/800001/")
        self.assertEqual(len(record["abstract"]), pubmed.MAX_ABSTRACT_CHARS)
        self.assertRegex(record["retrieval_date"], r"^\d{4}-\d{2}-\d{2}$")
        first["data"]["results"][0]["title"] = "mutated caller value"
        self.assertEqual(second["data"]["results"][0]["title"], "Fixed topic article 800001")
        sent_text = " ".join(str(value) for request in self.calls for value in request.url.params.values())
        self.assertNotIn("P001", sent_text)
        self.assertNotIn("notes", sent_text.lower())

    def test_invalid_generic_categories_and_extra_patient_fields_are_denied_before_http(self):
        with patch.object(pubmed, "_request_bytes") as http_request:
            with self.assertRaises(pubmed.PubMedInputError):
                pubmed.search_pubmed_literature("P001", "overview")
            with self.assertRaises(pubmed.PubMedInputError):
                pubmed.search_pubmed_literature("hypertension", "notes")
            invalid = mcp_server.search_pubmed_literature(topic="patient P001", focus="overview")
            self.assertEqual(invalid["error"]["code"], "invalid_public_search")
            with self.assertRaises(TypeError):
                mcp_server.search_pubmed_literature(
                    topic="hypertension", focus="overview", patient_id="P001",
                )
            with self.assertRaises(TypeError):
                mcp_server.search_pubmed_literature(
                    topic="hypertension", focus="overview", query="private note text",
                )
        http_request.assert_not_called()
        self.assertTrue(mcp_server.PUBLIC_LITERATURE_READ.read_only_hint)
        self.assertTrue(mcp_server.PUBLIC_LITERATURE_READ.open_world_hint)

    def test_pubmed_mcp_tool_is_denied_on_streamable_http_invocation(self):
        with patch.object(mcp_server, "TRANSPORT", "streamable-http"), \
             patch.object(mcp_server, "_search_pubmed_literature") as search:
            result = mcp_server.search_pubmed_literature(topic="hypertension", focus="overview")

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "permission_denied")
        search.assert_not_called()

    def test_slow_drip_response_obeys_absolute_search_deadline(self):
        class SlowDrip(httpx.AsyncByteStream):
            async def __aiter__(self):
                for chunk in (b'{"esearch', b'result":{"id', b'list":[]}}'):
                    await asyncio.sleep(0.02)
                    yield chunk

            async def aclose(self):
                return None

        def handler(_request):
            return httpx.Response(200, stream=SlowDrip())

        with patch.object(pubmed, "_new_http_client", side_effect=self._client_factory(handler)), \
             patch.object(pubmed, "_wait_for_rate_limit"), \
             patch.object(pubmed, "SEARCH_TIMEOUT_SECONDS", 0.035):
            started = pubmed.time.monotonic()
            result = pubmed.search_pubmed_literature("hypertension", "overview")
            elapsed = pubmed.time.monotonic() - started

        self.assertLess(elapsed, 0.5)
        self.assertEqual(result["data"]["status"], "warning")
        self.assertEqual(result["data"]["warning"]["code"], "knowledge_unavailable")

    def test_overlong_search_ids_are_rejected_before_efetch(self):
        oversized_id = "9" * (pubmed.MAX_PMID_DIGITS + 1)
        search_payload = json.dumps({"esearchresult": {"idlist": [oversized_id]}}).encode()
        with patch.object(pubmed, "_request_bytes", return_value=search_payload) as request, \
             patch.object(pubmed, "_wait_for_rate_limit"):
            result = pubmed.search_pubmed_literature("hypertension", "overview")

        self.assertEqual(result["data"]["status"], "warning")
        request.assert_called_once()
        self.assertEqual(request.call_args.args[0], "esearch.fcgi")

    def test_oversized_pmid_and_year_are_bounded_in_serialized_mcp_result(self):
        huge_pmid = "8" * (pubmed.MAX_PMID_DIGITS + 1)
        articles = [
            _article(int(huge_pmid[:10]), "oversized identifier"),
            _article(800002, "safe abstract"),
            _article(800003, "typical citation"),
        ]
        articles[0] = articles[0].replace(str(int(huge_pmid[:10])), huge_pmid)
        articles[1] = articles[1].replace("<Year>2024</Year>", f"<Year>{'9' * 100_000}</Year>")
        fetch_xml = ("<PubmedArticleSet>" + "".join(articles) + "</PubmedArticleSet>").encode()
        search_payload = json.dumps({
            "esearchresult": {"idlist": ["800001", "800002", "800003"]},
        }).encode()

        def request_bytes(endpoint, _params, _max_bytes, *, deadline=None):
            return search_payload if endpoint == "esearch.fcgi" else fetch_xml

        with patch.object(pubmed, "_request_bytes", side_effect=request_bytes), \
             patch.object(pubmed, "_wait_for_rate_limit"):
            result = pubmed.search_pubmed_literature("hypertension", "overview")

        serialized = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.assertLessEqual(len(serialized), pubmed.MAX_RESULT_BYTES)
        self.assertEqual([row["evidence_id"] for row in result["data"]["results"]], [
            "PMID:800002", "PMID:800003",
        ])
        self.assertEqual(result["data"]["results"][0]["publication_date"], "")
        self.assertEqual(result["data"]["results"][1]["publication_date"], "2024-02-03")

    def test_total_serialized_result_cap_truncates_abstracts(self):
        result = {
            "ok": True,
            "data": {
                "status": "ok",
                "results": [{"evidence_id": f"PMID:{index}", "abstract": "x" * 20_000} for index in range(5)],
            },
        }

        bounded = pubmed._cap_result_bytes(result, "hypertension", "overview")
        serialized = json.dumps(bounded, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.assertLessEqual(len(serialized), pubmed.MAX_RESULT_BYTES)
        self.assertTrue(bounded["data"]["result_truncated"])
        self.assertEqual(bounded["data"]["warning"]["code"], "result_truncated")
        self.assertTrue(bounded["data"]["results"])
        self.assertLess(len(bounded["data"]["results"][0]["abstract"]), 20_000)

    def test_total_serialized_result_cap_warns_when_removing_rows(self):
        result = {
            "ok": True,
            "data": {
                "status": "ok",
                "results": [{"evidence_id": f"PMID:{index}", "title": "t" * 10_000, "abstract": ""} for index in range(5)],
            },
        }

        bounded = pubmed._cap_result_bytes(result, "hypertension", "overview")
        serialized = json.dumps(bounded, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.assertLessEqual(len(serialized), pubmed.MAX_RESULT_BYTES)
        self.assertTrue(bounded["data"]["result_truncated"])
        self.assertEqual(bounded["data"]["warning"]["code"], "result_truncated")
        self.assertLess(len(bounded["data"]["results"]), 5)

    def test_http_response_failure_returns_warning_and_local_tools_still_work(self):
        def fail_request(*_args, **_kwargs):
            raise pubmed.PubMedSourceError("mock 503")

        fake_service = MagicMock()
        fake_service.demo_context.return_value = object()
        fake_service.call_tool.return_value = {"records": []}
        with patch.object(pubmed, "_request_bytes", side_effect=fail_request), \
             patch.object(mcp_server, "TRANSPORT", "stdio"), \
             patch.object(mcp_server, "SERVICE", fake_service):
            result = pubmed.search_pubmed_literature("hypertension", "overview")
            local_result = mcp_server.query_patient_records("P001", query_name="timeline")

        warning = result["data"]["warning"]
        self.assertEqual(result["data"]["status"], "warning")
        self.assertEqual(warning["code"], "knowledge_unavailable")
        self.assertIn("local chart tools remain available", warning["message"])
        self.assertTrue(local_result["ok"])
        fake_service.call_tool.assert_called_once()

    def test_http_response_bytes_are_capped(self):
        oversized_body = b"x" * 100
        with patch.object(pubmed, "_new_http_client", side_effect=self._client_factory(
                lambda request: httpx.Response(200, content=oversized_body))), \
             patch.object(pubmed, "_wait_for_rate_limit"):
            with self.assertRaisesRegex(pubmed.PubMedSourceError, "byte limit"):
                pubmed._request_bytes("esearch.fcgi", {}, 32)

    def test_unconfigured_or_invalid_ncbi_contact_is_not_sent(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(pubmed.configured_ncbi_email())
        with patch.dict(os.environ, {"HEALTHRAG_NCBI_EMAIL": "not a valid address"}, clear=True):
            self.assertIsNone(pubmed.configured_ncbi_email())
        with patch.dict(os.environ, {"HEALTHRAG_NCBI_EMAIL": "contact@example.org"}, clear=True):
            self.assertEqual(pubmed.configured_ncbi_email(), "contact@example.org")


if __name__ == "__main__":
    unittest.main()

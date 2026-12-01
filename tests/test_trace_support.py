from __future__ import annotations

import unittest

from healthshare_rag.trace_support import trace_evidence_payload, unverified_citations


class TraceSupportTests(unittest.TestCase):
    def test_external_evidence_payload_accepts_rows_and_data_shapes(self):
        pubmed = {
            "evidence_id": "PMID:12345",
            "record_type": "public_literature",
            "source": "PubMed",
            "publication_date": "2025-01-02",
            "retrieval_date": "2026-12-01",
            "url": "https://pubmed.ncbi.nlm.nih.gov/12345/",
        }
        rxnorm = {
            "evidence_id": "RxCUI:67890",
            "record_type": "rxnorm_concept",
            "source": "RxNorm",
            "retrieval_date": "2026-12-01",
            "url": "https://rxnav.nlm.nih.gov/REST/rxcui/67890/properties.json",
        }
        steps = [
            {"result": {"rows": {"status": "ok", "results": [pubmed]}}},
            {"result": {"data": {"status": "ok", "results": [rxnorm]}}},
        ]

        for step, expected in zip(steps, (pubmed, rxnorm)):
            with self.subTest(source=expected["source"]):
                payload = trace_evidence_payload(step)
                self.assertEqual(payload["results"][0], expected)

    def test_rxnorm_and_pubmed_citations_are_recognized_from_trace(self):
        result = {
            "answer": "Concept [RxCUI:67890] and literature [PMID:12345].",
            "trace": [{
                "result": {
                    "data": {"results": [
                        {"evidence_id": "RxCUI:67890"},
                        {"evidence_id": "PMID:12345"},
                    ]},
                },
            }],
        }
        self.assertEqual(unverified_citations(result), [])

    def test_unknown_rxnorm_citation_is_reported(self):
        result = {"answer": "Mapped concept [RxCUI:99999].", "trace": []}
        self.assertEqual(unverified_citations(result), ["RxCUI:99999"])


if __name__ == "__main__":
    unittest.main()

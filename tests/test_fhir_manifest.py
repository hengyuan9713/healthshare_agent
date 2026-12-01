"""Integrity checks for the hand-authored demo FHIR fixture manifest."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import unittest


FIXTURE_DIR = Path(__file__).parents[1] / "src/healthshare_rag/fixtures"
BUNDLE_PATH = FIXTURE_DIR / "demo_fhir_bundle.json"
MANIFEST_PATH = FIXTURE_DIR / "demo_fhir_manifest.json"


def _patient_references(value):
    references = []
    if isinstance(value, dict):
        reference = value.get("reference")
        if isinstance(reference, str) and reference.startswith("Patient/"):
            references.append(reference)
        for child in value.values():
            references.extend(_patient_references(child))
    elif isinstance(value, list):
        for child in value:
            references.extend(_patient_references(child))
    return references


class FHIRFixtureManifestTests(unittest.TestCase):
    def test_checksum_counts_generator_and_patient_references_match_bundle(self):
        raw = BUNDLE_PATH.read_bytes()
        bundle = json.loads(raw)
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest["source_bundle"], BUNDLE_PATH.name)
        self.assertEqual(manifest["generator"], "hand-authored")
        self.assertIsNone(manifest["seed"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), manifest["sha256"])

        raw_counts: Counter[str] = Counter()
        identities: dict[str, set[str]] = defaultdict(set)
        versions_by_identity: dict[tuple[str, str], list[str | None]] = defaultdict(list)
        patient_ids = set()
        references = []
        for entry in bundle["entry"]:
            resource = entry["resource"]
            resource_type = resource["resourceType"]
            resource_id = resource["id"]
            raw_counts[resource_type] += 1
            identities[resource_type].add(resource_id)
            meta = resource.get("meta")
            version_id = meta.get("versionId") if isinstance(meta, dict) else None
            versions_by_identity[(resource_type, resource_id)].append(
                version_id if isinstance(version_id, str) else None
            )
            if resource_type == "Patient":
                patient_ids.add(resource_id)
            references.extend(_patient_references(resource))

        self.assertEqual(dict(sorted(raw_counts.items())), manifest["resource_counts"]["raw_by_resource_type"])
        self.assertEqual(
            {kind: len(ids) for kind, ids in sorted(identities.items())},
            manifest["resource_counts"]["unique_by_resource_type_and_id"],
        )
        self.assertEqual(sum(raw_counts.values()), manifest["resource_counts"]["raw_total"])
        self.assertEqual(sum(map(len, identities.values())), manifest["resource_counts"]["unique_total"])
        self.assertEqual(sorted(patient_ids), manifest["fixture_patient_ids"])
        duplicate_versions = [
            {
                "resource_type": resource_type,
                "id": resource_id,
                "versions": sorted(versions, key=lambda value: (value is None, value or "")),
            }
            for (resource_type, resource_id), versions in sorted(versions_by_identity.items())
            if len(versions) > 1
        ]
        self.assertEqual(duplicate_versions, manifest["duplicate_resource_versions"])
        self.assertTrue(references)
        self.assertTrue(all(reference.split("/", 1)[1] in patient_ids for reference in references))


if __name__ == "__main__":
    unittest.main()

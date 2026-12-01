"""Bounded patient-scoped reader/importer for the isolated Mongo Synthea store."""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from hashlib import sha256
import json
import re
import time
from typing import Any
from urllib.parse import parse_qsl, urlsplit

if __package__:
    from .fhir_backend import (
        FHIRCapabilities,
        FHIRRecord,
        FHIRResourceCapability,
        FHIRResourceType,
        FHIRSearchParameter,
        FHIRSearchResult,
        FHIR_RESOURCE_TYPES,
        _parse_relative_reference,
    )
else:  # pragma: no cover - supports direct Streamlit script execution
    from fhir_backend import (
        FHIRCapabilities,
        FHIRRecord,
        FHIRResourceCapability,
        FHIRResourceType,
        FHIRSearchParameter,
        FHIRSearchResult,
        FHIR_RESOURCE_TYPES,
        _parse_relative_reference,
    )

_LOGICAL_ID = re.compile(r"^[A-Za-z0-9.-]{1,64}$", re.ASCII)
_SCOPED_TYPES = {
    "Observation", "Condition", "MedicationRequest", "Encounter",
    "AllergyIntolerance", "DocumentReference",
}
_MAX_RECORDS = 100
_MAX_RESULT_BYTES = 1_000_000
_MIN_RESULT_BYTES = 256
_MAX_RESOURCE_BYTES = 2 * 1024 * 1024
_MAX_IMPORT_PAYLOAD_BYTES = 500_000_000
_MAX_QUERY_MS = 5_000


class MongoFHIRBackend:
    """Read-only FHIR contract over documents imported by the Synthea command."""

    FHIR_VERSION = "4.0.1"

    def __init__(
        self,
        uri: str,
        *,
        database_name: str = "healthrag_synthea",
        collection_name: str = "fhir_resources",
        client: Any | None = None,
        max_records: int = _MAX_RECORDS,
        max_result_bytes: int = _MAX_RESULT_BYTES,
        deadline_seconds: float = 8.0,
    ) -> None:
        _validate_local_uri(uri)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", database_name, re.ASCII):
            raise ValueError("Mongo database name is invalid.")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", collection_name, re.ASCII):
            raise ValueError("Mongo collection name is invalid.")
        if not isinstance(max_records, int) or isinstance(max_records, bool) or not 1 <= max_records <= _MAX_RECORDS:
            raise ValueError(f"max_records must be between 1 and {_MAX_RECORDS}.")
        if (
            not isinstance(max_result_bytes, int) or isinstance(max_result_bytes, bool)
            or not _MIN_RESULT_BYTES <= max_result_bytes <= _MAX_RESULT_BYTES
        ):
            raise ValueError(f"max_result_bytes must be between {_MIN_RESULT_BYTES} and {_MAX_RESULT_BYTES}.")
        if not isinstance(deadline_seconds, (int, float)) or isinstance(deadline_seconds, bool) or not 0 < deadline_seconds <= 30:
            raise ValueError("deadline_seconds must be between 0 and 30.")
        self.max_records = max_records
        self.max_result_bytes = max_result_bytes
        self.deadline_seconds = float(deadline_seconds)
        self._owns_client = client is None
        if client is None:
            try:
                from pymongo import AsyncMongoClient
            except ImportError as exc:
                raise RuntimeError('Install the "mongo" extra to use MongoFHIRBackend.') from exc
            client = AsyncMongoClient(
                uri,
                serverSelectionTimeoutMS=3_000,
                connectTimeoutMS=3_000,
                socketTimeoutMS=10_000,
                timeoutMS=12_000,
                maxPoolSize=10,
                maxConnecting=2,
            )
        self.client = client
        self.database = client[database_name]
        self.collection = self.database[collection_name]

    async def close(self) -> None:
        if self._owns_client:
            await self.client.close()

    async def ensure_indexes(self) -> None:
        """Create repeatable lookup/index constraints for the import collection."""
        try:
            async with asyncio.timeout(self.deadline_seconds):
                await self.collection.create_index(
                    [("manifest_sha256", 1), ("patient_id", 1), ("resource_type", 1), ("resource_id", 1)],
                    unique=True,
                    name="uniq_patient_resource",
                )
                await self.collection.create_index(
                    [("manifest_sha256", 1), ("resource_type", 1)],
                    name="manifest_resource_type_lookup",
                )
        except Exception as exc:
            raise RuntimeError("Mongo index setup failed; credentials and server details are hidden.") from exc

    async def import_population(
        self,
        run_dir: str,
        *,
        batch_size: int = 200,
        max_import_resources: int = 500_000,
    ) -> dict:
        """Verify manifest and idempotently upsert resources in bounded batches."""
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= 500:
            raise ValueError("batch_size must be between 1 and 500.")
        if (
            not isinstance(max_import_resources, int) or isinstance(max_import_resources, bool)
            or not 1 <= max_import_resources <= 500_000
        ):
            raise ValueError("max_import_resources is outside the supported bound.")
        from pymongo import ReplaceOne
        if __package__:
            from .synthea import (
                MAX_RESOURCE_BYTES,
                MAX_TOTAL_OUTPUT_BYTES,
                PopulationError,
                _json_bytes,
                iter_mongo_documents,
                load_manifest,
            )
        else:  # pragma: no cover - supports direct Streamlit script execution
            from synthea import (
                MAX_RESOURCE_BYTES,
                MAX_TOTAL_OUTPUT_BYTES,
                PopulationError,
                _json_bytes,
                iter_mongo_documents,
                load_manifest,
            )

        import_deadline = time.monotonic() + 3_600
        try:
            manifest = load_manifest(run_dir)
        except PopulationError as exc:
            raise ValueError(str(exc)) from exc
        if time.monotonic() > import_deadline:
            raise TimeoutError("Mongo population manifest verification exceeded its one-hour deadline.")
        if manifest["bundle_total_bytes"] > MAX_TOTAL_OUTPUT_BYTES:
            raise ValueError("Population exceeds the Mongo import byte limit.")
        expected_count = sum(manifest["unique_resource_counts"].values())
        if expected_count > max_import_resources:
            raise ValueError("Population exceeds the configured Mongo resource-count limit.")

        try:
            await self.client.admin.command("ping")
            await self.ensure_indexes()
        except Exception as exc:
            raise RuntimeError("Mongo is unavailable or its indexes could not be prepared; details are hidden.") from exc
        state = self.database["population_state"]
        try:
            active_before = await state.find_one({"_id": "active"}, projection={"manifest_sha256": 1})
        except Exception as exc:
            raise RuntimeError("Mongo population state could not be read; details are hidden.") from exc
        if (
            isinstance(active_before, dict)
            and active_before.get("manifest_sha256") != manifest["manifest_sha256"]
        ):
            raise ValueError(
                "Mongo already contains a different active population. Use a separate database for another manifest."
            )
        operations = []
        batch_bytes = 0
        document_count = 0
        import_payload_bytes = 0
        upserted = modified = matched = 0

        async def flush() -> None:
            nonlocal operations, batch_bytes, upserted, modified, matched
            if not operations:
                return
            if time.monotonic() > import_deadline:
                raise TimeoutError("Mongo population import exceeded its one-hour deadline.")
            async with asyncio.timeout(35):
                result = await self.collection.bulk_write(operations, ordered=False)
            if time.monotonic() > import_deadline:
                raise TimeoutError("Mongo population import exceeded its one-hour deadline.")
            upserted += result.upserted_count
            modified += result.modified_count
            matched += result.matched_count
            operations = []
            batch_bytes = 0

        for document in iter_mongo_documents(run_dir, manifest):
            if time.monotonic() > import_deadline:
                raise TimeoutError("Mongo population import exceeded its one-hour deadline.")
            document_count += 1
            if document_count > max_import_resources:
                raise ValueError("Population exceeded the configured Mongo resource-count limit.")
            size = len(_json_bytes(document))
            if size > MAX_RESOURCE_BYTES + 8_192:
                raise ValueError("A Mongo resource document exceeded its per-document byte limit.")
            if import_payload_bytes + size > _MAX_IMPORT_PAYLOAD_BYTES:
                raise ValueError("Serialized Mongo resource documents exceeded the 500 MB import payload limit.")
            if operations and (len(operations) >= batch_size or batch_bytes + size > 8 * 1024 * 1024):
                await flush()
            operations.append(ReplaceOne({"_id": document["_id"]}, document, upsert=True))
            batch_bytes += size
            import_payload_bytes += size
        await flush()
        if document_count != expected_count:
            raise ValueError("Imported resource count does not match the verified manifest.")
        try:
            async with asyncio.timeout(35):
                await self.database["population_manifests"].replace_one(
                    {"_id": manifest["manifest_sha256"]},
                    {
                        "_id": manifest["manifest_sha256"],
                        "manifest": manifest,
                        "patient_count": manifest["patient_count"],
                        "resource_count": document_count,
                        "synthetic": True,
                        "synthea_version": manifest["generator"]["version"],
                    },
                    upsert=True,
                )
        except Exception as exc:
            raise RuntimeError("Mongo manifest record could not be saved; imported resource upserts can be repeated.") from exc
        active_record = {
            "_id": "active",
            "manifest_sha256": manifest["manifest_sha256"],
            "patient_count": manifest["patient_count"],
        }
        try:
            if active_before is None:
                await state.insert_one(active_record)
            else:
                result = await state.update_one(
                    {"_id": "active", "manifest_sha256": manifest["manifest_sha256"]},
                    {"$set": {"patient_count": manifest["patient_count"]}},
                )
                if result.matched_count != 1:
                    raise ValueError(
                        "A different population became active during import; use a separate Mongo database."
                    )
        except Exception as exc:
            current = await state.find_one({"_id": "active"}, projection={"manifest_sha256": 1})
            if not isinstance(current, dict) or current.get("manifest_sha256") != manifest["manifest_sha256"]:
                raise ValueError(
                    "A different population became active during import; use a separate Mongo database."
                ) from exc
        return {
            "status": "ok",
            "manifest_sha256": manifest["manifest_sha256"],
            "patient_count": manifest["patient_count"],
            "resource_count": document_count,
            "mongo_payload_bytes": import_payload_bytes,
            "upserted_count": upserted,
            "modified_count": modified,
            "matched_count": matched,
        }

    async def capabilities(self) -> FHIRCapabilities:
        try:
            async with asyncio.timeout(self.deadline_seconds):
                await self.client.admin.command("ping")
                state = await self.database["population_state"].find_one(
                    {"_id": "active"}, projection={"manifest_sha256": 1}
                )
                active = state.get("manifest_sha256") if isinstance(state, dict) else None
                if not isinstance(active, str) or not re.fullmatch(r"[0-9a-f]{64}", active, re.ASCII):
                    return FHIRCapabilities(self.FHIR_VERSION, (), status="empty")
                present = set(await self.collection.distinct(
                    "resource_type",
                    {"patient_id": {"$type": "string"}, "synthetic": True, "manifest_sha256": active},
                    maxTimeMS=_MAX_QUERY_MS,
                ))
        except TimeoutError:
            return FHIRCapabilities(None, (), status="timeout", error_code="mongo_deadline", message="Mongo FHIR query timed out.")
        except Exception:
            return FHIRCapabilities(None, (), status="unavailable", error_code="mongo_unavailable", message="Mongo FHIR data is unavailable.")
        resources = tuple(
            FHIRResourceCapability(
                kind,
                ("read", "search-type"),
                (FHIRSearchParameter("_id", "token"),) if kind == "Patient" else (
                    FHIRSearchParameter("subject" if kind == "DocumentReference" else "patient", "reference"),
                    FHIRSearchParameter("_id", "token"),
                ),
            )
            for kind in FHIR_RESOURCE_TYPES if kind in present
        )
        return FHIRCapabilities(self.FHIR_VERSION, resources, status="ok" if resources else "empty")

    async def list_patients(self) -> list[dict[str, str]]:
        """List only Patient resources named by the verified active manifest."""
        active = await self._active_manifest()
        if active is None:
            raise RuntimeError("No active Mongo population is available.")
        try:
            async with asyncio.timeout(self.deadline_seconds):
                stored = await self.database["population_manifests"].find_one(
                    {"_id": active},
                    projection={
                        "manifest.patient_ids": 1,
                        "manifest.manifest_sha256": 1,
                    },
                )
                manifest = stored.get("manifest") if isinstance(stored, dict) else None
                patient_ids = manifest.get("patient_ids") if isinstance(manifest, dict) else None
                if (
                    not isinstance(manifest, dict)
                    or manifest.get("manifest_sha256") != active
                    or not isinstance(patient_ids, list)
                    or not 10 <= len(patient_ids) <= 20
                    or len(set(patient_ids)) != len(patient_ids)
                    or any(not isinstance(item, str) or not _LOGICAL_ID.fullmatch(item) for item in patient_ids)
                ):
                    raise RuntimeError("The active Mongo manifest is invalid.")
                cursor = self.collection.find({
                    "manifest_sha256": active,
                    "resource_type": "Patient",
                    "synthetic": True,
                    "patient_id": {"$in": patient_ids},
                }, max_time_ms=_MAX_QUERY_MS).sort("patient_id", 1).limit(21)
                documents = await cursor.to_list(length=21)
        except TimeoutError as exc:
            raise RuntimeError("Mongo patient listing timed out.") from exc
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError("Mongo patient listing failed.") from exc
        patients = []
        for document in documents:
            patient_id = document.get("patient_id")
            record = self._record(document, "Patient", patient_id) if isinstance(patient_id, str) else None
            if record is None:
                raise RuntimeError("Mongo patient resource failed its integrity check.")
            names = record.resource.get("name")
            name = ""
            if isinstance(names, list) and names and isinstance(names[0], dict):
                name_item = names[0]
                if isinstance(name_item.get("text"), str):
                    name = name_item["text"].strip()
                else:
                    given = name_item.get("given")
                    parts = [item.strip() for item in given[:5] if isinstance(item, str)] if isinstance(given, list) else []
                    family = name_item.get("family")
                    if isinstance(family, str) and family.strip():
                        parts.append(family.strip())
                    name = " ".join(parts)
            name = " ".join(name.split())[:200] or patient_id
            patients.append({"patient_id": patient_id, "name": name or patient_id})
        if {item["patient_id"] for item in patients} != set(patient_ids):
            raise RuntimeError("Mongo Patient resources do not match the active manifest.")
        return patients

    async def search(
        self,
        resource_type: FHIRResourceType,
        *,
        fhir_patient_id: str,
        authorized_fhir_patient_ids: Sequence[str],
        limit: int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        code: str | None = None,
        resource_id: str | None = None,
        category: str | None = None,
    ) -> FHIRSearchResult:
        scope = _validate_scope(fhir_patient_id, authorized_fhir_patient_ids)
        if scope is not None:
            return self._bound(_with_patient(scope, fhir_patient_id))
        if resource_type not in FHIR_RESOURCE_TYPES:
            return self._bound(FHIRSearchResult("unsupported_resource", fhir_patient_id=fhir_patient_id, error_code="unsupported_resource", message="FHIR resource type is not supported."))
        if date_from is not None or date_to is not None or code is not None:
            return self._bound(FHIRSearchResult("unsupported_parameter", fhir_patient_id=fhir_patient_id, error_code="unsupported_search_parameter", message="Mongo FHIR storage does not implement date or code filters."))
        if category is not None and (
            resource_type != "Observation" or category not in {"laboratory", "vital-signs"}
        ):
            return self._bound(FHIRSearchResult(
                "unsupported_parameter", fhir_patient_id=fhir_patient_id,
                error_code="unsupported_category", message="Mongo FHIR category filters support laboratory or vital-signs Observations only.",
            ))
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
            return self._bound(FHIRSearchResult("invalid_request", fhir_patient_id=fhir_patient_id, error_code="invalid_limit", message="limit must be a positive integer."))
        if resource_id is not None and (not isinstance(resource_id, str) or not _LOGICAL_ID.fullmatch(resource_id)):
            return self._bound(FHIRSearchResult("invalid_request", fhir_patient_id=fhir_patient_id, error_code="invalid_resource_id", message="A valid FHIR resource ID is required."))
        requested = self.max_records if limit is None else min(limit, self.max_records)
        query = {"patient_id": fhir_patient_id, "resource_type": resource_type, "synthetic": True}
        dataset = await self._active_manifest()
        if dataset is None:
            return self._bound(FHIRSearchResult(
                "unavailable", fhir_patient_id=fhir_patient_id,
                error_code="mongo_dataset_unavailable",
                message="No verified Synthea population is active in Mongo.",
            ))
        query["manifest_sha256"] = dataset
        if resource_id is not None:
            query["resource_id"] = resource_id
        if category is not None:
            query["resource.category.coding.code"] = category
        try:
            async with asyncio.timeout(self.deadline_seconds):
                date_paths = {
                    "Patient": ["$resource.birthDate"],
                    "Observation": [
                        "$resource.effectiveDateTime", "$resource.effectivePeriod.start",
                        "$resource.effectiveInstant", "$resource.issued",
                    ],
                    "Condition": [
                        "$resource.onsetDateTime", "$resource.onsetPeriod.start", "$resource.recordedDate",
                    ],
                    "Encounter": ["$resource.period.start", "$resource.date"],
                    "MedicationRequest": ["$resource.authoredOn"],
                    "AllergyIntolerance": ["$resource.onsetDateTime", "$resource.recordedDate"],
                    "DocumentReference": ["$resource.date"],
                }[resource_type]
                cursor = await self.collection.aggregate([
                    {"$match": query},
                    {"$addFields": {"_healthrag_effective": {"$ifNull": [*date_paths, None]}}},
                    {"$sort": {"_healthrag_effective": -1, "resource_id": 1}},
                    {"$limit": requested + 1},
                ], maxTimeMS=_MAX_QUERY_MS)
                documents = await cursor.to_list(length=requested + 1)
        except TimeoutError:
            return self._bound(FHIRSearchResult("timeout", fhir_patient_id=fhir_patient_id, error_code="mongo_deadline", message="Mongo FHIR search timed out."))
        except Exception:
            return self._bound(FHIRSearchResult("unavailable", fhir_patient_id=fhir_patient_id, error_code="mongo_unavailable", message="Mongo FHIR data is unavailable."))
        records: list[FHIRRecord] = []
        for document in documents[:requested]:
            record = self._record(document, resource_type, fhir_patient_id)
            if record is None:
                return self._bound(FHIRSearchResult(
                    "malformed", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                    incomplete=bool(records), error_code="stored_patient_scope_mismatch",
                    message="Mongo returned a record with invalid patient scope or resource integrity.",
                ))
            candidate = FHIRSearchResult("ok", fhir_patient_id=fhir_patient_id, resources=tuple(records + [record]))
            if candidate.serialized_size_bytes > self.max_result_bytes:
                return self._bound(FHIRSearchResult(
                    "truncated", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                    truncated=True, incomplete=True, error_code="result_byte_limit",
                    message="Mongo FHIR result reached its serialized byte limit.",
                ))
            records.append(record)
        truncated = len(documents) > requested
        return self._bound(FHIRSearchResult(
            "truncated" if truncated else ("ok" if records else "empty"),
            fhir_patient_id=fhir_patient_id, resources=tuple(records), truncated=truncated,
            incomplete=truncated, error_code="record_limit" if truncated else None,
            message="Mongo FHIR search reached its record limit." if truncated else None,
        ))

    async def read(
        self,
        resource_type: FHIRResourceType,
        resource_id: str,
        *,
        fhir_patient_id: str,
        authorized_fhir_patient_ids: Sequence[str],
    ) -> FHIRSearchResult:
        result = await self.search(
            resource_type, fhir_patient_id=fhir_patient_id,
            authorized_fhir_patient_ids=authorized_fhir_patient_ids,
            limit=1, resource_id=resource_id,
        )
        if result.status == "empty":
            return self._bound(FHIRSearchResult(
                "not_found", fhir_patient_id=fhir_patient_id,
                error_code="resource_not_found", message="FHIR resource was not found for this patient.",
            ))
        return result

    async def resolve_reference(
        self,
        reference: str,
        *,
        fhir_patient_id: str,
        authorized_fhir_patient_ids: Sequence[str],
    ) -> FHIRSearchResult:
        parsed = _parse_relative_reference(reference)
        if parsed is None:
            return self._bound(FHIRSearchResult(
                "invalid_request", fhir_patient_id=fhir_patient_id,
                error_code="unsafe_reference", message="Only safe relative FHIR references are supported.",
            ))
        kind, resource_id = parsed
        return await self.read(
            kind, resource_id, fhir_patient_id=fhir_patient_id,
            authorized_fhir_patient_ids=authorized_fhir_patient_ids,
        )

    def _record(self, document: dict, kind: str, patient_id: str) -> FHIRRecord | None:
        resource = document.get("resource")
        if (
            not isinstance(resource, dict) or document.get("synthetic") is not True
            or document.get("patient_id") != patient_id or document.get("resource_type") != kind
            or not isinstance(document.get("resource_id"), str)
            or resource.get("resourceType") != kind or resource.get("id") != document.get("resource_id")
        ):
            return None
        encoded = json.dumps(resource, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(encoded) > _MAX_RESOURCE_BYTES or sha256(encoded).hexdigest() != document.get("resource_sha256"):
            return None
        if kind == "Patient":
            if resource.get("id") != patient_id:
                return None
        elif kind in _SCOPED_TYPES and document.get("patient_ref_ids") != [patient_id]:
            return None
        evidence = {
            "source": "Synthea MongoDB population",
            "synthetic": "true",
            "manifest_sha256": str(document.get("manifest_sha256", "")),
            "bundle_sha256": str(document.get("bundle_sha256", "")),
            "resource_sha256": str(document.get("resource_sha256", "")),
        }
        return FHIRRecord(kind, document["resource_id"], resource, evidence)

    async def _active_manifest(self) -> str | None:
        try:
            async with asyncio.timeout(self.deadline_seconds):
                state = await self.database["population_state"].find_one(
                    {"_id": "active"}, projection={"manifest_sha256": 1}
                )
        except Exception:
            return None
        digest = state.get("manifest_sha256") if isinstance(state, dict) else None
        return digest if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest, re.ASCII) else None

    def _bound(self, result: FHIRSearchResult) -> FHIRSearchResult:
        if result.serialized_size_bytes <= self.max_result_bytes:
            return result
        records = list(result.resources)
        while records:
            records.pop()
            result = FHIRSearchResult(
                "truncated", fhir_patient_id=result.fhir_patient_id, resources=tuple(records),
                truncated=True, incomplete=True, error_code="result_byte_limit",
                message="Mongo FHIR result reached its serialized byte limit.",
            )
            if result.serialized_size_bytes <= self.max_result_bytes:
                return result
        return FHIRSearchResult("truncated", truncated=True, error_code="result_byte_limit")


def _validate_local_uri(uri: str) -> None:
    try:
        parsed = urlsplit(uri)
        hosts = parsed.netloc.rsplit("@", 1)[-1].split(",")
        host = parsed.hostname
        port = parsed.port
        query = parse_qsl(parsed.query, keep_blank_values=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Mongo URI must target the configured local instance.") from exc
    if (
        parsed.scheme != "mongodb" or not host or host.lower() not in {"localhost", "127.0.0.1", "::1"}
        or len(hosts) != 1 or query != [("authSource", "admin")]
        or parsed.fragment or parsed.path not in {"", "/"} or port not in {27017, 27018}
        or not parsed.username or not parsed.password
        or "\r" in parsed.username or "\n" in parsed.username
        or "\r" in parsed.password or "\n" in parsed.password
    ):
        raise ValueError("Mongo URI must target the local development instance with admin authentication.")


def _validate_scope(patient_id: str, authorized: Sequence[str]) -> FHIRSearchResult | None:
    if not isinstance(patient_id, str) or not _LOGICAL_ID.fullmatch(patient_id):
        return FHIRSearchResult("invalid_request", error_code="invalid_patient_id", message="A valid FHIR patient ID is required.")
    if (
        isinstance(authorized, (str, bytes, bytearray, memoryview))
        or not isinstance(authorized, Sequence)
        or len(authorized) > 10_000
    ):
        return FHIRSearchResult("invalid_request", error_code="invalid_authorized_patient_scope", message="Authorized patient IDs must be a sequence.")
    if any(not isinstance(item, str) or not _LOGICAL_ID.fullmatch(item) for item in authorized):
        return FHIRSearchResult("invalid_request", error_code="invalid_authorized_patient_scope", message="Authorized patient IDs are invalid.")
    if patient_id not in authorized:
        return FHIRSearchResult("forbidden", error_code="patient_scope_denied", message="FHIR patient is outside the authorized scope.")
    return None


def _with_patient(result: FHIRSearchResult, patient_id: str) -> FHIRSearchResult:
    return FHIRSearchResult(
        result.status, fhir_patient_id=patient_id,
        canonical_patient_id=result.canonical_patient_id, resources=result.resources,
        truncated=result.truncated, error_code=result.error_code, message=result.message,
        incomplete=result.incomplete, operation_outcome=result.operation_outcome,
    )

"""Read-only backend contract for the accepted synthetic FHIR records.

This module is intentionally standalone. The application and shared service
continue to use their existing SQLite workflows; this adapter is a first step
toward a portable FHIR backend contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from collections.abc import Sequence
from typing import Literal, Protocol, TypeAlias


FHIRResourceType: TypeAlias = Literal[
    "Patient",
    "Observation",
    "Condition",
    "MedicationRequest",
    "Encounter",
    "AllergyIntolerance",
    "DocumentReference",
]

FHIR_RESOURCE_TYPES: tuple[FHIRResourceType, ...] = (
    "Patient",
    "Observation",
    "Condition",
    "MedicationRequest",
    "Encounter",
    "AllergyIntolerance",
    "DocumentReference",
)

FHIRSearchStatus: TypeAlias = Literal[
    "ok",
    "empty",
    "truncated",
    "partial",
    "forbidden",
    "unauthorized",
    "not_found",
    "rate_limited",
    "server_error",
    "timeout",
    "network_error",
    "http_error",
    "redirect_blocked",
    "operation_outcome",
    "unknown_patient",
    "ambiguous_patient",
    "unsupported_resource",
    "unsupported_parameter",
    "invalid_request",
    "malformed",
    "unavailable",
]

_PATIENT_ID = re.compile(r"^[A-Za-z0-9.-]{1,64}$", re.ASCII)


@dataclass(frozen=True)
class FHIRSearchParameter:
    """A FHIR server-advertised search parameter and search type."""

    name: str
    type: str


@dataclass(frozen=True)
class FHIRResourceCapability:
    """Supported interactions for one FHIR resource type."""

    resource_type: FHIRResourceType
    interactions: tuple[str, ...]
    search_parameters: tuple[FHIRSearchParameter, ...] = ()


@dataclass(frozen=True)
class FHIRCapabilities:
    """FHIR version and resource types available through a backend."""

    fhir_version: str | None
    resources: tuple[FHIRResourceCapability, ...]
    status: FHIRSearchStatus = "ok"
    error_code: str | None = None
    message: str | None = None
    operation_outcome: dict | None = None


@dataclass(frozen=True)
class FHIRRecord:
    """An original FHIR resource paired with accepted source evidence."""

    resource_type: FHIRResourceType
    resource_id: str
    resource: dict
    evidence: dict[str, str]


@dataclass(frozen=True)
class FHIRSearchResult:
    """Bounded patient-scoped search result with an explicit completion state."""

    status: FHIRSearchStatus
    fhir_patient_id: str | None = None
    canonical_patient_id: str | None = None
    resources: tuple[FHIRRecord, ...] = ()
    truncated: bool = False
    error_code: str | None = None
    message: str | None = None
    incomplete: bool = False
    operation_outcome: dict | None = None

    def to_dict(self) -> dict:
        """Return the complete serialized response shape used for byte bounds."""
        return {
            "status": self.status,
            "fhir_patient_id": self.fhir_patient_id,
            "canonical_patient_id": self.canonical_patient_id,
            "resources": [
                {
                    "resource_type": record.resource_type,
                    "resource_id": record.resource_id,
                    "resource": record.resource,
                    "evidence": record.evidence,
                }
                for record in self.resources
            ],
            "truncated": self.truncated,
            "error_code": self.error_code,
            "message": self.message,
            "incomplete": self.incomplete,
            "operation_outcome": self.operation_outcome,
        }

    def to_json(self) -> str:
        """Serialize the complete response deterministically and compactly."""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @property
    def serialized_size_bytes(self) -> int:
        return len(self.to_json().encode("utf-8"))


class FHIRBackend(Protocol):
    """Common read-only contract implemented by SQLite and remote FHIR backends."""

    async def capabilities(self) -> FHIRCapabilities:
        """Report the R4 version and supported resource interactions."""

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
    ) -> FHIRSearchResult:
        """Search within one explicitly authorized FHIR logical patient ID."""

    async def read(
        self,
        resource_type: FHIRResourceType,
        resource_id: str,
        *,
        fhir_patient_id: str,
        authorized_fhir_patient_ids: Sequence[str],
    ) -> FHIRSearchResult:
        """Read one resource only when it belongs to the authorized patient."""

    async def resolve_reference(
        self,
        reference: str,
        *,
        fhir_patient_id: str,
        authorized_fhir_patient_ids: Sequence[str],
    ) -> FHIRSearchResult:
        """Resolve one safe relative FHIR reference within the patient scope."""


class SQLiteFHIRBackend:
    """Read accepted FHIR_DEMO versions from SQLite without schema mutation."""

    SOURCE_SYSTEM = "FHIR_DEMO"
    FHIR_VERSION = "4.0.1"
    MAX_RECORDS = 100
    MIN_RESULT_BYTES = 256
    MAX_RESULT_BYTES = 1_000_000
    MAX_SQLITE_VM_STEPS = 2_000_000

    def __init__(
        self,
        database_path: str | Path,
        *,
        max_records: int = MAX_RECORDS,
        max_result_bytes: int = MAX_RESULT_BYTES,
        max_sqlite_vm_steps: int = MAX_SQLITE_VM_STEPS,
    ) -> None:
        if not isinstance(max_records, int) or isinstance(max_records, bool) or not 1 <= max_records <= self.MAX_RECORDS:
            raise ValueError(f"max_records must be between 1 and {self.MAX_RECORDS}.")
        if (
            not isinstance(max_result_bytes, int)
            or isinstance(max_result_bytes, bool)
            or not self.MIN_RESULT_BYTES <= max_result_bytes <= self.MAX_RESULT_BYTES
        ):
            raise ValueError(
                f"max_result_bytes must be between {self.MIN_RESULT_BYTES} and {self.MAX_RESULT_BYTES}."
            )
        if (
            not isinstance(max_sqlite_vm_steps, int)
            or isinstance(max_sqlite_vm_steps, bool)
            or not 1_000 <= max_sqlite_vm_steps <= self.MAX_SQLITE_VM_STEPS
        ):
            raise ValueError(f"max_sqlite_vm_steps must be between 1000 and {self.MAX_SQLITE_VM_STEPS}.")
        self.database_path = Path(database_path).expanduser()
        self.max_records = max_records
        self.max_result_bytes = max_result_bytes
        self.max_sqlite_vm_steps = max_sqlite_vm_steps

    def _open_readonly(self) -> sqlite3.Connection:
        """Open an existing database in read-only mode; never initialize it."""
        if not self.database_path.is_file():
            raise FileNotFoundError("FHIR SQLite database is unavailable.")
        uri = self.database_path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    def _fetch_payload(self, connection: sqlite3.Connection, evidence_id: str) -> str | None:
        """Fetch one byte-checked payload on the active read transaction."""
        row = connection.execute(
            "SELECT payload_json FROM source_record_versions WHERE evidence_id=?",
            (evidence_id,),
        ).fetchone()
        return row["payload_json"] if row is not None else None

    async def capabilities(self) -> FHIRCapabilities:
        """List supported FHIR resource types present in the accepted store."""
        try:
            with closing(self._open_readonly()) as connection:
                rows = connection.execute(
                    """SELECT DISTINCT resource_type
                       FROM source_record_versions
                       WHERE source_system=?
                       ORDER BY resource_type""",
                    (self.SOURCE_SYSTEM,),
                ).fetchall()
        except (OSError, sqlite3.Error):
            return FHIRCapabilities(
                None, (), status="unavailable", error_code="sqlite_unavailable",
                message="FHIR SQLite data is unavailable or uninitialized.",
            )
        else:
            available = {row[0] for row in rows}
        resources = tuple(
            FHIRResourceCapability(
                kind,
                ("read", "search-type"),
                (
                    FHIRSearchParameter("_id", "token"),
                ) if kind == "Patient" else (
                    FHIRSearchParameter("subject" if kind == "DocumentReference" else "patient", "reference"),
                    FHIRSearchParameter("_id", "token"),
                ),
            )
            for kind in FHIR_RESOURCE_TYPES if kind in available
        )
        return FHIRCapabilities(self.FHIR_VERSION, resources)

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
    ) -> FHIRSearchResult:
        """Return latest accepted resources for one authorized logical patient.

        Authorization is checked before opening the database. A logical FHIR
        patient ID must also resolve to exactly one canonical local patient via
        the explicit ``identity_candidates`` mapping.
        """
        if resource_type not in FHIR_RESOURCE_TYPES:
            return self._bounded_result(FHIRSearchResult(
                "unsupported_resource", fhir_patient_id=fhir_patient_id,
                error_code="unsupported_resource", message="FHIR resource type is not supported.",
            ))
        if date_from is not None or date_to is not None or code is not None:
            return self._bounded_result(FHIRSearchResult(
                "unsupported_parameter", error_code="unsupported_search_parameter",
                message="This SQLite adapter does not implement date or code filters.",
            ))
        if resource_id is not None and (
            not isinstance(resource_id, str) or not _PATIENT_ID.fullmatch(resource_id)
        ):
            return self._bounded_result(FHIRSearchResult(
                "invalid_request", error_code="invalid_resource_id",
                message="A valid FHIR logical resource ID is required.",
            ))
        if not isinstance(fhir_patient_id, str) or not _PATIENT_ID.fullmatch(fhir_patient_id):
            return self._bounded_result(FHIRSearchResult(
                "invalid_request", error_code="invalid_patient_id",
                message="A valid FHIR logical patient ID is required.",
            ))
        if (
            isinstance(authorized_fhir_patient_ids, (str, bytes, bytearray, memoryview))
            or not isinstance(authorized_fhir_patient_ids, Sequence)
        ):
            return self._bounded_result(FHIRSearchResult(
                "invalid_request", fhir_patient_id=fhir_patient_id,
                error_code="invalid_authorized_patient_scope",
                message="Authorized FHIR patient IDs must be a sequence of valid logical IDs.",
            ))
        authorized_ids = tuple(authorized_fhir_patient_ids)
        if any(not isinstance(value, str) or not _PATIENT_ID.fullmatch(value) for value in authorized_ids):
            return self._bounded_result(FHIRSearchResult(
                "invalid_request", fhir_patient_id=fhir_patient_id,
                error_code="invalid_authorized_patient_scope",
                message="Authorized FHIR patient IDs must be a sequence of valid logical IDs.",
            ))
        if fhir_patient_id not in authorized_ids:
            return self._bounded_result(FHIRSearchResult(
                "forbidden", fhir_patient_id=fhir_patient_id, error_code="patient_scope_denied",
                message="The requested FHIR patient is outside the authorized scope.",
            ))
        if limit is None:
            requested_limit = self.max_records
        elif not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            return self._bounded_result(FHIRSearchResult(
                "invalid_request", fhir_patient_id=fhir_patient_id, error_code="invalid_limit",
                message="limit must be a positive integer.",
            ))
        else:
            requested_limit = min(limit, self.max_records)

        try:
            with closing(self._open_readonly()) as connection:
                connection.execute("BEGIN")
                return self._search_snapshot(
                    connection, resource_type, fhir_patient_id, requested_limit, resource_id
                )
        except (OSError, sqlite3.Error):
            return self._bounded_result(FHIRSearchResult(
                "unavailable", fhir_patient_id=fhir_patient_id,
                error_code="sqlite_unavailable", message="FHIR SQLite data is unavailable.",
            ))

    def _search_snapshot(
        self,
        connection: sqlite3.Connection,
        resource_type: FHIRResourceType,
        fhir_patient_id: str,
        requested_limit: int,
        resource_id: str | None = None,
    ) -> FHIRSearchResult:
        """Resolve, select, and load results in one bounded read transaction."""
        try:
            candidates = connection.execute(
                """SELECT patient_id FROM identity_candidates
                   WHERE source_system=? AND external_patient_id=?
                   ORDER BY patient_id LIMIT 2""",
                (self.SOURCE_SYSTEM, fhir_patient_id),
            ).fetchall()
            if not candidates:
                return self._bounded_result(FHIRSearchResult(
                    "unknown_patient", fhir_patient_id=fhir_patient_id,
                    error_code="unknown_fhir_patient", message="FHIR patient ID has no explicit identity mapping.",
                ))
            canonical_ids = {row["patient_id"] for row in candidates}
            if len(canonical_ids) != 1:
                return self._bounded_result(FHIRSearchResult(
                    "ambiguous_patient", fhir_patient_id=fhir_patient_id,
                    error_code="ambiguous_fhir_patient", message="FHIR patient ID maps to multiple local patients.",
                ))
            canonical_patient_id = next(iter(canonical_ids))
            query_steps = 0
            query_budget_exceeded = False

            def enforce_query_budget() -> int:
                nonlocal query_steps, query_budget_exceeded
                query_steps += 1_000
                if query_steps > self.max_sqlite_vm_steps:
                    query_budget_exceeded = True
                    return 1
                return 0

            connection.set_progress_handler(enforce_query_budget, 1_000)
            rows = connection.execute(
                """SELECT current.evidence_id, current.resource_type, current.source_record_id,
                          current.source_version, current.payload_hash, current.raw_patient_id,
                          current.ingested_at,
                          length(CAST(current.payload_json AS BLOB)) AS payload_size
                   FROM source_record_versions AS current
                   WHERE current.source_system=? AND current.patient_id=?
                     AND current.resource_type=? AND current.raw_patient_id=?
                     AND (? IS NULL OR current.source_record_id=?)
                     AND NOT EXISTS (
                       SELECT 1 FROM source_record_versions AS successor
                       WHERE successor.source_system=current.source_system
                         AND successor.resource_type=current.resource_type
                         AND successor.source_record_id=current.source_record_id
                         AND successor.supersedes_evidence_id=current.evidence_id
                     )
                   ORDER BY current.ingested_at DESC,
                            current.source_record_id DESC,
                            current.evidence_id DESC
                   LIMIT ?""",
                (
                    self.SOURCE_SYSTEM,
                    canonical_patient_id,
                    resource_type,
                    fhir_patient_id,
                    resource_id,
                    resource_id,
                    requested_limit + 1,
                ),
            ).fetchall()
        except sqlite3.Error:
            if locals().get("query_budget_exceeded", False):
                return self._bounded_result(FHIRSearchResult(
                    "unavailable", fhir_patient_id=fhir_patient_id,
                    canonical_patient_id=locals().get("canonical_patient_id"),
                    error_code="sqlite_work_limit", message="FHIR search exceeded its database work bound.",
                ))
            return self._bounded_result(FHIRSearchResult(
                "unavailable", fhir_patient_id=fhir_patient_id,
                error_code="sqlite_unavailable", message="FHIR SQLite data is unavailable.",
            ))
        if query_budget_exceeded:
            return self._bounded_result(FHIRSearchResult(
                "unavailable", fhir_patient_id=fhir_patient_id,
                canonical_patient_id=canonical_patient_id,
                error_code="sqlite_work_limit", message="FHIR search exceeded its database work bound.",
            ))

        results: list[FHIRRecord] = []
        truncated = False
        for row in rows:
            if len(results) >= requested_limit or len(results) >= self.max_records:
                truncated = True
                break
            if row["payload_size"] > self.max_result_bytes:
                truncated = True
                break
            try:
                payload_json = self._fetch_payload(connection, row["evidence_id"])
            except sqlite3.Error:
                return self._bounded_result(FHIRSearchResult(
                    "unavailable", fhir_patient_id=fhir_patient_id,
                    canonical_patient_id=canonical_patient_id, resources=tuple(results),
                    truncated=bool(results),
                    error_code="sqlite_work_limit" if query_budget_exceeded else "sqlite_unavailable",
                    message=(
                        "FHIR search exceeded its database work bound."
                        if query_budget_exceeded else "FHIR SQLite data is unavailable."
                    ),
                ))
            if payload_json is None:
                return self._bounded_result(FHIRSearchResult(
                    "malformed", fhir_patient_id=fhir_patient_id,
                    canonical_patient_id=canonical_patient_id, resources=tuple(results),
                    truncated=bool(results), error_code="accepted_resource_missing",
                    message="An accepted FHIR payload is unavailable.",
                ))
            if len(payload_json.encode("utf-8")) > self.max_result_bytes:
                truncated = True
                break
            try:
                resource = json.loads(payload_json)
            except (TypeError, json.JSONDecodeError):
                return self._bounded_result(FHIRSearchResult(
                    "malformed", fhir_patient_id=fhir_patient_id,
                    canonical_patient_id=canonical_patient_id, resources=tuple(results),
                    truncated=bool(results), error_code="malformed_accepted_resource",
                    message="An accepted FHIR payload could not be decoded.",
                ))
            if (
                not isinstance(resource, dict)
                or resource.get("resourceType") != resource_type
                or resource.get("id") != row["source_record_id"]
            ):
                return self._bounded_result(FHIRSearchResult(
                    "malformed", fhir_patient_id=fhir_patient_id,
                    canonical_patient_id=canonical_patient_id, resources=tuple(results),
                    truncated=bool(results), error_code="malformed_accepted_resource",
                    message="An accepted FHIR payload does not match its stored resource identity.",
                ))
            canonical_payload = json.dumps(
                resource, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            if sha256(canonical_payload.encode("utf-8")).hexdigest() != row["payload_hash"]:
                return self._bounded_result(FHIRSearchResult(
                    "malformed", fhir_patient_id=fhir_patient_id,
                    canonical_patient_id=canonical_patient_id, resources=tuple(results),
                    truncated=bool(results), error_code="payload_hash_mismatch",
                    message="An accepted FHIR payload does not match its canonical evidence hash.",
                ))
            if not _resource_matches_patient(resource, resource_type, fhir_patient_id):
                return self._bounded_result(FHIRSearchResult(
                    "malformed", fhir_patient_id=fhir_patient_id,
                    canonical_patient_id=canonical_patient_id, resources=tuple(results),
                    truncated=bool(results), error_code="patient_identity_mismatch",
                    message="An accepted FHIR resource does not identify the requested patient.",
                ))
            evidence = {
                "evidence_id": row["evidence_id"],
                "source_system": self.SOURCE_SYSTEM,
                "source_record_id": row["source_record_id"],
                "source_version": row["source_version"],
                "payload_hash": row["payload_hash"],
            }
            record = FHIRRecord(resource_type, row["source_record_id"], resource, evidence)
            candidate = FHIRSearchResult(
                "ok", fhir_patient_id, canonical_patient_id, tuple(results + [record])
            )
            if candidate.serialized_size_bytes > self.max_result_bytes:
                truncated = True
                break
            results.append(record)

        if len(rows) > requested_limit and len(results) >= requested_limit:
            truncated = True
        status: FHIRSearchStatus = "truncated" if truncated else ("ok" if results else "empty")
        return self._bounded_result(FHIRSearchResult(
            status=status,
            fhir_patient_id=fhir_patient_id,
            canonical_patient_id=canonical_patient_id,
            resources=tuple(results),
            truncated=truncated,
            error_code="result_limit" if truncated else None,
            message="FHIR results were truncated at the configured bound." if truncated else None,
        ))

    async def read(
        self,
        resource_type: FHIRResourceType,
        resource_id: str,
        *,
        fhir_patient_id: str,
        authorized_fhir_patient_ids: Sequence[str],
    ) -> FHIRSearchResult:
        if resource_type not in FHIR_RESOURCE_TYPES:
            return self._bounded_result(FHIRSearchResult(
                "unsupported_resource", fhir_patient_id=fhir_patient_id,
                error_code="unsupported_resource", message="FHIR resource type is not supported.",
            ))
        if not isinstance(resource_id, str) or not _PATIENT_ID.fullmatch(resource_id):
            return self._bounded_result(FHIRSearchResult(
                "invalid_request", fhir_patient_id=fhir_patient_id,
                error_code="invalid_resource_id", message="A valid FHIR logical resource ID is required.",
            ))
        result = await self.search(
            resource_type,
            fhir_patient_id=fhir_patient_id,
            authorized_fhir_patient_ids=authorized_fhir_patient_ids,
            limit=1,
            resource_id=resource_id,
        )
        if result.status == "empty":
            return self._bounded_result(FHIRSearchResult(
                "not_found", fhir_patient_id=fhir_patient_id,
                error_code="resource_not_found", message="Resource was not found for the requested patient.",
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
            return self._bounded_result(FHIRSearchResult(
                "invalid_request", fhir_patient_id=fhir_patient_id,
                error_code="unsafe_reference", message="Only safe relative FHIR references are supported.",
            ))
        resource_type, resource_id = parsed
        if resource_type not in FHIR_RESOURCE_TYPES:
            return self._bounded_result(FHIRSearchResult(
                "unsupported_resource", fhir_patient_id=fhir_patient_id,
                error_code="unsupported_resource", message="FHIR resource type is not supported.",
            ))
        return await self.read(
            resource_type, resource_id,
            fhir_patient_id=fhir_patient_id,
            authorized_fhir_patient_ids=authorized_fhir_patient_ids,
        )

    def _bounded_result(self, result: FHIRSearchResult) -> FHIRSearchResult:
        """Ensure the complete response envelope and resources fit the byte cap."""
        if result.serialized_size_bytes <= self.max_result_bytes:
            return result
        resources = list(result.resources)
        while resources:
            resources.pop()
            result = FHIRSearchResult(
                status=result.status if result.status not in ("ok", "empty") else "truncated",
                fhir_patient_id=result.fhir_patient_id,
                canonical_patient_id=result.canonical_patient_id,
                resources=tuple(resources),
                truncated=True,
                error_code=result.error_code or "result_limit",
                message=result.message or "FHIR results were truncated at the configured bound.",
            )
            if result.serialized_size_bytes <= self.max_result_bytes:
                return result
        minimal = FHIRSearchResult(
            "truncated", truncated=True, error_code="result_limit"
        )
        return minimal


def _resource_matches_patient(resource: dict, resource_type: str, fhir_patient_id: str) -> bool:
    if resource_type == "Patient":
        return resource.get("id") == fhir_patient_id
    references = []
    for key in ("subject", "patient"):
        value = resource.get(key)
        if isinstance(value, dict) and isinstance(value.get("reference"), str):
            references.append(value["reference"])
    return bool(references) and all(reference == f"Patient/{fhir_patient_id}" for reference in references)


_RESOURCE_ID = re.compile(r"^[A-Za-z0-9.-]{1,64}$", re.ASCII)


def _parse_relative_reference(reference: str) -> tuple[str, str] | None:
    if not isinstance(reference, str) or len(reference) > 160:
        return None
    parts = reference.split("/")
    if len(parts) != 2 or parts[0] not in FHIR_RESOURCE_TYPES or not _RESOURCE_ID.fullmatch(parts[1]):
        return None
    return parts[0], parts[1]

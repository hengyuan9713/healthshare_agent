"""Bounded, read-only HTTP client for FHIR R4 servers.

The adapter discovers server support from ``CapabilityStatement`` and never
selects a resource interaction or search parameter by assumption. It is not
wired into the Streamlit/service runtime in this milestone.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
import ipaddress
import json
import inspect
import re
from collections.abc import Callable, Sequence
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit

import httpx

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


TokenProvider = Callable[[], str | None]
_LOGICAL_ID = re.compile(r"^[A-Za-z0-9.-]{1,64}$", re.ASCII)
_CODE = re.compile(r"^[A-Za-z0-9.-]{1,64}$", re.ASCII)
_SYSTEM = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]{0,30}:[A-Za-z0-9:/._-]{1,120}$", re.ASCII)
_RESIDUAL_PATH_ESCAPE = re.compile(r"%[0-9A-Fa-f]{2}")

_DATE_PARAMETER = {
    "Observation": "date",
    "Condition": "onset-date",
    "MedicationRequest": "authoredon",
    "Encounter": "date",
    "AllergyIntolerance": "date",
    "DocumentReference": "date",
}
_CODE_PARAMETER = {
    "Observation": "code",
    "Condition": "code",
    "MedicationRequest": "medication",
    "Encounter": "type",
    "AllergyIntolerance": "code",
    "DocumentReference": "type",
}


@dataclass(frozen=True)
class _HTTPResponse:
    url: str
    status_code: int | None = None
    headers: dict[str, str] | None = None
    data: dict | None = None
    body_size: int = 0
    error: FHIRSearchResult | None = None


class HTTPFHIRBackend:
    """Patient-scoped FHIR R4 search/read adapter over HTTPX."""

    FHIR_VERSION = "4.0.1"
    MAX_PAGES = 20
    MAX_RECORDS = 100
    MAX_RESPONSE_BYTES = 512_000
    MAX_TOTAL_RESPONSE_BYTES = 2_000_000
    MIN_RESULT_BYTES = 256
    MAX_RESULT_BYTES = 1_000_000
    MAX_DEADLINE_SECONDS = 60.0

    def __init__(
        self,
        base_url: str,
        *,
        token_provider: TokenProvider | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        request_timeout_seconds: float = 5.0,
        deadline_seconds: float = 20.0,
        max_pages: int = 5,
        max_records: int = 100,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        max_total_response_bytes: int = MAX_TOTAL_RESPONSE_BYTES,
        max_result_bytes: int = MAX_RESULT_BYTES,
    ) -> None:
        self.base_url, self._origin, self._base_path = _validate_base_url(base_url)
        if not callable(token_provider) and token_provider is not None:
            raise ValueError("token_provider must be callable.")
        self.token_provider = token_provider
        self.client = client
        self.transport = transport
        if request_timeout_seconds <= 0 or request_timeout_seconds > self.MAX_DEADLINE_SECONDS:
            raise ValueError("request_timeout_seconds is outside the supported bound.")
        if deadline_seconds <= 0 or deadline_seconds > self.MAX_DEADLINE_SECONDS:
            raise ValueError(f"deadline_seconds must be between 0 and {self.MAX_DEADLINE_SECONDS}.")
        if not isinstance(max_pages, int) or isinstance(max_pages, bool) or not 1 <= max_pages <= self.MAX_PAGES:
            raise ValueError(f"max_pages must be between 1 and {self.MAX_PAGES}.")
        if not isinstance(max_records, int) or isinstance(max_records, bool) or not 1 <= max_records <= self.MAX_RECORDS:
            raise ValueError(f"max_records must be between 1 and {self.MAX_RECORDS}.")
        if not isinstance(max_response_bytes, int) or isinstance(max_response_bytes, bool) or not 1 <= max_response_bytes <= self.MAX_RESPONSE_BYTES:
            raise ValueError(f"max_response_bytes must be between 1 and {self.MAX_RESPONSE_BYTES}.")
        if (
            not isinstance(max_total_response_bytes, int)
            or isinstance(max_total_response_bytes, bool)
            or not max_response_bytes <= max_total_response_bytes <= self.MAX_TOTAL_RESPONSE_BYTES
        ):
            raise ValueError("max_total_response_bytes is outside the supported bound.")
        if not self.MIN_RESULT_BYTES <= max_result_bytes <= self.MAX_RESULT_BYTES:
            raise ValueError(f"max_result_bytes must be between {self.MIN_RESULT_BYTES} and {self.MAX_RESULT_BYTES}.")
        self.request_timeout_seconds = float(request_timeout_seconds)
        self.deadline_seconds = float(deadline_seconds)
        self.max_pages = max_pages
        self.max_records = max_records
        self.max_response_bytes = max_response_bytes
        self.max_total_response_bytes = max_total_response_bytes
        self.max_result_bytes = max_result_bytes

    @asynccontextmanager
    async def _client_scope(self):
        if self.client is not None:
            yield self.client
            return
        async with httpx.AsyncClient(
            transport=self.transport,
            follow_redirects=False,
            timeout=httpx.Timeout(self.request_timeout_seconds),
        ) as client:
            yield client

    def _url_allowed(self, url: str) -> bool:
        try:
            parsed = urlsplit(url)
            origin = _url_origin(parsed)
        except (ValueError, TypeError):
            return False
        if (
            origin != self._origin
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
        ):
            return False
        decoded_path = unquote(parsed.path)
        if (
            _RESIDUAL_PATH_ESCAPE.search(decoded_path)
            or "\\" in decoded_path
            or any(part in (".", "..") for part in decoded_path.split("/"))
        ):
            return False
        if self._base_path:
            return decoded_path == self._base_path or decoded_path.startswith(self._base_path + "/")
        return decoded_path.startswith("/")

    def _endpoint(self, suffix: str) -> str:
        return f"{self.base_url.rstrip('/')}/{suffix.lstrip('/')}"

    async def _auth_headers(self, url: str) -> tuple[dict[str, str] | None, FHIRSearchResult | None]:
        if not self._url_allowed(url):
            return None, FHIRSearchResult(
                "invalid_request", error_code="unsafe_server_url",
                message="FHIR request URL is outside the configured server base.",
            )
        headers = {"Accept": "application/fhir+json, application/json"}
        if self.token_provider is None:
            return headers, None
        try:
            token = self.token_provider()
            if inspect.isawaitable(token):
                token = await token
        except Exception:
            return None, FHIRSearchResult(
                "unauthorized", error_code="token_provider_failed",
                message="FHIR authorization could not be obtained.",
            )
        if token is None or token == "":
            return headers, None
        if not isinstance(token, str) or len(token) > 4096 or any(ch in token for ch in "\r\n"):
            return None, FHIRSearchResult(
                "unauthorized", error_code="invalid_token_provider_value",
                message="FHIR authorization could not be obtained.",
            )
        headers["Authorization"] = f"Bearer {token}"
        return headers, None

    async def _request_json(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        params: Sequence[tuple[str, str]] = (),
        fhir_patient_id: str | None = None,
    ) -> _HTTPResponse:
        headers, auth_error = await self._auth_headers(url)
        if auth_error is not None:
            return _HTTPResponse(url, error=_with_patient(auth_error, fhir_patient_id))
        request_params = {"params": list(params)} if params else {}
        try:
            async with asyncio.timeout(self.request_timeout_seconds):
                async with client.stream(
                    "GET", url, headers=headers,
                    follow_redirects=False,
                    timeout=httpx.Timeout(self.request_timeout_seconds),
                    **request_params,
                ) as response:
                    body = bytearray()
                    response_too_large = False
                    diagnostic_limit = self.max_response_bytes + 4_096
                    async for chunk in response.aiter_bytes():
                        if len(body) + len(chunk) > self.max_response_bytes:
                            response_too_large = True
                        remaining = diagnostic_limit - len(body)
                        if remaining > 0:
                            body.extend(chunk[:remaining])
                        if len(body) >= diagnostic_limit:
                            break
                    response_url = str(response.request.url)
                    status_code = int(response.status_code)
                    response_headers = dict(response.headers)
        except (TimeoutError, httpx.TimeoutException):
            return _HTTPResponse(url, error=FHIRSearchResult(
                "timeout", fhir_patient_id=fhir_patient_id,
                error_code="request_timeout", message="FHIR server request timed out.",
            ))
        except httpx.RequestError:
            return _HTTPResponse(url, error=FHIRSearchResult(
                "network_error", fhir_patient_id=fhir_patient_id,
                error_code="request_failed", message="FHIR server could not be reached.",
            ))
        body_size = len(body)
        if response_too_large:
            oversized_outcome = _is_operation_outcome_prefix(bytes(body))
            if 300 <= status_code < 400:
                error = FHIRSearchResult(
                    "redirect_blocked", fhir_patient_id=fhir_patient_id,
                    error_code="redirect_blocked", message="FHIR server redirects are disabled.",
                )
            elif oversized_outcome and 200 <= status_code < 300:
                error = FHIRSearchResult(
                    "operation_outcome", fhir_patient_id=fhir_patient_id,
                    error_code="operation_outcome_byte_limit",
                    message="FHIR server returned an oversized OperationOutcome; body omitted.",
                )
            elif oversized_outcome:
                error = _http_error(
                    status_code, {"resourceType": "OperationOutcome"}, fhir_patient_id
                )
            elif not 200 <= status_code < 300:
                error = _http_error(status_code, None, fhir_patient_id)
            else:
                error = FHIRSearchResult(
                    "truncated", fhir_patient_id=fhir_patient_id,
                    truncated=True, incomplete=True,
                    error_code="response_byte_limit",
                    message="FHIR server response exceeded the configured byte limit.",
                )
            return _HTTPResponse(response_url, status_code, response_headers, body_size=body_size, error=error)
        data: dict | None = None
        if body:
            try:
                parsed_data = json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed_data = None
            if isinstance(parsed_data, dict):
                data = parsed_data

        if 300 <= status_code < 400:
            error = FHIRSearchResult(
                "redirect_blocked", fhir_patient_id=fhir_patient_id,
                error_code="redirect_blocked", message="FHIR server redirects are disabled.",
            )
            return _HTTPResponse(response_url, status_code, response_headers, data, body_size, error)
        if not 200 <= status_code < 300:
            return _HTTPResponse(
                response_url, status_code, response_headers, data, body_size,
                _http_error(status_code, data, fhir_patient_id),
            )
        if data is None:
            return _HTTPResponse(response_url, status_code, response_headers, None, body_size, FHIRSearchResult(
                "malformed", fhir_patient_id=fhir_patient_id,
                error_code="invalid_json", message="FHIR server returned invalid JSON.",
            ))
        if data.get("resourceType") == "OperationOutcome":
            return _HTTPResponse(
                response_url, status_code, response_headers, data, body_size,
                FHIRSearchResult(
                    "operation_outcome", fhir_patient_id=fhir_patient_id,
                    error_code="operation_outcome", message="FHIR server returned an OperationOutcome.",
                    operation_outcome=data,
                ),
            )
        return _HTTPResponse(response_url, status_code, response_headers, data, body_size)

    async def _discover(
        self, client: httpx.AsyncClient
    ) -> tuple[FHIRCapabilities | None, FHIRSearchResult | None, int]:
        response = await self._request_json(client, self._endpoint("metadata"))
        if response.error is not None:
            return None, response.error, response.body_size
        statement = response.data
        if not isinstance(statement, dict) or statement.get("resourceType") != "CapabilityStatement":
            return None, FHIRSearchResult(
                "malformed", error_code="invalid_capability_statement",
                message="FHIR metadata did not contain a CapabilityStatement.",
            ), response.body_size
        version = statement.get("fhirVersion")
        if version != self.FHIR_VERSION:
            return FHIRCapabilities(
                version if isinstance(version, str) else None, (),
                status="unsupported_resource", error_code="unsupported_fhir_version",
                message="FHIR server must advertise FHIR R4 version 4.0.1.",
            ), None, response.body_size
        rests = statement.get("rest")
        if not isinstance(rests, list):
            return None, FHIRSearchResult(
                "malformed", error_code="invalid_capability_statement",
                message="CapabilityStatement.rest is missing or malformed.",
            ), response.body_size
        by_type: dict[str, tuple[set[str], dict[tuple[str, str], FHIRSearchParameter]]] = {}
        for rest in rests:
            if not isinstance(rest, dict) or rest.get("mode") != "server":
                continue
            resources = rest.get("resource")
            if not isinstance(resources, list):
                continue
            for resource in resources:
                if not isinstance(resource, dict):
                    continue
                resource_type = resource.get("type")
                if resource_type not in FHIR_RESOURCE_TYPES:
                    continue
                interactions, search_parameters = by_type.setdefault(resource_type, (set(), {}))
                for interaction in resource.get("interaction") or []:
                    if isinstance(interaction, dict) and isinstance(interaction.get("code"), str):
                        interactions.add(interaction["code"])
                for param in resource.get("searchParam") or []:
                    if (
                        isinstance(param, dict)
                        and isinstance(param.get("name"), str)
                        and isinstance(param.get("type"), str)
                    ):
                        item = FHIRSearchParameter(param["name"], param["type"])
                        search_parameters[(item.name, item.type)] = item
        capabilities = FHIRCapabilities(
            self.FHIR_VERSION,
            tuple(
                FHIRResourceCapability(
                    kind,
                    tuple(sorted(by_type[kind][0])),
                    tuple(sorted(by_type[kind][1].values(), key=lambda item: (item.name, item.type))),
                )
                for kind in FHIR_RESOURCE_TYPES if kind in by_type
            ),
        )
        return capabilities, None, response.body_size

    async def capabilities(self) -> FHIRCapabilities:
        try:
            async with asyncio.timeout(self.deadline_seconds):
                async with self._client_scope() as client:
                    capabilities, error, _metadata_bytes = await self._discover(client)
        except TimeoutError:
            return FHIRCapabilities(
                None, (), status="timeout", error_code="request_deadline",
                message="FHIR capability discovery exceeded its deadline.",
            )
        if error is not None:
            return FHIRCapabilities(
                None, (), status=error.status, error_code=error.error_code,
                message=error.message, operation_outcome=error.operation_outcome,
            )
        assert capabilities is not None
        return capabilities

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
        scope_error = _validate_patient_scope(fhir_patient_id, authorized_fhir_patient_ids)
        if scope_error is not None:
            return _bound_result(_with_patient(scope_error, fhir_patient_id), self.max_result_bytes)
        if resource_type not in FHIR_RESOURCE_TYPES:
            return _bound_result(FHIRSearchResult(
                "unsupported_resource", fhir_patient_id=fhir_patient_id,
                error_code="unsupported_resource", message="FHIR resource type is not supported.",
            ), self.max_result_bytes)
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
            return _bound_result(FHIRSearchResult(
                "invalid_request", fhir_patient_id=fhir_patient_id,
                error_code="invalid_limit", message="limit must be a positive integer.",
            ), self.max_result_bytes)
        requested_limit = self.max_records if limit is None else min(limit, self.max_records)
        if resource_id is not None and (not isinstance(resource_id, str) or not _LOGICAL_ID.fullmatch(resource_id)):
            return _bound_result(FHIRSearchResult(
                "invalid_request", fhir_patient_id=fhir_patient_id,
                error_code="invalid_resource_id", message="A valid FHIR logical resource ID is required.",
            ), self.max_result_bytes)
        filter_error = _validate_filters(date_from, date_to, code)
        if filter_error is not None:
            return _bound_result(_with_patient(filter_error, fhir_patient_id), self.max_result_bytes)
        try:
            async with asyncio.timeout(self.deadline_seconds):
                async with self._client_scope() as client:
                    capabilities, error, metadata_bytes = await self._discover(client)
                    if error is not None:
                        return _bound_result(_with_patient(error, fhir_patient_id), self.max_result_bytes)
                    assert capabilities is not None
                    if capabilities.status != "ok":
                        return _bound_result(FHIRSearchResult(
                            capabilities.status, fhir_patient_id=fhir_patient_id,
                            error_code=capabilities.error_code, message=capabilities.message,
                        ), self.max_result_bytes)
                    resource_cap = _resource_capability(capabilities, resource_type)
                    if resource_cap is None or "search-type" not in resource_cap.interactions:
                        return _bound_result(FHIRSearchResult(
                            "unsupported_resource", fhir_patient_id=fhir_patient_id,
                            error_code="unsupported_search", message="FHIR server does not advertise search for this resource.",
                        ), self.max_result_bytes)
                    params, param_error = _build_search_params(
                        resource_type, resource_cap, fhir_patient_id,
                        date_from=date_from, date_to=date_to, code=code, resource_id=resource_id,
                    )
                    if param_error is not None:
                        return _bound_result(_with_patient(param_error, fhir_patient_id), self.max_result_bytes)
                    return await self._run_search_pages(
                        client, resource_type, fhir_patient_id, resource_cap,
                        self._endpoint(resource_type), params, requested_limit, metadata_bytes,
                    )
        except TimeoutError:
            return _bound_result(FHIRSearchResult(
                "timeout", fhir_patient_id=fhir_patient_id,
                error_code="search_deadline", message="FHIR search exceeded its overall deadline.",
            ), self.max_result_bytes)

    async def _run_search_pages(
        self,
        client: httpx.AsyncClient,
        resource_type: FHIRResourceType,
        fhir_patient_id: str,
        resource_cap: FHIRResourceCapability,
        request_url: str,
        initial_params: Sequence[tuple[str, str]],
        requested_limit: int,
        initial_total_bytes: int,
    ) -> FHIRSearchResult:
        records: list[FHIRRecord] = []
        page_count = 0
        total_bytes = initial_total_bytes
        params = initial_params
        while True:
            if page_count >= self.max_pages:
                return _bound_result(FHIRSearchResult(
                    "truncated", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                    truncated=True, incomplete=True, error_code="page_limit",
                    message="FHIR search reached its page limit.",
                ), self.max_result_bytes)
            if not self._url_allowed(request_url):
                return _bound_result(FHIRSearchResult(
                    "partial", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                    incomplete=True, error_code="unsafe_next_link",
                    message="FHIR next link was outside the configured server base.",
                ), self.max_result_bytes)
            response = await self._request_json(
                client, request_url, params=params, fhir_patient_id=fhir_patient_id
            )
            params = ()
            page_count += 1
            total_bytes += response.body_size
            if total_bytes > self.max_total_response_bytes:
                message = "FHIR search exceeded the total response byte limit."
                if response.error is not None:
                    message += f" The current response also reported {response.error.status}."
                return _bound_result(FHIRSearchResult(
                    "truncated", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                    truncated=True, incomplete=True, error_code="total_response_byte_limit",
                    message=message,
                ), self.max_result_bytes)
            if response.error is not None:
                if page_count == 1:
                    return _bound_result(_with_patient(response.error, fhir_patient_id), self.max_result_bytes)
                return _bound_result(FHIRSearchResult(
                    "partial", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                    incomplete=True, error_code=response.error.error_code or response.error.status,
                    message="FHIR paging failed after earlier results; results are incomplete.",
                    operation_outcome=response.error.operation_outcome,
                ), self.max_result_bytes)
            bundle = response.data
            if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle" or bundle.get("type") != "searchset":
                page_error = FHIRSearchResult(
                    "malformed", fhir_patient_id=fhir_patient_id,
                    error_code="malformed_search_bundle", message="FHIR search did not return a searchset Bundle.",
                )
                if page_count == 1:
                    return _bound_result(page_error, self.max_result_bytes)
                return _bound_result(FHIRSearchResult(
                    "partial", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                    incomplete=True, error_code=page_error.error_code, message=page_error.message,
                ), self.max_result_bytes)
            entries = bundle.get("entry", [])
            if not isinstance(entries, list):
                return _bound_result(FHIRSearchResult(
                    "malformed", fhir_patient_id=fhir_patient_id,
                    error_code="malformed_search_bundle", message="FHIR Bundle.entry must be an array.",
                ), self.max_result_bytes)
            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(entry.get("resource"), dict):
                    return _bound_result(self._page_data_error(
                        page_count, fhir_patient_id, records, "malformed_search_entry",
                        "FHIR search Bundle contains a malformed entry.",
                    ), self.max_result_bytes)
                resource = entry["resource"]
                if resource.get("resourceType") == "OperationOutcome":
                    outcome_error = FHIRSearchResult(
                        "operation_outcome", fhir_patient_id=fhir_patient_id,
                        error_code="operation_outcome", message="FHIR search returned an OperationOutcome entry.",
                        operation_outcome=resource,
                    )
                    if page_count == 1:
                        return _bound_result(outcome_error, self.max_result_bytes)
                    return _bound_result(FHIRSearchResult(
                        "partial", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                        incomplete=True, error_code="operation_outcome",
                        message="FHIR paging returned an OperationOutcome after earlier results.",
                        operation_outcome=resource,
                    ), self.max_result_bytes)
                resource_id = resource.get("id")
                if (
                    resource.get("resourceType") != resource_type
                    or not isinstance(resource_id, str)
                    or not _LOGICAL_ID.fullmatch(resource_id)
                ):
                    return _bound_result(self._page_data_error(
                        page_count, fhir_patient_id, records, "malformed_resource",
                        "FHIR search returned an invalid resource identity.",
                    ), self.max_result_bytes)
                if not self._resource_matches_patient(resource, resource_type, fhir_patient_id):
                    return _bound_result(self._page_data_error(
                        page_count, fhir_patient_id, records, "patient_identity_mismatch",
                        "FHIR server returned a resource for a different patient.",
                    ), self.max_result_bytes)
                if len(records) >= requested_limit or len(records) >= self.max_records:
                    return _bound_result(FHIRSearchResult(
                        "truncated", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                        truncated=True, incomplete=True, error_code="record_limit",
                        message="FHIR search reached its record limit.",
                    ), self.max_result_bytes)
                evidence = {
                    "source": "FHIR",
                    "url": response.url,
                }
                response_headers = response.headers or {}
                if response_headers.get("etag"):
                    evidence["etag"] = response_headers["etag"]
                if response_headers.get("last-modified"):
                    evidence["last_modified"] = response_headers["last-modified"]
                record = FHIRRecord(resource_type, resource_id, resource, evidence)
                candidate = FHIRSearchResult(
                    "ok", fhir_patient_id=fhir_patient_id, resources=tuple(records + [record])
                )
                if candidate.serialized_size_bytes > self.max_result_bytes:
                    return _bound_result(FHIRSearchResult(
                        "truncated", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                        truncated=True, incomplete=True, error_code="result_byte_limit",
                        message="FHIR results reached the serialized byte limit.",
                    ), self.max_result_bytes)
                records.append(record)
            next_url = _next_link(bundle)
            total = bundle.get("total")
            if next_url == "":
                return _bound_result(FHIRSearchResult(
                    "partial", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                    incomplete=True, error_code="malformed_next_link",
                    message="FHIR server returned a malformed next link.",
                ), self.max_result_bytes)
            if next_url is None:
                if isinstance(total, int) and total > len(records):
                    return _bound_result(FHIRSearchResult(
                        "partial", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                        incomplete=True, error_code="missing_next_link",
                        message="FHIR server reported additional results without a next link.",
                    ), self.max_result_bytes)
                return _bound_result(FHIRSearchResult(
                    "ok" if records else "empty", fhir_patient_id=fhir_patient_id,
                    resources=tuple(records),
                ), self.max_result_bytes)
            request_url = urljoin(response.url, next_url)
            if not self._url_allowed(request_url):
                return _bound_result(FHIRSearchResult(
                    "partial", fhir_patient_id=fhir_patient_id, resources=tuple(records),
                    incomplete=True, error_code="unsafe_next_link",
                    message="FHIR next link was outside the configured server base.",
                ), self.max_result_bytes)

    def _page_data_error(
        self, page_count: int, patient_id: str, records: list[FHIRRecord], code: str, message: str
    ) -> FHIRSearchResult:
        if page_count == 1:
            return FHIRSearchResult("malformed", fhir_patient_id=patient_id, error_code=code, message=message)
        return FHIRSearchResult(
            "partial", fhir_patient_id=patient_id, resources=tuple(records),
            incomplete=True, error_code=code, message=message,
        )

    def _resource_matches_patient(self, resource: dict, resource_type: str, patient_id: str) -> bool:
        if resource_type == "Patient":
            return resource.get("id") == patient_id
        references = []
        for key in ("subject", "patient"):
            value = resource.get(key)
            if isinstance(value, dict) and isinstance(value.get("reference"), str):
                references.append(value["reference"])
        return bool(references) and all(self._reference_matches_patient(ref, patient_id) for ref in references)

    def _reference_matches_patient(self, reference: str, patient_id: str) -> bool:
        try:
            parsed = urlsplit(reference)
        except ValueError:
            return False
        if parsed.query or parsed.fragment or "\\" in unquote(parsed.path):
            return False
        if parsed.scheme or parsed.netloc:
            if not self._url_allowed(reference):
                return False
            reference_path = unquote(parsed.path)
            if self._base_path:
                reference_path = reference_path[len(self._base_path):]
            segments = [part for part in reference_path.split("/") if part]
        else:
            if reference.startswith("/"):
                return False
            segments = reference.split("/")
        if len(segments) == 2:
            return segments == ["Patient", patient_id]
        if len(segments) == 4:
            return segments[0:2] == ["Patient", patient_id] and segments[2] == "_history" and bool(_LOGICAL_ID.fullmatch(segments[3]))
        return False

    async def read(
        self,
        resource_type: FHIRResourceType,
        resource_id: str,
        *,
        fhir_patient_id: str,
        authorized_fhir_patient_ids: Sequence[str],
    ) -> FHIRSearchResult:
        scope_error = _validate_patient_scope(fhir_patient_id, authorized_fhir_patient_ids)
        if scope_error is not None:
            return _bound_result(_with_patient(scope_error, fhir_patient_id), self.max_result_bytes)
        if resource_type not in FHIR_RESOURCE_TYPES:
            return _bound_result(FHIRSearchResult(
                "unsupported_resource", fhir_patient_id=fhir_patient_id,
                error_code="unsupported_resource", message="FHIR resource type is not supported.",
            ), self.max_result_bytes)
        if not isinstance(resource_id, str) or not _LOGICAL_ID.fullmatch(resource_id):
            return _bound_result(FHIRSearchResult(
                "invalid_request", fhir_patient_id=fhir_patient_id,
                error_code="invalid_resource_id", message="A valid FHIR logical resource ID is required.",
            ), self.max_result_bytes)
        try:
            async with asyncio.timeout(self.deadline_seconds):
                async with self._client_scope() as client:
                    capabilities, error, metadata_bytes = await self._discover(client)
                    if error is not None:
                        return _bound_result(_with_patient(error, fhir_patient_id), self.max_result_bytes)
                    assert capabilities is not None
                    if capabilities.status != "ok":
                        return _bound_result(FHIRSearchResult(
                            capabilities.status, fhir_patient_id=fhir_patient_id,
                            error_code=capabilities.error_code, message=capabilities.message,
                            operation_outcome=capabilities.operation_outcome,
                        ), self.max_result_bytes)
                    resource_cap = _resource_capability(capabilities, resource_type)
                    if resource_cap is None or "read" not in resource_cap.interactions:
                        return _bound_result(FHIRSearchResult(
                            "unsupported_resource", fhir_patient_id=fhir_patient_id,
                            error_code="unsupported_read", message="FHIR server does not advertise read for this resource.",
                        ), self.max_result_bytes)
                    if resource_type == "Patient" and resource_id != fhir_patient_id:
                        return _bound_result(FHIRSearchResult(
                            "not_found", fhir_patient_id=fhir_patient_id,
                            error_code="patient_scope_mismatch", message="Patient reads are limited to the active patient.",
                        ), self.max_result_bytes)
                    url = self._endpoint(f"{resource_type}/{resource_id}")
                    response = await self._request_json(client, url, fhir_patient_id=fhir_patient_id)
                    if metadata_bytes + response.body_size > self.max_total_response_bytes:
                        message = "FHIR read exceeded the total response byte limit."
                        if response.error is not None:
                            message += f" The current response also reported {response.error.status}."
                        return _bound_result(FHIRSearchResult(
                            "truncated", fhir_patient_id=fhir_patient_id,
                            truncated=True, incomplete=True, error_code="total_response_byte_limit",
                            message=message,
                        ), self.max_result_bytes)
                    if response.error is not None:
                        return _bound_result(_with_patient(response.error, fhir_patient_id), self.max_result_bytes)
                    resource = response.data
                    if (
                        not isinstance(resource, dict)
                        or resource.get("resourceType") != resource_type
                        or resource.get("id") != resource_id
                    ):
                        return _bound_result(FHIRSearchResult(
                            "malformed", fhir_patient_id=fhir_patient_id,
                            error_code="malformed_resource", message="FHIR read returned an unexpected resource.",
                        ), self.max_result_bytes)
                    if not self._resource_matches_patient(resource, resource_type, fhir_patient_id):
                        return _bound_result(FHIRSearchResult(
                            "forbidden", fhir_patient_id=fhir_patient_id,
                            error_code="patient_identity_mismatch", message="FHIR read returned a different patient's resource.",
                        ), self.max_result_bytes)
                    evidence = _response_evidence(response)
                    result = FHIRSearchResult(
                        "ok", fhir_patient_id=fhir_patient_id,
                        resources=(FHIRRecord(resource_type, resource_id, resource, evidence),),
                    )
                    return _bound_result(result, self.max_result_bytes)
        except TimeoutError:
            return _bound_result(FHIRSearchResult(
                "timeout", fhir_patient_id=fhir_patient_id,
                error_code="read_deadline", message="FHIR read exceeded its overall deadline.",
            ), self.max_result_bytes)

    async def resolve_reference(
        self,
        reference: str,
        *,
        fhir_patient_id: str,
        authorized_fhir_patient_ids: Sequence[str],
    ) -> FHIRSearchResult:
        parsed = _parse_relative_reference(reference)
        if parsed is None:
            return _bound_result(FHIRSearchResult(
                "invalid_request", fhir_patient_id=fhir_patient_id,
                error_code="unsafe_reference", message="Only safe relative FHIR references are supported.",
            ), self.max_result_bytes)
        resource_type, resource_id = parsed
        return await self.read(
            resource_type, resource_id,
            fhir_patient_id=fhir_patient_id,
            authorized_fhir_patient_ids=authorized_fhir_patient_ids,
        )


def _validate_base_url(base_url: str) -> tuple[str, tuple[str, str, int], str]:
    if not isinstance(base_url, str) or not base_url or any(ch.isspace() for ch in base_url):
        raise ValueError("FHIR base URL must be a valid absolute URL.")
    try:
        parsed = urlsplit(base_url)
        origin = _url_origin(parsed)
    except (ValueError, TypeError) as exc:
        raise ValueError("FHIR base URL must be a valid absolute URL.") from exc
    if (
        parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment or parsed.hostname is None
        or parsed.scheme.lower() not in {"https", "http"}
    ):
        raise ValueError("FHIR base URL cannot include credentials, query, or fragment.")
    host = parsed.hostname.lower()
    if parsed.scheme.lower() != "https" and not _is_loopback(host):
        raise ValueError("FHIR base URL must use HTTPS except for loopback hosts.")
    path = unquote(parsed.path).rstrip("/")
    if (
        _RESIDUAL_PATH_ESCAPE.search(path)
        or "\\" in path
        or any(part in (".", "..") for part in path.split("/"))
    ):
        raise ValueError("FHIR base URL path is invalid.")
    normalized = urlunsplit((parsed.scheme.lower(), parsed.netloc, parsed.path.rstrip("/"), "", ""))
    return normalized, origin, path


def _url_origin(parsed) -> tuple[str, str, int]:
    if parsed.hostname is None:
        raise ValueError("URL has no hostname.")
    scheme = parsed.scheme.lower()
    host = parsed.hostname.lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, host, port


def _is_loopback(host: str) -> bool:
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _validate_patient_scope(patient_id: str, authorized: Sequence[str]) -> FHIRSearchResult | None:
    if not isinstance(patient_id, str) or not _LOGICAL_ID.fullmatch(patient_id):
        return FHIRSearchResult("invalid_request", error_code="invalid_patient_id", message="A valid FHIR patient ID is required.")
    if isinstance(authorized, (str, bytes, bytearray, memoryview)) or not isinstance(authorized, Sequence):
        return FHIRSearchResult("invalid_request", error_code="invalid_authorized_patient_scope", message="Authorized FHIR patient IDs must be a sequence.")
    if any(not isinstance(item, str) or not _LOGICAL_ID.fullmatch(item) for item in authorized):
        return FHIRSearchResult("invalid_request", error_code="invalid_authorized_patient_scope", message="Authorized FHIR patient IDs must be valid logical IDs.")
    if patient_id not in authorized:
        return FHIRSearchResult("forbidden", error_code="patient_scope_denied", message="The requested FHIR patient is outside the authorized scope.")
    return None


def _validate_filters(date_from: str | None, date_to: str | None, code: str | None) -> FHIRSearchResult | None:
    parsed_dates = []
    for value in (date_from, date_to):
        if value is None:
            parsed_dates.append(None)
            continue
        try:
            parsed_dates.append(date.fromisoformat(value) if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) else None)
        except ValueError:
            parsed_dates.append(None)
        if parsed_dates[-1] is None:
            return FHIRSearchResult("invalid_request", error_code="invalid_date_filter", message="Date filters must use YYYY-MM-DD.")
    if parsed_dates[0] and parsed_dates[1] and parsed_dates[0] > parsed_dates[1]:
        return FHIRSearchResult("invalid_request", error_code="invalid_date_range", message="date_from cannot be after date_to.")
    if code is not None:
        if not isinstance(code, str) or len(code) > 160:
            return FHIRSearchResult("invalid_request", error_code="invalid_code_filter", message="Code filter is invalid or too long.")
        if "|" in code:
            system, value = code.split("|", 1)
            valid = bool(_SYSTEM.fullmatch(system) and _CODE.fullmatch(value))
        else:
            valid = bool(_CODE.fullmatch(code))
        if not valid:
            return FHIRSearchResult("invalid_request", error_code="invalid_code_filter", message="Code filter must be a bounded code or system|code token.")
    return None


def _resource_capability(capabilities: FHIRCapabilities, resource_type: str) -> FHIRResourceCapability | None:
    return next((item for item in capabilities.resources if item.resource_type == resource_type), None)


def _build_search_params(
    resource_type: str,
    capability: FHIRResourceCapability,
    patient_id: str,
    *,
    date_from: str | None,
    date_to: str | None,
    code: str | None,
    resource_id: str | None,
) -> tuple[list[tuple[str, str]], FHIRSearchResult | None]:
    available = {(item.name, item.type) for item in capability.search_parameters}
    params: list[tuple[str, str]] = []
    if resource_type == "Patient":
        if ("_id", "token") not in available:
            return [], FHIRSearchResult("unsupported_resource", error_code="patient_id_search_unavailable", message="FHIR server does not advertise patient _id search.")
        params.append(("_id", patient_id))
    else:
        patient_param = next(
            (name for name in ("patient", "subject") if (name, "reference") in available),
            None,
        )
        if patient_param is None:
            return [], FHIRSearchResult("unsupported_resource", error_code="patient_search_unavailable", message="FHIR server does not advertise patient-scoped search for this resource.")
        params.append((patient_param, f"Patient/{patient_id}"))
    if resource_id is not None:
        if ("_id", "token") not in available:
            return [], FHIRSearchResult("unsupported_parameter", error_code="id_search_unavailable", message="FHIR server does not advertise _id search for this resource.")
        params.append(("_id", resource_id))
    if date_from is not None or date_to is not None:
        param = _DATE_PARAMETER.get(resource_type)
        if param is None or (param, "date") not in available:
            return [], FHIRSearchResult("unsupported_parameter", error_code="date_search_unavailable", message="FHIR server does not advertise the requested date search parameter.")
        if date_from is not None:
            params.append((param, f"ge{date_from}"))
        if date_to is not None:
            params.append((param, f"le{date_to}"))
    if code is not None:
        param = _CODE_PARAMETER.get(resource_type)
        if param is None or (param, "token") not in available:
            return [], FHIRSearchResult("unsupported_parameter", error_code="code_search_unavailable", message="FHIR server does not advertise the requested code search parameter.")
        params.append((param, code))
    return params, None


def _next_link(bundle: dict) -> str | None:
    links = bundle.get("link") or []
    if not isinstance(links, list):
        return ""
    for link in links:
        if isinstance(link, dict) and link.get("relation") == "next":
            href = link.get("url")
            return href if isinstance(href, str) else ""
    return None


def _is_operation_outcome_prefix(prefix: bytes) -> bool:
    """Identify a root OperationOutcome from a bounded JSON prefix only."""
    try:
        text = prefix.decode("utf-8")
    except UnicodeDecodeError:
        return False
    index = 0
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text) or text[index] != "{":
        return False
    depth = 0
    while index < len(text):
        char = text[index]
        if char == '"':
            end = _json_string_end(text, index)
            if end is None:
                return False
            if depth == 1:
                after = end
                while after < len(text) and text[after].isspace():
                    after += 1
                if after < len(text) and text[after] == ":":
                    try:
                        key = json.loads(text[index:end])
                    except json.JSONDecodeError:
                        return False
                    if key == "resourceType":
                        value_start = after + 1
                        while value_start < len(text) and text[value_start].isspace():
                            value_start += 1
                        if value_start >= len(text) or text[value_start] != '"':
                            return False
                        value_end = _json_string_end(text, value_start)
                        if value_end is None:
                            return False
                        try:
                            return json.loads(text[value_start:value_end]) == "OperationOutcome"
                        except json.JSONDecodeError:
                            return False
            index = end
            continue
        if char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth <= 0:
                return False
        index += 1
    return False


def _json_string_end(text: str, start: int) -> int | None:
    escaped = False
    for index in range(start + 1, len(text)):
        char = text[index]
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            return index + 1
    return None


def _response_evidence(response: _HTTPResponse) -> dict[str, str]:
    evidence = {"source": "FHIR", "url": response.url}
    headers = response.headers or {}
    if headers.get("etag"):
        evidence["etag"] = headers["etag"]
    if headers.get("last-modified"):
        evidence["last_modified"] = headers["last-modified"]
    return evidence


def _http_error(status_code: int, data: dict | None, patient_id: str | None) -> FHIRSearchResult:
    status: str
    if status_code == 401:
        status = "unauthorized"
    elif status_code == 403:
        status = "forbidden"
    elif status_code == 404:
        status = "not_found"
    elif status_code == 429:
        status = "rate_limited"
    elif status_code >= 500:
        status = "server_error"
    elif data and data.get("resourceType") == "OperationOutcome":
        status = "operation_outcome"
    else:
        status = "http_error"
    outcome = data if data and data.get("resourceType") == "OperationOutcome" else None
    return FHIRSearchResult(
        status, fhir_patient_id=patient_id,
        error_code=f"http_{status_code}", message=f"FHIR server returned HTTP {status_code}.",
        operation_outcome=outcome,
    )  # type: ignore[arg-type]


def _with_patient(result: FHIRSearchResult, patient_id: str | None) -> FHIRSearchResult:
    if result.fhir_patient_id == patient_id:
        return result
    return FHIRSearchResult(
        result.status,
        fhir_patient_id=patient_id,
        canonical_patient_id=result.canonical_patient_id,
        resources=result.resources,
        truncated=result.truncated,
        error_code=result.error_code,
        message=result.message,
        incomplete=result.incomplete,
        operation_outcome=result.operation_outcome,
    )


def _bound_result(result: FHIRSearchResult, maximum_bytes: int) -> FHIRSearchResult:
    if result.serialized_size_bytes <= maximum_bytes:
        return result
    records = list(result.resources)
    while records:
        records.pop()
        result = FHIRSearchResult(
            result.status if result.status not in ("ok", "empty") else "truncated",
            fhir_patient_id=result.fhir_patient_id,
            canonical_patient_id=result.canonical_patient_id,
            resources=tuple(records),
            truncated=True,
            error_code=result.error_code or "result_byte_limit",
            message=result.message or "FHIR results were truncated at the configured byte limit.",
            incomplete=result.incomplete,
            operation_outcome=result.operation_outcome,
        )
        if result.serialized_size_bytes <= maximum_bytes:
            return result
    compact = FHIRSearchResult(
        result.status,
        fhir_patient_id=result.fhir_patient_id,
        error_code=(
            "operation_outcome_byte_limit"
            if result.status == "operation_outcome" else result.error_code or "result_byte_limit"
        ),
        truncated=result.truncated,
        incomplete=result.incomplete,
    )
    if compact.serialized_size_bytes <= maximum_bytes:
        return compact
    return FHIRSearchResult("truncated", truncated=True, error_code="result_byte_limit")

#!/usr/bin/env python3
"""Validate and seed the bundled synthetic FHIR fixture into local HAPI."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit, urlunsplit

import httpx


FHIR_R4_VERSION = "4.0.1"
DEFAULT_BASE_URL = "http://127.0.0.1:8080/fhir"
DEFAULT_FIXTURE = Path(__file__).resolve().parent / "fixtures/demo_fhir_bundle.json"
MAX_RESPONSE_BYTES = 10 * 1024 * 1024
MAX_FIXTURE_BYTES = 2 * 1024 * 1024
MAX_REQUEST_BODY_BYTES = 1024 * 1024
MAX_FIXTURE_RESOURCES = 500
EXAMPLE_PASSWORD = "replace-with-a-local-random-password"
_LOGICAL_ID = re.compile(r"^[A-Za-z0-9.-]{1,64}$", re.ASCII)


class SandboxError(RuntimeError):
    """A bounded, user-safe sandbox operation failure."""


def load_env_file(path: str | Path) -> None:
    """Load simple KEY=VALUE entries without overriding the process environment."""
    env_path = Path(path)
    if not env_path.exists():
        return
    seen: set[str] = set()
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key.strip()):
            continue
        key = key.strip()
        if key == "FHIR_SANDBOX_POSTGRES_PASSWORD" and key in seen:
            raise SandboxError("Local sandbox env file has duplicate password settings.")
        seen.add(key)
        value = value.strip()
        if value.startswith(("\"", "'")):
            quote = value[0]
            closing = value.find(quote, 1)
            if closing < 0 or (value[closing + 1:].strip() and not value[closing + 1:].lstrip().startswith("#")):
                raise SandboxError("Local sandbox env file has a malformed quoted setting.")
            value = value[1:closing]
        else:
            comment = value.find(" #")
            if comment >= 0:
                value = value[:comment].rstrip()
        os.environ.setdefault(key, value)


class FHIRSandbox:
    """Small local-only HAPI workflow using bounded, redirect-free HTTP."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        validate_profile: str | None = None,
        client: httpx.Client | None = None,
        timeout_seconds: float = 30.0,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        self.base_url = _validate_local_base_url(base_url)
        if validate_profile is not None and (not validate_profile.startswith("https://") or len(validate_profile) > 512):
            raise ValueError("FHIR validation profile must be a bounded HTTPS canonical URL.")
        if not 0 < timeout_seconds <= 120:
            raise ValueError("timeout_seconds is outside the supported bound.")
        if not 1 <= max_response_bytes <= MAX_RESPONSE_BYTES:
            raise ValueError("max_response_bytes is outside the supported bound.")
        self.validate_profile = validate_profile or None
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes
        self._owns_client = client is None
        self.client = client or httpx.Client(
            follow_redirects=False,
            timeout=httpx.Timeout(timeout_seconds),
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "FHIRSandbox":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _url(self, suffix: str) -> str:
        if suffix and (suffix.startswith("/") or ".." in suffix.split("/")):
            raise SandboxError("Unsafe local FHIR request path.")
        return f"{self.base_url}/{suffix}" if suffix else self.base_url

    def _request_json(
        self,
        method: str,
        suffix: str,
        *,
        resource: dict | None = None,
        params: list[tuple[str, str]] | None = None,
    ) -> tuple[int, dict | None]:
        url = self._url(suffix)
        content = None if resource is None else _bounded_json_bytes(
            resource, MAX_REQUEST_BODY_BYTES, "FHIR request body"
        )
        headers = {"Accept": "application/fhir+json, application/json"}
        if content is not None:
            headers["Content-Type"] = "application/fhir+json"
        try:
            with self.client.stream(
                method,
                url,
                params=params,
                content=content,
                headers=headers,
                follow_redirects=False,
                timeout=httpx.Timeout(self.timeout_seconds),
            ) as response:
                body = bytearray()
                too_large = False
                for chunk in response.iter_bytes():
                    if len(body) + len(chunk) > self.max_response_bytes:
                        too_large = True
                        break
                    body.extend(chunk)
                status = response.status_code
        except httpx.TimeoutException as exc:
            raise SandboxError("Local HAPI request timed out.") from exc
        except httpx.RequestError as exc:
            raise SandboxError("Local HAPI request failed; check that the sandbox is running.") from exc
        if too_large:
            raise SandboxError("Local HAPI response exceeded the configured byte limit.")
        if 300 <= status < 400:
            raise SandboxError("Local HAPI redirects are disabled.")
        try:
            payload = json.loads(body) if body else None
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SandboxError("Local HAPI returned invalid JSON.") from exc
        if status < 200 or status >= 300:
            detail = _operation_outcome_summary(payload)
            suffix_detail = f" ({detail})" if detail else ""
            raise SandboxError(f"Local HAPI returned HTTP {status}{suffix_detail} for {method} {suffix}.")
        if payload is not None and not isinstance(payload, dict):
            raise SandboxError("Local HAPI returned a non-object FHIR response.")
        return status, payload

    def verify_metadata(self) -> dict:
        _status, metadata = self._request_json("GET", "metadata")
        if not isinstance(metadata, dict) or metadata.get("resourceType") != "CapabilityStatement":
            raise SandboxError("Local endpoint did not return a FHIR CapabilityStatement.")
        if metadata.get("fhirVersion") != FHIR_R4_VERSION:
            version = metadata.get("fhirVersion", "missing")
            raise SandboxError(f"Local HAPI advertises FHIR {version}; this sandbox requires R4 4.0.1.")
        return metadata

    def validate_resource(self, resource: dict) -> dict:
        resource_type = resource.get("resourceType")
        if not isinstance(resource_type, str) or not re.fullmatch(r"[A-Z][A-Za-z0-9]{0,63}", resource_type):
            raise SandboxError("Fixture has an invalid FHIR resource type.")
        params = [("profile", self.validate_profile)] if self.validate_profile else None
        _status, outcome = self._request_json(
            "POST", f"{resource_type}/$validate", resource=resource, params=params,
        )
        if not isinstance(outcome, dict) or outcome.get("resourceType") != "OperationOutcome":
            raise SandboxError(f"$validate for {resource_type} did not return OperationOutcome.")
        issues = outcome.get("issue")
        if not isinstance(issues, list) or not issues:
            raise SandboxError(f"$validate for {resource_type}/{resource.get('id')} returned no usable issues.")
        valid_severities = {"fatal", "error", "warning", "information"}
        if any(
            not isinstance(issue, dict)
            or not isinstance(issue.get("code"), str)
            or not issue["code"]
            or not isinstance(issue.get("severity"), str)
            or issue["severity"].lower() not in valid_severities
            for issue in issues
        ):
            raise SandboxError(f"$validate for {resource_type}/{resource.get('id')} returned malformed issues.")
        severe = [issue for issue in issues if issue["severity"].lower() in {"error", "fatal"}]
        if severe:
            summary = _operation_outcome_summary(outcome) or "validation returned error or fatal issues"
            raise SandboxError(f"FHIR validation failed for {resource_type}/{resource.get('id')}: {summary}.")
        return outcome

    def seed(self, bundle: dict | None = None) -> dict:
        fixture_bundle = bundle if bundle is not None else _load_fixture(DEFAULT_FIXTURE)
        _bounded_json_bytes(fixture_bundle, MAX_FIXTURE_BYTES, "FHIR fixture")
        resources = _fixture_resources(fixture_bundle)
        self.verify_metadata()
        for resource in resources:
            self.validate_resource(resource)
        latest = _latest_resources(resources)
        transaction = _transaction_bundle(latest)
        _status, response = self._request_json("POST", "", resource=transaction)
        if not isinstance(response, dict) or response.get("resourceType") != "Bundle" or response.get("type") != "transaction-response":
            raise SandboxError("HAPI did not return a transaction-response Bundle after seeding.")
        entries = response.get("entry")
        if not isinstance(entries, list) or len(entries) != len(latest):
            raise SandboxError("HAPI transaction response did not account for every seeded resource.")
        failures = []
        for index, entry in enumerate(entries):
            status = entry.get("response", {}).get("status") if isinstance(entry, dict) else None
            if not isinstance(status, str) or not re.match(r"^2\d\d(?:\s|$)", status):
                failures.append(f"entry {index + 1}: {status or 'missing status'}")
        if failures:
            raise SandboxError("FHIR transaction contained unsuccessful entries: " + "; ".join(failures[:5]))
        patient = self.verify_patient()
        return {
            "validated_fixture_resources": len(resources),
            "seeded_unique_resources": len(latest),
            "verified_patient_id": patient["id"],
        }

    def verify_patient(self) -> dict:
        _status, result = self._request_json("GET", "Patient", params=[("_id", "fhir-p001")])
        if not isinstance(result, dict) or result.get("resourceType") != "Bundle" or result.get("type") != "searchset":
            raise SandboxError("HAPI Patient search did not return a searchset Bundle.")
        entries = result.get("entry")
        matches = [
            entry.get("resource") for entry in entries
            if isinstance(entries, list) and isinstance(entry, dict)
            and isinstance(entry.get("resource"), dict)
            and entry["resource"].get("resourceType") == "Patient"
            and entry["resource"].get("id") == "fhir-p001"
        ] if isinstance(entries, list) else []
        if len(matches) != 1:
            raise SandboxError("HAPI Patient search did not return exactly synthetic Patient/fhir-p001.")
        patient = matches[0]
        names = patient.get("name")
        if not isinstance(names, list) or not any(
            isinstance(item, dict) and item.get("text") == "Demo Patient A" for item in names
        ):
            raise SandboxError("Patient/fhir-p001 did not match the expected synthetic fixture identity.")
        return patient

    def verify(self) -> dict:
        metadata = self.verify_metadata()
        patient = self.verify_patient()
        return {"fhir_version": metadata["fhirVersion"], "verified_patient_id": patient["id"]}


def _validate_local_base_url(value: str) -> str:
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except (ValueError, TypeError) as exc:
        raise ValueError("FHIR sandbox base URL must be a local absolute URL.") from exc
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment or not parsed.path.startswith("/")
    ):
        raise ValueError("FHIR sandbox base URL must not include credentials, query, or fragment.")
    if host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("FHIR sandbox base URL must point to localhost or a loopback address.")
    path = parsed.path.rstrip("/")
    if "\\" in path or any(part in {".", ".."} for part in path.split("/")) or "%" in path:
        raise ValueError("FHIR sandbox base URL path is invalid.")
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc += f":{port}"
    return urlunsplit((parsed.scheme.lower(), netloc, path, "", ""))


def _load_fixture(path: Path) -> dict:
    try:
        with path.open("rb") as fixture_file:
            contents = fixture_file.read(MAX_FIXTURE_BYTES + 1)
        if len(contents) > MAX_FIXTURE_BYTES:
            raise SandboxError("FHIR fixture file exceeded the configured byte limit.")
        data = json.loads(contents.decode("utf-8"))
    except SandboxError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SandboxError(f"Could not load synthetic FHIR fixture at {path}.") from exc
    return data


def _bounded_json_bytes(value: object, maximum_bytes: int, description: str) -> bytes:
    """Encode JSON incrementally, stopping before an oversized payload is built."""
    chunks: list[bytes] = []
    total = 0
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
    try:
        for part in encoder.iterencode(value):
            if len(part) > maximum_bytes - total:
                raise SandboxError(f"{description} exceeded the configured byte limit.")
            encoded = part.encode("utf-8")
            total += len(encoded)
            if total > maximum_bytes:
                raise SandboxError(f"{description} exceeded the configured byte limit.")
            chunks.append(encoded)
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise SandboxError(f"{description} could not be encoded as bounded JSON.") from exc
    return b"".join(chunks)


def _fixture_resources(bundle: dict) -> list[dict]:
    if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle" or not isinstance(bundle.get("entry"), list):
        raise SandboxError("FHIR seed fixture must be a Bundle with an entry array.")
    if len(bundle["entry"]) > MAX_FIXTURE_RESOURCES:
        raise SandboxError("FHIR seed fixture exceeds the configured resource count limit.")
    resources = []
    for entry in bundle["entry"]:
        resource = entry.get("resource") if isinstance(entry, dict) else None
        resource_type = resource.get("resourceType") if isinstance(resource, dict) else None
        resource_id = resource.get("id") if isinstance(resource, dict) else None
        if (
            not isinstance(resource_type, str)
            or not re.fullmatch(r"[A-Z][A-Za-z0-9]{0,63}", resource_type)
            or not isinstance(resource_id, str)
            or not _LOGICAL_ID.fullmatch(resource_id)
        ):
            raise SandboxError("FHIR seed fixture contains a resource without a safe type and logical ID.")
        resources.append(resource)
    return resources


def _version_key(resource: dict) -> tuple[int, int | str]:
    version = resource.get("meta", {}).get("versionId") if isinstance(resource.get("meta"), dict) else None
    if isinstance(version, str) and version.isdigit():
        return 1, int(version)
    return 0, version if isinstance(version, str) else ""


def _latest_resources(resources: list[dict]) -> list[dict]:
    latest: dict[tuple[str, str], tuple[int, dict]] = {}
    for index, resource in enumerate(resources):
        key = (resource["resourceType"], resource["id"])
        existing = latest.get(key)
        if existing is None or _version_key(resource) > _version_key(existing[1]):
            latest[key] = (index, resource)
    return [resource for _index, resource in sorted(latest.values(), key=lambda item: item[0])]


def _transaction_bundle(resources: list[dict]) -> dict:
    entries = []
    for original in resources:
        resource = copy.deepcopy(original)
        meta = resource.get("meta")
        if isinstance(meta, dict):
            meta.pop("versionId", None)
            meta.pop("lastUpdated", None)
            if not meta:
                resource.pop("meta", None)
        entries.append({
            "resource": resource,
            "request": {"method": "PUT", "url": f"{resource['resourceType']}/{resource['id']}"},
        })
    return {"resourceType": "Bundle", "type": "transaction", "entry": entries}


def _operation_outcome_summary(data: object) -> str:
    if not isinstance(data, dict) or data.get("resourceType") != "OperationOutcome":
        return ""
    codes = []
    issues = data.get("issue")
    if isinstance(issues, list):
        for issue in issues:
            if isinstance(issue, dict):
                severity = issue.get("severity")
                code = issue.get("code")
                if isinstance(severity, str) and isinstance(code, str):
                    codes.append(f"{severity}:{code}")
    return ", ".join(codes[:5])


def validate_sandbox_configuration() -> None:
    """Validate effective local config without ever echoing the database secret."""
    password = os.environ.get("FHIR_SANDBOX_POSTGRES_PASSWORD")
    if (
        not isinstance(password, str)
        or len(password) < 16
        or password == EXAMPLE_PASSWORD
        or any(char in password for char in "\r\n\x00$")
    ):
        raise SandboxError(
            "Set FHIR_SANDBOX_POSTGRES_PASSWORD to a local, non-example value of at least 16 characters."
        )
    try:
        _validate_local_base_url(os.environ.get("FHIR_SANDBOX_BASE_URL", DEFAULT_BASE_URL))
    except ValueError as exc:
        raise SandboxError("Set FHIR_SANDBOX_BASE_URL to a localhost or loopback FHIR endpoint.") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", default=".env", help="Local sandbox environment file (default: .env)")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check-config", help="Validate effective local sandbox settings without printing secrets")
    subparsers.add_parser("verify", help="Verify HAPI R4 metadata and synthetic patient fhir-p001")
    subparsers.add_parser("seed", help="Validate and idempotently seed synthetic fixtures")
    args = parser.parse_args(argv)
    load_env_file(args.env_file)
    if args.command == "check-config":
        try:
            validate_sandbox_configuration()
            print(json.dumps({"configuration": "valid"}))
            return 0
        except SandboxError as exc:
            print(f"FHIR sandbox configuration failed: {exc}", file=sys.stderr)
            return 1
    profile = os.environ.get("FHIR_SANDBOX_VALIDATE_PROFILE") or None
    base_url = os.environ.get("FHIR_SANDBOX_BASE_URL", DEFAULT_BASE_URL)
    try:
        with FHIRSandbox(base_url, validate_profile=profile) as sandbox:
            result = sandbox.verify() if args.command == "verify" else sandbox.seed()
        print(json.dumps(result, indent=2))
        return 0
    except (SandboxError, ValueError) as exc:
        print(f"FHIR sandbox {args.command} failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

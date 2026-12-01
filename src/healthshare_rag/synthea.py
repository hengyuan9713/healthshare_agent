"""Pinned Synthea generator and bounded population manifest/import commands."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import quote_plus

SYNTHEA_VERSION = "4.0.0"
SYNTHEA_SOURCE_COMMIT = "0185c09ea9d10a822c6f5f3ef9bdcbcbe960c813"
SYNTHEA_EMBEDDED_BUILD_VERSION = "v3.4.0-18-ga07a65555"
SYNTHEA_JAR_SHA256 = "ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1"
SYNTHEA_IMAGE = "healthrag-synthea:4.0.0"
DEFAULT_SEED = 27001
DEFAULT_DATE = date(2025, 1, 1)
MIN_PATIENTS = 10
DEFAULT_COUNT = 20
MAX_PATIENTS = 20
MAX_BUNDLE_BYTES = 32 * 1024 * 1024
MAX_RESOURCE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_OUTPUT_BYTES = 500_000_000
MAX_RESOURCE_COUNT = 500_000
MANIFEST_NAME = "population-manifest.json"
_ID = re.compile(r"^[A-Za-z0-9.-]{1,64}$", re.ASCII)
_TYPE = re.compile(r"^[A-Z][A-Za-z0-9]{0,63}$", re.ASCII)
_HASH = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_PASSWORD = re.compile(r"^[A-Za-z0-9._~-]{24,128}$", re.ASCII)
_ROOT = Path(__file__).resolve().parents[2]
_DATA = (_ROOT / "data" / "synthea").resolve()


class PopulationError(RuntimeError):
    """Safe population workflow failure."""


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _run_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = _ROOT / path
    resolved = path.resolve()
    try:
        resolved.relative_to(_DATA)
    except ValueError as exc:
        raise PopulationError("Population output must stay under ignored data/synthea.") from exc
    if resolved == _DATA:
        raise PopulationError("Choose a dedicated run directory under data/synthea/runs.")
    return resolved


def _args(count: int, seed: int, reference_date: date) -> list[str]:
    if isinstance(count, bool) or not isinstance(count, int) or not MIN_PATIENTS <= count <= MAX_PATIENTS:
        raise PopulationError(f"Patient count must be between {MIN_PATIENTS} and {MAX_PATIENTS}.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**63 - 1:
        raise PopulationError("Seed must be a non-negative 64-bit integer.")
    return [
        "-s", str(seed), "-p", str(count), "-r", f"{reference_date:%Y%m%d}", "-o", "false", "Massachusetts",
        "--exporter.baseDirectory=/output/",
        "--exporter.use_uuid_filenames=true",
        "--exporter.pretty_print=false",
        "--exporter.metadata.export=false",
        "--exporter.ccda.export=false",
        "--exporter.csv.export=false",
        "--exporter.cpcds.export=false",
        "--exporter.fhir.export=true",
        "--exporter.fhir_stu3.export=false",
        "--exporter.fhir_dstu2.export=false",
        "--exporter.fhir.transaction_bundle=true",
        "--exporter.fhir.bulk_data=false",
        "--exporter.fhir.use_us_core_ig=true",
        "--exporter.fhir.us_core_version=6.1.0",
        "--exporter.years_of_history=0",
        "--exporter.groups.fhir.export=false",
        "--exporter.hospital.fhir.export=false",
        "--exporter.practitioner.fhir.export=false",
        "--generate.thread_pool_size=1",
        "--generate.log_patients.detail=none",
    ]


def _hash_file(path: Path) -> tuple[str, int]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BUNDLE_BYTES:
        raise PopulationError("Population contains a non-regular or oversized bundle.")
    digest = sha256()
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_BUNDLE_BYTES:
                raise PopulationError("Population bundle exceeded its byte limit while hashing.")
            digest.update(chunk)
    return digest.hexdigest(), size


def _read_bundle(path: Path) -> dict:
    digest_size = path.stat().st_size
    if not 0 < digest_size <= MAX_BUNDLE_BYTES:
        raise PopulationError("FHIR bundle is outside the per-file byte limit.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PopulationError("FHIR bundle is not valid UTF-8 JSON.") from exc
    if not isinstance(data, dict) or data.get("resourceType") != "Bundle":
        raise PopulationError("Synthea output must contain FHIR Bundle resources.")
    entries = data.get("entry")
    if not isinstance(entries, list) or not entries or len(entries) > 50_000:
        raise PopulationError("FHIR Bundle entry list is invalid or oversized.")
    return data


def _identity(resource: object) -> tuple[str, str]:
    if not isinstance(resource, dict):
        raise PopulationError("FHIR Bundle entry has no resource object.")
    kind, rid = resource.get("resourceType"), resource.get("id")
    if not isinstance(kind, str) or not _TYPE.fullmatch(kind) or not isinstance(rid, str) or not _ID.fullmatch(rid):
        raise PopulationError("FHIR resource has an invalid type or logical ID.")
    if len(_json_bytes(resource)) > MAX_RESOURCE_BYTES:
        raise PopulationError("FHIR resource exceeded its per-resource byte limit.")
    return kind, rid


def _bundle_counts(bundle: dict) -> tuple[Counter, Counter, str]:
    raw = Counter()
    patients = set()
    unique = {}
    for entry in bundle["entry"]:
        if not isinstance(entry, dict):
            raise PopulationError("Malformed FHIR Bundle entry.")
        resource = entry.get("resource")
        kind, rid = _identity(resource)
        raw[kind] += 1
        if kind == "Patient":
            patients.add(rid)
        key = kind, rid
        prior = unique.get(key)
        if prior is not None and _json_bytes(prior) != _json_bytes(resource):
            raise PopulationError("Conflicting duplicate resource IDs in a generated Bundle.")
        unique[key] = resource
    if len(patients) != 1:
        raise PopulationError("Each generated Bundle must contain exactly one Patient.")
    return raw, Counter(kind for kind, _rid in unique), next(iter(patients))


def _manifest_sha(manifest: dict) -> str:
    fields = dict(manifest)
    fields.pop("manifest_sha256", None)
    return sha256(_json_bytes(fields)).hexdigest()


def build_manifest(run_dir: str | Path, *, count: int, seed: int, reference_date: date) -> dict:
    root = _run_path(run_dir)
    folder = root / "fhir"
    if not folder.is_dir() or folder.is_symlink():
        raise PopulationError("Synthea did not produce a FHIR directory.")
    files = sorted(folder.glob("*.json"), key=lambda item: item.name)
    if len(files) != count:
        raise PopulationError(f"Expected {count} patient Bundles; found {len(files)}.")
    patients, inventory = [], []
    raw_counts, unique_counts = Counter(), Counter()
    total_bytes, total_resources = 0, 0
    for path in files:
        digest, size = _hash_file(path)
        total_bytes += size
        if total_bytes > MAX_TOTAL_OUTPUT_BYTES:
            raise PopulationError("Generated population exceeded the output byte limit.")
        raw, unique, patient_id = _bundle_counts(_read_bundle(path))
        patients.append(patient_id)
        if len(set(patients)) != len(patients):
            raise PopulationError("Generated output has duplicate Patient IDs.")
        raw_counts.update(raw)
        unique_counts.update(unique)
        total_resources += sum(raw.values())
        if total_resources > MAX_RESOURCE_COUNT:
            raise PopulationError("Generated population exceeded the resource-count limit.")
        inventory.append({
            "name": path.name, "sha256": digest, "size_bytes": size, "patient_id": patient_id,
            "raw_resource_counts": dict(sorted(raw.items())),
            "unique_resource_counts": dict(sorted(unique.items())),
        })
    manifest = {
        "schema_version": 1,
        "generator": {
            "name": "Synthea", "version": SYNTHEA_VERSION,
            "image": SYNTHEA_IMAGE, "release_jar_sha256": SYNTHEA_JAR_SHA256,
            "source_tag_commit": SYNTHEA_SOURCE_COMMIT,
            "reported_embedded_build_version": SYNTHEA_EMBEDDED_BUILD_VERSION,
        },
        "generation": {
            "seed": seed, "reference_date": reference_date.isoformat(),
            "population_size": count, "region": "Massachusetts",
            "format": "FHIR R4 transaction Bundle JSON",
            "configuration": {
                "uuid_filenames": True, "pretty_print": False,
                "us_core_version": "6.1.0", "transaction_bundle": True,
                "bulk_data": False, "other_formats": False,
                "secondary_fhir_versions": False, "thread_pool_size": 1,
                "years_of_history": 0,
                "population_overflow": False,
            },
            "arguments": _args(count, seed, reference_date),
        },
        "patient_count": len(patients),
        "patient_ids": sorted(patients),
        "bundle_file_count": len(inventory),
        "bundle_total_bytes": total_bytes,
        "resource_count": total_resources,
        "raw_resource_counts": dict(sorted(raw_counts.items())),
        "unique_resource_counts": dict(sorted(unique_counts.items())),
        "bundle_files": inventory,
        "population_sha256": sha256("".join(f"{x['name']}\0{x['sha256']}\n" for x in inventory).encode()).hexdigest(),
    }
    manifest["manifest_sha256"] = _manifest_sha(manifest)
    return manifest


def load_manifest(run_dir: str | Path) -> dict:
    root = _run_path(run_dir)
    path = root / MANIFEST_NAME
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise PopulationError("Population manifest is missing or oversized.")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PopulationError("Population manifest is invalid JSON.") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or manifest.get("manifest_sha256") != _manifest_sha(manifest):
        raise PopulationError("Population manifest checksum or schema is invalid.")
    gen = manifest.get("generator")
    generation = manifest.get("generation")
    count, patients, files = manifest.get("patient_count"), manifest.get("patient_ids"), manifest.get("bundle_files")
    if (
        not isinstance(gen, dict)
        or gen.get("name") != "Synthea" or gen.get("version") != SYNTHEA_VERSION
        or gen.get("image") != SYNTHEA_IMAGE
        or gen.get("release_jar_sha256") != SYNTHEA_JAR_SHA256
        or gen.get("source_tag_commit") != SYNTHEA_SOURCE_COMMIT
        or gen.get("reported_embedded_build_version") != SYNTHEA_EMBEDDED_BUILD_VERSION
        or not isinstance(count, int) or isinstance(count, bool) or not MIN_PATIENTS <= count <= MAX_PATIENTS
        or not isinstance(patients, list) or len(patients) != count or len(set(patients)) != count
        or any(not isinstance(x, str) or not _ID.fullmatch(x) for x in patients)
        or not isinstance(files, list) or len(files) != count
        or not isinstance(generation, dict) or generation.get("population_size") != count
        or generation.get("region") != "Massachusetts"
        or generation.get("format") != "FHIR R4 transaction Bundle JSON"
    ):
        raise PopulationError("Population manifest does not match the supported Synthea profile.")
    try:
        manifest_date = date.fromisoformat(generation["reference_date"])
        manifest_seed = generation["seed"]
        expected_arguments = _args(count, manifest_seed, manifest_date)
    except (KeyError, TypeError, ValueError, PopulationError) as exc:
        raise PopulationError("Population manifest has invalid generation arguments.") from exc
    if (
        isinstance(manifest_seed, bool) or not isinstance(manifest_seed, int)
        or generation.get("arguments") != expected_arguments
        or generation.get("configuration") != {
            "uuid_filenames": True, "pretty_print": False,
            "us_core_version": "6.1.0", "transaction_bundle": True,
            "bulk_data": False, "other_formats": False,
            "secondary_fhir_versions": False, "thread_pool_size": 1,
            "years_of_history": 0,
            "population_overflow": False,
        }
    ):
        raise PopulationError("Population manifest generator configuration is not the pinned profile.")
    aggregate, seen, total = [], set(), 0
    raw_counts, unique_counts, patient_ids = Counter(), Counter(), set()
    for item in files:
        if not isinstance(item, dict):
            raise PopulationError("Population manifest file entry is invalid.")
        name, digest, size = item.get("name"), item.get("sha256"), item.get("size_bytes")
        if (
            not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,200}\.json", name, re.ASCII)
            or name in seen or not isinstance(digest, str) or not _HASH.fullmatch(digest)
            or not isinstance(size, int) or isinstance(size, bool) or not 1 <= size <= MAX_BUNDLE_BYTES
        ):
            raise PopulationError("Population manifest contains unsafe file metadata.")
        seen.add(name)
        total += size
        aggregate.append(f"{name}\0{digest}\n")
        path = root / "fhir" / name
        actual_hash, actual_size = _hash_file(path)
        bundle = _read_bundle(path)
        raw, unique, pid = _bundle_counts(bundle)
        if actual_hash != digest or actual_size != size or pid != item.get("patient_id"):
            raise PopulationError("Bundle checksum, size, or patient does not match the manifest.")
        if item.get("raw_resource_counts") != dict(sorted(raw.items())) or item.get("unique_resource_counts") != dict(sorted(unique.items())):
            raise PopulationError("Bundle resource counts do not match the manifest.")
        raw_counts.update(raw)
        unique_counts.update(unique)
        patient_ids.add(pid)
    if (
        total != manifest.get("bundle_total_bytes") or total > MAX_TOTAL_OUTPUT_BYTES
        or patient_ids != set(patients)
        or dict(sorted(raw_counts.items())) != manifest.get("raw_resource_counts")
        or dict(sorted(unique_counts.items())) != manifest.get("unique_resource_counts")
        or sum(raw_counts.values()) != manifest.get("resource_count")
        or sum(raw_counts.values()) > MAX_RESOURCE_COUNT
        or sha256("".join(aggregate).encode()).hexdigest() != manifest.get("population_sha256")
    ):
        raise PopulationError("Population file inventory does not match the manifest.")
    return manifest


def _resolve_patient_ref(ref: object, references: dict[str, tuple[str, str]]) -> tuple[str, str] | None:
    if not isinstance(ref, str) or len(ref) > 2048:
        return None
    if ref in references:
        return references[ref]
    parts = ref.split("?")[0].split("#")[0].rstrip("/").split("/")
    if len(parts) >= 2 and _TYPE.fullmatch(parts[-2]) and _ID.fullmatch(parts[-1]):
        return parts[-2], parts[-1]
    return None


def iter_mongo_documents(run_dir: str | Path, manifest: dict):
    """Read each verified Bundle and yield bounded, patient-associated documents."""
    root = _run_path(run_dir)
    scoped = {"Observation", "Condition", "MedicationRequest", "Encounter", "AllergyIntolerance", "DocumentReference"}
    for item in manifest["bundle_files"]:
        path = root / "fhir" / item["name"]
        digest, size = _hash_file(path)
        if digest != item["sha256"] or size != item["size_bytes"]:
            raise PopulationError("Bundle changed during Mongo import.")
        bundle = _read_bundle(path)
        _raw, _unique, patient_id = _bundle_counts(bundle)
        if patient_id != item["patient_id"]:
            raise PopulationError("Bundle patient changed during Mongo import.")
        references = {}
        for entry in bundle["entry"]:
            ident = _identity(entry["resource"])
            if isinstance(entry.get("fullUrl"), str):
                references[entry["fullUrl"]] = ident
        latest = {}
        for entry in bundle["entry"]:
            resource = entry["resource"]
            kind, rid = _identity(resource)
            key = (kind, rid)
            if key in latest and _json_bytes(latest[key]) != _json_bytes(resource):
                raise PopulationError("Conflicting resource versions require a reviewed import policy.")
            latest[key] = resource
        for (kind, rid), resource in latest.items():
            patient_refs = set()
            for field in ("patient", "subject"):
                value = resource.get(field)
                ref = value.get("reference") if isinstance(value, dict) else None
                if ref is not None:
                    target = _resolve_patient_ref(ref, references)
                    if target is None and kind in scoped:
                        raise PopulationError("Patient-scoped FHIR resource has an unresolved patient reference.")
                    if target and target[0] == "Patient":
                        patient_refs.add(target[1])
            if kind == "Patient" and rid != patient_id:
                raise PopulationError("Patient resource does not match its Bundle patient.")
            if kind in scoped and patient_refs != {patient_id}:
                raise PopulationError("Patient-scoped resource references a different patient.")
            encoded = _json_bytes(resource)
            if len(encoded) > MAX_RESOURCE_BYTES:
                raise PopulationError("FHIR resource exceeded its Mongo byte limit.")
            yield {
                "_id": f"{manifest['manifest_sha256']}|{patient_id}|{kind}|{rid}",
                "patient_id": patient_id, "resource_type": kind, "resource_id": rid,
                "resource": resource, "patient_ref_ids": sorted(patient_refs),
                "resource_sha256": sha256(encoded).hexdigest(),
                "manifest_sha256": manifest["manifest_sha256"], "bundle_sha256": digest,
                "synthea_version": SYNTHEA_VERSION, "synthetic": True,
            }


def generate_population(
    run_dir: str | Path, *, count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED,
    reference_date: date = DEFAULT_DATE,
) -> dict:
    """Run the pinned image into a fresh staging directory and manifest it."""
    args = _args(count, seed, reference_date)
    root = _run_path(run_dir)
    if root.exists():
        raise PopulationError("Run directory already exists; choose a fresh path.")
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = root.parent / f".{root.name}.staging-{os.getpid()}"
    if stage.exists():
        raise PopulationError("A Synthea staging directory already exists; inspect it before retrying.")
    stage.mkdir()
    uid = getattr(os, "getuid", lambda: 1000)()
    gid = getattr(os, "getgid", lambda: 1000)()
    command = [
        "docker", "run", "--rm", "--network", "none", "--cpus=2", "--memory=1500m",
        "--pids-limit=256", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--env", "JAVA_TOOL_OPTIONS=-Xmx1200m",
        "--user", f"{uid}:{gid}", "--volume", f"{stage.resolve()}:/output",
        SYNTHEA_IMAGE, *args,
    ]
    try:
        result = subprocess.run(command, check=False, timeout=3600)
        if result.returncode != 0:
            raise PopulationError("Synthea container failed; inspect the container output.")
        manifest = build_manifest(stage, count=count, seed=seed, reference_date=reference_date)
        (stage / MANIFEST_NAME).write_bytes(_json_bytes(manifest) + b"\n")
        stage.rename(root)
        return manifest
    except subprocess.TimeoutExpired as exc:
        raise PopulationError("Synthea exceeded the one-hour generation limit.") from exc
    except OSError as exc:
        raise PopulationError("Synthea could not write its output directory.") from exc
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def _mongo_credentials(env_file: str | Path) -> tuple[str, str]:
    path = Path(env_file)
    if not path.is_file():
        raise PopulationError("Copy .env.mongo.example to .env.mongo and set a local Mongo password.")
    settings: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or key not in {"MONGO_INITDB_ROOT_USERNAME", "MONGO_INITDB_ROOT_PASSWORD"}:
            continue
        if key in settings:
            raise PopulationError("Mongo env file contains duplicate credentials.")
        if value.startswith(("'", '"')):
            quote = value[0]
            end = value.find(quote, 1)
            if end < 0 or (value[end + 1:].strip() and not value[end + 1:].lstrip().startswith("#")):
                raise PopulationError("Mongo env file has malformed quoted credentials.")
            value = value[1:end]
        else:
            comment = value.find(" #")
            if comment >= 0:
                value = value[:comment].rstrip()
        if "$" in value:
            raise PopulationError("Mongo credentials cannot use Compose interpolation.")
        settings[key] = value
    username = os.getenv("MONGO_INITDB_ROOT_USERNAME", settings.get("MONGO_INITDB_ROOT_USERNAME", "healthrag"))
    password = os.getenv("MONGO_INITDB_ROOT_PASSWORD", settings.get("MONGO_INITDB_ROOT_PASSWORD", ""))
    if (
        not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", username, re.ASCII)
        or not _PASSWORD.fullmatch(password)
        or password.lower() == "replace-with-a-local-random-password"
    ):
        raise PopulationError("Set a URL-safe Mongo password of 24–128 characters; its value remains hidden.")
    return username, password


def _default_run_dir(count: int, seed: int, reference_date: date) -> Path:
    return _DATA / "runs" / f"synthea-{SYNTHEA_VERSION}-seed{seed}-date{reference_date:%Y%m%d}-count{count}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="healthrag-synthea")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate the pinned Synthea FHIR R4 population.")
    generate.add_argument("--count", type=int, default=DEFAULT_COUNT)
    generate.add_argument("--seed", type=int, default=DEFAULT_SEED)
    generate.add_argument("--reference-date", default=DEFAULT_DATE.isoformat())
    generate.add_argument("--run-dir")
    check = commands.add_parser("check-mongo-config", help="Validate Mongo credentials without printing them.")
    check.add_argument("--env-file", default=".env.mongo")
    importer = commands.add_parser("import-mongo", help="Idempotently import a manifested population into Mongo.")
    importer.add_argument("--run-dir", required=True)
    importer.add_argument("--env-file", default=".env.mongo")
    importer.add_argument("--database", default="healthrag_synthea")
    importer.add_argument("--batch-size", type=int, default=200)
    importer.add_argument("--max-import-resources", type=int, default=MAX_RESOURCE_COUNT)
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            try:
                reference_date = date.fromisoformat(args.reference_date)
            except ValueError as exc:
                raise PopulationError("Reference date must use YYYY-MM-DD.") from exc
            run_dir = args.run_dir or _default_run_dir(args.count, args.seed, reference_date)
            manifest = generate_population(run_dir, count=args.count, seed=args.seed, reference_date=reference_date)
            print(json.dumps({
                "run_dir": str(_run_path(run_dir)),
                "manifest_sha256": manifest["manifest_sha256"],
                "patient_count": manifest["patient_count"],
                "resource_count": manifest["resource_count"],
                "bundle_total_bytes": manifest["bundle_total_bytes"],
            }, sort_keys=True))
            return 0
        username, password = _mongo_credentials(args.env_file)
        if args.command == "check-mongo-config":
            print("Mongo local configuration is valid; credentials are hidden.")
            return 0
        if not 1 <= args.batch_size <= 500 or not 1 <= args.max_import_resources <= MAX_RESOURCE_COUNT:
            raise PopulationError("Mongo import bounds are outside the supported range.")
        from .fhir_mongo import MongoFHIRBackend
        import asyncio
        uri = f"mongodb://{quote_plus(username)}:{quote_plus(password)}@127.0.0.1:27018/?authSource=admin"
        async def import_run() -> dict:
            backend = MongoFHIRBackend(uri, database_name=args.database)
            try:
                return await backend.import_population(
                    args.run_dir, batch_size=args.batch_size,
                    max_import_resources=args.max_import_resources,
                )
            finally:
                await backend.close()

        result = asyncio.run(import_run())
        print(json.dumps(result, sort_keys=True))
        return 0
    except PopulationError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception:
        print("Mongo import failed; database and credential details are hidden.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted; completed Mongo upserts can be safely repeated.", file=sys.stderr)
        return 130
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

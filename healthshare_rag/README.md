# HealthShare-inspired clinical RAG agent lab

Educational project using synthetic data only (three synthetic patients plus FHIR/HL7 feed fixtures). Not affiliated with InterSystems. Not suitable for real patient records, clinical decisions, or production PHI.

## Quick start

Use Python 3.11+ in a virtual environment. The MCP Python SDK v2 requires Python 3.11+.

```bash
cd /path/to/healthshare_agent
mkdir -p ~/.venvs
python3 -m venv ~/.venvs/healthshare_rag
source ~/.venvs/healthshare_rag/bin/activate
python -m pip install -e ".[web,llm,mcp,notebook]"
healthrag init --replay-fixtures
healthrag --format json doctor
python -m streamlit run healthshare_rag/app.py --server.address 127.0.0.1 --server.port 8502
```

Keep the virtual environment outside iCloud-synced Desktop/Documents folders on macOS. In this checkout, iCloud had offloaded compiled package files in the in-project `.venv` as `.icloud` placeholders, which caused NumPy, Pandas, and PyArrow import failures.

## Headless service and CLI

The `healthrag` executable, local stdio MCP adapter, and Streamlit workflows now use `HealthRAGService` in `healthshare_rag/service.py`. These paths call named workflows directly; they do not start the optional internal LLM. The Streamlit chat retains the existing agent loop, but its tool calls now go through the shared service.

External agents should load the small bootstrap Skill at `healthshare_rag/skills/healthrag-cli/SKILL.md`, then discover only the capabilities relevant to the task:

```bash
healthrag --format json skills search "laboratory"
healthrag --format json skills describe lab-review
healthrag --format json tools search "timeline"
healthrag --format json tools describe healthrag.query_patient_records
healthrag --format json data query --patient P001 --query labs --lab-test creatinine
healthrag --format json data query --patient P001 --query medications
healthrag --format json data query --patient P001 --query vitals
healthrag --format json data summarize --patient P001 --group-by record_type
healthrag --format json skills run lab-review --patient P001 --question "Review creatinine history"
healthrag --format json mcp list
```

Global `--limit`, `--cursor`, and `--fields` options bound list and record output. Use `--format text` for a human-readable representation. Skills and tool descriptions are loaded selectively; only the selected `describe` command returns full instructions or an input schema. `skills run` invokes an allowlisted deterministic workflow and never executes Skill scripts.

The CLI includes `skills list/search/describe/resource/run`, `tools list/search/describe/call`, `data query/filter/summarize/inspect`, `mcp list`, and `doctor`. Tool invocation uses a fixed registry with argument validation. Data queries use approved record categories and date filters; arbitrary SQL and shell execution are not exposed. Dynamic connection management, REST/SDK interfaces, and IRIS/PostgreSQL adapters are later milestones.

The local CLI and stdio MCP adapter currently use a synthetic demo policy that scopes each request to its selected synthetic patient. This is not user authentication or production patient authorization. Do not point this demo at real patient data. The default database is the existing checkout database when present, otherwise `~/.healthrag/demo.sqlite`; set `HEALTHSHARE_DB` to make the CLI, MCP server, and Streamlit app share a specific database file.

Service construction is read-only. Initialize the local synthetic database explicitly with `healthrag init`; use `--replay-fixtures` to ingest the bundled FHIR and HL7 fixtures. The Streamlit demo explicitly initializes its configured synthetic database at startup.

The Streamlit app seeds the replayable chart on first startup. Each synthetic patient has multiple dated visits. The patient timeline is organized into demographics, encounter history, vitals and laboratory results, problem list, medication requests, allergies, and narrative notes. Each row retains its source evidence ID and has an expandable payload and source-version history. The Data pipeline page can replay the same fixtures to demonstrate idempotency.

In Streamlit, choose a synthetic patient and Offline mode. Example questions:

- What is the latest creatinine result?
- Why was the patient hospitalized and what was the creatinine history?
- Summarize the patient history and labs.

Open the evidence expander to see retrieved rows. Use **Data pipeline** to replay the FHIR R4 and HL7 v2 fixtures. Use **Patient timeline** to inspect normalized values, source versions, source effective time, ingestion time, and provenance IDs. Use **Reports & review** to create a persisted report draft and a fixture-driven simulated review packet. In chat, explicit report-generation requests route to that same deterministic workflow in one step, so the assistant does not fetch each chart category separately.

## Provenance and replay contract

- A source version is uniquely keyed by `(source_system, resource_type, source_record_id, source_version)`.
- Its evidence ID is a stable hash of that key and includes the source version.
- Same key and same canonical payload hash is a no-op. It does not change the payload, ingestion timestamp, or note index version.
- Same key with a different payload hash is stored in the conflict table and is quarantined; the previously accepted source record and projection remain unchanged.
- A new source version is retained beside prior versions. `supersedes_evidence_id` points to the preceding accepted source version in version order (numeric dotted versions first, otherwise lexical order). Late-arriving versions cause the derived links for that source record to be recomputed; payloads and version identities remain unchanged. The timeline selects the latest version by the same ordering, then ingestion timestamp and evidence ID. It sorts selected records by source effective time, then version and stable source identity.
- Source patient identifiers resolve only through explicit rows in `identity_candidates`. Zero candidates are quarantined as unresolved; more than one is quarantined as ambiguous. There is no fuzzy or name-based matching.
- `apply_identity_mapping` replaces the complete candidate set for a source identifier, so an explicitly reviewed ambiguous mapping can be resolved without guessing.
- The existing RAG SQL tables project only the latest accepted version for each imported source record. Accepted source identities and payloads are retained; derived supersedes links are recomputed when late versions arrive.
- FHIR identity uses `resourceType/id/meta.versionId`; the supported HL7 ORU subset uses `OBR-3:OBX-set-id` as record ID and `MSH-10` as source version.

## Normalization and time rules

Terminology/unit mappings use the exact tuple `(source_system, code_system, code, source_unit)`. A mapping stores the canonical test and unit, multiplier, offset, and decimal precision. Conversion is `source_value * multiplier + offset`, rounded with decimal half-up rounding. The synthetic fixture converts creatinine from `umol/L` to `mg/dL` using 88.4 umol/L per mg/dL, consistent with the [KDIGO conversion table](https://kdigo.org/wp-content/uploads/2017/02/KDIGO_2012_CKD_GL.pdf).

Original input remains in the source payload. Missing values and unmapped code/unit tuples keep an empty normalized object and a warning. A date-only value remains a date. An offset timestamp is normalized to UTC. A timestamp without a timezone is preserved in the payload but not guessed; its normalized effective time is empty with a warning. Date filters are inclusive UTC calendar dates (`YYYY-MM-DD`) and exclude records whose effective time is unavailable. Ingestion time is independent of source effective time and is never substituted for it.

The note retrieval index is versioned by a deterministic hash of the latest accepted note evidence IDs and payload hashes for a patient. A new version is created only when that note evidence set changes; lab-only updates do not change the note index version.

## Tests

Tests are kept in the repository-level `tests/` directory, separate from the application package. From the repository root, install the test dependencies and run them with:

```bash
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
```

## Report drafts and citations

Report claims are assembled from backend evidence objects. The report renderer is deterministic and does not call an LLM, so the model cannot add report facts. Each claim has structured text, stable version-aware `source_ids`, `reference_status`, and `support_status`. Reference validation checks that IDs resolve and belong to the requested patient; it does not prove the citation supports the wording. New claims begin `unreviewed`; a local demo annotation can record `supported` or `unsupported`. Drafts remain `DRAFT`.

Each saved draft records patient, report type, per-type draft version, generation time, evidence snapshot/version, note index version, claim references, and status. Optional supported/unsupported review annotations are stored separately from the immutable draft JSON with a review timestamp; the local demo does not authenticate the reviewer. Drafts are synthetic educational artifacts, not signed or clinically authored documents. FHIR R4 [`Composition`](https://hl7.org/fhir/R4/composition.html) and [`Provenance`](https://hl7.org/fhir/R4/provenance.html) are relevant future export formats, but this prototype does not claim to implement a FHIR document export.

## Automated synthetic review packet

`prepare_triage_packet` is a fixture lookup, not a medical triage system. The only configured fixture returns `simulated_review_packet`, `human_review_required: true`, and no clinical severity score. An unknown protocol or encounter without a matching fixture returns `not_assessed` and requires human review. The workflow does not call the LLM.

## MCP interoperability

The local server exposes:

- `query_patient_records` — explicit patient ID, fixed query enum, optional inclusive date range.
- `search_notes` — explicit patient ID and bounded query/limit.
- `get_patient_timeline` — latest accepted versions with provenance.
- `get_source_version_history` — all accepted versions for a citation, scoped to the explicit patient.
- `check_data_quality` — accepted-version/index state and data-quality summary. Remote callers receive patient-scoped fields; database-wide quarantine/conflict counts are withheld.
- `prepare_triage_packet` — fixture-only result.
- `generate_report_draft` — persists a deterministic draft.

Every tool call validates the supplied patient ID on the backend and returns either `{ok: true, ...}` or `{ok: false, error: {code, message}}`. No ingestion tool is exposed. Initialize the synthetic database first, then run the local stdio server from the repository root:

```bash
healthrag init
python -m healthshare_rag.mcp_server
```

Or launch it in the MCP Inspector from this directory:

```bash
healthrag init
mcp dev mcp_server.py
```

stdio is for a trusted local MCP host/Inspector. For a remote endpoint, configure authenticated Streamable HTTP. The server verifies access tokens issued by an external OIDC authorization server; it does not issue tokens or provide a login page. Remote mode refuses to start unless issuer, JWKS, resource URL, and an explicit subject-to-patient policy are configured.

Install the auth extra and configure a deployment-owned allowlist (example values only):

```bash
pip install -e '.[mcp-auth]'
export HEALTHRAG_MCP_TRANSPORT=streamable-http
export HEALTHRAG_MCP_HOST=127.0.0.1
export HEALTHRAG_MCP_PORT=8000
export HEALTHRAG_OIDC_ISSUER_URL='https://login.example.org/'
export HEALTHRAG_OIDC_JWKS_URL='https://login.example.org/.well-known/jwks.json'
export HEALTHRAG_MCP_RESOURCE_URL='https://healthrag.example.org/mcp'
export HEALTHRAG_MCP_ACCESS_POLICY='{"user-subject-from-token":{"patient_ids":["P001"],"permissions":["records:read","quality:read"]}}'
python -m healthshare_rag.mcp_server
```

The identity provider must issue a signed JWT access token whose `iss` matches the issuer, `aud` matches `HEALTHRAG_MCP_RESOURCE_URL`, and `sub` is present. The token must carry `healthrag:mcp` and the scope matching each allowed permission (`healthrag:records:read`, `healthrag:quality:read`, `healthrag:triage:prepare`, or `healthrag:reports:write`). A tool is listed only when both its token scope and the configured user's permission allow it. A tool call is allowed only when those checks pass and the requested `patient_id` is listed for that exact subject. The server checks every call; a caller cannot expand access by changing the patient ID argument. Configure signing algorithms with `HEALTHRAG_OIDC_ALGORITHMS` (default `RS256`; asymmetric algorithms only).

Keep the HTTP listener on localhost for development. For remote users, run behind a trusted TLS-terminating reverse proxy, set `HEALTHRAG_MCP_HOST` to the appropriate interface, and set the resource URL to the public HTTPS `/mcp` URL. Provision the access policy through deployment secrets/configuration, never commit user identities or credentials. Local stdio mode remains a trusted-process boundary and uses the synthetic demo policy; it is not remote-user authentication. Do not point either mode at real patient data. The database-wide quarantine and conflict totals are withheld from remote MCP callers. See the [MCP Python SDK authorization guide](https://github.com/modelcontextprotocol/python-sdk/blob/main/docs/run/authorization.md), [transport guide](https://py.sdk.modelcontextprotocol.io/run/), and [OpenAI MCP guide](https://developers.openai.com/api/docs/guides/tools-connectors-mcp).

## Optional LLM providers

The chat engine can use the offline demo, OpenAI, or Gemini. Enter an OpenAI or Gemini key in the sidebar, then click **Use key for this session**, or set `OPENAI_API_KEY` / `GEMINI_API_KEY` in the environment. Sidebar keys remain in the current Streamlit session's memory and are not written to the database or project files; use **Clear session key** to remove one. Optionally set `OPENAI_MODEL` (default `gpt-4.1-mini`) or `GEMINI_MODEL` (default `gemini-3.8-flash`). On macOS/Linux, for example: `export GEMINI_API_KEY='your-key'`. Do not put API keys in source files or commit them.

Gemini calls use Google's OpenAI-compatible Chat Completions endpoint through the OpenAI Python SDK. The provider adapter converts the app's function declarations and executes returned tool calls through the same patient-scoped service tools. API calls may incur costs. Both providers receive the synthetic question and retrieved evidence; do not use real records.

## Scope and current limitations

The supported ingestion subset is FHIR Bundle resources `Patient`, `Encounter`, `Observation` (laboratory and vital-sign categories), `Condition`, `MedicationRequest`, `AllergyIntolerance`, and `DocumentReference` with inline document attachment content, plus a narrow HL7 v2 ORU^R01 subset containing `MSH`, `PID`, `OBR`, and numeric `OBX`. The synthetic chart includes identifiers, demographic fields, visit class/status/reason/location, coded observations with source and normalized values, problem status, medication status/dosage, allergy status/reactions, and encounter-linked notes. These are fixture-oriented parsers, not general-purpose FHIR validation or HL7 v2 parsing implementations. There is no external document URL fetching, FHIR server façade, clinical validation, signature workflow, or production PHI protection. Remote MCP has OIDC JWT verification and explicit per-subject patient/tool allowlists, but this prototype still lacks a user/tenant management system, managed authorization-policy storage, token issuance, rate limiting, and production operational controls. Local stdio and the Streamlit demo are synthetic demo scopes, not user authentication. Chat is an educational retrieval demo; chat responses are not automatically claim-verified. Review current intended-use boundaries against the [FDA Clinical Decision Support Software guidance (January 29, 2026)](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software).

## Demo acceptance walkthrough

1. In **Data pipeline**, the first replay should report accepted FHIR/HL7 records. Run it again: those records should report as replays, with no index version change.
2. Confirm the Patient timeline lists at least three encounters for each synthetic patient, and includes the profile, vitals/labs, problem list, medications, allergies, and notes. P001's FHIR creatinine v1 (`88.4 umol/L`) normalizes to `1.0 mg/dL` and v2 (`97.24 umol/L`) to `1.1 mg/dL`. The timeline shows v2 and its version-history expander retains v1. Original quantity, code, and unit remain in each source payload. P003's ALT and P002's HL7 creatinine exercise the FHIR and HL7 paths.
3. In **Patient timeline**, verify UTC source times, stable version-specific `SRC-...` IDs, separate ingestion timestamps, and source payload details. Date-only records remain date-only.
4. In **Reports & review**, generate two drafts of the same type: versions increase, with evidence and note-index versions recorded. Resolve each citation through its source expander. A fake or cross-patient ID passed to `validate_claim_references` returns `missing` or `cross_patient`; resolved references still begin with support status `unreviewed`.
5. Change a claim's local demo annotation to `supported` or `unsupported`. The saved draft JSON remains unchanged; the claim review state and timestamp are stored separately.
6. Select P001 / E02 / `TRIAGE_DEMO_V1` for the configured simulated packet. Use another encounter or `UNKNOWN_PROTOCOL` to see `not_assessed` with `human_review_required: true`.
7. In MCP Inspector (`mcp dev mcp_server.py`), discover the seven documented tools and call them with a valid and invalid patient ID. Confirm no ingestion tool is listed.

Changed-payload conflict, unresolved/ambiguous identity, missing/unknown normalization, and prompt-injection handling can be exercised through the workflow functions with modified synthetic fixture payloads. These are not activated by the one-click demo fixture.

The maintained application path is the Streamlit app, shared service, and workflow module.

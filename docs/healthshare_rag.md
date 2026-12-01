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
python -m streamlit run src/healthshare_rag/app.py --server.address 127.0.0.1 --server.port 8502
```

Keep the virtual environment outside iCloud-synced Desktop/Documents folders on macOS. In this checkout, iCloud had offloaded compiled package files in the in-project `.venv` as `.icloud` placeholders, which caused NumPy, Pandas, and PyArrow import failures.

## Headless service and CLI

The `healthrag` executable, local stdio MCP adapter, and Streamlit workflows use `HealthRAGService` in `src/healthshare_rag/service.py`. Offline chat calls deterministic workflows directly. In OpenAI and Gemini modes, each turn and the full conversation go to the selected provider; the model chooses whether to answer, clarify, or invoke a workflow through the local MCP server. The MCP server validates patient scope before running a tool.

External agents should load the small bootstrap Skill at `src/healthshare_rag/skills/healthrag-cli/SKILL.md`, then discover only the capabilities relevant to the task:

```bash
healthrag --format json skills search "laboratory"
healthrag --format json skills describe lab-review
healthrag --format json tools search "timeline"
healthrag --format json tools describe healthrag.query_patient_records
healthrag --format json data query --patient P001 --query labs --lab-test creatinine
healthrag --format json data query --patient P001 --query medications
healthrag --format json data query --patient P001 --query vitals
healthrag --format json data summarize --patient P001 --group-by record_type
healthrag --format json data trend --patient P001 --measure creatinine
healthrag --format json data cohort --query conditions --term hypertension
healthrag --format json skills run lab-review --patient P001 --question "Review creatinine history"
healthrag --format json mcp list
```

Global `--limit`, `--cursor`, and `--fields` options bound list and record output. Use `--format text` for a human-readable representation. Skills and tool descriptions are loaded selectively; only the selected `describe` command returns full instructions or an input schema. `skills run` invokes an allowlisted deterministic workflow and never executes Skill scripts.

The CLI includes `skills list/search/describe/resource/run`, `tools list/search/describe/call`, `data query/filter/summarize/trend/cohort/inspect`, `mcp list`, and `doctor`. Tool invocation uses a fixed registry with argument validation. Data queries use approved record categories and date filters; arbitrary SQL and shell execution are not exposed.

The local CLI and stdio MCP adapter currently use a synthetic demo policy that scopes each request to its selected synthetic patient. This is not user authentication or production patient authorization. Do not point this demo at real patient data. The default database is `data/demo.sqlite` in a checkout when present, otherwise `~/.healthrag/demo.sqlite`; set `HEALTHSHARE_DB` to make the CLI, MCP server, and Streamlit app share a specific database file.

Service construction is read-only. Initialize the local synthetic database explicitly with `healthrag init`; use `--replay-fixtures` to ingest the bundled FHIR and HL7 fixtures. The Streamlit demo explicitly initializes its configured synthetic database at startup.

The Streamlit app seeds the replayable chart on first startup. Each synthetic patient has multiple dated visits. Records include demographics, encounters, vitals, labs, problems, medication requests, allergies, and notes, each with source evidence and version history. Ask explicitly to replay the bundled feeds when you want to demonstrate idempotent ingestion.

The interface uses a chat-first clinical cockpit pattern, informed by Counsel Health's public emphasis on continuous conversations and relevant chart context. In Assistant, name P001/P002/P003 or the synthetic patient's name for individual chart work, or ask an aggregate cohort question. The active patient follows the conversation for pronoun-based follow-ups; changing the patient name changes the focus. OpenAI and Gemini receive the full MCP tool catalog and select actions themselves; the server enforces the active patient scope. The Patient timeline, Reports & review, and Data pipeline workspaces retain the earlier UI's detailed source, report, review-packet, and replay views. The UI includes a side context panel, in-line patient/cohort visualizations, and expandable source details. The light palette adapts InterSystems' dark blue and teal brand cues; it is not a formal InterSystems UI theme.

In Streamlit, choose Offline, OpenAI, or Gemini mode. Example prompts:

- Summarize Demo Patient A's visits, conditions, and recent labs.
- Show P001's creatinine trend with dates, units, and source IDs.
- Review P001's medication list and allergies.
- Summarize P002's hospitalization and related notes.
- How many demo patients have hypertension?
- Show the cohort's creatinine trend by month.
- Create a source-linked encounter report for Demo Patient B.
- Summarize the authorized cohort's lab results in 2026.

Offline mode handles common chart, trend, and aggregate requests without an API key. In OpenAI and Gemini modes, every turn—including greetings and clarifications—is sent through the selected provider with the full conversation history and full MCP tool catalog. The model chooses tools, and the local MCP server enforces patient scope. Fixture replay is available to the model only through trusted local stdio MCP and should be called only for an explicit replay request. Open **Sources and analysis details** below an answer to review evidence. Patient trend and cohort requests can render line/bar charts alongside the response.

### Workflow Skills

In provider mode, the app supplies the available workflow Skill instructions with each request. The model chooses which guidance applies and which MCP tool to call; Skills do not grant additional permissions. The chart-review workflow covers longitudinal records, encounter review distinguishes structured events from narrative explanations, medication review reports only recorded orders/allergies, trend analysis keeps units separate, and cohort analysis returns aggregate counts plus descriptive monthly summaries.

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
- `analyze_patient_trends` — chronological lab/vital points and unit-safe arithmetic change.
- `summarize_cohort` — aggregate counts and numeric summaries across only the caller's authorized patient set; no patient-level rows.
- `get_patient_timeline` — latest accepted versions with provenance.
- `get_source_version_history` — all accepted versions for a citation, scoped to the explicit patient.
- `check_data_quality` — accepted-version/index state and data-quality summary. Remote callers receive patient-scoped fields; database-wide quarantine/conflict counts are withheld.
- `prepare_triage_packet` — fixture-only result.
- `generate_report_draft` — persists a deterministic draft.
- `replay_demo_fixtures` — local stdio only; replays bundled synthetic feeds after an explicit request.

Every patient-level tool validates the supplied patient ID on the backend; cohort aggregation uses only the caller's authorized patient set. Tools return either `{ok: true, ...}` or `{ok: false, error: {code, message}}`. Fixture replay is not listed or callable on remote HTTP. Initialize the synthetic database first, then run the local stdio server from the repository root:

```bash
healthrag init
python -m healthshare_rag.mcp_server
```

Or launch it in the MCP Inspector from this directory:

```bash
healthrag init
mcp dev src/healthshare_rag/mcp_server.py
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
export HEALTHRAG_MCP_ACCESS_POLICY='{"user-subject-from-token":{"patient_ids":["P001","P002","P003"],"permissions":["records:read","quality:read","cohort:read"]}}'
python -m healthshare_rag.mcp_server
```

The identity provider must issue a signed JWT access token whose `iss` matches the issuer, `aud` matches `HEALTHRAG_MCP_RESOURCE_URL`, and `sub` is present. The token must carry `healthrag:mcp` and the scope matching each allowed permission (`healthrag:records:read`, `healthrag:quality:read`, `healthrag:triage:prepare`, `healthrag:reports:write`, or `healthrag:cohort:read`). A tool is listed only when both its token scope and the configured user's permission allow it. Patient-specific tools additionally require the requested `patient_id` to be listed for that subject; cohort aggregation runs only over that subject's configured patient IDs. Configure signing algorithms with `HEALTHRAG_OIDC_ALGORITHMS` (default `RS256`; asymmetric algorithms only).

Keep the HTTP listener on localhost for development. For remote users, run behind a trusted TLS-terminating reverse proxy, set `HEALTHRAG_MCP_HOST` to the appropriate interface, and set the resource URL to the public HTTPS `/mcp` URL. Provision the access policy through deployment secrets/configuration, never commit user identities or credentials. Local stdio mode remains a trusted-process boundary and uses the synthetic demo policy; it is not remote-user authentication. Do not point either mode at real patient data. The database-wide quarantine and conflict totals are withheld from remote MCP callers. See the [MCP Python SDK authorization guide](https://github.com/modelcontextprotocol/python-sdk/blob/main/docs/run/authorization.md), [transport guide](https://py.sdk.modelcontextprotocol.io/run/), and [OpenAI MCP guide](https://developers.openai.com/api/docs/guides/tools-connectors-mcp).

## Optional LLM providers

The chat engine can use the offline demo, OpenAI, or Gemini. Enter an OpenAI or Gemini key in the sidebar, then click **Use key for this session**, or set `OPENAI_API_KEY` / `GEMINI_API_KEY` in the environment. Sidebar keys remain in the current Streamlit session's memory and are not written to the database or project files; use **Clear session key** to remove one. Optionally set `OPENAI_MODEL` (default `gpt-4.1-mini`) or `GEMINI_MODEL` (default `gemini-3.8-flash`). On macOS/Linux, for example: `export GEMINI_API_KEY='your-key'`. Do not put API keys in source files or commit them.

Gemini calls use Google's OpenAI-compatible Chat Completions endpoint through the OpenAI Python SDK. OpenAI and Gemini discover tools from the local MCP server and invoke those tools over MCP after the model requests them. API calls may incur costs. Providers receive the full synthetic conversation and evidence returned by the selected tools; do not use real records.

## Scope and current limitations

The supported ingestion subset is FHIR Bundle resources `Patient`, `Encounter`, `Observation` (laboratory and vital-sign categories), `Condition`, `MedicationRequest`, `AllergyIntolerance`, and `DocumentReference` with inline document attachment content, plus a narrow HL7 v2 ORU^R01 subset containing `MSH`, `PID`, `OBR`, and numeric `OBX`. These fixture-oriented parsers are not general-purpose FHIR validation or HL7 v2 parsing implementations. No live Epic endpoint, SMART OAuth flow, FHIR server façade, external document URL fetching, clinical validation, signature workflow, or production PHI protection is configured. Epic deployment endpoints and resource/search capabilities vary by organization; a production connection needs the target organization's app registration, least-privilege SMART scopes, endpoint capability checks, and security review. The aggregate analytics tools provide arithmetic and descriptive statistics only; monthly means are sparse-demo summaries, not validated population trends, and the sample is too small for quality measurement or statistical inference. Remote MCP has OIDC JWT verification and explicit per-subject patient/tool allowlists, but this prototype still lacks a user/tenant management system, managed authorization-policy storage, token issuance, rate limiting, and production operational controls. Local stdio and the Streamlit demo are synthetic demo scopes, not user authentication. Chat answers are educational and are not automatically claim-verified. Review current intended-use boundaries against the [FDA Clinical Decision Support Software guidance (January 29, 2026)](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software).

### Product and interoperability references

- [Counsel Health](https://www.counselhealth.com/) publicly describes a conversational patient front door with ongoing context; its [EHR design article](https://www.counselhealth.com/blog/why-we-built-our-own-ehr) discusses context-aware summaries and a purpose-built interface. The local chat-first cockpit borrows these interaction principles, not Counsel's private product implementation.
- [Epic's FHIR interface catalog](https://open.epic.com/Interface/FHIR) and [technical specifications](https://open.epic.com/TechnicalSpecifications) document a standards-based exchange surface whose available resources, search parameters, and behavior are organization-specific. A real Epic integration still needs the target organization's app registration, SMART OAuth configuration, endpoint discovery/capability checks, and security approval.
- Cohort counts here are exploratory summaries. A production quality measure needs a defined population, numerator/denominator logic, exclusions, and terminology value sets; see [CMS eCQM Basics](https://ecqi.healthit.gov/sites/default/files/eCQM-Basics-February-2026.pdf#page=1).

## Demo acceptance walkthrough

1. Ask for a patient by ID or name; confirm the context panel switches to that chart. Ask a follow-up with a pronoun and confirm the prior patient focus carries forward.
2. Ask for P001's creatinine trend and compare its dated points, chart, units, and evidence IDs to the timeline.
3. Ask how many demo patients have hypertension; confirm the cohort answer contains aggregate counts without patient-level rows.
4. Ask for the cohort's creatinine trend by month; confirm measure/unit-separated averages, chart, aggregate evidence ID, and sparse-data caveat.
5. Ask for a patient report; confirm the deterministic draft retains claim citations and the evidence panel lists its source IDs.
6. In the CLI or MCP Inspector, discover and call `analyze_patient_trends` and `summarize_cohort`. The cohort permission is separately gated as `cohort:read`.

Changed-payload conflict, unresolved/ambiguous identity, missing/unknown normalization, and prompt-injection handling can be exercised through the workflow functions with modified synthetic fixture payloads. These are not activated by the one-click demo fixture.

The maintained application path is the Streamlit app, shared service, and workflow module.

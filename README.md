# HealthRAG synthetic EHR assistant

An educational, synthetic-data-only healthcare records assistant. OpenAI and Gemini decide whether to answer, clarify, or call patient-history, trend, cohort, and report workflows through MCP. The project also includes Offline workflows, FHIR/HL7 fixtures, a CLI, and timeline, report-review, and data-pipeline workspaces. It is not medical advice and must not be used with real patient data.

The Streamlit UI is prompt-first: name a demo patient for chart-specific questions, or ask for an aggregate across the cohort. Patient trends render dated line charts; cohort prompts can return distributions and month-bucketed measure averages. Source IDs and aggregate references stay attached to evidence details. The layout follows a minimal clinical-cockpit pattern, with conversational chart review and a compact context panel.

## Quick start

From the repository root, use Python 3.11 or newer. Keep the virtual environment outside iCloud-synced folders on macOS.

```bash
python3 -m venv ~/.venvs/healthshare_rag
source ~/.venvs/healthshare_rag/bin/activate
python -m pip install -e ".[web,llm,mcp]"
healthrag init --replay-fixtures
python -m streamlit run src/healthshare_rag/app.py --server.address 127.0.0.1 --server.port 8502
```

For a reproducible Python 3.14 environment, use the committed `uv.lock` with uv 0.13.10. Activate an environment outside the repository, then run:

```bash
python3.14 -m venv ~/.venvs/healthshare_rag
source ~/.venvs/healthshare_rag/bin/activate
uv sync --active --locked --extra web --extra llm --extra mcp --python 3.14
```

This syncs the active environment from the lock while keeping the optional dependency groups declared in `pyproject.toml`. The project ranges remain unchanged.

The app defaults to the existing runtime. To use Agno for OpenAI turns, install its optional pinned integration and set the selector before starting Streamlit:

```bash
uv sync --active --locked --extra web --extra agno --python 3.14
export HEALTHRAG_AGENT_RUNTIME=agno
```

Agno uses its `Agent` with OpenAI Responses and the local stdio MCP server. It also exposes local `add`, `subtract`, `multiply`, `divide`, `exponentiate`, and `square_root` calculator functions from the [Agno Calculator toolkit](https://docs.agno.com/tools/toolkits/local/calculator), restricted with `include_tools`; no external-search toolkit is used. Calculator use is limited to arithmetic on user-specified values or facts retrieved through MCP first, and it must not be used for dosing, diagnosis, risk scoring, or recommendations. Offline mode stays on the deterministic legacy workflow. Gemini continues through the legacy provider adapter in this milestone. To run the Agno integration tests, sync `--extra test --extra agno` and run `python -m unittest discover -s tests -v`.

The local stdio MCP catalog also includes a bounded PubMed search over fixed general topic/focus categories. It sends only mapped generic search terms, never the chat prompt or chart content. Returned abstracts are untrusted external literature and stay separate from chart evidence; the adapter returns a `knowledge_unavailable` warning if PubMed cannot be reached. This search is denied on Streamable HTTP.

The local stdio MCP catalog also includes `lookup_rxnorm_concept` for three fixed generic names present in the synthetic charts: amlodipine, albuterol, and levothyroxine. It performs normalized RxNorm concept mapping only; it does not interpret a patient's medication list, provide DailyMed labels, or offer dosing, interaction, or clinical advice. The lookup sends only the selected allowlisted generic name to RxNav and is denied on Streamable HTTP. If RxNav is unavailable, the tool returns a warning; there is no offline RxNorm fallback, though local chart tools remain available. It uses NLM's documented `findRxcuiByString` and `getRxConceptProperties` APIs ([normalized search](https://lhncbc.nlm.nih.gov/RxNav/APIs/api-RxNorm.findRxcuiByString.html), [concept properties](https://lhncbc.nlm.nih.gov/RxNav/APIs/api-RxNorm.getRxConceptProperties.html), [API overview and rate guidance](https://lhncbc.nlm.nih.gov/RxNav/APIs/index.html)). RxNav's drug interaction feature was discontinued on January 2, 2024, and this app does not provide interaction advice ([NLM FAQ](https://lhncbc.nlm.nih.gov/RxNav/information/FAQs.html)).

This product uses public RxNorm data from the U.S. National Library of Medicine (NLM), part of NIH/HHS. NLM is not responsible for this product and does not endorse or recommend it ([NLM RxNav API overview](https://lhncbc.nlm.nih.gov/RxNav/APIs/index.html)).

## Optional Synthea population and MongoDB store

The population workflow generates FHIR R4 transaction Bundles with the official [Synthea v4.0.0 release](https://github.com/synthetichealth/synthea/releases/tag/v4.0.0) inside a local Docker image. The release JAR is verified against SHA-256 ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1; the fixed profile uses seed 27001, reference date 2025-01-01, Massachusetts, one generator thread, and 20 patients by default (the supported range is 10–20). Synthea's `exporter.years_of_history=0` disables history filtering, and `-o false` disables population overflow so each run emits exactly the requested patient count. A deterministic manifest records these arguments/configuration, patient IDs, raw and unique resource counts, per-Bundle hashes, total bytes, population hash, and manifest hash.

The upstream v4.0.0 release metadata has a known discrepancy: its release JAR reports embedded build metadata v3.4.0-18-ga07a65555. The manifest records the release tag/commit and this reported embedded version separately; see [upstream issue #1698](https://github.com/synthetichealth/synthea/issues/1698). The generator requires Java 17+, supplied inside the pinned Temurin Docker image. Generated data and manifests are ignored under data/synthea/ and must not be committed.

Install the optional Mongo driver, prepare a local password file, build the generator image, and generate the default 20-patient population:

```bash
uv sync --active --locked --extra mongo --extra web
cp .env.mongo.example .env.mongo
# Replace the example value with a unique URL-safe password of 24–128 characters.
make synthea-generate
make mongo-up
make mongo-import
```

Set SYNTHEA_COUNT=10–20, SYNTHEA_SEED, SYNTHEA_REFERENCE_DATE, or SYNTHEA_RUN_DIR to choose a generation run. Existing run directories are never overwritten. MongoDB uses the separate pinned mongo:8.0.38-noble service, bound only to 127.0.0.1:27018, in Compose project healthrag-synthea-mongo with volume healthrag-synthea-mongodb-data. It does not change the HAPI/PostgreSQL sandbox in infra/compose.yaml.

The importer verifies the manifest and every Bundle hash, patient identity, and patient reference before repeatable upserts. It caps each Bundle at 32 MiB, each resource at 2 MiB, generated population Bundles at 500,000,000 bytes total and 500,000 resources, serialized Mongo resource documents at 500,000,000 bytes total, and each Mongo write batch at 8 MiB. The Mongo payload budget counts serialized upsert documents only; it excludes Docker image/engine overhead and Mongo index overhead. The import result reports the serialized Mongo payload byte count. Mongo indexes patient, resource type, and resource ID. Each Mongo database keeps one active manifest; import rejects a different run in the same database, so import another population with a separate database such as `MONGO_DATABASE=healthrag_synthea_run2 make mongo-import`. The Mongo reader validates each resource against the active manifest and its stored integrity hash, scopes searches to one authorized patient, sorts dated records newest-first, and bounds each response. The app and local MCP service use SQLite by default. A local `.env.mongo` file does not start Docker or change the selected backend; set `HEALTHRAG_DATA_BACKEND=mongo` to opt into Mongo. Mongo mode connects the chat and patient timeline to the imported FHIR population. It exposes patient chart reads only; SQLite-only cohort, notes search, trend, report, triage, and feed-replay workflows remain unavailable in that mode. To run with Mongo, install the optional driver (`uv sync --active --locked --extra mongo --extra web`), set `HEALTHRAG_DATA_BACKEND=mongo`, and launch the app after `make mongo-up` and `make mongo-import`. This is not a FHIR HTTP endpoint, and it does not import the population into HAPI.

In Streamlit, the sidebar's **Patient data source** selector switches the current session between Local SQLite and MongoDB · Synthea. It initializes from `HEALTHRAG_DATA_BACKEND` and is passed through to provider MCP children; it does not start Docker. CLI and standalone MCP processes continue to use the environment setting. See the [technical report](docs/technical-report.md) for the UI, report workflow, and connectivity details.

The image follows the [official MongoDB Docker image](https://hub.docker.com/_/mongo), and the importer uses MongoDB's [official asynchronous PyMongo API](https://www.mongodb.com/docs/languages/python/pymongo-driver/current/async/).

## Optional local HAPI FHIR R4 sandbox

The repository includes an isolated HAPI FHIR JPA server and PostgreSQL sandbox for interoperability work. The HAPI image is pinned to `hapiproject/hapi:v8.12.0-2`; PostgreSQL is pinned to `postgres:16.16-bookworm`. HAPI is published only on `127.0.0.1:8080`; PostgreSQL has no host port. This sandbox uses synthetic fixtures only. The app can use the separate Mongo Synthea data path described above; selecting the HAPI HTTP backend at runtime remains deferred.

Install the optional HTTP dependency, set a local database password, then start the services and seed the fixture:

```bash
python -m pip install -e ".[fhir-http]"
cp .env.example .env
# Edit .env and replace FHIR_SANDBOX_POSTGRES_PASSWORD with a local random password.
make fhir-up
make fhir-verify
make fhir-seed
```

The packaged sandbox CLI is available as `python -m healthshare_rag.fhir_sandbox`; the Make targets use this module entry point.

`make fhir-seed` checks that `/fhir/metadata` advertises FHIR R4 4.0.1, calls the FHIR R4 `$validate` operation for each fixture entry, and stops if the result has a malformed issue list or any error/fatal issue. It then sends a transaction Bundle of `PUT` requests using each resource's existing logical ID and references. When the fixture contains multiple versions of one resource, it validates each version and seeds the highest numeric `meta.versionId`. Fixture files/direct objects are bounded to 2 MiB, and each validation/transaction request body to 1 MiB. It finishes by searching for `Patient?_id=fhir-p001` and checking the returned synthetic identity. `make fhir-up` validates the effective local password from `.env` or the process environment, rejects the example/duplicate/interpolated values, and does not print the secret. Set `FHIR_SANDBOX_VALIDATE_PROFILE` in `.env` to apply an additional canonical profile during `$validate`.

To stop the local services, run `make fhir-down`. To erase the sandbox database volume, use `CONFIRM_FHIR_RESET=DELETE make fhir-reset`; the target stops/removes this Compose project's containers and removes only the named `healthrag-fhir-sandbox-postgres-data` volume. No command starts or resets Docker automatically during tests or app startup.

The HAPI image, PostgreSQL environment, and R4 configuration follow the [official HAPI JPA server starter](https://github.com/hapifhir/hapi-fhir-jpaserver-starter). Validation uses the [FHIR R4 `$validate` operation](https://hl7.org/fhir/R4/resource-operation-validate.html). Container startup and live validation require Docker and have not been verified in this environment. HAPI runtime selection in the app and broader adapter contract coverage remain out of scope for this sandbox slice. The generated Synthea population is stored in Mongo by the separate workflow above; it is not seeded into HAPI here.

The detailed guide covers workflows, citations, analytics, CLI, MCP, and configuration: [docs/healthshare_rag.md](docs/healthshare_rag.md).

## Project layout

- `src/healthshare_rag/` — Streamlit app, shared service, deterministic workflows, CLI, MCP adapter, Skills, and synthetic FHIR/HL7 fixtures.
- `data/` — local mutable demo database, ignored by Git.
- `tests/` — unittest suite, kept outside the application package.
- `docs/` — detailed project and MCP guide, plus the [technical report](docs/technical-report.md).
- `pyproject.toml` — package metadata and optional dependency groups; `uv.lock` records a reproducible dependency resolution.

Run the core tests from the repository root with `python -m pip install -e ".[test]"` followed by `python -m unittest discover -s tests -v`. For the Agno integration test, install `.[test,agno]`.

In OpenAI and Gemini modes, each turn and the full chat history go to the selected model. It chooses whether to answer, clarify, or call a workflow through MCP; patient scope is enforced by the MCP server. For local MCP use, run `python -m healthshare_rag.mcp_server` over trusted stdio. Remote Streamable HTTP requires an external OIDC provider and explicit per-user patient/tool policy; see the detailed guide before exposing an endpoint.

# HealthShare technical report

**Prepared:** December 3, 2026

**Scope:** Current synthetic-data Streamlit application and the backend/reporting changes in this checkout.

## Summary

HealthShare is an educational clinical-records assistant built around synthetic patient data. The Streamlit app now lets each browser session choose Local SQLite or the imported Synthea MongoDB store. Chat, patient timeline, report review, and data-pipeline views share a `HealthRAGService`; provider-backed chat routes through a local stdio MCP child, while offline chat calls deterministic workflows directly.

SQLite remains the complete workflow store. MongoDB provides bounded, patient-scoped FHIR chart reads and timelines. Report drafts are deterministic and source linked. The report review page renders record-count bars, line charts for measures with multiple dates, and a compact table for one-date measurements.

## Design and request flow

```mermaid
flowchart LR
    U[User] --> UI[Streamlit interface]
    UI --> R[Chat runtime]
    R -->|Offline| S[HealthRAGService]
    R -->|OpenAI / Gemini| MCP[Local stdio MCP child]
    MCP --> S
    S --> DB{Selected data store}
    DB --> SQL[(SQLite)]
    DB --> Mongo[(MongoDB Synthea FHIR)]
    SQL --> W[Deterministic workflows]
    W --> SQL
```

The UI exposes an early **Patient data source** selector so service construction uses the chosen backend. Its initial value comes from `HEALTHRAG_DATA_BACKEND` (SQLite by default); the Streamlit selection is held in that browser session and is not written to process configuration. Switching stores clears chat and patient-focus state so records from the previous store are not carried into the new context. The selected backend is also passed to provider MCP children, including Agno, so the tool catalog and the service agree with the UI.

## Database connectivity

| Store | Connection and selection | Supported workflows |
|---|---|---|
| SQLite | File path from `HEALTHSHARE_DB`; otherwise the checkout’s `data/demo.sqlite` when present, then `~/.healthrag/demo.sqlite`. Default backend; select **Local SQLite** in the app. | Patient records and timeline, note search, trend analysis, cohort summaries, deterministic reports, review annotations, data quality, and synthetic feed replay. |
| MongoDB | Select **MongoDB · Synthea** in the app or set `HEALTHRAG_DATA_BACKEND=mongo` for non-UI processes. Requires the `mongo` extra and an already imported population. The reader uses `HEALTHRAG_MONGO_URI` or credentials in `.env.mongo`, with database/collection overrides through `HEALTHRAG_MONGO_DATABASE`, `HEALTHRAG_MONGO_COLLECTION`, `MONGO_DATABASE`, and `MONGO_COLLECTION`. The documented local Compose service listens on `127.0.0.1:27018`. | Bounded, patient-scoped Synthea FHIR reads and patient timelines. SQLite-only cohort, note search, trend, report, triage, and feed-replay workflows are not available in Mongo mode. |

The Mongo reader uses the asynchronous PyMongo client through `MongoFHIRBackend`. Imported records are checked against the active population manifest and stored hashes; queries are scoped to one patient and bounded by record and byte limits. Selecting Mongo does not start Docker or import data. The separate HAPI/PostgreSQL sandbox is not selected by the app and is not connected to this runtime path.

## Report generation and source references

`generate_report_draft` builds report claims from accepted backend records without asking an LLM to create or change report facts. Draft metadata captures the report type and version, generation time, evidence snapshot/version, and note-search index snapshot. Reference validation checks that each source ID exists and belongs to the selected patient; it does not establish that a source semantically supports claim wording. Claim support annotations remain a separate local demo review action.

Claims use compact numbered references such as `[3]`. Each report carries a source index mapping those numbers to the stable version-aware `SRC-…` evidence IDs and source metadata. The review page keeps the claim list compact and opens source records and original payloads only when requested. Existing saved drafts without the newer visualization/reference fields remain readable through UI fallbacks.

Report visualization data is derived only from records whose claim references passed validation. The review page shows record counts as a bar chart, a line chart for measures with at least two distinct dates, and a compact table for one-date or undated measurements. Measures and units remain separate. The Markdown download contains the count summary, dated values, numbered references, and source index; the charts are rendered in the review UI rather than embedded as images in the Markdown file.

## User interface

The interface uses a white canvas, restrained teal accents, smaller controls, lighter borders, and simpler chat surfaces. A local inline SVG wordmark sits above the source selector in the sidebar. No logo, icon, or charting dependency is fetched from a third party.

The sidebar combines workspace navigation, backend and answer-engine selectors, capability notes, and provider-key controls. The assistant remains prompt-first with patient/cohort context alongside the chat. Patient Timeline presents a responsive profile card with the supplied name, patient ID, available demographic fields, profile status, and source evidence. Missing demographic values are omitted instead of inferred; displayed values are HTML escaped. Decorative SVG icons are marked hidden from assistive technology while the adjacent labels remain visible.

The Reports & review workspace provides report type selection, draft generation, saved-draft selection, Markdown download, visual summaries, claim review annotations, expandable source details, and the separate simulated review-packet fixture. Other workspaces continue to expose patient timelines and the synthetic data pipeline.

## Runtime and dependencies

No new runtime package was added for these changes. The UI uses Streamlit and Pandas from the existing `web` extra; Mongo requires the existing optional PyMongo `mongo` extra. The current app and package set were checked with Python 3.14.7 in `/Users/a4/.venvs/healthshare_rag`.

OpenAI and Gemini modes send the conversation and retrieved synthetic evidence through the selected provider. Provider calls use the local MCP boundary for chart workflows, and the MCP child receives only the backend and database settings required for that turn. Do not use real patient information with this educational app.

## Verification

- Existing suite: **132 tests passed** using the project virtual environment plus the existing local Agno package tree; this includes the optional Agno integration test.
- Dependency check: `pip check` in the project virtual environment reported **No broken requirements found**.
- UI smoke review: the app started on localhost with SQLite and was inspected in headless Chrome at 1440 × 1100. The sidebar selector/wordmark, patient profile card, report count chart, and dated-measurement view rendered. The in-app browser control was not available in this session, so local Chrome was used for the visual check.
- Backend switch: selecting MongoDB surfaced the expected `mongo_not_ready` state because no verified Mongo population was reachable from this preview. Returning to Local SQLite restored the app. Docker was not started.
- The base Anaconda Python 3.10 environment is not the app environment and has unrelated `pip check` conflicts in its own Anaconda packages. The documented project environment is Python 3.11+ and its dedicated virtual environment passed the dependency check.

## Current limits

This prototype is for synthetic educational records, not medical advice or production PHI. Mongo mode intentionally has fewer workflows than SQLite. Report citation resolution is not semantic claim validation, review annotations are not authenticated clinical attestations, and the visual summaries are descriptive only. No live provider request or live Mongo/HAPI connectivity was part of this verification.

## Implementation references

- [Streamlit application](../src/healthshare_rag/app.py)
- [Shared service and backend selection](../src/healthshare_rag/service.py)
- [Legacy runtime contract](../src/healthshare_rag/runtime.py)
- [Agno runtime](../src/healthshare_rag/agno_runtime.py)
- [Mongo FHIR reader](../src/healthshare_rag/fhir_mongo.py)
- [Report workflow](../src/healthshare_rag/workflows.py)
- [Timeline and review UI](../src/healthshare_rag/workspace_views.py)
- [Theme and profile-card styles](../src/healthshare_rag/theme.css)

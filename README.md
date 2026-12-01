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

The detailed guide covers workflows, citations, analytics, CLI, MCP, and configuration: [docs/healthshare_rag.md](docs/healthshare_rag.md).

## Project layout

- `src/healthshare_rag/` — Streamlit app, shared service, deterministic workflows, CLI, MCP adapter, Skills, and synthetic FHIR/HL7 fixtures.
- `data/` — local mutable demo database, ignored by Git.
- `tests/` — unittest suite, kept outside the application package.
- `docs/` — detailed project and MCP guide.
- `pyproject.toml` — package metadata and optional dependency groups.

Run the tests from the repository root with `python -m pip install -e ".[test]"` followed by `python -m unittest discover -s tests -v`.

In OpenAI and Gemini modes, each turn and the full chat history go to the selected model. It chooses whether to answer, clarify, or call a workflow through MCP; patient scope is enforced by the MCP server. For local MCP use, run `python -m healthshare_rag.mcp_server` over trusted stdio. Remote Streamable HTTP requires an external OIDC provider and explicit per-user patient/tool policy; see the detailed guide before exposing an endpoint.

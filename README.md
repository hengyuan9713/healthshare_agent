# HealthRAG synthetic EHR assistant

An educational, synthetic-data-only healthcare records assistant. The demo brings together a Streamlit interface, a shared Python service, replayable FHIR/HL7 fixtures, traceable report drafts, a CLI, and MCP tools. It is not medical advice and must not be used with real patient data.

## Quick start

From the repository root, use Python 3.11 or newer. Keep the virtual environment outside iCloud-synced folders on macOS.

```bash
python3 -m venv ~/.venvs/healthshare_rag
source ~/.venvs/healthshare_rag/bin/activate
python -m pip install -e ".[web,llm,mcp]"
healthrag init --replay-fixtures
python -m streamlit run healthshare_rag/app.py --server.address 127.0.0.1 --server.port 8502
```

The detailed guide covers the workspace, workflows, citations, CLI, MCP, and configuration: [healthshare_rag/README.md](healthshare_rag/README.md).

## Project layout

- `healthshare_rag/` — Streamlit app, shared service, deterministic workflows, CLI, MCP adapter, Skills, and synthetic FHIR/HL7 fixtures.
- `tests/` — unittest suite, kept outside the application package.
- `pyproject.toml` — package metadata and optional dependency groups.

Run the tests from the repository root with `python -m pip install -e ".[test]"` followed by `python -m unittest discover -s tests -v`.

For local MCP use, run `python -m healthshare_rag.mcp_server` over trusted stdio. Remote Streamable HTTP requires an external OIDC provider and explicit per-user patient/tool policy; see the detailed guide before exposing an endpoint.

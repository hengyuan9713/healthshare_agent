# HealthShare-inspired clinical RAG agent lab

Educational project using synthetic data only. Not affiliated with InterSystems. Not suitable for real patient records or clinical decisions.

## Quick start

Use Python 3.10+ in a fresh virtual environment (recommended). On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m notebook HealthShare_RAG_Agent.ipynb
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead. Run notebook cells top to bottom. They create the SQLite database and optionally export an equivalent app to `rag_webapp/`.

## Launch the ready-made app

From the extracted project directory:

```bash
python -m streamlit run app.py
```

Select a synthetic patient and choose Offline mode. Example questions:
- What is the latest creatinine result?
- Why was the patient hospitalized and what was the creatinine history?
- Summarize the patient history and labs.

Open the evidence expander to inspect the actual retrieved rows and notes. For P001, the latest creatinine is 1.0 mg/dL on 2026-03-08 (L03). P002 has a different result (L05).

## Optional LLM agent

Set `OPENAI_API_KEY` securely in your terminal environment before launching Jupyter or Streamlit. Set `OPENAI_MODEL` if you want to override the default `gpt-4.1-mini` with another tool-capable model you can access. Choose LLM mode in the app, or set `RUN_LLM = True` in the notebook. API calls may incur costs. Synthetic question and retrieved evidence are transmitted to the API. Do not use real records.

## Test

```bash
python -m unittest -v test_healthrag.py
```

## Files
- `HealthShare_RAG_Agent.ipynb` — executable tutorial, with saved offline outputs
- `healthrag.py` — database, retrieval, tools, agent logic
- `app.py` — Streamlit UI
- `test_healthrag.py` — five unit tests, including a mocked API round trip
- `requirements.txt` — dependencies

## Scope and limits
SQLite persists records; the small lexical TF-IDF index is built in memory per patient. The offline engine is deterministic, not an LLM. The LLM engine uses a bounded tool loop and fixed parameterized read-only queries. The model cannot override the selected patient in tool arguments. Patient selection is not authentication; the app is a local single-user teaching demo, with no real user permissions, clinical validation, automated claim verification or production PHI safeguards. Visible chat history is display-only; questions are independent. The live API and Streamlit UI require external configuration/dependencies and were not run in the authoring environment. Notebook offline execution and unit tests were verified.

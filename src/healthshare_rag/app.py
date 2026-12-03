"""Prompt-routed HealthRAG clinical-records demo UI."""
from __future__ import annotations

import os
from pathlib import Path
import re

import pandas as pd
import streamlit as st

if __package__:
    from .agent_adapter import safe_provider_error_message
    from .healthrag import MONGO_SYSTEM, UNIFIED_SYSTEM, is_cohort_request, report_request_type
    from .service import HealthRAGError, HealthRAGService, configured_data_backend, default_database_path
    from .runtime import RequestContext, RuntimeOptions, create_agent_runtime, run_agent_runtime_sync
    from .trace_support import trace_evidence_payload, unverified_citations
    from .workspace_views import render_data_pipeline, render_patient_timeline, render_reports_review
else:  # pragma: no cover - supports `streamlit run app.py` from package folder
    from agent_adapter import safe_provider_error_message
    from healthrag import MONGO_SYSTEM, UNIFIED_SYSTEM, is_cohort_request, report_request_type
    from service import HealthRAGError, HealthRAGService, configured_data_backend, default_database_path
    from runtime import RequestContext, RuntimeOptions, create_agent_runtime, run_agent_runtime_sync
    from trace_support import trace_evidence_payload, unverified_citations
    from workspace_views import render_data_pipeline, render_patient_timeline, render_reports_review


st.set_page_config(page_title="HealthShare Clinical Assistant", page_icon="🩺", layout="wide")
st.markdown(
    f"<style>{Path(__file__).with_name('theme.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)
DB = default_database_path()
AGENT_RUNTIME = create_agent_runtime()

if "runtime_data_backend" not in st.session_state:
    st.session_state["runtime_data_backend"] = configured_data_backend()
st.sidebar.markdown(
    """<div class="healthshare-brand">
      <svg class="healthshare-brand__mark" viewBox="0 0 40 40" aria-hidden="true" focusable="false">
        <rect x="1" y="1" width="38" height="38" rx="11" fill="#167c80"/>
        <path d="M8 21h6l3.2-7.3 5.1 13.2 3.7-8.1 2.2 2.2H32" fill="none"
          stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <span class="healthshare-brand__copy">
        <strong>HealthShare</strong>
        <span>Synthetic EHR workspace</span>
      </span>
    </div>""",
    unsafe_allow_html=True,
)
selected_data_backend = st.sidebar.selectbox(
    "Patient data source",
    ["sqlite", "mongo"],
    key="runtime_data_backend",
    format_func=lambda value: {"sqlite": "Local SQLite", "mongo": "MongoDB · Synthea"}[value],
    help="Choose the chart store for this Streamlit session. MongoDB requires an imported Synthea population.",
)


@st.cache_resource
def application_service(database_path, data_backend):
    service = HealthRAGService(database_path, data_backend=data_backend)
    service.initialize_demo_data()
    if service.data_backend == "sqlite":
        service.ingest_demo_fixtures(service.demo_context("streamlit"))
    return service


try:
    service = application_service(DB, selected_data_backend)
except HealthRAGError as exc:
    st.error(f"{exc.code}: {exc.message}")
    st.stop()
except Exception:
    st.error(f"Could not activate the selected {selected_data_backend.upper()} data source. Check the optional Mongo driver, connection settings, and imported population.")
    st.stop()
patients = service.list_patients()
patient_labels = {row["patient_id"]: row["name"] for row in patients}
if st.session_state.get("_healthrag_data_backend") != service.data_backend:
    for state_key in ("messages", "active_patient_id", "last_request_scope", "workspace_patient_id"):
        st.session_state.pop(state_key, None)
    st.session_state["_healthrag_data_backend"] = service.data_backend
if st.session_state.get("active_patient_id") not in patient_labels:
    st.session_state.pop("active_patient_id", None)
if st.session_state.get("workspace_patient_id") not in patient_labels:
    st.session_state["workspace_patient_id"] = next(iter(patient_labels), "")
PATIENT_ALIASES = {
    "P001": ("demo patient a", "patient a"),
    "P002": ("demo patient b", "patient b"),
    "P003": ("demo patient c", "patient c"),
}


def _activate_session_key(active_state_key, input_state_key):
    key_value = st.session_state.get(input_state_key, "").strip()
    if key_value:
        st.session_state[active_state_key] = key_value
    else:
        st.session_state.pop(active_state_key, None)


def _clear_session_key(active_state_key, input_state_key):
    st.session_state.pop(active_state_key, None)
    st.session_state[input_state_key] = ""


def _explicit_patient_mentions(question):
    text = question.casefold()
    matches = set()
    for patient_id, name in patient_labels.items():
        if re.search(rf"\b{re.escape(patient_id.casefold())}\b", text):
            matches.add(patient_id)
        if name.casefold() in text:
            matches.add(patient_id)
        for alias in PATIENT_ALIASES.get(patient_id, ()):
            if re.search(rf"\b{re.escape(alias)}\b", text):
                matches.add(patient_id)
    return sorted(matches)


def _mongo_patient_choice_text():
    return "; ".join(f"{patient_id} — {name}" for patient_id, name in patient_labels.items())


def _assistant_system(focus_id=None, ambiguous_patients=False):
    if ambiguous_patients:
        focus = "The request names multiple individual demo patients. Ask which one to focus on; do not query patient or cohort data."
    elif focus_id:
        scope = (
            "Only bounded patient-scoped FHIR chart reads are available from Mongo."
            if service.data_backend == "mongo"
            else "Patient-specific tools are scoped to this patient; summarize_cohort remains aggregate-only over the demo cohort."
        )
        focus = f"Current patient focus: {focus_id} — {patient_labels[focus_id]}. {scope}"
    else:
        focus = (
            "No patient focus has been set. Ask the user to name one of the synthetic patients shown in the sidebar before a chart query."
            if service.data_backend == "mongo"
            else "No patient focus has been set. Ask the user to name a demo patient before any individual-chart query."
        )
    if service.data_backend == "mongo":
        focus += (
            " The active data source is the imported Synthea MongoDB population. Use query_patient_records "
            "for patient, observation, encounter, condition, medication, allergy, or document-reference data. "
            "Results are bounded and can report truncation. No SQLite-backed cohort, notes-search, report, "
            "triage, or feed-replay workflow is available in this mode."
        )
        focus += " Available synthetic patient IDs and names: " + _mongo_patient_choice_text() + "."
    instructions = [
        MONGO_SYSTEM if service.data_backend == "mongo" else UNIFIED_SYSTEM,
        focus,
        "You own routing for every user turn. Read the complete conversation, then answer directly, ask one concise clarification, or call the most relevant workflow through the discovered MCP tools. The app does not select tools for you. Tool results are current evidence; never treat previous assistant messages as evidence.",
    ]
    skill_ids = []
    available_skills = service.list_skills() if service.data_backend == "sqlite" else []
    for summary in available_skills:
        skill_id = summary["name"]
        if skill_id == "healthrag-cli":
            continue
        try:
            skill = service.describe_skill(skill_id)
        except HealthRAGError:
            continue
        instructions.append(
            f"Available workflow Skill — {skill['name']} ({skill['description']}). "
            f"Apply it when relevant:\n{skill['instructions']}"
        )
        skill_ids.append(skill_id)
    return "\n\n".join(instructions), skill_ids


def _assistant_tool_names(question, cohort=False, pipeline=False):
    """Expose only tools relevant to this turn; state-changing ingestion is opt-in."""
    if service.data_backend == "mongo":
        return ["query_patient_records"]
    if pipeline:
        return ["replay_demo_fixtures"]
    if cohort:
        return ["summarize_cohort"]
    text = question.casefold()
    names = ["query_patient_records", "search_notes"]
    trend_terms = (
        "trend", "trajectory", "over time", "changed", "change", "compare",
        "chart", "plot", "graph", "visual",
    )
    if any(term in text for term in trend_terms):
        names.append("analyze_patient_trends")
    if report_request_type(question):
        names.append("generate_report_draft")
    return names


def _display_value(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, list):
        return ", ".join(_display_value(item) for item in value if item not in (None, "")) or "—"
    if isinstance(value, dict):
        return "; ".join(
            f"{key.replace('_', ' ').capitalize()}: {_display_value(item)}"
            for key, item in value.items() if item not in (None, "", [], {})
        ) or "—"
    return str(value)


def _trace_action(step):
    labels = {
        "query_patient_records": "Read patient chart records",
        "search_notes": "Search narrative notes",
        "analyze_patient_trends": "Analyze dated measure trend",
        "summarize_cohort": "Aggregate authorized cohort",
        "generate_report_draft": "Generate source-linked report draft",
        "generate_patient_report": "Generate source-linked report draft",
        "query_records": "Read patient chart records",
        "replay_demo_fixtures": "Replay synthetic interoperability feeds",
        "search_pubmed_literature": "Search external public literature",
        "lookup_rxnorm_concept": "Look up external RxNorm concept",
    }
    return labels.get(step.get("tool"), str(step.get("tool", "Workflow")).replace("_", " ").capitalize())


def _record_trace_rows(step, payload):
    rows = []
    action = _trace_action(step)
    if isinstance(payload, dict):
        records = payload.get("records") or payload.get("results") or []
        for row in records:
            if not isinstance(row, dict):
                continue
            normalized = row.get("normalized") if isinstance(row.get("normalized"), dict) else {}
            label = (normalized.get("test") or normalized.get("display") or normalized.get("reason")
                     or normalized.get("medication") or normalized.get("allergen") or normalized.get("name")
                     or normalized.get("text") or row.get("name") or row.get("title") or row.get("text")
                     or row.get("record_type") or "Record")
            value = normalized.get("value", row.get("value"))
            unit = normalized.get("unit", row.get("unit"))
            detail = f"{label}: {_display_value(value)} {unit or ''}".strip() if value is not None else _display_value(label)
            effective = row.get("effective")
            if isinstance(effective, dict):
                effective = effective.get("value")
            effective = (effective or row.get("observed_at") or row.get("visit_date")
                         or row.get("note_date") or row.get("publication_date"))
            rows.append({
                "Activity": action,
                "Finding": detail,
                "Date": _display_value(effective),
                "Evidence ID": row.get("evidence_id") or row.get("record_id") or row.get("lab_id") or row.get("note_id") or "—",
                "Source": row.get("source") or "",
                "URL": row.get("url") or "",
            })
        for point in payload.get("points", []) if isinstance(payload.get("points"), list) else []:
            rows.append({
                "Activity": action,
                "Finding": f"{point.get('display') or payload.get('measure')}: {point.get('value')} {point.get('unit') or ''}".strip(),
                "Date": point.get("date") or "—",
                "Evidence ID": point.get("evidence_id") or "—",
            })
        for claim in payload.get("claims", []) if isinstance(payload.get("claims"), list) else []:
            if isinstance(claim, dict):
                for source_id in claim.get("source_ids") or ["No source reference"]:
                    rows.append({
                        "Activity": action,
                        "Finding": claim.get("text", "Report claim"),
                        "Date": "—",
                        "Evidence ID": source_id,
                    })
        for item in payload.get("category_counts", []) if isinstance(payload.get("category_counts"), list) else []:
            rows.append({
                "Activity": action,
                "Finding": f"{item.get('category')}: {item.get('record_count')} records across {item.get('patient_count')} patients",
                "Date": "Aggregate",
                "Evidence ID": payload.get("aggregate_id", "Aggregate summary"),
            })
        for item in payload.get("numeric_summaries", []) if isinstance(payload.get("numeric_summaries"), list) else []:
            rows.append({
                "Activity": action,
                "Finding": f"{item.get('measure')}: mean {item.get('mean')} {item.get('unit')} (n={item.get('measurement_count')})",
                "Date": "Aggregate",
                "Evidence ID": payload.get("aggregate_id", "Aggregate summary"),
            })
        for item in payload.get("monthly_numeric_summaries", []) if isinstance(payload.get("monthly_numeric_summaries"), list) else []:
            rows.append({
                "Activity": action,
                "Finding": f"{item.get('measure')} monthly mean: {item.get('mean')} {item.get('unit')} (n={item.get('measurement_count')})",
                "Date": item.get("period") or "Aggregate",
                "Evidence ID": payload.get("aggregate_id", "Aggregate summary"),
            })
        for source, label in (("fhir", "FHIR R4"), ("hl7", "HL7 v2 ORU")):
            summary = payload.get(source)
            if isinstance(summary, dict):
                rows.append({
                    "Activity": action,
                    "Finding": f"{label}: {summary.get('accepted', 0)} accepted, {summary.get('replayed', 0)} replayed, {summary.get('conflicts', 0)} conflicts, {summary.get('quarantined', 0)} quarantined",
                    "Date": "Feed replay",
                    "Evidence ID": "—",
                })
    elif isinstance(payload, list):
        for row in payload:
            if not isinstance(row, dict):
                continue
            finding = row.get("text") or row.get("reason") or row.get("test") or row.get("record_type") or "Record"
            value = row.get("value")
            if value is not None:
                finding = f"{finding}: {value} {row.get('unit') or ''}".strip()
            rows.append({
                "Activity": action,
                "Finding": _display_value(finding),
                "Date": row.get("observed_at") or row.get("visit_date") or row.get("note_date") or "—",
                "Evidence ID": next((row[key] for key in ("evidence_id", "record_id", "lab_id", "encounter_id", "note_id") if row.get(key)), "—"),
                "Source": row.get("source") or "",
                "URL": row.get("url") or "",
            })
    return rows


def _render_visuals(trace):
    for step in trace:
        if step.get("tool") not in {"analyze_patient_trends", "summarize_cohort"}:
            continue
        payload = trace_evidence_payload(step)
        if not isinstance(payload, dict):
            continue
        if step.get("tool") == "analyze_patient_trends" and payload.get("points"):
            points = payload["points"]
            chart = pd.DataFrame({
                "Date": [point.get("date") for point in points],
                "Value": [point.get("value") for point in points],
            }).set_index("Date")
            st.markdown("**Trend visualization**")
            st.line_chart(chart, y_label=f"{payload.get('measure', 'Measure')} · {points[0].get('unit', '')}")
            st.caption("Dated values are shown as recorded; the chart does not imply clinical significance.")
        elif step.get("tool") == "summarize_cohort":
            categories = payload.get("category_counts") or []
            numeric = payload.get("numeric_summaries") or []
            monthly = payload.get("monthly_numeric_summaries") or []
            if categories:
                chart = pd.DataFrame(categories).set_index("category")[["patient_count"]]
                st.markdown("**Cohort distribution · patients per category**")
                st.bar_chart(chart, y_label="Patients")
            if numeric:
                st.markdown("**Numeric cohort summaries · units kept separate**")
                st.dataframe(numeric, width="stretch", hide_index=True)
            if monthly:
                st.markdown("**Cohort trends · monthly means by measure and unit**")
                monthly_frame = pd.DataFrame(monthly)
                for index, ((measure, unit), group) in enumerate(
                    monthly_frame.groupby(["measure", "unit"], sort=True)
                ):
                    if index >= 6:
                        st.caption("Additional measure series are available in source details.")
                        break
                    group = group.sort_values("period")
                    if len(group) >= 2:
                        st.line_chart(
                            group.set_index("period")[["mean"]],
                            y_label=f"{measure} · {unit or 'unit not supplied'}",
                        )
                st.caption("Monthly values are descriptive averages; units remain separate and no statistical inference is made.")


def render_result(result):
    st.markdown(result.get("answer", "No response was returned."))
    provider = result.get("provider")
    if provider:
        provider_name = {"openai": "OpenAI", "gemini": "Gemini", "offline": "Offline"}.get(provider, provider)
        st.caption(f"Answer engine: {provider_name}")
    unknown = unverified_citations(result)
    if unknown:
        st.warning("These citation labels were not returned by the evidence tools: " + ", ".join(unknown))
    if result.get("skills"):
        st.caption("Skills available to the model: " + " · ".join(name.replace("-", " ").title() for name in result["skills"]))
    trace = result.get("trace") or []
    if trace:
        _render_visuals(trace)
        with st.expander(f"Sources and analysis details · {len(trace)} operation(s)"):
            st.caption("Evidence IDs identify supporting records. Public literature is separate from synthetic chart evidence; aggregate rows do not contain patient-level evidence IDs.")
            rows = [row for step in trace for row in _record_trace_rows(step, trace_evidence_payload(step))]
            if rows:
                st.dataframe(rows, width="stretch", hide_index=True)
            else:
                st.caption("No source rows were returned for these operations.")


def _history_for_model(messages):
    history = []
    for message in messages:
        if message["role"] == "user":
            text = message["text"]
        else:
            text = message.get("result", {}).get("answer", "")
        if isinstance(text, str) and text.strip():
            history.append({"role": message["role"], "content": text})
    return history


def _is_general_chat(question):
    """Identify turns that should reach the model without chart tools."""
    text = question.casefold()
    if re.search(
        r"\b(who are you|what are you|what is your name|what's your name|what do you do|"
        r"what can you do|what is your purpose|tell me about yourself|are you an ai|"
        r"how does this work|thank you|thanks)\b",
        text,
    ):
        return True
    record_terms = re.compile(
        r"\b(patient|patients|chart|charts|record|records|history|lab|labs|creatinine|alt|sodium|"
        r"potassium|hemoglobin|glucose|a1c|vital|vitals|blood pressure|heart rate|oxygen saturation|"
        r"weight|temperature|visit|admission|hospitalization|encounter|diagnosis|diagnoses|condition|"
        r"conditions|problem list|medication|medications|meds|prescription|allergy|allergies|note|notes|"
        r"report|draft|trend|trajectory|cohort|population|fhir|hl7|evidence|source id)\b"
    )
    return not record_terms.search(text)


def _is_follow_up(question):
    text = question.casefold().strip(" .,!?\n")
    return bool(re.match(
        r"^(?:and\b|also\b|what about\b|how about\b|tell me more\b|more\b|what else\b|"
        r"can you (?:expand|show|list|give|compare|summarize|explain)\b|expand on\b|show me\b|"
        r"list the\b|give me\b|what does that\b|is that\b|was that\b|when\b|why\b|how so\b)",
        text,
    ))


def _is_explicit_pipeline_request(question):
    text = question.casefold()
    return bool(re.search(r"\b(replay|re-ingest|reingest|ingest)\b", text)
                and any(term in text for term in ("fhir", "hl7", "feed", "fixture", "pipeline")))


with st.sidebar:
    workspace_options = (
        ["Assistant", "Patient timeline"] if service.data_backend == "mongo"
        else ["Assistant", "Patient timeline", "Reports & review", "Data pipeline"]
    )
    if st.session_state.get("workspace_section") not in workspace_options:
        st.session_state["workspace_section"] = workspace_options[0]
    section = st.radio("Workspace", workspace_options, key="workspace_section")
    st.markdown("**Built-in capabilities**")
    if service.data_backend == "mongo":
        st.markdown(
            "- Patient history from imported Synthea FHIR\n"
            "- Bounded lab, vital, visit, condition, medication, and allergy reads\n"
            "- Source IDs and integrity hashes from MongoDB"
        )
    else:
        st.markdown(
            "- Patient history and visit context\n"
            "- Lab and vital trends with charts\n"
            "- Aggregate cohort counts and distributions\n"
            "- Replay synthetic FHIR/HL7 feeds on explicit request\n"
            "- Source-linked report drafts"
        )
    st.divider()
    runtime_api_key = None
    mode = st.session_state.get("chat_mode", "offline")
    if section == "Assistant":
        if service.data_backend == "mongo":
            with st.expander("Synthetic Mongo patient IDs and names"):
                for patient in patients:
                    st.caption(f"{patient['patient_id']} — {patient['name']}")
        st.divider()
        mode = st.selectbox(
            "Answer engine", ["offline", "openai", "gemini"],
            key="chat_mode",
            format_func=lambda value: {"offline": "Offline", "openai": "OpenAI", "gemini": "Gemini"}[value],
        )
        st.caption("Offline uses deterministic workflows without a key. OpenAI and Gemini send every turn through the selected provider, which chooses whether to answer, clarify, or call an MCP workflow.")
        st.caption(f"Chart data source: {'Synthea MongoDB' if service.data_backend == 'mongo' else 'local SQLite'}.")
    else:
        st.selectbox(
            "Patient chart", list(patient_labels),
            format_func=lambda value: f"{value} — {patient_labels[value]}",
            key="workspace_patient_id",
        )

    key_env_name = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}.get(mode) if section == "Assistant" else None
    if key_env_name:
        active_state_key = f"active_api_key_{mode}"
        input_state_key = f"api_key_input_{mode}"
        with st.expander(f"{mode.title()} API key", expanded=False):
            st.caption("Only synthetic chart evidence and the full conversation are sent to this provider.")
            st.text_input(
                f"{mode.title()} API key", type="password", key=input_state_key,
                placeholder="Paste API key",
                help="The key stays in this Streamlit session and is not written to the project files.",
            )
            st.button("Use key for this session", key=f"activate_{mode}_api_key",
                      on_click=_activate_session_key, args=(active_state_key, input_state_key), type="primary")
            st.button("Clear session key", key=f"clear_{mode}_api_key",
                      on_click=_clear_session_key, args=(active_state_key, input_state_key))
            if st.session_state.get(active_state_key):
                st.caption("Session key active. The value is hidden.")
            elif os.getenv(key_env_name):
                st.caption(f"Using {key_env_name} from the environment.")
            else:
                st.caption(f"Enter a key or set {key_env_name} in the environment.")
        runtime_api_key = st.session_state.get(active_state_key)
    if section == "Assistant":
        st.divider()
        with st.expander("Example questions", expanded=False):
            if service.data_backend == "mongo":
                example_patient = patients[0]
                st.markdown(
                    f"- Summarize {example_patient['name']}’s history and visits.\n"
                    f"- Review recent labs for {example_patient['patient_id']} with dates and source IDs.\n"
                    f"- List active conditions for {example_patient['name']}.\n"
                    f"- Review medication requests for {example_patient['patient_id']}."
                )
            else:
                st.markdown(
                    "- Summarize Demo Patient A’s history and visits.\n"
                    "- Show P001’s creatinine trend with dates and source IDs.\n"
                    "- How many demo patients have hypertension?\n"
                    "- Replay the synthetic FHIR and HL7 feeds.\n"
                    "- Draft a source-linked encounter report for Demo Patient B.\n"
                    "- Compare cohort lab summaries for 2026."
                )
    st.markdown("**Interoperability**")
    st.caption(
        "Imported synthetic FHIR R4 population in Mongo."
        if service.data_backend == "mongo"
        else "FHIR R4 Bundle · HL7 v2 ORU fixtures. Live Epic OAuth/API access is not configured."
    )
    if st.button("Clear conversation"):
        st.session_state["messages"] = []
        st.session_state.pop("active_patient_id", None)
        st.session_state.pop("last_request_scope", None)
        st.rerun()


st.title("HealthShare Clinical Assistant")
st.caption("Synthetic EHR demo · Educational use only · Not medical advice")
if section == "Assistant":
    chat_column, context_column = st.columns([2.15, 1], gap="large")

    with chat_column:
        st.subheader("Ask about the record")
        st.caption(
            "Name one of the synthetic patients listed in the sidebar. Follow-up questions keep the active chart focus."
            if service.data_backend == "mongo"
            else "Name a demo patient in your prompt, or ask for an aggregate across the demo cohort. Follow-up questions keep the active chart focus."
        )
        messages = st.session_state.setdefault("messages", [])
        for message in messages:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    render_result(message["result"])
                else:
                    st.write(message["text"])

        question = st.chat_input(
            "Ask about a patient’s history, labs, visits, conditions, medications, or allergies"
            if service.data_backend == "mongo"
            else "Ask about history, trends, reports, or the cohort"
        )
        if question:
            mentions = _explicit_patient_mentions(question)
            follow_up = _is_follow_up(question)
            previous_scope = st.session_state.get("last_request_scope")
            cohort = is_cohort_request(question) or (
                previous_scope == "cohort" and follow_up and not mentions
            )
            pipeline = _is_explicit_pipeline_request(question)
            ambiguous_patients = len(mentions) > 1 and not cohort and not pipeline
            general_chat = (
                _is_general_chat(question) and not mentions and not cohort and not pipeline and not follow_up
            )

            if ambiguous_patients:
                st.session_state.pop("active_patient_id", None)
                active_patient_id = None
            elif len(mentions) == 1 and not cohort:
                active_patient_id = mentions[0]
                st.session_state["active_patient_id"] = active_patient_id
            else:
                active_patient_id = st.session_state.get("active_patient_id")

            patient_specific = not (cohort or pipeline or general_chat or ambiguous_patients)
            st.session_state["last_request_scope"] = (
                "patient" if patient_specific else "cohort" if cohort else "pipeline" if pipeline else "conversation"
            )
            if mode == "offline" and ambiguous_patients:
                response = {
                    "answer": "You named more than one patient. Ask for a cohort aggregate, or focus on one patient at a time so I can keep the chart evidence separate.",
                    "trace": [], "provider": "offline",
                }
            elif mode == "offline" and general_chat:
                response = {
                    "answer": (
                        "I can summarize a patient’s imported synthetic FHIR chart, including observations, visits, conditions, medication requests, and allergies. Choose a patient from the sidebar list."
                        if service.data_backend == "mongo"
                        else "I can summarize a synthetic patient chart, review dated labs or vitals, calculate an aggregate cohort summary, and draft a source-linked report. Name P001, P002, or P003 for an individual chart."
                    ),
                    "trace": [], "provider": "offline",
                }
            elif mode == "offline" and patient_specific and not active_patient_id:
                response = {
                    "answer": (
                        "Which synthetic patient should I review? Please choose one of the IDs or names in the sidebar."
                        if service.data_backend == "mongo"
                        else "Which demo patient should I review? Please name Demo Patient A (P001), Demo Patient B (P002), or Demo Patient C (P003). For a cohort question, ask for an aggregate across demo patients."
                    ),
                    "trace": [], "provider": "offline",
                }
            elif mode == "offline":
                focus_id = active_patient_id if patient_specific else None
                answer = run_agent_runtime_sync(
                    AGENT_RUNTIME,
                    question,
                    RequestContext(patient_id=focus_id),
                    RuntimeOptions(
                        mode="offline",
                        service=service,
                        interface="streamlit-assistant",
                        tool_names=tuple(_assistant_tool_names(question, cohort, pipeline)),
                    ),
                )
                response = answer.to_response()
            else:
                # The provider sees the full tool catalog through MCP and chooses
                # whether to answer, clarify, or invoke a workflow. Patient focus is
                # passed separately and enforced by the MCP server.
                focus_id = None if ambiguous_patients else active_patient_id
                system_prompt, selected_skills = _assistant_system(focus_id, ambiguous_patients)
                prior_history = _history_for_model(messages)
                key_env_name = "OPENAI_API_KEY" if mode == "openai" else "GEMINI_API_KEY"
                api_key = runtime_api_key or os.getenv(key_env_name)
                if mode == "openai" and not api_key:
                    response = {"answer": "Enter an OpenAI API key in the sidebar, set OPENAI_API_KEY, or choose Offline.", "trace": []}
                elif mode == "gemini" and not api_key:
                    response = {"answer": "Enter a Gemini API key in the sidebar, set GEMINI_API_KEY, or choose Offline.", "trace": []}
                else:
                    try:
                        with st.spinner("Reviewing the requested records…"):
                            answer = run_agent_runtime_sync(
                                AGENT_RUNTIME,
                                question,
                                RequestContext(
                                    patient_id=focus_id,
                                    history=tuple(prior_history),
                                ),
                                RuntimeOptions(
                                    mode=mode,
                                    system_prompt=system_prompt,
                                    database_path=DB,
                                    data_backend=service.data_backend,
                                ),
                                api_key=api_key,
                            )
                        response = answer.to_response()
                        response["skills"] = selected_skills
                    except Exception as exc:
                        response = {"answer": safe_provider_error_message(mode, exc), "trace": []}

            messages.append({"role": "user", "text": question})
            with st.chat_message("user"):
                st.write(question)
            messages.append({"role": "assistant", "result": response})
            with st.chat_message("assistant"):
                render_result(response)

    with context_column:
        st.markdown("### Chart context")
        focus_id = st.session_state.get("active_patient_id")
        last_scope = st.session_state.get("last_request_scope")
        if last_scope == "pipeline":
            st.info("Feed pipeline · synthetic FHIR R4 and HL7 v2 fixtures")
            st.caption("Replay runs only when explicitly requested; exact replays are idempotent.")
        elif last_scope == "cohort":
            st.info(f"Aggregate scope · {len(patient_labels)} synthetic demo charts")
            st.caption("Cohort results contain counts and distributions, not patient-level rows.")
        elif focus_id and focus_id in patient_labels:
            st.info(f"{patient_labels[focus_id]} · {focus_id}")
            st.caption("Focus follows the patient named in the conversation. Name another demo patient to switch charts.")
            try:
                context = service.demo_context("streamlit-context", focus_id)
                timeline = service.patient_timeline(focus_id, context)
                visit_count = sum(row["record_type"] == "encounter" for row in timeline)
                dated = [row["effective"]["value"][:10] for row in timeline if row["effective"].get("value")]
                first_date, last_date = (min(dated), max(dated)) if dated else ("—", "—")
                st.metric("Visits represented", visit_count)
                st.caption(f"Synthetic record span: {first_date} to {last_date}")
                evidence_count = len(timeline)
                st.caption(
                    f"Mongo records returned (bounded): {evidence_count}"
                    if service.data_backend == "mongo"
                    else f"Accepted source records: {evidence_count}"
                )
            except HealthRAGError as exc:
                st.warning(f"{exc.code}: {exc.message}")
        else:
            st.info("No individual chart focus yet")
            st.caption(
                "Start with one patient ID or name from the sidebar list."
                if service.data_backend == "mongo"
                else "Start by naming P001, P002, or P003 in your prompt."
            )

        st.markdown("### What you can ask")
        if service.data_backend == "mongo":
            st.markdown(
                "**History**\n\nSummarize a named patient's imported synthetic FHIR chart.\n\n"
                "**Labs and vitals**\n\nReview bounded dated observations and their source IDs.\n\n"
                "**Visits and problems**\n\nReview encounters, conditions, medication requests, and allergies."
            )
        else:
            st.markdown(
                "**History**\n\nSummarize visits, conditions, medications, and notes.\n\n"
                "**Trends**\n\nCompare dated lab or vital measurements and see a chart.\n\n"
                "**Cohorts**\n\nAsk for aggregate counts or measure distributions.\n\n"
                "**Reports**\n\nRequest a deterministic report draft with evidence IDs."
            )
        st.markdown("### Connected formats")
        st.caption(
            "Imported synthetic FHIR R4 resources are read from the patient-scoped Mongo collection."
            if service.data_backend == "mongo"
            else "FHIR R4 and HL7 v2 ORU demo fixtures are normalized into a shared timeline with source provenance."
        )


else:
    workspace_patient_id = st.session_state.get("workspace_patient_id", next(iter(patient_labels)))
    if section == "Patient timeline":
        render_patient_timeline(service, workspace_patient_id)
    elif section == "Reports & review":
        render_reports_review(service, workspace_patient_id)
    elif section == "Data pipeline":
        render_data_pipeline(service, workspace_patient_id)

st.caption("Synthetic demonstration data only. Patient scope and cohort summaries are local demo capabilities, not authentication or clinical workflows.")

"""Prompt-routed HealthRAG clinical-records demo UI."""
from __future__ import annotations

import os
from pathlib import Path
import re

import pandas as pd
import streamlit as st

if __package__:
    from .agent_adapter import ServiceAgentTools, run_mcp_agent, safe_provider_error_message
    from .healthrag import UNIFIED_SYSTEM, is_cohort_request, report_request_type, run_agent
    from .service import HealthRAGError, HealthRAGService, default_database_path
    from .workspace_views import render_data_pipeline, render_patient_timeline, render_reports_review
else:  # pragma: no cover - supports `streamlit run app.py` from package folder
    from agent_adapter import ServiceAgentTools, run_mcp_agent, safe_provider_error_message
    from healthrag import UNIFIED_SYSTEM, is_cohort_request, report_request_type, run_agent
    from service import HealthRAGError, HealthRAGService, default_database_path
    from workspace_views import render_data_pipeline, render_patient_timeline, render_reports_review


st.set_page_config(page_title="HealthShare Clinical Assistant", page_icon="🩺", layout="wide")
st.markdown(
    f"<style>{Path(__file__).with_name('theme.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)
DB = default_database_path()


@st.cache_resource
def application_service():
    service = HealthRAGService(DB)
    service.initialize_demo_data()
    service.ingest_demo_fixtures(service.demo_context("streamlit"))
    return service


service = application_service()
patients = service.list_patients()
patient_labels = {row["patient_id"]: row["name"] for row in patients}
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


def _assistant_system(focus_id=None, ambiguous_patients=False):
    if ambiguous_patients:
        focus = "The request names multiple individual demo patients. Ask which one to focus on; do not query patient or cohort data."
    elif focus_id:
        focus = (
            f"Current patient focus: {focus_id} — {patient_labels[focus_id]}. "
            "Patient-specific tools are scoped to this patient; summarize_cohort remains aggregate-only over the demo cohort."
        )
    else:
        focus = "No patient focus has been set. Ask the user to name a demo patient before any individual-chart query."
    instructions = [
        UNIFIED_SYSTEM,
        focus,
        "You own routing for every user turn. Read the complete conversation, then answer directly, ask one concise clarification, or call the most relevant workflow through the discovered MCP tools. The app does not select tools for you. Tool results are current evidence; never treat previous assistant messages as evidence.",
    ]
    skill_ids = []
    for summary in service.list_skills():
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
                     or normalized.get("text") or row.get("text") or row.get("record_type") or "Record")
            value = normalized.get("value", row.get("value"))
            unit = normalized.get("unit", row.get("unit"))
            detail = f"{label}: {_display_value(value)} {unit or ''}".strip() if value is not None else _display_value(label)
            effective = row.get("effective")
            if isinstance(effective, dict):
                effective = effective.get("value")
            effective = effective or row.get("observed_at") or row.get("visit_date") or row.get("note_date")
            rows.append({
                "Activity": action,
                "Finding": detail,
                "Date": _display_value(effective),
                "Evidence ID": row.get("evidence_id") or row.get("record_id") or row.get("lab_id") or row.get("note_id") or "—",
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
            })
    return rows


def _unverified_citations(result):
    known = set()

    def collect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"evidence_id", "record_id", "lab_id", "encounter_id", "note_id", "aggregate_id"} and isinstance(item, str):
                    known.add(item)
                elif key == "source_ids" and isinstance(item, list):
                    known.update(source_id for source_id in item if isinstance(source_id, str))
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(result.get("trace") or [])
    answer = result.get("answer", "")
    cited = set(re.findall(r"\[((?:SRC-[A-Za-z0-9-]+)|(?:AGG-[A-Za-z0-9-]+)|(?:[LEN]\d{2,5}))\]", answer))
    return sorted(cited - known)


def _render_visuals(trace):
    for step in trace:
        if step.get("tool") not in {"analyze_patient_trends", "summarize_cohort"}:
            continue
        payload = (step.get("result") or {}).get("rows")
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
    unknown = _unverified_citations(result)
    if unknown:
        st.warning("These citation labels were not returned by the evidence tools: " + ", ".join(unknown))
    if result.get("skills"):
        st.caption("Skills available to the model: " + " · ".join(name.replace("-", " ").title() for name in result["skills"]))
    trace = result.get("trace") or []
    if trace:
        _render_visuals(trace)
        with st.expander(f"Sources and analysis details · {len(trace)} operation(s)"):
            st.caption("Evidence IDs identify the supporting synthetic source records. Aggregate rows do not contain patient-level evidence IDs.")
            rows = [row for step in trace for row in _record_trace_rows(step, (step.get("result") or {}).get("rows"))]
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
    st.header("HealthShare")
    st.caption("Synthetic EHR assistant")
    section = st.radio("Workspace", ["Assistant", "Patient timeline", "Reports & review", "Data pipeline"], key="workspace_section")
    st.markdown("**Built-in capabilities**")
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
        st.divider()
        mode = st.selectbox(
            "Answer engine", ["offline", "openai", "gemini"],
            key="chat_mode",
            format_func=lambda value: {"offline": "Offline", "openai": "OpenAI", "gemini": "Gemini"}[value],
        )
        st.caption("Offline uses deterministic workflows without a key. OpenAI and Gemini send every turn through the selected provider, which chooses whether to answer, clarify, or call an MCP workflow.")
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
            st.markdown(
                "- Summarize Demo Patient A’s history and visits.\n"
                "- Show P001’s creatinine trend with dates and source IDs.\n"
                "- How many demo patients have hypertension?\n"
                "- Replay the synthetic FHIR and HL7 feeds.\n"
                "- Draft a source-linked encounter report for Demo Patient B.\n"
                "- Compare cohort lab summaries for 2026."
            )
    st.markdown("**Interoperability**")
    st.caption("FHIR R4 Bundle · HL7 v2 ORU fixtures. Live Epic OAuth/API access is not configured.")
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
        st.caption("Name a demo patient in your prompt, or ask for an aggregate across the demo cohort. Follow-up questions keep the active chart focus.")
        messages = st.session_state.setdefault("messages", [])
        for message in messages:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    render_result(message["result"])
                else:
                    st.write(message["text"])

        question = st.chat_input("Ask about history, trends, reports, or the cohort")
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
                    "answer": "I can summarize a synthetic patient chart, review dated labs or vitals, calculate an aggregate cohort summary, and draft a source-linked report. Name P001, P002, or P003 for an individual chart.",
                    "trace": [], "provider": "offline",
                }
            elif mode == "offline" and patient_specific and not active_patient_id:
                response = {
                    "answer": "Which demo patient should I review? Please name Demo Patient A (P001), Demo Patient B (P002), or Demo Patient C (P003). For a cohort question, ask for an aggregate across demo patients.",
                    "trace": [], "provider": "offline",
                }
            elif mode == "offline":
                focus_id = active_patient_id if patient_specific else None
                agent_tools = ServiceAgentTools(
                    service, focus_id, "streamlit-assistant",
                    tool_names=_assistant_tool_names(question, cohort, pipeline),
                )
                response = run_agent(question, agent_tools, mode="offline")
                response.setdefault("provider", "offline")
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
                            response = run_mcp_agent(
                                question=question,
                                provider=mode,
                                api_key=api_key,
                                system_prompt=system_prompt,
                                history=prior_history,
                                database_path=DB,
                                patient_id=focus_id,
                            )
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
                st.caption(f"Accepted source records: {evidence_count}")
            except HealthRAGError as exc:
                st.warning(f"{exc.code}: {exc.message}")
        else:
            st.info("No individual chart focus yet")
            st.caption("Start by naming P001, P002, or P003 in your prompt.")

        st.markdown("### What you can ask")
        st.markdown(
            "**History**\n\nSummarize visits, conditions, medications, and notes.\n\n"
            "**Trends**\n\nCompare dated lab or vital measurements and see a chart.\n\n"
            "**Cohorts**\n\nAsk for aggregate counts or measure distributions.\n\n"
            "**Reports**\n\nRequest a deterministic report draft with evidence IDs."
        )
        st.markdown("### Connected formats")
        st.caption("FHIR R4 and HL7 v2 ORU demo fixtures are normalized into a shared timeline with source provenance.")


else:
    workspace_patient_id = st.session_state.get("workspace_patient_id", next(iter(patient_labels)))
    if section == "Patient timeline":
        render_patient_timeline(service, workspace_patient_id)
    elif section == "Reports & review":
        render_reports_review(service, workspace_patient_id)
    elif section == "Data pipeline":
        render_data_pipeline(service, workspace_patient_id)

st.caption("Synthetic demonstration data only. Patient scope and cohort summaries are local demo capabilities, not authentication or clinical workflows.")

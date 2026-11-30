import json
import os

import streamlit as st
try:
    from .healthrag import report_request_type, run_agent
    from .agent_adapter import ServiceAgentTools, safe_provider_error_message
    from .service import HealthRAGError, HealthRAGService, default_database_path
except ImportError:
    from healthrag import report_request_type, run_agent
    from agent_adapter import ServiceAgentTools, safe_provider_error_message
    from service import HealthRAGError, HealthRAGService, default_database_path


st.set_page_config(page_title="HealthShare-inspired RAG lab", page_icon="🩺", layout="wide")
DB = default_database_path()


@st.cache_resource
def application_service():
    service = HealthRAGService(DB)
    service.initialize_demo_data()
    # Load the replayable EHR-like synthetic chart on the first app startup.
    # The fixture ingest is idempotent and remains available in Data pipeline.
    service.ingest_demo_fixtures(service.demo_context("streamlit"))
    return service


service = application_service()
st.title("Clinical records assistant")
st.caption("Synthetic data only • Educational prototype • Not medical advice")
patients = service.list_patients()
labels = {p["patient_id"]: p["name"] for p in patients}


def _activate_session_key(active_state_key, input_state_key):
    key_value = st.session_state.get(input_state_key, "").strip()
    if key_value:
        st.session_state[active_state_key] = key_value
    else:
        st.session_state.pop(active_state_key, None)


def _clear_session_key(active_state_key, input_state_key):
    st.session_state.pop(active_state_key, None)
    st.session_state[input_state_key] = ""


runtime_api_key = None
with st.sidebar:
    st.header("Settings")
    patient = st.selectbox("Demo patient", list(labels), format_func=lambda p: f"{p} — {labels[p]}")
    section = st.radio("Workspace", ["Assistant", "Patient timeline", "Reports & review", "Data pipeline"])
    mode = st.radio("Chat engine", ["offline", "openai", "gemini"],
                    format_func=lambda m: {
                        "offline": "Offline (rules + retrieval)",
                        "openai": "OpenAI (tool-calling agent)",
                        "gemini": "Gemini (tool-calling agent)",
                    }[m])
    st.caption("Enter the selected provider's API key here or configure it in the environment. API requests send synthetic evidence to that provider.")
    key_env_name = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}.get(mode)
    if key_env_name:
        active_state_key = f"active_api_key_{mode}"
        input_state_key = f"api_key_input_{mode}"
        with st.expander(f"{mode.title()} API key", expanded=True):
            st.text_input(
                f"{mode.title()} API key",
                type="password",
                key=input_state_key,
                placeholder="Paste API key",
                help="Enter the key, then click Use key. It stays in this browser session's memory and is not written to disk.",
            )
            st.button(
                "Use key for this session",
                key=f"activate_{mode}_api_key",
                on_click=_activate_session_key,
                args=(active_state_key, input_state_key),
            )
            st.button(
                "Clear session key",
                key=f"clear_{mode}_api_key",
                on_click=_clear_session_key,
                args=(active_state_key, input_state_key),
            )
            runtime_api_key = st.session_state.get(active_state_key)
            if runtime_api_key:
                st.caption("Session key active. The key value is hidden.")
            elif os.getenv(key_env_name):
                st.caption(f"Using {key_env_name} from the environment.")
            else:
                st.caption(f"Enter a key and click Use key, or set {key_env_name} before starting the app.")
        runtime_api_key = st.session_state.get(active_state_key)
    if st.button("Clear conversation"):
        st.session_state.pop("messages", None)
    st.markdown("**Try asking**\n- Latest creatinine result?\n- What medications are listed?\n- What allergies are recorded?\n- Summarize the visits, diagnoses, and vitals.")


scope = (patient, mode)
if st.session_state.get("scope") != scope:
    st.session_state["messages"] = []
    st.session_state["scope"] = scope
messages = st.session_state.setdefault("messages", [])


def render_result(result):
    st.markdown(result["answer"])
    with st.expander("Retrieved evidence and tool calls"):
        st.json(result["trace"])


def render_chart_table(title, columns, rows):
    st.markdown(f"**{title}**")
    if not rows:
        st.caption("No records in this category.")
        return
    widths = [max(1, len(str(label)) // 8 + 1) for label, _ in columns]
    header = st.columns(widths)
    for cell, (label, _) in zip(header, columns):
        cell.markdown(f"**{label}**")
    for row in rows:
        cells = st.columns(widths)
        for cell, (_, field) in zip(cells, columns):
            value = row.get(field)
            if isinstance(value, list):
                value = ", ".join(str(item) for item in value if item not in (None, ""))
            if isinstance(value, dict):
                value = json.dumps(value, ensure_ascii=False, sort_keys=True)
            cell.write("—" if value in (None, "") else str(value))


if section == "Assistant":
    for message in messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_result(message["result"])
            else:
                st.write(message["text"])

    if question := st.chat_input("Ask about the selected synthetic patient"):
        messages.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            agent_tools = ServiceAgentTools(service, patient, "streamlit-agent")
            if report_request_type(question):
                result = run_agent(question, agent_tools, mode="offline")
            elif mode == "openai" and not (runtime_api_key or os.getenv("OPENAI_API_KEY")):
                result = {"answer": "Enter an OpenAI API key in the sidebar, set OPENAI_API_KEY, or choose offline mode.", "trace": []}
            elif mode == "gemini" and not (runtime_api_key or os.getenv("GEMINI_API_KEY")):
                result = {"answer": "Enter a Gemini API key in the sidebar, set GEMINI_API_KEY, or choose offline mode.", "trace": []}
            else:
                try:
                    with st.spinner("Retrieving records..."):
                        result = run_agent(
                            question,
                            agent_tools,
                            mode="offline" if mode == "offline" else "llm",
                            provider=None if mode == "offline" else mode,
                            api_key=runtime_api_key or None,
                        )
                except Exception as exc:
                    result = {"answer": safe_provider_error_message(mode, exc), "trace": []}
            render_result(result)
            messages.append({"role": "assistant", "result": result})

elif section == "Patient timeline":
    st.subheader(f"Patient timeline — {patient}")
    st.caption("EHR-style synthetic chart assembled from multiple visits and feeds. Every row keeps its source evidence ID, original payload, effective time, and ingestion provenance.")
    try:
        context = service.demo_context("streamlit", patient)
        records = service.patient_timeline(patient, context)
        if not records:
            st.info("No records found for this patient.")
        grouped = {}
        for row in records:
            grouped.setdefault(row["record_type"], []).append(row)

        profiles = grouped.get("patient", [])
        if profiles:
            profile = profiles[-1]
            values = profile["normalized"]
            st.markdown("### Patient demographics")
            render_chart_table("Patient profile", [("Field", "field"), ("Value", "value"), ("Source evidence", "evidence_id")], [
                {"field": "Patient ID", "value": patient, "evidence_id": profile["evidence_id"]},
                {"field": "Name", "value": values.get("name"), "evidence_id": profile["evidence_id"]},
                {"field": "MRN", "value": values.get("mrn"), "evidence_id": profile["evidence_id"]},
                {"field": "Date of birth", "value": values.get("birth_date"), "evidence_id": profile["evidence_id"]},
                {"field": "Administrative gender", "value": values.get("administrative_gender"), "evidence_id": profile["evidence_id"]},
                {"field": "Preferred language", "value": values.get("language"), "evidence_id": profile["evidence_id"]},
                {"field": "Active", "value": values.get("active"), "evidence_id": profile["evidence_id"]},
            ])

        encounter_rows = []
        for row in grouped.get("encounter", []):
            norm = row["normalized"]
            encounter_rows.append({
                "date": row["effective"]["value"], "status": norm.get("status"),
                "class": norm.get("class_display") or norm.get("class_code"),
                "visit_type": norm.get("type"), "reason": norm.get("reason"),
                "location": norm.get("locations") or norm.get("service_provider"),
                "evidence_id": row["evidence_id"],
            })
        st.markdown(f"### Visits ({len(encounter_rows)})")
        render_chart_table("Encounter history", [
            ("Date", "date"), ("Status", "status"), ("Class", "class"),
            ("Visit type", "visit_type"), ("Reason", "reason"), ("Location", "location"),
            ("Source evidence", "evidence_id"),
        ], encounter_rows)

        clinical_rows = []
        for kind in ("vital", "lab"):
            for row in grouped.get(kind, []):
                norm = row["normalized"]
                ranges = norm.get("reference_range") or []
                range_text = "; ".join(
                    str(item.get("text") or " – ".join(str(item.get(key, "")) for key in ("low", "high") if item.get(key) is not None))
                    for item in ranges
                )
                clinical_rows.append({
                    "date": row["effective"]["value"], "category": "Vital" if kind == "vital" else "Lab",
                    "test": norm.get("test") or norm.get("display"), "value": norm.get("value"),
                    "unit": norm.get("unit"), "reference_range": range_text,
                    "interpretation": norm.get("interpretation"), "status": norm.get("status"),
                    "encounter_id": norm.get("encounter_id"), "evidence_id": row["evidence_id"],
                })
        st.markdown(f"### Vitals and laboratory results ({len(clinical_rows)})")
        render_chart_table("Observation results", [
            ("Date", "date"), ("Kind", "category"), ("Test", "test"), ("Value", "value"),
            ("Unit", "unit"), ("Reference range", "reference_range"),
            ("Interpretation", "interpretation"), ("Encounter", "encounter_id"),
            ("Source evidence", "evidence_id"),
        ], clinical_rows)

        condition_rows = [{
            "onset": row["normalized"].get("onset") or row["effective"]["value"],
            "problem": row["normalized"].get("display"),
            "clinical_status": row["normalized"].get("clinical_status"),
            "verification": row["normalized"].get("verification_status"),
            "category": row["normalized"].get("category"),
            "encounter_id": row["normalized"].get("encounter_id"), "evidence_id": row["evidence_id"],
        } for row in grouped.get("condition", [])]
        st.markdown("### Problem list")
        render_chart_table("Conditions", [
            ("Onset", "onset"), ("Diagnosis / problem", "problem"), ("Clinical status", "clinical_status"),
            ("Verification", "verification"), ("Category", "category"),
            ("Encounter", "encounter_id"), ("Source evidence", "evidence_id"),
        ], condition_rows)

        medication_rows = [{
            "date": row["normalized"].get("authored_on") or row["effective"]["value"],
            "medication": row["normalized"].get("medication"), "status": row["normalized"].get("status"),
            "intent": row["normalized"].get("intent"), "dosage": row["normalized"].get("dosage"),
            "requester": row["normalized"].get("requester"), "encounter_id": row["normalized"].get("encounter_id"),
            "evidence_id": row["evidence_id"],
        } for row in grouped.get("medication", [])]
        st.markdown("### Medication list")
        render_chart_table("Medication requests", [
            ("Date", "date"), ("Medication", "medication"), ("Status", "status"),
            ("Intent", "intent"), ("Dosage instructions", "dosage"), ("Requester", "requester"),
            ("Encounter", "encounter_id"), ("Source evidence", "evidence_id"),
        ], medication_rows)

        allergy_rows = [{
            "recorded": row["normalized"].get("recorded_date") or row["effective"]["value"],
            "allergen": row["normalized"].get("allergen"), "status": row["normalized"].get("clinical_status"),
            "verification": row["normalized"].get("verification_status"),
            "criticality": row["normalized"].get("criticality"), "category": row["normalized"].get("category"),
            "reaction": row["normalized"].get("reactions"), "evidence_id": row["evidence_id"],
        } for row in grouped.get("allergy", [])]
        st.markdown("### Allergies")
        render_chart_table("Allergy list", [
            ("Recorded", "recorded"), ("Substance", "allergen"), ("Clinical status", "status"),
            ("Verification", "verification"), ("Criticality", "criticality"),
            ("Category", "category"), ("Reaction", "reaction"), ("Source evidence", "evidence_id"),
        ], allergy_rows)

        note_rows = [{"date": row["effective"]["value"], "type": row["normalized"].get("type"),
                      "text": row["normalized"].get("text"), "evidence_id": row["evidence_id"]}
                     for row in grouped.get("note", [])]
        st.markdown("### Clinical notes")
        render_chart_table("Notes", [("Date", "date"), ("Note type", "type"),
                                      ("Text", "text"), ("Source evidence", "evidence_id")], note_rows)

        st.markdown("### Source provenance")
        for record in records:
            effective = record["effective"]["value"] or "Effective date unavailable"
            norm = record["normalized"]
            if record["record_type"] == "lab" and {"test", "value", "unit"} <= set(norm):
                label = f"{norm['test']}: {norm['value']:g} {norm['unit']}"
            elif record["record_type"] == "encounter":
                label = norm.get("reason", "Encounter")
            elif record["record_type"] == "note":
                label = norm.get("text", "Note text unavailable")
            else:
                label = norm.get("display") or norm.get("medication") or norm.get("allergen") or norm.get("name") or norm.get("reason") or record["record_type"]
            with st.expander(f"{effective} · {record['record_type']} · {label[:100]} · {record['evidence_id']}"):
                st.json({key: record[key] for key in ("evidence_id", "patient_id", "record_type", "source", "effective", "ingested_at", "supersedes_evidence_id", "normalized", "warnings", "payload")})
                st.write("Accepted source-version history, oldest first")
                if record["supersedes_evidence_id"]:
                    history = service.source_version_history(patient, record["evidence_id"], context)
                else:
                    history = [{"evidence_id": record["evidence_id"],
                                "source_version": record["source"]["source_version"],
                                "payload_hash": record["source"]["payload_hash"],
                                "effective": record["effective"],
                                "ingested_at": record["ingested_at"],
                                "supersedes_evidence_id": None,
                                "payload": record["payload"],
                                "normalized": record["normalized"],
                                "warnings": record["warnings"]}]
                st.json(history)
    except HealthRAGError as exc:
        st.error(f"{exc.code}: {exc.message}")

elif section == "Reports & review":
    st.subheader("Professional report draft")
    st.caption("Backend-derived claims • versioned citations • citation resolution is separate from claim support")
    report_type = st.selectbox("Report type", ["longitudinal_summary", "encounter_summary", "lab_summary"])
    if st.button("Generate report draft", type="primary"):
        try:
            report = service.generate_report(patient, report_type, service.demo_context("streamlit", patient))
            st.session_state["selected_report_id"] = report["report_id"]
        except HealthRAGError as exc:
            st.error(f"{exc.code}: {exc.message}")
    context = service.demo_context("streamlit", patient)
    drafts = service.list_report_drafts(patient, context)
    if drafts:
        selected_default = next((i for i, draft in enumerate(drafts)
                                 if draft["report_id"] == st.session_state.get("selected_report_id")), 0)
        drafts_by_id = {draft["report_id"]: draft for draft in drafts}
        selected_report_id = st.selectbox(
            "Saved drafts", list(drafts_by_id), index=selected_default,
            format_func=lambda report_id: f"{drafts_by_id[report_id]['report_type']} · v{drafts_by_id[report_id]['draft_version']} · {drafts_by_id[report_id]['generated_at']} · {drafts_by_id[report_id]['status']}",
        )
        selected = drafts_by_id[selected_report_id]
        st.session_state["selected_report_id"] = selected_report_id
        st.download_button("Download draft as Markdown", selected["body_markdown"],
                           file_name=f"{selected['report_id']}.md", mime="text/markdown")
        st.markdown(selected["body_markdown"])
        st.write("Claim review states")
        st.dataframe([{"claim_id": c["claim_id"], "claim": c["text"],
                       "source_ids": ", ".join(c["source_ids"]),
                       "reference_status": c["reference_status"],
                       "support_status": c["support_status"],
                       "reviewed_at": c.get("reviewed_at")} for c in selected["claims"]],
                     width="stretch", hide_index=True)
        timeline_by_id = {row["evidence_id"]: row for row in service.patient_timeline(patient, context)}
        for claim in selected["claims"]:
            with st.expander(f"Review annotation for {claim['claim_id']} · current: {claim['support_status']}"):
                review_options = ["unreviewed", "supported", "unsupported"]
                with st.form(key=f"review-form-{selected['report_id']}-{claim['claim_id']}"):
                    review_choice = st.selectbox(
                        "Claim support annotation", review_options,
                        index=review_options.index(claim["support_status"]),
                        key=f"review-{selected['report_id']}-{claim['claim_id']}",
                    )
                    save_review = st.form_submit_button("Save demo annotation")
                if save_review:
                    try:
                        service.set_claim_review_status(selected["report_id"], claim["claim_id"], review_choice, context)
                        st.rerun()
                    except HealthRAGError as exc:
                        st.error(f"{exc.code}: {exc.message}")
                st.caption("This is a local demo annotation. The app does not authenticate reviewers or record a clinical attestation.")
            with st.expander(f"Source for {claim['claim_id']} · {', '.join(claim['source_ids'])}"):
                for source_id in claim["source_ids"]:
                    source = timeline_by_id.get(source_id)
                    if source:
                        st.json({"citation_id": source_id,
                                 "source": source["source"],
                                 "effective": source["effective"],
                                 "ingested_at": source["ingested_at"],
                                 "source_payload": source["payload"]})
                    else:
                        st.error(f"Source {source_id} is not in this patient's current timeline.")
        with st.expander("Evidence snapshot and report metadata"):
            st.json({key: selected[key] for key in ("report_id", "patient_id", "report_type", "draft_version", "generated_at", "evidence_version", "index_version", "evidence_snapshot", "limitations")})

    st.divider()
    st.subheader("Simulated review packet")
    context = service.demo_context("streamlit", patient)
    encounters = service.patient_timeline(patient, context, record_type="encounter")
    encounter_ids = sorted({row["source"]["source_record_id"] for row in encounters})
    encounter_id = None
    protocol_id = None
    if encounter_ids:
        encounter_id = st.selectbox("Encounter", encounter_ids)
        protocol_id = st.selectbox("Synthetic protocol fixture", ["TRIAGE_DEMO_V1", "UNKNOWN_PROTOCOL"])
        if st.button("Prepare simulated review packet"):
            st.session_state["triage_result"] = service.prepare_triage(patient, encounter_id, protocol_id, context)
    triage_result = st.session_state.get("triage_result")
    if (triage_result and triage_result.get("patient_id") == patient
            and triage_result.get("encounter_id") == encounter_id
            and triage_result.get("protocol_id") == protocol_id):
        st.info(f"Status: {triage_result['status']} · human_review_required: {triage_result['human_review_required']}")
        st.json(triage_result)
    st.caption("The fixture contains no clinical severity score. Unknown protocols return not_assessed and require human review; no model generates or changes a result.")

elif section == "Data pipeline":
    st.subheader("Synthetic interoperability pipeline")
    st.write("Replay FHIR R4 Bundle and HL7 v2 ORU fixtures. Exact replays are no-ops; changed payloads at an existing source version are quarantined as conflicts.")
    if st.button("Ingest / replay synthetic FHIR + HL7 fixtures", type="primary"):
        try:
            st.session_state["ingestion_result"] = service.ingest_demo_fixtures(service.demo_context("streamlit"))
        except (HealthRAGError, OSError, ValueError) as exc:
            message = exc.message if isinstance(exc, HealthRAGError) else str(exc)
            st.error(message)
    if st.session_state.get("ingestion_result"):
        st.write("Most recent pipeline call")
        st.json(st.session_state["ingestion_result"])
    quality = service.data_quality(patient, service.demo_context("streamlit", patient))
    st.subheader("Data quality and provenance")
    st.metric("Accepted source versions", quality["accepted_source_versions"])
    st.metric("Version conflicts (database-wide)", quality["source_version_conflicts"])
    st.metric("Quarantined input (database-wide)", quality["quarantined_records"])
    st.write("Current note index version:", quality["current_note_index_version"])
    st.write("Warnings", quality["warnings"] or ["No quality warnings recorded."])
    st.caption("The source-version archive is immutable. The existing RAG tables expose only the latest accepted version for each ingested source record.")


st.caption("Each chat question is processed independently; visible chat history is display-only. Patient selection is demo scope, not authentication.")

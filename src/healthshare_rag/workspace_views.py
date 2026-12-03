"""Patient timeline, report review, and data pipeline views."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

if __package__:
    from .service import HealthRAGError
else:  # pragma: no cover - supports direct Streamlit script execution
    from service import HealthRAGError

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

def render_chart_table(title, columns, rows):
    st.markdown(f"**{title}**")
    if not rows:
        st.caption("No records in this category.")
        return
    display_rows = []
    for row in rows:
        display_rows.append({label: _display_value(row.get(field)) for label, field in columns})
    st.dataframe(display_rows, width="stretch", hide_index=True)

def render_detail_table(values):
    rows = [
        {"Field": label.replace("_", " ").capitalize(), "Value": _display_value(value)}
        for label, value in values.items()
        if value not in (None, "", [], {})
    ]
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)


_PROFILE_ICONS = {
    "mrn": '<svg viewBox="0 0 20 20" aria-hidden="true" focusable="false"><rect x="2.5" y="4" width="15" height="12" rx="2"/><circle cx="7" cy="9" r="1.5"/><path d="M5 13c.6-1.3 3.4-1.3 4 0m2-3h4m-4 3h4"/></svg>',
    "birth": '<svg viewBox="0 0 20 20" aria-hidden="true" focusable="false"><rect x="3" y="4.5" width="14" height="13" rx="2"/><path d="M6.5 2.5v4m7-4v4M3 8h14m-10 3h2m3 0h2m-7 3h2"/></svg>',
    "gender": '<svg viewBox="0 0 20 20" aria-hidden="true" focusable="false"><circle cx="10" cy="6.5" r="3"/><path d="M4.5 17c.6-3.2 2.4-4.8 5.5-4.8s4.9 1.6 5.5 4.8"/></svg>',
    "language": '<svg viewBox="0 0 20 20" aria-hidden="true" focusable="false"><path d="M3 4.5h14v9H9l-4 3v-3H3z"/><path d="M7 7.5h6m-6 3h4"/></svg>',
    "status": '<svg viewBox="0 0 20 20" aria-hidden="true" focusable="false"><circle cx="10" cy="10" r="7"/><path d="M10 9v4m0-6h.01"/></svg>',
}


def render_patient_profile(profile, patient_id):
    values = profile.get("normalized") or {}
    name = values.get("name") or patient_id
    initials = "".join(part[0] for part in str(name).split()[:2] if part).upper() or "P"
    active = values.get("active")
    status = "Active" if active is True else "Inactive" if active is False else None
    facts = [
        ("mrn", "Medical record number", values.get("mrn")),
        ("birth", "Date of birth", values.get("birth_date")),
        ("gender", "Administrative gender", values.get("administrative_gender")),
        ("language", "Preferred language", values.get("language")),
        ("status", "Profile status", status),
    ]
    fact_markup = "".join(
        "<div class=\"patient-profile__fact\">"
        f"{_PROFILE_ICONS[icon]}"
        "<span class=\"patient-profile__fact-copy\">"
        f"<span class=\"patient-profile__label\">{html.escape(label)}</span>"
        f"<strong>{html.escape(_display_value(value))}</strong>"
        "</span></div>"
        for icon, label, value in facts if value not in (None, "", [], {})
    )
    if not fact_markup:
        fact_markup = '<p class="patient-profile__empty">No additional demographic details are present in this source profile.</p>'
    st.markdown(
        f"""<section class="patient-profile" role="group" aria-label="Synthetic patient profile">
          <div class="patient-profile__identity">
            <span class="patient-profile__avatar" aria-hidden="true">{html.escape(initials)}</span>
            <div class="patient-profile__name-block">
              <span class="patient-profile__eyebrow">Synthetic patient profile</span>
              <h3>{html.escape(str(name))}</h3>
              <span class="patient-profile__id">Patient ID · {html.escape(str(patient_id))}</span>
            </div>
          </div>
          <div class="patient-profile__facts">{fact_markup}</div>
          <div class="patient-profile__footer">
            <span>Source evidence</span>
            <code>{html.escape(str(profile.get('evidence_id') or 'Not supplied'))}</code>
            <span class="patient-profile__synthetic">Synthetic demo record</span>
          </div>
        </section>""",
        unsafe_allow_html=True,
    )


def render_report_visualizations(report):
    visualizations = report.get("visualizations") or {}
    counts = visualizations.get("record_counts") or []
    series_items = visualizations.get("measurement_series") or []
    if not counts and not series_items:
        return
    st.markdown("### Visual summary")
    if counts:
        count_frame = pd.DataFrame(counts).rename(columns={
            "record_type": "Record type", "record_count": "Records",
        })
        count_frame["Record type"] = count_frame["Record type"].str.replace("_", " ").str.title()
        st.bar_chart(count_frame.set_index("Record type")[["Records"]], y_label="Records")
    single_date_rows = []
    for item in series_items:
        points = item.get("points") or []
        if not points:
            continue
        dated_points = [point for point in points if point.get("date")]
        distinct_dates = {point["date"] for point in dated_points}
        measure = item.get("measure", "Measure")
        unit = item.get("unit") or ""
        if len(distinct_dates) < 2:
            single_date_rows.extend({
                "Measure": measure,
                "Date": point.get("date") or "Date not supplied",
                "Value": point.get("value"),
                "Unit": unit or "—",
            } for point in points)
            continue
        frame = pd.DataFrame(dated_points).sort_values("date")
        st.markdown(f"**{measure} · {unit or 'unit not supplied'}**")
        st.line_chart(frame.set_index("date")[["value"]], y_label=unit or "Value")
    if single_date_rows:
        st.dataframe(single_date_rows, width="stretch", hide_index=True)
    st.caption("Charts summarize records in this draft. They show recorded values and counts, without clinical interpretation.")

def render_ingestion_summary(result):
    labels = {"fhir": "FHIR R4", "hl7": "HL7 v2 ORU"}
    summary_rows = []
    record_rows = []
    for source, summary in result.items():
        if source not in labels or not isinstance(summary, dict):
            continue
        summary_rows.append({
            "Feed": labels[source],
            "Accepted": summary.get("accepted", 0),
            "Replayed": summary.get("replayed", 0),
            "Conflicts": summary.get("conflicts", 0),
            "Quarantined": summary.get("quarantined", 0),
            "Ignored": summary.get("ignored", 0),
        })
        for record in summary.get("records", []):
            record_rows.append({
                "Feed": labels[source],
                "Outcome": str(record.get("status", "unknown")).replace("_", " ").title(),
                "Patient": record.get("patient_id") or "—",
                "Evidence ID": record.get("evidence_id") or record.get("quarantine_id") or "—",
                "Reason": record.get("reason") or "—",
            })
    if summary_rows:
        st.dataframe(summary_rows, width="stretch", hide_index=True)
    if record_rows:
        with st.expander("Record-level pipeline details"):
            st.dataframe(record_rows, width="stretch", hide_index=True)

def render_patient_timeline(service, patient):
    st.subheader(f"Patient timeline — {patient}")
    st.caption("Longitudinal chart assembled from synthetic visits and feeds. Source IDs and provenance stay attached to each record.")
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
            render_patient_profile(profile, patient)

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
        render_chart_table("Allergy list", [
            ("Recorded", "recorded"), ("Substance", "allergen"), ("Clinical status", "status"),
            ("Verification", "verification"), ("Criticality", "criticality"),
            ("Category", "category"), ("Reaction", "reaction"), ("Source evidence", "evidence_id"),
        ], allergy_rows)

        note_rows = [{"date": row["effective"]["value"], "type": row["normalized"].get("type"),
                      "text": row["normalized"].get("text"), "evidence_id": row["evidence_id"]}
                     for row in grouped.get("note", [])]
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
                st.markdown("**Record and source details**")
                render_detail_table({
                    "evidence_id": record["evidence_id"],
                    "patient_id": record["patient_id"],
                    "record_type": record["record_type"],
                    "source_system": record["source"].get("source_system"),
                    "source_version": record["source"].get("source_version"),
                    "source_record_id": record["source"].get("source_record_id"),
                    "effective": record["effective"],
                    "ingested_at": record["ingested_at"],
                    "warnings": record["warnings"],
                })
                st.markdown("**Normalized clinical fields**")
                render_detail_table(record["normalized"])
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
                st.markdown("**Accepted source-version history**")
                history_rows = [{
                    "Version": item.get("source_version", "—"),
                    "Evidence ID": item.get("evidence_id", "—"),
                    "Effective": (item.get("effective") or {}).get("value", "—"),
                    "Received": item.get("ingested_at", "—"),
                    "Previous version": item.get("supersedes_evidence_id") or "—",
                } for item in history]
                st.dataframe(history_rows, width="stretch", hide_index=True)
                for item in history:
                    version_label = item.get("source_version", "current")
                    with st.expander(f"Original source payload · version {version_label}"):
                        st.json(item.get("payload", {}))
    except HealthRAGError as exc:
        st.error(f"{exc.code}: {exc.message}")

def render_reports_review(service, patient):
    st.subheader("Report drafts")
    st.caption("Structured summary with source-linked claims. Review annotations are demo-only.")
    report_types = {
        "Longitudinal summary": "longitudinal_summary",
        "Encounter summary": "encounter_summary",
        "Lab summary": "lab_summary",
    }
    report_type_label = st.selectbox("Report type", list(report_types))
    report_type = report_types[report_type_label]
    if st.button("Generate draft", type="primary"):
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
            format_func=lambda report_id: f"{drafts_by_id[report_id]['report_type'].replace('_', ' ').title()} · v{drafts_by_id[report_id]['draft_version']} · {drafts_by_id[report_id]['status']}",
        )
        selected = drafts_by_id[selected_report_id]
        st.session_state["selected_report_id"] = selected_report_id
        st.download_button("Download draft as Markdown", selected["body_markdown"],
                           file_name=f"{selected['report_id']}.md", mime="text/markdown")
        render_report_visualizations(selected)
        st.markdown(selected["body_markdown"])
        st.markdown("### Claim review status")
        st.dataframe([{"Claim": c["claim_id"], "Finding": c["text"],
                       "References": ", ".join(f"[{number}]" for number in c.get("reference_numbers", []))
                       or ", ".join(c.get("source_ids", [])),
                       "Reference check": c["reference_status"],
                       "Review": c["support_status"],
                       "Reviewed": c.get("reviewed_at")} for c in selected["claims"]],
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
            reference_label = (
                ", ".join(f"[{number}]" for number in claim.get("reference_numbers", []))
                or ", ".join(claim.get("source_ids", []))
            )
            with st.expander(f"Sources for {claim['claim_id']} · {reference_label or 'source details'}"):
                for source_id in claim["source_ids"]:
                    source = timeline_by_id.get(source_id)
                    if source:
                        st.markdown(f"**{source_id}** · {source['record_type']}")
                        render_detail_table({
                            "source_system": source["source"].get("source_system"),
                            "source_record_id": source["source"].get("source_record_id"),
                            "source_version": source["source"].get("source_version"),
                            "effective": source["effective"],
                            "ingested_at": source["ingested_at"],
                        })
                        with st.expander("Original source payload"):
                            st.json(source["payload"])
                    else:
                        st.error(f"Source {source_id} is not in this patient's current timeline.")
        with st.expander("Evidence snapshot and report metadata"):
            render_detail_table({key: selected.get(key) for key in (
                "report_id", "patient_id", "report_type", "draft_version",
                "generated_at", "evidence_version", "index_version",
            )})
            snapshot = selected.get("evidence_snapshot") or {}
            if isinstance(snapshot, dict):
                render_detail_table(snapshot)
            if selected.get("limitations"):
                st.info(_display_value(selected["limitations"]))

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
        triage_status = triage_result.get("status", "not_assessed").replace("_", " ").title()
        st.info(f"{triage_status} · Human review required: {'Yes' if triage_result.get('human_review_required') else 'No'}")
        render_detail_table({key: value for key, value in triage_result.items()
                             if key not in {"status", "human_review_required", "patient_id"}})
    st.caption("The fixture contains no clinical severity score. Unknown protocols return not_assessed and require human review; no model generates or changes a result.")

def render_data_pipeline(service, patient):
    st.subheader("Data pipeline")
    st.caption("Replay the synthetic FHIR and HL7 feeds. Exact replays are safe; conflicting source versions are quarantined.")
    if st.button("Replay synthetic feeds", type="primary"):
        try:
            st.session_state["ingestion_result"] = service.ingest_demo_fixtures(service.demo_context("streamlit"))
        except (HealthRAGError, OSError, ValueError) as exc:
            message = exc.message if isinstance(exc, HealthRAGError) else str(exc)
            st.error(message)
    if st.session_state.get("ingestion_result"):
        st.markdown("### Latest replay")
        render_ingestion_summary(st.session_state["ingestion_result"])
    quality = service.data_quality(patient, service.demo_context("streamlit", patient))
    st.markdown("### Data quality and provenance")
    quality_columns = st.columns(3)
    quality_columns[0].metric("Versions · demo DB", quality["accepted_source_versions"])
    quality_columns[1].metric("Conflicts · demo DB", quality["source_version_conflicts"])
    quality_columns[2].metric("Quarantined · demo DB", quality["quarantined_records"])
    st.caption("Quality counts cover the synthetic demo database; records in the timeline are patient scoped.")
    st.caption(f"Note index version: {quality['current_note_index_version'] or 'Not built'}")
    if quality["warnings"]:
        st.warning("\n".join(quality["warnings"]))
    else:
        st.success("No quality warnings recorded.")
    st.caption("Source versions are retained; the patient timeline shows the latest accepted version for each source record.")

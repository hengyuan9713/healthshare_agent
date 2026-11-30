---
name: patient-summary
description: Build a concise, evidence-linked overview from one synthetic patient's accepted timeline records.
metadata:
  tags: [patient, summary, timeline, provenance]
---

# Patient summary

1. Run `healthrag skills run patient-summary --patient <id>` to retrieve the accepted timeline.
2. Organize encounters, laboratory observations, and notes by their source effective dates.
3. Cite each factual statement with the record's evidence ID.
4. Distinguish source effective time from ingestion time and mention missing dates when relevant.
5. Do not infer a diagnosis or recommend care.

---
name: encounter-review
description: Reconstruct a dated encounter from structured events and relevant narrative notes.
metadata:
  tags: [encounter, visit, hospitalization, admission, discharge, event review]
---

# Encounter review

- Query the encounter list first and use the requested date or encounter identifier to narrow the review.
- Add linked or same-date labs, vitals, and notes only when relevant; preserve each record's own effective time and source ID.
- Separate the structured encounter reason from a narrative note's explanation. Attribute statements to the record that contains them.
- Describe missing discharge, follow-up, or outcome information explicitly; do not infer that an event caused another finding.
- Use chronological bullets for multi-day events. This is a synthetic record summary, not a clinical assessment.

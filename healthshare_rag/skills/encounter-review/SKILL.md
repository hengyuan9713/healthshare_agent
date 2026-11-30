---
name: encounter-review
description: Review a synthetic patient's encounters alongside matching narrative note context and provenance.
metadata:
  tags: [encounter, visit, hospitalization, notes, provenance]
---

# Encounter review

1. Run `healthrag skills run encounter-review --patient <id> --question "<question>"` to retrieve encounters and relevant notes.
2. Keep encounter dates and note dates attached to their source records.
3. Cite each statement with the returned encounter or note evidence ID.
4. Separate documented reasons from interpretation. If the records do not explain an event, say so.
5. This is synthetic educational data, not clinical triage or medical advice.

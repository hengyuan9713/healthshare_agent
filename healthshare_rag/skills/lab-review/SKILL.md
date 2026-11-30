---
name: lab-review
description: Review a synthetic patient's laboratory history with source-linked values and relevant note context.
metadata:
  tags: [laboratory, labs, observations, provenance]
---

# Laboratory review

1. Use `healthrag skills run lab-review --patient <id> --question "<question>"` to retrieve laboratory records and relevant notes in one bounded workflow.
2. Describe measurements chronologically and retain each returned evidence ID.
3. Distinguish source values and normalized values when both are present.
4. State when evidence is missing or conflicting. Do not infer diagnosis, causation, or treatment.

The runner returns retrieved evidence only; the calling agent is responsible for a concise, cited explanation.

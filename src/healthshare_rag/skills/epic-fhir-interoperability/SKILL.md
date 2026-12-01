---
name: epic-fhir-interoperability
description: Explain Epic FHIR R4 data exchange, supported-resource variability, and source-preserving ingestion expectations.
metadata:
  tags: [Epic, FHIR, interoperability, US Core, HL7, provenance, mapping]
---

# Epic and FHIR interoperability

- Treat this project's Epic-like examples as FHIR R4 fixtures, not a live Epic connection.
- Epic endpoints and supported resources/search parameters vary by organization. Confirm the target endpoint's CapabilityStatement and local app-registration requirements.
- Preserve source identifiers, coding system plus code, source and normalized units, encounter references, effective times, source version, and provenance.
- Use SMART on FHIR/OAuth and least-privilege scopes for a real tenant; never ask an LLM to perform OAuth or receive client secrets.
- The current ingestion fixture parser is a limited FHIR/HL7 subset, not a general validator or production connector. Do not imply completeness or query external endpoints from this demo.

---
name: cohort-analytics
description: Summarize authorized synthetic cohorts with privacy-conscious counts and unit-separated measure distributions.
metadata:
  tags: [cohort, population health, aggregate, analytics, quality, utilization]
---

# Cohort analytics

- Use the aggregate cohort operation once with the requested record category, term, and dates.
- Do not enumerate patient charts to compute a cohort result. The operation returns aggregate counts and numeric summaries only.
- State the authorized cohort size, matching patient count, matching record count, date interval, and any category or term filters.
- Keep measures and units separate; do not pool different measurement units or infer statistical significance from this demo-sized sample.
- For requests about cohort trends over time, use the returned month-bucketed numeric summaries and chart only months with available observations. Call them descriptive averages; never imply a population-level trend from a sparse synthetic sample.
- Describe these results as exploratory synthetic-data aggregates, not validated quality measures.

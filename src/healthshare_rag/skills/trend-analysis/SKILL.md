---
name: trend-analysis
description: Compare a patient's dated laboratory or vital measurements with unit-aware arithmetic and evidence links.
metadata:
  tags: [trend, trajectory, time series, laboratory, vitals, change, comparison]
---

# Trend analysis

- Retrieve the full requested measurement history and preserve chronological order, effective dates, units, and evidence IDs.
- If no measure is specified, inspect the timeline for available numeric labs/vitals and ask the user to choose when more than one is plausible.
- Compare values only when they use the same normalized measure and unit. Keep distinct units in separate series.
- State the first-to-latest arithmetic difference and percent change when defined; identify the interval explicitly.
- Separate arithmetic movement from clinical interpretation. Do not classify results as clinically significant or infer cause.
- If there are fewer than two comparable points, say that a trend cannot be calculated.

---
title: "Internal reference: dashboard metric definitions"
access: [staff]
last_modified: 2026-09-30
---
# Internal reference: dashboard metric definitions

> SYNTHETIC DOCUMENT. Invented for the permission-aware retrieval demo.

## Price spike flag

A price spike flag is raised when the final spot price at a reference node exceeds $500/MWh for three or more consecutive trading periods. The flag is shown in red on the operations dashboard.

## Dry-year indicator

The internal dry-year indicator turns amber when national hydro storage falls below 80% of the historical mean for that week of the year, and red below 65%. It uses the same storage series as the public security of supply reports but adds our own weighting by catchment.

## Forecast error

Demand forecast error on the dashboard is the mean absolute percentage error over the previous seven days, computed per region. Values above 4% trigger a model review.

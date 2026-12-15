---
title: "Internal note: reconciling EMI wholesale price data"
access: [staff]
last_modified: 2026-11-20
---
# Internal note: reconciling EMI wholesale price data

> SYNTHETIC DOCUMENT. Invented for the permission-aware retrieval demo. Not an Electricity Authority document.

## Purpose

This note describes how the analytics team checks the wholesale price extracts it loads every morning before they are used in dashboards and forecasts.

## Daily check

The price load runs at 06:30 NZT. At 09:00 the on-duty analyst compares the number of trading periods loaded per node against the expected 48 (46 or 50 on daylight saving change days). A node with missing trading periods is flagged amber.

Final prices are compared against the interim prices loaded the previous day. A difference above 2% on more than 10 nodes for the same trading period is escalated to the team lead, because it usually means a pricing error claim or a re-run of the pricing schedule.

## Tolerances

- Missing trading periods: zero tolerance for the reference nodes OTA2201 and BEN2201.
- Interim versus final price drift: 2% per node, 10 nodes per trading period.
- Late file: if the extract has not arrived by 08:00 NZT, re-run the loader once, then raise a ticket in the data-platform queue.

## Ownership

The data reconciliation rota is owned by the market analytics team lead. Changes to tolerances need sign-off in the fortnightly data quality review.

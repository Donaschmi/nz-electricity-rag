---
title: "Runbook: knowledge index sync failures"
access: [staff]
last_modified: 2026-12-01
---
# Runbook: knowledge index sync failures

> SYNTHETIC DOCUMENT. Invented for the permission-aware retrieval demo.

## When this runbook applies

Use this runbook when the weekly sync workflow for the question-answering assistant fails, or when users report that the assistant cites a page that no longer exists.

## First response

1. Open the failed workflow run and read the fetch summary line. A high `failed` count with HTTP 5xx errors means the source website was unavailable: re-run the workflow after one hour. Do not delete anything.
2. If the `gone` count is unexpectedly high (more than five documents), check whether the source website was restructured. Update sources.yaml with the new URLs before re-running, otherwise the index will drop those documents.
3. If ingestion failed with an embedding dimension mismatch, someone changed the embedding model. The index must be rebuilt from scratch: delete the index and run a full ingest.

## Escalation

If the sync has failed two weeks in a row, escalate to the knowledge engineering lead. The retrieval evaluation must pass before any rebuilt index is promoted.

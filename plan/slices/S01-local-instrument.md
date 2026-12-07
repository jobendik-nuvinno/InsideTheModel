---
id: S01
title: Local instrument
milestone: M1
status: done
requirements: [R-001]
depends_on: []
blocked_by: ""
---
## Goal

Load pinned weights and persist sequential MLX jobs across restarts.

## Acceptance

- [x] Load pinned weights and persist sequential MLX jobs across restarts (R-001) · test: "test_restart"

## Outcome

The local API, queue and SQLite records passed restart, cancellation and failure-recovery checks. The live server retained 34 records across an additional process restart. [Full-suite evidence](../evidence/20261207T140428Z-a69626c-run.json).

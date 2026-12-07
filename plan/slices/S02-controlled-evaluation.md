---
id: S02
title: Controlled evaluation
milestone: M1
status: done
requirements: [R-002]
depends_on: []
blocked_by: ""
---
## Goal

Compare task-level measurements under matched prompts and report paired regressions.

## Acceptance

- [x] Compare task-level measurements under matched prompts and report paired regressions (R-002) · test: "test_evaluation"

## Outcome

The matched study recorded task-level scores through two adapter checkpoints. A separate two-shot probe exposed a tie-sensitive change on one logic item. [Full-suite evidence](../evidence/20261207T140428Z-a69626c-run.json).

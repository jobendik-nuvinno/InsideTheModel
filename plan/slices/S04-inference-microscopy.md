---
id: S04
title: Inference microscopy
milestone: M1
status: done
requirements: [R-004]
depends_on: []
blocked_by: ""
---
## Goal

Inspect real logits, weight differences and activation vectors.

## Acceptance

- [x] Inspect real logits, weight differences and activation vectors (R-004) · test: "test_inspection"

## Outcome

Raw token probabilities predict the greedy next token. The matrix inspector measured official and adapter deltas and real last-position hidden states. [Full-suite evidence](../evidence/20261207T140428Z-a69626c-run.json).

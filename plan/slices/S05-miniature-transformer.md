---
id: S05
title: Miniature transformer
milestone: M1
status: done
requirements: [R-005]
depends_on: []
blocked_by: ""
---
## Goal

Train a tiny GPT from initialization and inspect the numerical forward pass.

## Acceptance

- [x] Train a tiny GPT from initialization and inspect the numerical forward pass (R-005) · test: "test_miniature"

## Outcome

The small decoder trained from scratch, reloaded for instruction tuning and exposed numerical attention, causal masking, softmax and gradients in the browser. [Full-suite evidence](../evidence/20261207T140428Z-a69626c-run.json).

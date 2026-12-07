---
id: S03
title: Post-training
milestone: M1
status: done
requirements: [R-003]
depends_on: []
blocked_by: ""
---
## Goal

Create versioned splits and train, reload and inspect frozen-base LoRA and DPO derivatives.

## Acceptance

- [x] Create versioned splits and train, reload and inspect frozen-base LoRA and DPO derivatives (R-003) · test: "test_training"

## Outcome

Genuine SFT and fixed-reference DPO updated adapter-only tensors. Both stages reloaded for generation and preserved the upstream base weight digest. [Full-suite evidence](../evidence/20261207T140428Z-a69626c-run.json).

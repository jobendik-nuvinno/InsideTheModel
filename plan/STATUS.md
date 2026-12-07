---
updated: 2026-12-07
next: []
waiting_on: []
blockers: []
---
The local laboratory is implemented and verified on the M5 Pro. Launch with `./start.sh`. A walkthrough is in `docs/experiment-1.md`. The portable demonstration and interpretation are in `docs/verification/`.

The delivery suite passed on commit a69626c with 10 backend/ML checks, two component checks and two browser workflows. Evidence retains the earlier DPO numerical failure and the subsequent clean passes. The fixed DPO path uses matching tensor packing for the reference and policy.

SmolLM2 1.7B is the tested full-size family. Full-weight training is available on the miniature GPT. Large-model training uses adapters and supports checkpoint reuse, without exact mid-optimizer resume.

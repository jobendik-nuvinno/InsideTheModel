# Decisions

## D-001 · Comparable starting weights

Use the official, revision-pinned BF16 SmolLM2 1.7B sibling pair. Verified tensor shapes, counts, tokenizer files, special-token policies and upstream lineage are in the model dossier. Use upstream chat rendering on Instruct, the recorded training format on local adapters and shared raw text for controlled comparisons.

## D-002 · One model worker at a time

Use FastAPI, SQLite WAL, isolated MLX worker processes and a native browser-module client. Local inference requires neither a Node runtime nor remote assets. The queue owns one worker per workspace. A workspace lease and atomic checkpoint manifest publication keep concurrent access consistent.

## D-003 · Task-level evidence

Keep versioned objective trials, rubric reviews and behavior counts. Pair identical protocols by task and seed, then run a separately labeled prompt-sensitivity study using the same saved weights. Exact label ties follow fixed candidate order. The final worked example shows why inspecting raw logits matters.

## D-004 · Transparent updates

Keep original checkpoints in the shared cache. Store LoRA factors separately for each run and checkpoint. Compute true assistant-masked SFT loss and fixed-reference DPO loss. Use full-network training on the miniature GPT for detailed numerical inspection. Keep full-size full-weight training and optimizer-state resume outside the verified scope.

## D-005 · Evidence and persistence

Keep machine-specific caches and private experiment databases out of Git. Publish original example data, locked dependencies, the measured demonstration, tests and reproducible commands. Tests use isolated temporary workspaces.


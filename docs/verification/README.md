# Local verification · December 7, 2026

The recorded experiment ran offline against a loopback FastAPI server on an Apple M5 Pro with 64 GiB of unified memory, Python 3.12.15, MLX 0.32.5 and MLX-LM 0.32.2. Both official SmolLM2 checkpoints loaded from the local cache. The three-condition comparison, baseline, training trace and checkpoint evaluations are in [experiment.json](experiment.json). The decisive label scores and next-token distributions are in [observations.json](observations.json).

## What the experiment found

The base model received four Adam steps using the Pedagogical Assistant dataset. Eight examples were available for training, two for validation and two for the final held-out loss. Four examples were sampled with replacement, processing 146 non-padding input positions. Rank-four LoRA factors covered the query and value projections of the final two blocks. All 65,536 trainable scalars belonged to those factors. Checkpoints at steps two and four both reloaded.

| Measurement | Observed value |
| --- | ---: |
| Initial validation NLL | 2.74016 |
| Final validation NLL | 2.73307 |
| Final held-out NLL, two examples | 2.89117 |
| Adapter-factor distance from initialization | 0.46971 |
| Peak MLX allocation reported during SFT | 3,492,614,424 bytes |
| Worker RSS at the last recorded training step | 3,616,489,472 bytes |
| Effective weight difference, final layer query projection | 0.40775 Frobenius norm |
| Base-to-adapter final-position hidden cosine on the inspection prompt | 0.999974 |

The standardized evaluation had **16 objectively scored items** plus **seven human-rubric items**. All 16 scored outcomes tied between Base and the final adapter. Repeating the evaluation with two-shot prompts produced one scored decline and 15 ties. The difference occurred on a synthetic deduction question, item `l1`.

The underlying scores matter. Base assigned log probabilities −0.8672 and −0.7422 to A and B respectively, favoring the correct answer B. At step four the adapter assigned **exactly −0.8071 to both A and B** at the recorded precision. The fixed first-maximum rule selected A. This is a measured change in the label distribution and a tie-sensitive change in the score. One such item provides little evidence for a general capability regression or forgetting. The two-sided sign test for one discordant item gives p = 1.

| Standardized category | Base | Official Instruct | Local adapter, step four |
| --- | ---: | ---: | ---: |
| Mathematics | 3/5 | 2/5 | 3/5 |
| Logic | 1/4 | 1/4 | 1/4 |
| Knowledge | 3/3 | 3/3 | 3/3 |
| Programming | 2/3 | 2/3 | 2/3 |
| Instruction format | 0/1 | 0/1 | 0/1 |

On the natural-use shadow question, Official Instruct began an explanation involving Earth's rotation. Base continued with a repetitive section-number sequence. The four-step adapter repeated the question in dialogue form. Each run had a 48-token generation budget. These observations describe a single input with different effective templates. The complete responses and prompts are in the measurement file.

On the identical raw text **“The ocean is”**, all three conditions ranked token 253 (` a`) first. Its probability was 0.20803 for Base, 0.38343 for Instruct and 0.20912 for the adapter. Entropies were 7.0077, 4.8819 and 6.9996 bits respectively. This comparison isolates prompt text and uses the complete vocabulary for normalization.

The 24,320-parameter miniature GPT generated before training, trained for 24 pre-training steps, reloaded and received eight instruction-tuning steps. Its parameter distance after pre-training exceeded 16. Its short greedy samples remained rudimentary. Measurements and loss are available in the saved miniature experiment records.

## Verification scope

- Both official checkpoint files retained their SHA-256 digests. Base was checked before and after optimization. Instruct was checked around the three-way comparison and inspection. The two hashes are in the measurement file.
- The tests inspect saved LoRA tensor names, trainable counts, loss and gradient norms, reload both SFT and DPO adapters, and generate with each. The DPO smoke test uses three explicitly authored preference fixtures in temporary storage. It checks the starting reference loss and that a real DPO optimizer update changes the adapter.
- The suite covers fixed splits, leakage checks, model settings, numerical metrics, real inference, deterministic greedy decoding, causal masking, local HTTP endpoints, exports, restart recovery, cancellation and failed-worker recovery. A real container accepts the correct test function and rejects an incorrect function.
- Frontend component checks cover chart and numerical trace rendering. Playwright operates the interface with a fresh local database, compares actual models, records a preference, advances the token explorer, edits a dataset, trains and evaluates a matched study, and inspects the miniature model on a mobile viewport.
- [Overview screenshot](overview.png) was captured from the running lab. The checked-in JSON files are portable observations. The local workspace also retains the complete source experiment records, logs and adapter artifacts.

The [test command](../../scripts/test.sh) runs the backend, component and browser suites. [Verification evidence](../../plan/evidence/) records the tested Git revision and exit code. Earlier development runs are retained locally under their own IDs. The IDs in [experiment.json](experiment.json) identify the run discussed here.


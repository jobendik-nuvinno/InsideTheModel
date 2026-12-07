# Inside the Model

A local research instrument for comparing a pretrained language model, its official instruction-tuned derivative and adapters you train yourself. The browser submits experiments to a Python service. A separate MLX process loads one checkpoint at a time, runs inference or optimization, and saves the measurements to SQLite.

![Laboratory overview with a measured LoRA training trace](docs/verification/overview.png)

## Run on Apple Silicon

Install Python 3.12 and [uv](https://docs.astral.sh/uv/). From a new checkout:

```sh
git clone https://github.com/jobendik-nuvinno/InsideTheModel.git
cd InsideTheModel
./setup.sh models
./start.sh
```

Open **http://127.0.0.1:8741**. On macOS, `open http://127.0.0.1:8741` opens your default browser. On the development Mac the checkout is `/Users/jobendik/projects/GPT-experiment`. Use `PORT=8742 ./start.sh` to choose another port. One server owns each workspace at a time.

The first setup installs pinned native dependencies and downloads two official BF16 checkpoints. Each weight file is 3,422,777,952 bytes. Allow approximately 8 GiB of free disk for setup plus room for your artifacts. The local Python environment measured 421 MiB on the development machine. Run `./setup.sh` without the `models` argument to use the miniature GPT first. The browser UI ships with the server and needs no Node installation, build service, remote fonts or cloud credentials.

The optional code-execution benchmark runs only in a local Linux container. Start Docker Desktop or Colima, then fetch the verified Python image:

```sh
docker pull python@sha256:c5ba3deef00c7758561a0f03c26f44f10589263d40e732b8748e0d1f38f6dd89
```

Without that image or a responding daemon, the code generation trial remains visible and unscored. Once models and dependencies are cached, use `HF_HUB_OFFLINE=1 ./start.sh` for offline operation.

## First experiment

Open **Model comparison** and compare Base and Official Instruct on one question. Expand **Effective prompt** for each response. Repeat with **Controlled completion**. Then open **Regression studies** and run a matched study on one of the example datasets. The worker measures Base first, trains the adapter, evaluates every saved checkpoint, and pairs the scores by task and seed. In the study record, **Prompt sensitivity** repeats the protocol on the same weights using an alternative prompt format.

The [walkthrough](docs/experiment-1.md) follows all three conditions through a full experiment. The [model dossier and methods](docs/methods.md) describes the checkpoints, measurements and limits on interpretation. The [verification record](docs/verification/README.md) links real local results and test evidence.

## Laboratory instruments

| Area | What you can inspect or change |
| --- | --- |
| Overview | Cached and loaded checkpoints, memory, queue, completed jobs, latest loss and comparison |
| Model comparison | Natural, shared continuation or two-shot inputs, sampling settings, actual prompt IDs, output IDs, stop reason and timed responses |
| Evaluations | Fixed versioned diagnostic items, label log probabilities, sandboxed Python tests, JSON compliance, human rubrics and descriptive behavior measures |
| Regression studies | Before/after task deltas, per-capability checkpoint trajectories, paired sign tests and sensitivity to prompt format |
| Datasets | A conversation composer, editable JSONL, import/export, fixed splits, duplicate checks and content-addressed versions |
| Fine-tuning | Assistant-token SFT, LoRA rank/scale/layers, gradient accumulation, validation and held-out loss, immutable intermediate adapters |
| Preferences | Pairwise human choices with provenance, explicit reference-policy DPO, separate adapter lineage |
| Token probabilities | Full-vocabulary entropy, top tokens, a selected token's probability and interactive continuation steps |
| Weights & activations | Effective matrix shape, values, histogram and norm, layer-specific differences and last-token hidden-state cosine |
| Miniature GPT | Random initialization, two educational corpora, full-network pre-training, instruction tuning, exact causal attention and gradients |
| Experiment history | Persistent jobs, machine-readable exports, human reports, errors and cancellation |

## Storage and operation

The default workspace is `.lab/` inside the checkout. Set `INSIDE_HOME=/absolute/path` before launch to use another location. The server binds to loopback. The workspace is for one local operator.

- `experiments.sqlite` stores protocols, versions, preferences, reviews, timestamped events and results. SQLite WAL supports polling while training writes progress.
- `adapters/<run>/<step>/` holds the adapter weights, configuration and lineage manifest. Only finished checkpoint writes enter the registry. Each training job has its own run ID.
- `mini/` holds independent tiny-model snapshots. `logs/` holds worker diagnostics. Hugging Face stores upstream weights in its shared cache. Training writes to the workspace.
- Stop the server before copying the whole workspace for a backup. Restart with the same directory to revisit existing runs. A halted worker is marked interrupted. Completed adapter checkpoints remain selectable for inference, evaluation and DPO.
- JSON exports include configuration, environment, events, results, linked human judgments and the relevant training examples for fitting jobs. CSV exports contain trial rows, trajectories or job events. Markdown exports summarize observations. For an exact archival copy, retain the workspace, Git revision and pinned model files together.

The HTTP API is documented interactively at **/docs**. Core modules are `lab/engine.py`, `train.py`, `evaluate.py`, `study.py` and `mini.py`. The web client uses native ES modules, shared rendering components and SVG charts. This keeps the normal installation small. User-visible text is in the browser modules and authored content, separate from tensor operations. English is the current interface language.

## Verify or reproduce

```sh
npm ci
npx playwright install chromium
./scripts/test.sh
```

The full suite requires the cached official weights and Apple Silicon with working Metal. Docker enables the real isolated-code scoring test. For fast checks on an initialized Mac, run `.venv/bin/python -m pytest -m 'not models'`. Tests use temporary workspaces. Playwright starts its own local server. Use `INSIDE_TEST_PORT` if its default port 18741 is occupied.

To repeat the recorded experiment against a running server:

```sh
PYTHONPATH=. .venv/bin/python scripts/experiment.py
```

This creates new experiment records and writes a portable measurement summary to `.lab/verified-experiment.json`. `INSIDE_EVIDENCE` changes the output path. `INSIDE_URL` changes the target local server. The execution order includes a baseline, real optimization, checkpoint reloads, a changed-prompt study, official Instruct evaluation, raw logits, weight/activation inspection, and miniature pre-training and SFT.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Model marked “Download required” | Run `./setup.sh models` online in the same environment. Check free disk and the configured Hugging Face cache. |
| Metal initialization failure | Run natively on arm64 macOS with the pinned Python environment. Confirm `.venv/bin/python -c 'import mlx.core as mx; print(mx.device_info())'` reports the GPU. |
| Low-memory rejection | Inspect **Runtime**, reduce microbatch size and the number of adapted layers, or free memory. Increase gradient accumulation to preserve effective batch size. |
| Study records cannot be paired | Match suite, scoring protocol, prompt mode, sampling settings, seeds and sandbox image. Use **Prompt sensitivity** for a deliberate change of format. |
| Coding score missing | Check `docker info` and fetch the pinned sandbox image. Existing evaluation records retain their original scoring status. |
| Training example rejected | Read the validation message. Supply alternating turns with a nonempty assistant response, disjoint prompts and at most 512 training tokens per example. |
| Worker stopped | Open its record and the matching file under `.lab/logs/`. Start another job with adjusted settings. Jobs queue sequentially. |
| Another server owns this workspace | Open the already running server, or choose both another `INSIDE_HOME` and another `PORT`. |

See [the implementation plan](plan/PROJECT.md) and [handover](plan/STATUS.md) for project history.


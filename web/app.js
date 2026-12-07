import {
  api,
  esc,
  icon,
  title,
  panel,
  badge,
  num,
  size,
  options,
  select,
  field,
  detail,
  table,
  lineChart,
  lossChart,
  names,
  short,
  kindName,
  date,
  listrow,
} from "./ui.js";
import { result, trace, measuredCell } from "./results.js";
const $ = (s) => document.querySelector(s),
  main = $("#main");
const groups = [
  ["Workspace", ["overview", "compare", "evaluate", "reports"]],
  ["Training", ["sft", "datasets", "dpo"]],
  ["Inspection", ["tokens", "weights", "mini"]],
  ["Records", ["history", "guide"]],
];
const descriptions = {
  compare:
    "Run the same task across checkpoints and inspect exactly what each model received.",
  evaluate:
    "Measure capabilities on fixed items with explicit scoring procedures.",
  sft: "Optimize low-rank adapters on a frozen base checkpoint.",
  tokens:
    "Inspect the next-token distribution and follow a continuation one token at a time.",
  weights: "Measure projection weights and hidden states on a shared input.",
  mini: "Follow a small decoder from random initialization through pre-training and instruction tuning.",
  dpo: "Optimize a policy using human preferences and a fixed reference policy.",
};
let state,
  page,
  active,
  traceStep = 0,
  routeSeq = 0,
  refreshing = false,
  editingDataset = false;
const modeValues = [
  ["natural", "Natural usage"],
  ["controlled", "Controlled completion"],
  ["few-shot", "Two-shot completion"],
];
const modeHelp =
  '<p class="help">Natural usage uses raw text for Base, the official chat template for Instruct, and the local dialogue format for adapters. Controlled and two-shot runs share literal prompt text.</p>';
function tip(msg) {
  let n = $("#notice");
  n.textContent = msg;
  n.hidden = false;
  clearTimeout(tip.timer);
  tip.timer = setTimeout(() => (n.hidden = true), 7000);
}
function showErr(e) {
  tip(e.message || String(e));
}
const getState = () => api("state");
const route = () => decodeURIComponent(location.hash.slice(1)) || "overview";
function nav() {
  const current = page === "run" ? "history" : page;
  $("#nav").innerHTML = groups
    .map(
      ([g, ks]) =>
        '<div class="nav-group">' +
        g.toUpperCase() +
        "</div>" +
        ks
          .map(
            (k) =>
              '<a class="navlink ' +
              (k === current ? "active" : "") +
              '" href="#' +
              k +
              '">' +
              icon(k) +
              "<span>" +
              names[k] +
              "</span></a>",
          )
          .join(""),
    )
    .join("");
  $("#crumb").textContent = names[current] || "Experiment";
}
function metrics() {
  let m = state.memory,
    h = state.history,
    done = h.filter((r) => r.status === "completed").length,
    jobs = h.filter((r) => ["queued", "running"].includes(r.status)).length;
  return (
    '<div class="stats">' +
    [
      [
        "mini",
        "Checkpoints",
        state.models.filter((x) => x.available !== false).length,
        "Available locally",
      ],
      ["history", "Experiments", done, "Completed records"],
      [
        "sft",
        "Compute queue",
        jobs,
        jobs ? "Running and queued" : "Worker idle",
      ],
      [
        "memory",
        "Available memory",
        size(m.available),
        size(m.total) + " unified memory",
      ],
    ]
      .map(
        ([i, k, v, n]) =>
          '<div class="metric"><div class="label">' +
          icon(i) +
          esc(k) +
          "</div><strong>" +
          esc(v) +
          "</strong><small>" +
          esc(n) +
          "</small></div>",
      )
      .join("") +
    "</div>"
  );
}
async function dashboard(seq) {
  const h = state.history;
  const training = h.find(
    (r) =>
      ["sft", "dpo"].includes(r.kind) &&
      ["completed", "running"].includes(r.status),
  );
  const comparison = h.find(
    (r) => r.kind === "compare" && r.status === "completed",
  );
  const evaluation = h.find(
    (r) => r.kind === "evaluate" && r.status === "completed",
  );
  const [tr, co, ev] = await Promise.all(
    [training, comparison, evaluation].map((r) =>
      r ? api("runs/" + r.id) : null,
    ),
  );
  if (seq !== routeSeq) return;
  const models = state.models.filter(
    (m) => !["base", "instruct"].includes(m.id),
  );
  const latest = models.sort(
    (a, b) =>
      h.findIndex((r) => r.id === a.run) - h.findIndex((r) => r.id === b.run) ||
      b.step - a.step,
  )[0];
  const cards = [state.models[0], state.models[1], latest]
    .map(
      (m, i) =>
        '<a class="modelcard" href="#' +
        (i === 2 ? "sft" : "compare") +
        '"><div class="row"><span class="letter ' +
        ["", "b", "c"][i] +
        '">' +
        ["A", "B", "C"][i] +
        '</span><span class="tag">' +
        (m
          ? m.id === state.loaded
            ? "Loaded"
            : m.available === false
              ? "Download required"
              : "On disk"
          : "Awaiting training") +
        "</span></div><h3>" +
        [state.family + " Base", state.family + " Instruct", "Custom adapter"][
          i
        ] +
        "</h3><small>" +
        esc(
          m
            ? i < 2
              ? "BF16 · " + size(m.bytes) + " · " + m.revision.slice(0, 7)
              : m.stage.toUpperCase() +
                " · step " +
                m.step +
                " · " +
                m.run.slice(0, 7)
            : "Train a version from Model A",
        ) +
        "</small></a>",
    )
    .join("");
  const chart = tr
    ? lossChart(tr.events)
    : '<div class="empty">Train an adapter to measure training and validation loss. <a href="#sft">Open fine-tuning →</a></div>';
  const mem = state.memory;
  main.innerHTML =
    title(
      "WORKSPACE",
      "Laboratory overview",
      "Local experiments in language model training and behavior.",
      '<a class="button primary" href="#compare">' +
        icon("compare") +
        " Compare models</a>",
    ) +
    metrics() +
    '<div class="columns"><div>' +
    panel(
      "Training signal",
      chart +
        (tr
          ? '<p class="chart-note">' +
            (tr.kind === "dpo"
              ? "Preference loss"
              : "Assistant-token cross-entropy") +
            " · " +
            esc(short(tr.result?.final || "base")) +
            " · " +
            esc(date(tr.created)) +
            "</p>"
          : ""),
      tr ? '<a class="tag" href="#run/' + tr.id + '">View run ↗</a>' : "",
      "OPTIMIZATION TRACE",
    ) +
    "</div><div>" +
    panel(
      "Recent experiments",
      h.length
        ? h.slice(0, 4).map(listrow).join("")
        : '<p class="empty">Saved jobs appear here as they run.</p>',
      '<a href="#history" class="tag">View all ↗</a>',
      "ACTIVITY",
    ) +
    '</div></div><div class="section-title"><h2>Model registry</h2><span>' +
    esc(state.family) +
    ' family</span></div><div class="model-grid">' +
    cards +
    '</div><div class="columns gutter"><div>' +
    panel(
      "Latest comparison",
      co
        ? '<div class="section-desc">' +
            esc(co.config.prompt) +
            "</div>" +
            table(
              ["Checkpoint", "Output tokens", "Duration", "Throughput"],
              co.result.rows.map((x) => [
                esc(short(x.model)),
                x.output_tokens,
                num(x.seconds, 2) + " s",
                num(x.tokens_per_second, 1) + " tok/s",
              ]),
            )
        : '<p class="empty">Compare models to measure generation.</p>',
      co ? '<a href="#run/' + co.id + '" class="tag">Read outputs ↗</a>' : "",
    ) +
    "</div><div>" +
    panel(
      "Runtime",
      table(
        ["Measurement", "Current value"],
        [
          ["Loaded model", esc(state.loaded ? short(state.loaded) : "None")],
          [
            "macOS pressure · free",
            mem.pressure_free_percent == null
              ? "—"
              : mem.pressure_free_percent + "%",
          ],
          ["Server RSS", size(mem.server_rss)],
          ["Worker RSS", size(mem.worker_rss)],
          [
            "Latest evaluation",
            ev
              ? '<a href="#run/' +
                ev.id +
                '">' +
                ev.result.rows.length +
                " trials ↗</a>"
              : "—",
          ],
        ],
      ),
    ) +
    "</div></div>";
}
function models() {
  return (
    "<fieldset><legend>Experimental conditions</legend>" +
    state.models
      .map(
        (m) =>
          '<label class="choice"><input name="model" type="checkbox" value="' +
          esc(m.id) +
          '" ' +
          (["base", "instruct"].includes(m.id) ? "checked" : "") +
          ">" +
          esc(short(m.id)) +
          "</label>",
      )
      .join("") +
    "</fieldset>"
  );
}
const prompt = (s = "Explain why a shadow changes length during the day.") =>
  '<label class="field">Input text<textarea name="prompt" rows="3" required>' +
  esc(s) +
  "</textarea></label>";
const sampling = () =>
  '<details><summary>Generation settings</summary><div class="fields">' +
  field(
    "temperature",
    "Temperature",
    0,
    "number",
    'step=".01" min="0" max="2"',
  ) +
  field("top_p", "Top-p", 1, "number", 'step=".01" min=".01" max="1"') +
  field(
    "max_tokens",
    "Maximum output tokens",
    64,
    "number",
    'min="1" max="1024"',
  ) +
  field("seed", "Random seed", 42) +
  field(
    "stops",
    "Stop strings · separate with |",
    "",
    "text",
    'placeholder="Separate with |"',
  ) +
  "</div></details>";
const dsSelect = () =>
  select(
    "dataset",
    "Dataset version",
    state.datasets.map((d) => [d.id, d.name + " · " + d.id.slice(0, 6)]),
    state.datasets.find((x) => x.name === "Pedagogical Assistant")?.id,
  );
function trainFields() {
  return (
    '<div class="fields">' +
    field("steps", "Optimizer steps", 4) +
    field("lr", "Learning rate", 0.0002, "number", 'step="any"') +
    field("batch", "Microbatch size", 1) +
    field("every", "Save every N steps", 2) +
    '</div><details><summary>Adapter and optimization settings</summary><div class="fields">' +
    field("layers", "Last N layers", 2) +
    field("rank", "LoRA rank", 4) +
    field("scale", "LoRA scale", 4) +
    field("accumulation", "Gradient accumulation", 1) +
    field("seed", "Random seed", 42) +
    '</div><p class="help">Query and value projections only. A continued SFT adapter retains its original rank, scale and layer selection.</p></details>'
  );
}
function experiment(kind) {
  let inputs = "",
    label = "Run experiment";
  if (kind === "compare") {
    inputs =
      prompt() +
      select("mode", "Prompt protocol", modeValues) +
      modeHelp +
      models() +
      sampling();
    label = "Compare models";
  }
  if (kind === "tokens") {
    inputs =
      prompt("The ocean is") +
      '<div class="fields">' +
      select("mode", "Prompt protocol", modeValues, "controlled") +
      field(
        "selected",
        "Inspect token ID (optional)",
        "",
        "number",
        'min="0" max="49151"',
      ) +
      "</div>" +
      models();
    label = "Inspect probabilities";
  }
  if (kind === "weights") {
    inputs =
      prompt("The ocean is") +
      models() +
      '<div class="fields">' +
      field(
        "layer",
        "Transformer layer · 0–" + (state.layers - 1),
        state.layers - 1,
      ) +
      select("group", "Projection", [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
      ]) +
      '</div><p class="help">LoRA computes W effective = W base + scale × BᵀAᵀ. The explorer measures the full effective matrix. Activation similarity is descriptive.</p>';
    label = "Inspect weights";
  }
  if (kind === "evaluate") {
    inputs =
      models() +
      '<div class="fields">' +
      select("mode", "Evaluation protocol", [
        ["benchmark", "Standardized benchmark"],
        ...modeValues,
      ]) +
      field("seeds", "Evaluation seeds", "42", "text") +
      "</div>" +
      sampling() +
      '<p class="help">Fixed diagnostic suite. Multiple-choice items use next-token label log probabilities. Code and format items use explicit tests. Teaching, creativity and behavior retain full responses for human review.</p>';
    label = "Run evaluation";
  }
  if (kind === "sft") {
    inputs =
      '<div class="fields">' +
      select("parent", "Starting checkpoint", [
        ["base", "A · " + state.family + " Base"],
      ]) +
      dsSelect() +
      "</div>" +
      trainFields() +
      '<p class="help">For a regression study, save a base evaluation before training and reuse its protocol afterward. <a href="#reports">Open study workspace →</a></p>';
    label = "Start fine-tuning";
  }
  if (kind === "dpo") {
    inputs =
      select("parent", "Reference and initial policy", [
        ["base", "Base"],
        ...state.models
          .filter((x) => x.stage === "sft")
          .map((x) => [x.id, short(x.id)]),
      ]) +
      "<fieldset><legend>Preference dataset · select at least three distinct prompts</legend>" +
      state.preferences
        .map(
          (p) =>
            '<label class="choice"><input type="checkbox" name="preference" value="' +
            p.id +
            '" checked>' +
            esc(p.prompt.slice(0, 72)) +
            "</label>",
        )
        .join("") +
      '</fieldset><p class="help">Save preferences below a completed comparison. DPO uses the chosen and rejected response log likelihoods under the starting policy as a fixed reference.</p>' +
      field("beta", "DPO β", 0.1, "number", 'step="any"') +
      trainFields();
    label = "Start DPO";
  }
  if (kind === "mini") {
    let parents = state.history.filter(
      (r) => r.kind === "mini" && r.status === "completed",
    );
    inputs =
      '<div class="fields">' +
      select("mini_stage", "Operation", [
        ["initialize", "Initialize random weights"],
        ["pretrain", "Pre-train"],
        ["sft", "Instruction fine-tune"],
        ["inspect", "Inspect saved model"],
      ]) +
      select("parent", "Starting weights", [
        ["", "New random initialization"],
        ...parents.map((r) => [
          r.id,
          r.id.slice(0, 7) + " · " + date(r.created),
        ]),
      ]) +
      select("corpus", "Pre-training corpus", [
        ["pattern", "Controlled color / number sequences"],
        ["prose", "The clockmaker · original prose"],
      ]) +
      "</div>" +
      prompt("red ") +
      '<div class="fields">' +
      field("steps", "Optimizer steps", 48) +
      field("lr", "Learning rate", 0.003, "number", 'step="any"') +
      field("batch", "Batch size", 4) +
      field("max_tokens", "Generation length", 24) +
      '</div><details><summary>Architecture · new initializations</summary><div class="fields">' +
      '<label class="field">Architecture preset<select id="mini-preset">' +
      options(
        [
          ["micro", "Microscope · 1 layer"],
          ["default", "Small decoder · 2 layers"],
          ["wide", "Wider decoder · 4 layers"],
        ],
        "default",
      ) +
      "</select></label>" +
      field("vocab", "Vocabulary size", 96) +
      field("context", "Context length", 32) +
      field("width", "Embedding width", 32) +
      field("heads", "Attention heads", 4) +
      field("depth", "Transformer layers", 2) +
      field("ff", "Feed-forward width", 64) +
      field("seed", "Random seed", 42) +
      "</div></details>";
    label = "Run miniature GPT";
  }
  return (
    title(
      ["sft", "dpo"].includes(kind)
        ? "POST-TRAINING"
        : kind === "evaluate"
          ? "MEASUREMENT"
          : "EXPERIMENT",
      names[kind],
      descriptions[kind],
    ) +
    panel(
      "Experiment configuration",
      '<form id="job-form">' +
        inputs +
        '<div class="actions gutter"><button class="primary">' +
        icon("play") +
        label +
        "</button></div></form>",
    ) +
    '<div id="out"></div>'
  );
}
function values(form) {
  let d = new FormData(form),
    c = {};
  for (let [k, v] of d.entries()) {
    if (k === "model" || k === "preference" || v === "") continue;
    const input = form.elements.namedItem(k);
    if (k === "seeds") c[k] = v.split(",").map(Number);
    else if (k === "stops") c[k] = v.split("|").filter(Boolean);
    else c[k] = input?.type === "number" ? Number(v) : v;
  }
  if (form.elements.namedItem("model")) {
    c.models = d.getAll("model");
    if (!c.models.length) throw Error("Select at least one checkpoint");
  }
  if (page === "dpo") c.preferences = d.getAll("preference");
  return c;
}
async function start(kind, c) {
  let data = await api("jobs/" + kind, c);
  location.hash = "run/" + data.id;
}
function turnFields() {
  return '<div class="fields draft-turn"><label class="field">User instruction<textarea class="draft-user" rows="2"></textarea></label><label class="field">Assistant response<textarea class="draft-assistant" rows="2"></textarea></label></div>';
}
function datasets() {
  return (
    title(
      "DATA MANAGEMENT",
      "Datasets",
      "Create immutable versions of instruction pairs or multi-turn conversations.",
    ) +
    panel(
      "Dataset library",
      table(
        ["Dataset", "Version", "Train / validation / test", "Actions"],
        state.datasets.map((d) => [
          esc(d.name),
          esc(d.id.slice(0, 10)),
          Object.values(d.counts).join(" / "),
          '<button data-edit="' +
            d.id +
            '">Edit a copy</button> <a class="button" href="/api/datasets/' +
            d.id +
            '/export">JSONL ↓</a>',
        ]),
      ),
    ) +
    panel(
      "Dataset editor",
      '<form id="ds-form"><div class="fields">' +
        field("name", "Dataset name", "", "text", "required") +
        field("source", "Provenance", "Local author", "text", "required") +
        field("license", "License", "User supplied", "text", "required") +
        field("seed", "Split seed", 42) +
        '</div><h3>Compose a conversation</h3><div id="draft-turns">' +
        turnFields() +
        '</div><div class="actions"><button type="button" data-new-turn="1">Add another turn</button><button type="button" data-append-example="1">Append example to dataset</button></div><label class="field">Import JSONL file<input id="file" type="file" accept=".jsonl,.txt"></label><label class="field">Examples · one JSON object per line<textarea name="rows" rows="9" required placeholder=\'{"instruction":"Your question","response":"Your answer"}\'></textarea></label><p class="help">Use instruction and response fields, or a messages array with alternating user and assistant turns. Supply at least three distinct conversations. New datasets receive deterministic disjoint splits. Editing a copy preserves split labels. Appended conversations join the training split of a labeled dataset; edit their JSONL split to assign them elsewhere.</p><button class="primary">Save dataset version</button></form>',
    )
  );
}
function reportForm() {
  let ev = state.history.filter(
    (r) => r.kind === "evaluate" && r.status === "completed",
  );
  let opts = ev.map((r) => [r.id, date(r.created) + " · " + r.id.slice(0, 7)]);
  let promptStudy =
    '<div class="flow"><span>1 · Base evaluation</span>→<span>2 · Train adapter</span>→<span>3 · Evaluate checkpoints</span></div><p class="help gutter">Start a matched study to run these stages in order. The record retains its protocol, all checkpoint measurements and paired task differences.</p><form id="study-form">' +
    dsSelect() +
    '<div class="fields">' +
    select("mode", "Evaluation protocol", [
      ["benchmark", "Standardized benchmark"],
      ...modeValues,
    ]) +
    field("max_tokens", "Generation limit", 32) +
    "</div>" +
    trainFields() +
    '<button class="primary gutter">Run matched study</button></form>';
  return (
    title(
      "SCIENTIFIC REPORTING",
      "Regression studies",
      "Track the same tasks across training checkpoints and inspect discordant outcomes.",
    ) +
    panel("Matched study", promptStudy) +
    panel(
      "Compare saved evaluations",
      ev.length
        ? '<form id="pair-form"><div class="fields">' +
            select("left", "Earlier evaluation", opts, ev.at(-1).id) +
            select("right", "Later evaluation", opts, ev[0].id) +
            '</div><div id="pair-models" class="fields"></div><button>Compare paired tasks</button></form><div id="paired"></div>'
        : '<p class="empty">Complete an evaluation to compare records.</p>',
    )
  );
}
async function pairModels() {
  let f = $("#pair-form");
  if (!f) return;
  let a = f.left.value,
    b = f.right.value;
  let [x, y] = await Promise.all([api("runs/" + a), api("runs/" + b)]);
  if (!$("#pair-models") || f.left.value !== a || f.right.value !== b) return;
  $("#pair-models").innerHTML =
    select(
      "a",
      "Earlier checkpoint",
      x.result.models.map((m) => [m.id, short(m.id)]),
    ) +
    select(
      "b",
      "Later checkpoint",
      y.result.models.map((m) => [m.id, short(m.id)]),
      y.result.models.at(-1).id,
    );
}
export function pairedView(p) {
  return (
    '<div class="reportnote">' +
    p.improved +
    " improved · " +
    p.regressed +
    " regressed · " +
    p.tied +
    " tied across " +
    p.tasks.length +
    " paired scored tasks. Exact sign-test p = " +
    num(p.sign_test_p, 4) +
    ".</div>" +
    table(
      ["Capability", "Item", "Before", "After", "Difference"],
      p.tasks.map((x) => [
        esc(x.category),
        esc(x.task),
        num(x.before),
        num(x.after),
        num(x.delta),
      ]),
    ) +
    '<p class="help">' +
    esc(p.interpretation) +
    " Repeat with another shared prompt protocol to investigate sensitivity.</p>"
  );
}
function guide() {
  return (
    title(
      "FIELD GUIDE",
      "Experiment 1",
      "What does post-training actually change?",
    ) +
    panel(
      "A first controlled experiment",
      "<ol>" +
        [
          [
            "compare",
            "Compare natural usage",
            "Choose Base and Official Instruct. Enter a question, run it, and open Effective prompt in each response panel. Read the exact text and token counts.",
          ],
          [
            "compare",
            "Hold the input fixed",
            "Repeat with Controlled completion and Two-shot completion. Compare the continuations and which conclusions survive the change in format.",
          ],
          [
            "evaluate",
            "Save a baseline",
            "Choose Base, Standardized benchmark, seed 42 and a fixed output limit. Open a trial to inspect the label probabilities or generated answer.",
          ],
          [
            "datasets",
            "Create a training set",
            "Edit a copy of Pedagogical Assistant. Add your own instruction and answer, give it a new name and save a version. Inspect the three split counts.",
          ],
          [
            "sft",
            "Train Model C",
            "Select the new dataset, four optimizer steps and checkpoint every two steps. Watch validation loss, gradient norm and adapter distance.",
          ],
          [
            "evaluate",
            "Repeat the measurements",
            "Select your saved checkpoints and reuse the original evaluation settings. A checkpoint with a lower training loss may still regress on a held-out item.",
          ],
          [
            "reports",
            "Inspect paired changes",
            "Select the baseline and post-training records. Count improved, regressed and tied items and inspect the per-task table. Repeat under alternative prompting.",
          ],
          [
            "tokens",
            "Inspect a continuation",
            "Use shared text and compare the probability of a chosen token ID. Click a predicted token to advance one position.",
          ],
          [
            "weights",
            "Inspect the update",
            "Choose Base and your adapter, the last layer and q_proj. Read the effective-weight difference and last-token activation cosine.",
          ],
          [
            "history",
            "Preserve the record",
            "Open each experiment and export JSON for exact settings, trial records and environment. Use Markdown for a readable report.",
          ],
        ]
          .map(
            ([k, t, p]) =>
              '<li><h3><a href="#' +
              k +
              '">' +
              t +
              " ↗</a></h3><p>" +
              p +
              "</p></li>",
          )
          .join("") +
        "</ol>",
    ) +
    panel(
      "Interpreting observations",
      "<p>Prompt accessibility, style and task accuracy are distinct measurements. A change in output or activation similarity cannot establish that knowledge was erased. Emotional language provides no evidence of subjective experience. A parameter difference alone cannot locate a concept.</p>",
    )
  );
}
async function render() {
  const seq = ++routeSeq;
  active = null;
  traceStep = 0;
  try {
    state = await getState();
    if (seq !== routeSeq) return;
    page = route().split("/")[0];
    nav();
    document.body.classList.remove("open");
    $("#connection").textContent = "Local runtime online";
    if (page === "overview") await dashboard(seq);
    else if (page === "run") {
      let r = await api("runs/" + route().split("/")[1]);
      if (seq !== routeSeq) return;
      active = r;
      main.innerHTML =
        title(
          "EXPERIMENT RECORD",
          kindName(r.kind),
          ["compare", "tokens", "weights", "mini"].includes(r.kind)
            ? r.config.prompt
            : "Saved settings, measurements and artifacts.",
          '<a class="button" href="#history">Experiment history</a>',
        ) +
        '<div id="out">' +
        recordView(r) +
        "</div>";
    } else if (descriptions[page]) main.innerHTML = experiment(page);
    else if (page === "datasets") main.innerHTML = datasets();
    else if (page === "reports") {
      main.innerHTML = reportForm();
      await pairModels();
    } else if (page === "history")
      main.innerHTML =
        title(
          "RECORDS",
          "Experiment history",
          "Open a record to inspect its protocol, results, exports and provenance.",
        ) +
        panel(
          "All experiments",
          state.history.map(listrow).join("") ||
            '<p class="empty">No experiments recorded.</p>',
        );
    else if (page === "guide") main.innerHTML = guide();
    else location.hash = "overview";
  } catch (e) {
    showErr(e);
    $("#connection").textContent = "Connection issue";
  }
}
function recordView(r) {
  let html = result(r, traceStep);
  if (r.kind === "study" && r.result) {
    let data = r.result;
    let curve = data.trajectory;
    html += panel(
      "Capability trajectory",
      lineChart(
        data.categories.map((cat) => ({
          name: cat,
          points: curve
            .filter((p) => p.category === cat)
            .map((x) => [x.step, x.mean]),
        })),
        "Training step",
        "Task mean",
      ) +
        table(
          ["Step", "Capability", "Correct / scored", "Distinct tasks"],
          curve.map((x) => [
            x.step,
            esc(x.category),
            x.correct_trials + " / " + x.scored_trials,
            x.n_scored,
          ]),
        ) +
        data.comparisons
          .map((p) => "<h3>Step " + p.step + "</h3>" + pairedView(p))
          .join("") +
        '<div class="actions gutter">' +
        Object.entries(data.records)
          .map(
            ([phase, id]) =>
              '<a class="button" href="#run/' +
              esc(id) +
              '">' +
              esc(phase) +
              " record ↗</a>",
          )
          .join("") +
        "</div>",
    );
  }
  if (r.kind === "study" && r.result) {
    html += panel(
      "Prompt sensitivity",
      '<form id="sensitivity-form">' +
        select(
          "mode",
          "Alternate prompting protocol",
          [["benchmark", "Standardized benchmark"], ...modeValues].filter(
            ([id]) => id !== r.config.mode,
          ),
        ) +
        '<p class="help">Repeat the same scored items on these saved weights. Compare the base-to-adapter change under each protocol.</p><button>Re-evaluate saved checkpoints</button></form>',
    );
  }
  if (r.kind === "sensitivity" && r.result)
    html += panel(
      "Sensitivity by task",
      table(
        [
          "Step",
          "Capability",
          "Task",
          "Change · " + r.result.original_mode,
          "Change · " + r.result.alternative_mode,
        ],
        r.result.sensitivity.map((x) => [
          x.step,
          esc(x.category),
          esc(x.task),
          num(x.original),
          num(x.alternative),
        ]),
      ) +
        "<details><summary>Inspect alternate-protocol trial evidence</summary>" +
        r.result.rows
          .map((x) => {
            const tie =
              x.log_prob?.filter((v) => v === Math.max(...x.log_prob)).length >
              1;
            return detail(
              short(x.model) +
                " · " +
                x.task +
                (tie ? " · tied maximum, first option wins" : ""),
              x,
            );
          })
          .join("") +
        "</details>",
    );
  if (
    r.kind === "evaluate" &&
    state.reviews.filter((x) => x.run === r.id).length
  )
    html += panel(
      "Human judgments",
      table(
        ["Task", "Checkpoint", "Rating", "Reviewer", "Evidence"],
        state.reviews
          .filter((x) => x.run === r.id)
          .map((x) => [
            esc(x.task),
            esc(short(x.model)),
            x.rating + " / 5",
            esc(x.reviewer),
            esc(x.note),
          ]),
      ),
    );
  return html;
}
main.addEventListener("submit", async (e) => {
  e.preventDefault();
  let f = e.target,
    btn = e.submitter;
  if (btn) btn.disabled = true;
  try {
    if (f.id === "job-form" || f.id === "study-form")
      await start(f.id === "study-form" ? "study" : page, values(f));
    if (f.id === "sensitivity-form")
      await start("sensitivity", { parent: active.id, mode: values(f).mode });
    if (f.id === "ds-form") {
      let c = values(f);
      c.rows = c.rows
        .trim()
        .split(/\r?\n/)
        .filter((x) => x.trim())
        .map((s, i) => {
          try {
            return JSON.parse(s);
          } catch {
            throw Error("Invalid JSON on line " + (i + 1));
          }
        });
      let d = await api("datasets", c);
      await render();
      tip("Saved dataset version " + d.id);
    }
    if (f.id === "pref-form") {
      await api("preferences", { ...values(f), run: active.id });
      tip("Preference pair saved");
    }
    if (f.classList.contains("review-form")) {
      let row = active.result.rows[Number(f.dataset.idx)];
      await api("reviews", {
        ...values(f),
        run: active.id,
        model: row.model,
        task: row.task,
        seed: row.seed,
      });
      await render();
      tip("Human review saved");
    }
    if (f.id === "pair-form") {
      let p = await api("paired?" + new URLSearchParams(new FormData(f)));
      $("#paired").innerHTML = pairedView(p);
    }
  } catch (err) {
    showErr(err);
  } finally {
    if (btn) btn.disabled = false;
  }
});
main.addEventListener("click", async (e) => {
  let t = e.target.closest("button");
  if (!t) return;
  try {
    if (t.dataset.cancel) {
      await api("runs/" + t.dataset.cancel + "/cancel", {});
      await render();
    }
    if (t.dataset.newTurn)
      $("#draft-turns").insertAdjacentHTML("beforeend", turnFields());
    if (t.dataset.appendExample) {
      let messages = [...document.querySelectorAll(".draft-turn textarea")].map(
        (el, i) => ({
          role: i % 2 ? "assistant" : "user",
          content: el.value.trim(),
        }),
      );
      if (messages.some((m) => !m.content))
        throw Error("Fill each user instruction and assistant response");
      let rows = $("#ds-form").elements.rows;
      const existing = rows.value
        .trim()
        .split(/\r?\n/)
        .filter(Boolean)
        .map((line) => JSON.parse(line));
      const entry = existing.some((row) => row.split)
        ? { messages, split: "train" }
        : { messages };
      rows.value = [rows.value.trim(), JSON.stringify(entry)]
        .filter(Boolean)
        .join("\n");
      $("#draft-turns").innerHTML = turnFields();
    }
    if (t.dataset.edit) {
      if (editingDataset) return;
      editingDataset = true;
      $("#ds-form").inert = true;
      try {
        let d = await api("datasets/" + t.dataset.edit),
          f = $("#ds-form");
        f.elements.name.value = d.name + " · revision";
        f.source.value = d.source;
        f.license.value = d.license;
        f.seed.value = d.seed;
        f.rows.value = Object.entries(d.splits)
          .flatMap(([split, entries]) =>
            entries.map((row) => ({ ...row, split })),
          )
          .map((x) => JSON.stringify(x))
          .join("\n");
        f.scrollIntoView({ behavior: "smooth" });
      } finally {
        editingDataset = false;
        if ($("#ds-form")) $("#ds-form").inert = false;
      }
    }
    if (t.dataset.token !== undefined) {
      let c = {
        ...active.config,
        prefix_ids: [...active.config.prefix_ids, Number(t.dataset.token)],
      };
      await start("tokens", c);
    }
    if (t.dataset.trace !== undefined) {
      traceStep = Number(t.dataset.trace);
      $("#trace").innerHTML = trace(active.result, traceStep);
    }
  } catch (err) {
    showErr(err);
  }
});
function inspectCell(e) {
  const el = e.target.closest("#trace .cell");
  if (!el || !active?.result) return;
  const stage = $("#trace select").selectedOptions[0].text;
  $("#cell-value").textContent = measuredCell(
    active.result,
    stage,
    Number(el.dataset.row),
    Number(el.dataset.col),
  );
}
main.addEventListener("focusin", inspectCell);
main.addEventListener("click", inspectCell);
main.addEventListener("change", async (e) => {
  try {
    if (e.target.id === "mini-preset") {
      const dims = {
        micro: [12, 8, 2, 1, 16],
        default: [32, 32, 4, 2, 64],
        wide: [64, 64, 4, 4, 128],
      }[e.target.value];
      ["context", "width", "heads", "depth", "ff"].forEach(
        (k, i) => (e.target.form.elements[k].value = dims[i]),
      );
    }
    if (e.target.id === "file" && e.target.files.length)
      $("#ds-form").rows.value = await e.target.files[0].text();
    if (e.target.name === "stage") {
      traceStep = Number(e.target.value);
      $("#trace").innerHTML = trace(active.result, traceStep);
    }
    if (
      e.target.closest("#pair-form") &&
      ["left", "right"].includes(e.target.name)
    )
      await pairModels();
  } catch (err) {
    showErr(err);
  }
});
$("#menu").onclick = () => document.body.classList.toggle("open");
window.addEventListener("hashchange", () => {
  scrollTo(0, 0);
  render();
});
setInterval(async () => {
  if (refreshing || document.hidden) return;
  refreshing = true;
  let seq = routeSeq;
  try {
    if (active && ["running", "queued"].includes(active.status)) {
      let r = await api("runs/" + active.id);
      if (seq === routeSeq) {
        active = r;
        $("#out").innerHTML = recordView(r);
      }
    } else if (page === "overview") {
      state = await getState();
      if (seq === routeSeq) await dashboard(seq);
    }
  } catch (e) {
    $("#connection").textContent = "Connection issue";
  } finally {
    refreshing = false;
  }
}, 1800);
render();

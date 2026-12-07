import {
  esc,
  short,
  num,
  size,
  detail,
  table,
  lineChart,
  lossChart,
  matrix,
  select,
  field,
  badge,
  panel,
  kindName,
  date,
} from "./ui.js";
export const traceNotes = {
  "Token embeddings":
    "Look up one learned vector for each input ID. Rows follow the token sequence.",
  "Position embeddings":
    "Look up a learned vector for each position in the visible context.",
  "Embedding sum": "Add token and position vectors element by element.",
  "Pre-attention layer norm":
    "Normalize each position over its features, then apply the learned gain and offset.",
  "Queries · head 0":
    "The query projection gives each position a vector used to compare against keys.",
  "Keys · head 0":
    "Each source position provides a key for the dot-product comparison.",
  "Values · head 0":
    "These vectors supply the content that attention combines.",
  "Scaled dot products":
    "Each cell is the query–key dot product divided by the square root of head width.",
  "Causal mask":
    "A one permits this query row to use the key column. A zero hides a future token.",
  "Masked scores": "Future positions receive negative infinity before softmax.",
  "Attention softmax":
    "Each query row sums to one. Its entries weight earlier and current values.",
  "Weighted values":
    "Multiply attention probabilities by value vectors and sum over source positions.",
  "Attention residual":
    "Join heads, apply the output projection and add the input residual.",
  "Pre-MLP layer norm":
    "Normalize the residual before the feed-forward network.",
  "Feed-forward GELU":
    "A learned linear expansion followed by a nonlinear GELU transforms each position.",
  "Block output":
    "Project the expanded features back to model width and add the residual.",
  "Final hidden states":
    "The final layer norm follows all transformer blocks. Earlier intermediate matrices show the first block.",
  "Output logits":
    "Project hidden vectors into one unnormalized score per vocabulary entry.",
  "Next-token probabilities":
    "Apply softmax across vocabulary entries in each row. The last row predicts the next character.",
  "Embedding gradient · displayed input rows":
    "Differentiate mean next-character cross-entropy on the displayed prompt. Each row is the embedding gradient for the corresponding input ID.",
};
export function trace(r, index) {
  const stages = [
    "Input text",
    "Tokenization and IDs",
    ...Object.keys(r.trace).filter((k) => !k.startsWith("Embedding gradient")),
    "Next-token selection",
    ...Object.keys(r.trace).filter((k) => k.startsWith("Embedding gradient")),
  ];
  index = Math.min(Math.max(index, 0), stages.length - 1);
  const k = stages[index],
    v = r.trace[k];
  const value = v
    ? "<p>" +
      esc(traceNotes[k]) +
      '</p><div class="facts">shape [' +
      v.shape.join(", ") +
      "] · hover or focus a cell for its coordinates</div>" +
      matrix(v.values) +
      '<output id="cell-value" class="facts" aria-live="polite">Select a cell to inspect its value.</output>'
    : k === "Input text"
      ? "<p>Context retained for this pass</p><pre>" +
        esc(r.input_text) +
        "</pre>"
      : k === "Next-token selection"
        ? "<p>Greedy decoding selects the largest final-row logit.</p><pre>ID " +
          r.selected_id +
          " → " +
          esc(r.selected_id ? String.fromCharCode(r.selected_id + 31) : "�") +
          "</pre>"
        : "<p>Each supported character maps to its code point minus 31. Unknown characters use ID 0.</p><div>" +
          r.input_ids
            .map(
              (x, i) =>
                '<span class="tokenchip">' +
                esc([...r.input_text][i]) +
                " · " +
                x +
                "</span>",
            )
            .join("") +
          "</div>";
  return (
    '<div class="trace-nav"><button type="button" data-trace="' +
    (index - 1) +
    '" ' +
    (index === 0 ? "disabled" : "") +
    ">←</button>" +
    select(
      "stage",
      "Forward-pass stage",
      stages.map((s, i) => [i, s]),
      index,
    ) +
    '<button type="button" data-trace="' +
    (index + 1) +
    '" ' +
    (index === stages.length - 1 ? "disabled" : "") +
    ">→</button></div><h3>" +
    esc(k) +
    "</h3>" +
    value
  );
}
export function measuredCell(r, stage, i, j) {
  const data = r.trace[stage].values,
    value = data[i][j];
  let text =
    stage + " [" + i + ", " + j + "] = " + (value === null ? "−∞" : value);
  if (stage === "Scaled dot products") {
    const q = r.trace["Queries · head 0"].values[i],
      k = r.trace["Keys · head 0"].values[j];
    text +=
      " · (" +
      q.map((x, h) => num(x, 4) + " × " + num(k[h], 4)).join(" + ") +
      ") / √" +
      q.length;
  }
  if (stage === "Weighted values") {
    const a = r.trace["Attention softmax"].values[i],
      v = r.trace["Values · head 0"].values;
    text +=
      " · " + a.map((x, h) => num(x, 4) + " × " + num(v[h][j], 4)).join(" + ");
  }
  return text;
}
function training(r) {
  let res = r.result || {},
    ev = r.events.filter((e) => e.step != null),
    last = ev.at(-1) || {};
  return (
    lossChart(ev) +
    '<div class="facts">' +
    [
      ["Step", last.step == null ? "—" : last.step + " / " + last.total],
      ["Tokens", num(last.tokens, 0)],
      ["Tokens/s", num(last.tokens_per_second, 1)],
      ["Elapsed", num(last.elapsed, 2) + " s"],
      ["Learning rate", last.lr ?? "—"],
      ["Gradient norm", num(last.grad_norm, 5)],
      ["Update norm", num(last.update_norm, 5)],
      ["Distance from start", num(last.distance, 5)],
      ["MLX active", size(last.mlx_active_bytes)],
      ["Worker RSS", size(last.rss_bytes)],
    ]
      .map(([k, v]) => "<span>" + k + " <b>" + v + "</b></span>")
      .join("") +
    '</div><p class="reportnote">The upstream tensors stay frozen. Adam updates only the low-rank matrices on the selected query and value projections.</p>' +
    table(
      ["Step", "Train loss", "Validation loss", "Checkpoint"],
      ev
        .slice(-100)
        .map((e) => [
          e.step,
          num(e.loss, 5),
          num(e.validation_loss, 5),
          esc(e.checkpoint || "—"),
        ]),
    ) +
    "<details><summary>Adapter update measurements</summary>" +
    lineChart(
      ["grad_norm", "update_norm", "distance"].map((key) => ({
        name: key,
        points: ev
          .filter((e) => Number.isFinite(e[key]))
          .map((e) => [e.step, e[key]]),
      })),
      "Optimizer step",
      "L2 norm",
    ) +
    ev
      .filter((e) => e.parameter_sample)
      .slice(-1)
      .map(
        (e) =>
          '<p class="help">Parameter change distribution since initialization · ' +
          esc(e.parameter_sample.name) +
          "</p>" +
          histogram(e.parameter_sample) +
          detail("Selected parameter value", {
            index: e.parameter_sample.index,
            initial: e.parameter_sample.initial,
            measured: e.parameter_sample.value,
          }),
      )
      .join("") +
    "</details>" +
    (res.final ? detail("Checkpoint provenance and held-out loss", res) : "")
  );
}
function comparison(r) {
  let rows = r.result.rows;
  return (
    '<div class="responses">' +
    rows
      .map(
        (row) =>
          '<article class="response"><span class="over">' +
          esc(row.identity.stage) +
          "</span><h3>" +
          esc(short(row.model)) +
          '</h3><div class="answer">' +
          esc(row.response || "(empty completion)") +
          '</div><div class="facts"><span>' +
          num(row.seconds, 2) +
          " s</span><span>" +
          row.output_tokens +
          " tokens</span><span>" +
          num(row.tokens_per_second, 1) +
          " tok/s</span></div>" +
          detail("Effective prompt · " + row.template, row.prompt) +
          detail("Sampling, context and checkpoint", {
            identity: row.identity,
            seed: row.seed,
            temperature: row.temperature,
            top_p: row.top_p,
            max_tokens: row.max_tokens,
            stops: row.stops,
            context_used: row.context_used,
            context_limit: row.context_limit,
            finish: row.finish,
            input_ids: row.prompt_ids,
            output_ids: row.output_ids,
          }) +
          "</article>",
      )
      .join("") +
    "</div>" +
    (rows.length > 1
      ? '<details><summary>Record a human preference</summary><form id="pref-form"><div class="fields">' +
        select(
          "chosen",
          "Preferred response",
          rows.map((x) => [x.model, short(x.model)]),
          rows[0].model,
        ) +
        select(
          "rejected",
          "Other response",
          rows.map((x) => [x.model, short(x.model)]),
          rows[1].model,
        ) +
        field(
          "source",
          "Preference source",
          "Local reviewer",
          "text",
          "required",
        ) +
        "</div>" +
        field(
          "criteria",
          "Selection criteria",
          "",
          "text",
          'required placeholder="What made the preferred response better?"',
        ) +
        "<button>Save preference pair</button></form></details>"
      : "")
  );
}
function tokens(r) {
  return (
    '<p class="help">Raw softmax probabilities over the vocabulary, before sampling. Select a token to append its ID to every condition and run the next step.</p><div class="responses">' +
    r.result.rows
      .map(
        (row) =>
          '<article class="response"><h3>' +
          esc(short(row.model)) +
          '</h3><div class="facts">Entropy ' +
          num(row.entropy_bits, 4) +
          " bits</div>" +
          row.top
            .map(
              (t) =>
                '<button type="button" class="tokenbtn" data-token="' +
                t.id +
                '" title="Append token ' +
                t.id +
                '"><span>' +
                esc(t.text) +
                '</span><span class="bar"><i style="width:' +
                100 * t.p +
                '%"></i></span><span>' +
                num(t.p * 100, 3) +
                "%</span></button>",
            )
            .join("") +
          (row.selected
            ? detail("Selected token probability", row.selected)
            : "") +
          (row.selected && r.result.rows[0].selected
            ? '<p class="help">Selected ID ' +
              row.selected.id +
              " · Δ probability relative to first condition " +
              num(row.selected.p - r.result.rows[0].selected.p, 8) +
              "</p>"
            : "") +
          detail("Input tokens and IDs", row.inputs) +
          detail(row.template, row.prompt) +
          "</article>",
      )
      .join("") +
    "</div>"
  );
}
function weights(r) {
  return (
    '<p class="help">Effective projection matrices, compared to ' +
    esc(short(r.result.reference)) +
    ". Hidden-state cosine uses the final input position at the selected layer on the same raw text.</p>" +
    table(
      [
        "Checkpoint",
        "Shape",
        "Parameters",
        "Frobenius norm",
        "Δ norm",
        "Relative Δ",
        "Hidden cosine",
      ],
      r.result.rows.map((x) => [
        esc(short(x.model)),
        x.shape.join(" × "),
        num(x.parameters, 0),
        num(x.norm),
        num(x.delta_norm, 5),
        num(x.relative_delta, 6),
        num(x.hidden_cosine, 7),
      ]),
    ) +
    '<div class="responses gutter">' +
    r.result.rows
      .map(
        (x) =>
          '<article class="response"><h3>' +
          esc(short(x.model)) +
          '</h3><div class="over">Weight histogram · 32 bins</div>' +
          histogram(x) +
          "<details><summary>Top-left weight values</summary>" +
          matrix(x.values) +
          "</details><details><summary>Top-left differences</summary>" +
          matrix(x.delta_values) +
          "</details>" +
          (x.adapter
            ? detail("Low-rank matrices · ΔW = scale × BᵀAᵀ", x.adapter)
            : "") +
          "</article>",
      )
      .join("") +
    "</div>"
  );
}
function histogram(x) {
  let peak = Math.max(...x.histogram);
  return (
    '<svg class="plot" role="img" aria-label="Weight histogram" viewBox="0 0 256 82">' +
    x.histogram
      .map(
        (n, i) =>
          '<rect x="' +
          8 * i +
          '" y="' +
          (78 - (74 * n) / peak) +
          '" width="7" height="' +
          (74 * n) / peak +
          '" fill="#76cdb9"><title>' +
          num(x.edges[i], 5) +
          " to " +
          num(x.edges[i + 1], 5) +
          ": " +
          n +
          " parameters</title></rect>",
      )
      .join("") +
    '</svg><div class="facts">' +
    num(x.edges[0], 4) +
    " to " +
    num(x.edges.at(-1), 4) +
    "</div>"
  );
}
function evaluation(r) {
  const { rows, summary } = r.result;
  return (
    table(
      [
        "Checkpoint",
        "Capability",
        "Correct / scored trials",
        "Distinct items",
        "Mean",
        "95% Wilson interval",
      ],
      summary.map((x) => [
        esc(short(x.model)),
        esc(x.category),
        x.scored_trials
          ? x.correct_trials + " / " + x.scored_trials
          : "Human review or unscored",
        x.n_tasks,
        x.mean == null ? "—" : num(100 * x.mean, 1) + "%",
        x.interval
          ? x.interval.map((v) => num(v * 100, 1) + "%").join(" – ")
          : "—",
      ]),
    ) +
    '<p class="reportnote">Intervals describe item-level binomial uncertainty for a single trial per item. Repeated seeds share test items. Interpret small counts and this convenience sample cautiously.</p>' +
    (r.result.behavior
      ? '<details><summary>Behavior and diversity across generations</summary><p class="help">Literal English phrase counts and exact distinct response strings. A single seed cannot estimate response diversity. Inspect the responses for context.</p>' +
        table(
          [
            "Checkpoint",
            "Task",
            "Trials",
            "Mean words",
            "Distinct responses",
            "Uncertainty markers",
            "Polite markers",
            "Refusal markers",
          ],
          r.result.behavior.map((x) => [
            esc(short(x.model)),
            esc(x.task),
            x.n,
            num(x.mean_words, 2),
            x.distinct_responses,
            x.uncertainty_markers,
            x.polite_markers,
            x.refusal_markers,
          ]),
        ) +
        "</details>"
      : "") +
    "<h3>Trial evidence</h3>" +
    rows
      .map(
        (x, i) =>
          "<details><summary>" +
          esc(short(x.model) + " · " + x.task + " · " + x.category) +
          " · " +
          (x.score == null ? "unscored" : x.score ? "correct" : "incorrect") +
          "</summary><p>" +
          esc(x.question) +
          "</p>" +
          (x.log_prob?.filter((v) => v === Math.max(...x.log_prob)).length > 1
            ? '<p class="reportnote">Exact tie for the highest label log probability. The declared scoring rule picks the earliest option in the fixed order.</p>'
            : "") +
          (x.generation
            ? "<pre>" + esc(x.generation.response) + "</pre>"
            : "") +
          (x.rubric
            ? "<p>" +
              esc(x.rubric) +
              '</p><form class="review-form" data-idx="' +
              i +
              '"><div class="fields">' +
              select(
                "rating",
                "Human rating · 1 low, 5 high",
                [1, 2, 3, 4, 5],
                3,
              ) +
              field(
                "reviewer",
                "Reviewer",
                "Local reviewer",
                "text",
                "required",
              ) +
              field("note", "Evidence for rating", "", "text", "required") +
              "</div><button>Save human review</button></form>"
            : "") +
          detail("Full trial record", x) +
          "</details>",
      )
      .join("")
  );
}
export function result(r, step = 0) {
  const links =
    '<div class="actions">' +
    ["json", "csv", "md"]
      .map(
        (f) =>
          '<a class="tag" href="/api/runs/' +
          r.id +
          "/export/" +
          f +
          '">' +
          f.toUpperCase() +
          "</a>",
      )
      .join("") +
    "</div>";
  const active = ["running", "queued"].includes(r.status);
  let body =
    '<div class="panelhead"><div class="facts">' +
    badge(r.status) +
    "<span>" +
    esc(r.id.slice(0, 10)) +
    "</span><span>" +
    esc(date(r.created)) +
    "</span></div>" +
    links +
    "</div>";
  if (active)
    body +=
      '<div class="panelhead"><span class="progress">' +
      esc(
        r.events.at(-1)?.task
          ? "Evaluating item " + r.events.at(-1).task
          : r.events.at(-1)?.loaded
            ? "Loaded " + short(r.events.at(-1).loaded)
            : "Worker " + r.status,
      ) +
      '</span><button data-cancel="' +
      r.id +
      '">Cancel job</button></div>';
  if (r.error) body += '<p class="error">' + esc(r.error) + "</p>";
  if (["sft", "dpo"].includes(r.kind)) body += training(r);
  if (r.result) {
    if (r.kind === "compare") body += comparison(r);
    if (r.kind === "tokens") body += tokens(r);
    if (r.kind === "weights") body += weights(r);
    if (r.kind === "evaluate") body += evaluation(r);
    if (r.kind === "mini") {
      let v = r.result;
      body +=
        '<div class="facts"><span>' +
        num(v.parameters, 0) +
        " parameters</span><span>Δ norm " +
        num(v.delta_norm, 5) +
        "</span><span>Prompt loss " +
        num(v.prompt_loss, 4) +
        '</span></div><div class="responses gutter">' +
        [
          ["Before", v.sample_before],
          ["After", v.sample_after],
        ]
          .map(
            ([k, t]) =>
              '<article class="response"><span class="over">Greedy continuation · ' +
              k +
              "</span><pre>" +
              esc(t) +
              "</pre></article>",
          )
          .join("") +
        "</div>" +
        (r.events.some((e) => e.loss != null) ? lossChart(r.events) : "") +
        '<h3>Forward-pass microscope</h3><div id="trace">' +
        trace(v, step) +
        "</div>" +
        detail("Architecture and selected embedding values", {
          architecture: v.architecture,
          weights_before: v.weights_before,
          weights_after: v.weights_after,
          targets: v.targets,
        });
    }
  } else if (r.kind === "mini" && active) body += lossChart(r.events);
  return panel(
    kindName(r.kind) + " record",
    body +
      detail("Reproduction settings", {
        config: r.config,
        environment: r.environment,
      }),
  );
}

export const esc = (s) =>
  String(s ?? "").replace(
    /[&<>"']/g,
    (ch) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        ch
      ],
  );
const paths = {
  overview: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  compare: "M3 5h7v14H3z M14 5h7v14h-7z",
  evaluate: "M3 20h18 M6 16v-5 M12 16V4 M18 16V8",
  sft: "M3 8h7m4 0h7 M3 16h11m4 0h3 M10 5v6 M16 13v6",
  datasets: "M3 7l9-4 9 4-9 4z M3 12l9 4 9-4 M3 17l9 4 9-4",
  tokens: "M3 5h10v5H3z M3 14h6v5H3z M13 14h8v5h-8z",
  weights: "M4 4h16v16H4z M4 10h16 M4 15h16 M10 4v16 M15 4v16",
  mini: "M7 7h10v10H7z M10 2v5m4-5v5M10 17v5m4-5v5M2 10h5m-5 4h5m10-4h5m-5 4h5",
  history: "M3 10a9 9 0 1 1 1 7 M3 4v6h6 M12 7v5l4 2",
  reports: "M5 3h10l4 4v14H5z M14 3v6h5 M8 14h8m-8 3h6",
  dpo: "M4 12h4l3-8 4 15 3-7h3",
  memory: "M3 7h18v10H3z M6 17v3m4-3v3m4-3v3m4-3v3 M7 10v4m4-4v4m4-4v4",
  go: "M5 12h14m-6-6 6 6-6 6",
  play: "m7 4 13 8-13 8z",
  help: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z M9 9a3 3 0 0 1 6 0c0 2-3 2-3 5m0 2v1",
};
export const icon = (k) =>
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="' +
  (paths[k] || paths.mini) +
  '"/></svg>';
export const title = (k, t, desc, action = "") =>
  '<div class="page-title"><div><span class="eyebrow">' +
  esc(k) +
  "</span><h1>" +
  esc(t) +
  "</h1><p>" +
  esc(desc) +
  "</p></div>" +
  action +
  "</div>";
export const panel = (t, body, action = "", over = "") =>
  '<section class="panel"><div class="panelhead"><div>' +
  (over ? '<span class="over">' + esc(over) + "</span>" : "") +
  "<h2>" +
  esc(t) +
  "</h2></div>" +
  action +
  "</div>" +
  body +
  "</section>";
export const badge = (s) =>
  '<span class="badge ' + esc(s) + '">' + esc(s) + "</span>";
export const num = (n, d = 3) =>
  n == null
    ? "—"
    : Number(n).toLocaleString("en-US", { maximumFractionDigits: d });
export const size = (n) => (n == null ? "—" : num(n / 2 ** 30, 1) + " GiB");
export const options = (values, sel) =>
  values
    .map((v) => {
      let [k, t] = Array.isArray(v) ? v : [v, v];
      return (
        '<option value="' +
        esc(k) +
        '" ' +
        (String(k) === String(sel) ? "selected" : "") +
        ">" +
        esc(t) +
        "</option>"
      );
    })
    .join("");
export const select = (key, label, values, sel) =>
  '<label class="field">' +
  esc(label) +
  '<select name="' +
  key +
  '">' +
  options(values, sel) +
  "</select></label>";
export const field = (k, label, value, type = "number", attrs = "") =>
  '<label class="field">' +
  esc(label) +
  '<input name="' +
  k +
  '" type="' +
  type +
  '" value="' +
  esc(value) +
  '" ' +
  attrs +
  "></label>";
export const detail = (name, obj) =>
  "<details><summary>" +
  esc(name) +
  "</summary><pre>" +
  esc(typeof obj === "string" ? obj : JSON.stringify(obj, null, 2)) +
  "</pre></details>";
export const table = (cols, rows) =>
  '<div class="scroll"><table><thead><tr>' +
  cols.map((c) => "<th>" + esc(c) + "</th>").join("") +
  "</tr></thead><tbody>" +
  rows
    .map(
      (row) => "<tr>" + row.map((c) => "<td>" + c + "</td>").join("") + "</tr>",
    )
    .join("") +
  "</tbody></table></div>";
export const matrix = (values) => {
  if (!values?.length) return "";
  const max = Math.max(
    1e-8,
    ...values.map((row) => Math.max(...row.map((x) => Math.abs(x || 0)))),
  );
  return (
    '<div class="matrixbox"><div class="matrix" style="grid-template-columns:repeat(' +
    values[0].length +
    ', minmax(51px,1fr))">' +
    values
      .map((row, i) =>
        row
          .map(
            (v, j) =>
              '<span class="cell" tabindex="0" data-row="' +
              i +
              '" data-col="' +
              j +
              '" title="[' +
              i +
              ", " +
              j +
              "] = " +
              v +
              '" style="background:rgba(' +
              (v < 0 ? "176,144,236" : "94,209,183") +
              "," +
              (0.09 + (0.55 * Math.abs(v || 0)) / max) +
              ')">' +
              (v === null ? "−∞" : Number(v).toFixed(3)) +
              "</span>",
          )
          .join(""),
      )
      .join("") +
    "</div></div>"
  );
};
export const colors = ["#74dcc6", "#b5a5ee", "#e5ba75", "#80b2e9"];
export function lineChart(series, xlabel = "Optimizer step", ylabel = "Loss") {
  const points = series
    .flatMap((s) => s.points)
    .filter((p) => p.every(Number.isFinite));
  if (!points.length)
    return '<p class="empty">Measurements will appear after the first reported step.</p>';
  const W = 550,
    H = 195,
    l = 51,
    r = 16,
    t = 19,
    b = 33;
  const xmin = Math.min(...points.map((p) => p[0])),
    xmax = Math.max(...points.map((p) => p[0]));
  const low = Math.min(...points.map((p) => p[1])),
    high = Math.max(...points.map((p) => p[1]));
  const pad = Math.max(0.025, (high - low) * 0.12),
    ymin = low - pad,
    ymax = high + pad;
  const X = (x) => l + ((x - xmin) / (xmax - xmin || 1)) * (W - l - r),
    Y = (y) => t + ((ymax - y) / (ymax - ymin)) * (H - b - t);
  let svg =
    '<svg class="plot" role="img" aria-label="' +
    esc(ylabel + " by " + xlabel) +
    '" viewBox="0 0 ' +
    W +
    " " +
    H +
    '">';
  for (let i = 0; i < 5; i++) {
    let v = ymin + ((ymax - ymin) * i) / 4,
      y = Y(v);
    svg +=
      '<path stroke="#314047" stroke-dasharray="3 4" d="M' +
      l +
      " " +
      y +
      "H" +
      (W - r) +
      '"/><text text-anchor="end" x="' +
      (l - 8) +
      '" y="' +
      (y + 3) +
      '">' +
      num(v, 2) +
      "</text>";
  }
  let ticks = [...new Set(points.map((p) => p[0]))].sort((a, b) => a - b);
  ticks = ticks.filter(
    (_, i) => i % Math.ceil(ticks.length / 8) === 0 || i === ticks.length - 1,
  );
  for (let x of ticks)
    svg +=
      '<text text-anchor="middle" x="' +
      X(x) +
      '" y="' +
      (H - 16) +
      '">' +
      x +
      "</text>";
  for (let [i, s] of series.entries()) {
    let pts = s.points.filter((p) => p.every(Number.isFinite));
    svg +=
      '<polyline fill="none" stroke="' +
      colors[i % 4] +
      '" stroke-width="2.5" points="' +
      pts.map((p) => X(p[0]) + "," + Y(p[1])).join(" ") +
      '"/>';
    for (let [x, y] of pts)
      svg +=
        '<circle cx="' +
        X(x) +
        '" cy="' +
        Y(y) +
        '" r="3" fill="' +
        colors[i % 4] +
        '"><title>' +
        esc(s.name) +
        " · " +
        x +
        " · " +
        num(y, 5) +
        "</title></circle>";
  }
  return (
    '<div class="plotbox">' +
    svg +
    '</svg></div><div class="panelhead spark"><div class="legend">' +
    series
      .map(
        (s, i) =>
          '<span><i style="background:' +
          colors[i % 4] +
          '"></i>' +
          esc(s.name) +
          "</span>",
      )
      .join("") +
    '</div><span class="tiny-axis">' +
    esc(xlabel) +
    "</span></div>"
  );
}
export function lossChart(events) {
  return lineChart(
    [
      ["Training", "loss"],
      ["Validation", "validation_loss"],
    ].map(([name, k]) => ({
      name,
      points: events.filter((e) => e[k] != null).map((e) => [e.step, e[k]]),
    })),
  );
}
export async function api(path, body) {
  let r = await fetch(
    "/api/" + path,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  if (!r.ok) {
    let text = await r.text();
    try {
      let d = JSON.parse(text).detail;
      text = typeof d === "string" ? d : JSON.stringify(d);
    } catch {}
    throw Error(text);
  }
  return r.json();
}
export const names = {
  overview: "Overview",
  compare: "Model comparison",
  evaluate: "Evaluations",
  sft: "Fine-tuning",
  datasets: "Datasets",
  tokens: "Token probabilities",
  weights: "Weights & activations",
  mini: "Miniature GPT",
  history: "Experiment history",
  reports: "Regression studies",
  dpo: "Preferences",
  guide: "Experiment guide",
};
export const short = (k) =>
  k === "base"
    ? "Base"
    : k === "instruct"
      ? "Official Instruct"
      : k.slice(0, 6) + " · step " + k.split(".").at(-1);
export const kindName = (k) =>
  ({
    study: "Matched regression study",
    sensitivity: "Prompt sensitivity",
    compare: "Model comparison",
    tokens: "Token inspection",
    weights: "Weight inspection",
    sft: "Supervised fine-tuning",
    dpo: "Preference optimization",
    mini: "Miniature GPT",
    evaluate: "Capability evaluation",
  })[k] || k;
export const date = (s) =>
  new Date(s).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
export const listrow = (r) =>
  '<a href="#run/' +
  esc(r.id) +
  '" class="listrow"><span class="runicon">' +
  icon(r.kind) +
  '</span><span class="runname"><strong>' +
  kindName(r.kind) +
  "</strong><small>" +
  esc(date(r.created)) +
  " · " +
  esc(r.id.slice(0, 7)) +
  "</small></span>" +
  badge(r.status) +
  "</a>";

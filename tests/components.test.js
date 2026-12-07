import test from "node:test";
import assert from "node:assert/strict";
import { esc, lineChart, matrix } from "../web/ui.js";
import { trace } from "../web/results.js";
test("renders measurements, units and accessible hover values", () => {
  assert.match(
    lineChart([
      {
        name: "Validation",
        points: [
          [0, 1.23],
          [2, 1.11],
        ],
      },
    ]),
    /Validation · 2 · 1.11/,
  );
  assert.doesNotMatch(lineChart([]), /<circle/);
  assert.match(matrix([[null, 0.5]]), /−∞/);
  assert.equal(esc("<value>"), "&lt;value&gt;");
});
test("trace selector exposes the actual selected token", () => {
  const r = { trace: {}, selected_id: 83, input_text: "r", input_ids: [83] };
  assert.match(trace(r, 2), /ID 83/);
});

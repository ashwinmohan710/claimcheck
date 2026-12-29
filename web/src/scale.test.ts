import assert from "node:assert/strict";
import { test } from "node:test";
import { angle, ends, headline } from "./scale.ts";

test("the heavier side goes down and the beam never over-rotates", () => {
  const { left, right } = ends(angle(1), 100, 50, 80);
  assert.ok(right.y > 50 && left.y < 50);
  assert.equal(angle(5), angle(1));
  assert.equal(angle(0), 0);
});

test("headline matches the verdict", () => {
  const base = { claim: "", mode: "both", papers: [], experts: null };
  assert.equal(headline({ ...base, verdict: "NOINFO", tilt: 0 }), "These abstracts don't settle it");
  assert.equal(headline({ ...base, verdict: "CONTRADICT", tilt: -1 }), "Tips to refuted");
  assert.equal(headline({ ...base, verdict: "SUPPORT", tilt: 0.2 }), "Leans toward supported");
});

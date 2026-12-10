// node tests/js/test_decision.mjs: the app's decision must match smearsense/score.py (fixtures from scipy).
import { readFileSync } from "node:fs";
import { logTail, slideLogit, slideLogitV1, decide, lgamma } from "../../app/scan/decision.js";

const cases = JSON.parse(readFileSync(new URL("./decision_fixtures.json", import.meta.url)));
let worst = 0, fails = 0;
for (const c of cases) {
  if (c.rule === "v1") {
    const z = slideLogitV1(c.n, c.fields, c.cutoff);
    const d = decide(c.n, 0, c.fields, { rule: "v1", slide_cutoff: c.cutoff, temperature: 1, refer_below_confidence: 0 });
    if (Math.abs(z - c.z) > 1e-9 || d.infected !== c.call) { fails++; console.log("V1 MISMATCH", c, z, d.infected); }
    continue;
  }
  const lt = logTail(c.n, c.w, c.blank);
  const err = Math.abs(lt - c.log_tail) / Math.max(1, Math.abs(c.log_tail));
  worst = Math.max(worst, err);
  const call = slideLogit(c.n, c.w, c.blank) > 0;
  if (err > 1e-6 || call !== c.call) { fails++; console.log("MISMATCH", c, lt); }
}
for (const [x, ref] of [[1, 0], [2, 0], [0.5, Math.log(Math.sqrt(Math.PI))], [10, Math.log(362880)]])
  if (Math.abs(lgamma(x) - ref) > 1e-10) { fails++; console.log("lgamma", x); }
console.log(`${cases.length} cases, worst relative error ${worst.toExponential(2)}, ${fails} failures`);
process.exit(fails ? 1 : 0);

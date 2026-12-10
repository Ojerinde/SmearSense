// node tests/js/test_decision.mjs: the app's slide decision must match smearsense/score.py.
import { readFileSync } from "node:fs";
import { decide, slideLogit } from "../../app/scan/decision.js";

const cases = JSON.parse(readFileSync(new URL("./decision_fixtures.json", import.meta.url)));
let fails = 0;
for (const c of cases) {
  const z = slideLogit(c.n, c.fields, c.cutoff);
  const model = { slide_cutoff: c.cutoff, temperature: 1, refer_below_confidence: 0 };
  if (Math.abs(z - c.z) > 1e-9 || decide(c.n, 0, c.fields, model).infected !== c.call) {
    fails++;
    console.log("MISMATCH", c, z);
  }
}
console.log(`${cases.length} cases, ${fails} failures`);
process.exit(fails ? 1 : 0);

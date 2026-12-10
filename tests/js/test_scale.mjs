// node tests/js/test_scale.mjs: the app's scale calibration must choose as smearsense/scale.py does
// (fixtures from tests/js/make_scale_fixtures.py).
import { readFileSync } from "node:fs";
import { choose, statsOf, N_FACTORS } from "../../app/scan/scale.js";

const cases = JSON.parse(readFileSync(new URL("./scale_fixtures.json", import.meta.url)));
let fails = 0;
for (const c of cases) {
  const stats = statsOf(c.sides);
  for (let k = 0; k < N_FACTORS; k++)
    if (Math.abs(stats[k][1] - c.medians[k]) > 1e-9) { fails++; console.log("MEDIAN", k, stats[k][1], c.medians[k]); }
  const [k, flagged] = choose(stats, c.ref);
  if (k !== c.k || flagged !== c.flagged) { fails++; console.log("MISMATCH", { k, flagged }, { k: c.k, flagged: c.flagged }); }
}
console.log(`${cases.length} cases, ${fails} failures`);
process.exit(fails ? 1 : 0);

// The app's microscope calibration against smearsense/scale.py on the same 32 probe photos.
//
//   node tests/js/browser_calibration.mjs <built site> <puppeteer-core dir> <browser exe> <probe folder> <SCALE_LOG.json>
//
// The browser decodes and resizes images with its own code, so counts may differ slightly; the factor must agree.
import path from "node:path";
import { readFile } from "node:fs/promises";
import { open, waitForModel } from "./harness.mjs";
import { median } from "../../app/scan/scale.js";

const [site, pptrDir, exe, probeDir, logPath] = process.argv.slice(2);
const { base, page, logs, close } = await open(site, pptrDir, exe);
await page.goto(`${base}/scan/?backend=wasm`, { waitUntil: "load" });
await waitForModel(page);

const order = JSON.parse(await readFile(path.join(probeDir, "order.json"), "utf8"));
const input = await page.$("#photo");
const start = Date.now();
for (const [i, [name]] of order.entries()) {
  await input.uploadFile(path.resolve(probeDir, name));
  await page.waitForFunction((n) => {
    const slide = JSON.parse(localStorage.getItem("smearsense-slide-v2") || "{\"fields\":[]}");
    return slide.fields.length >= n && document.getElementById("busy").classList.contains("hidden");
  }, { timeout: 900000, polling: 1000 }, i + 1);
  process.stderr.write(`${i + 1}/${order.length} ${((Date.now() - start) / 1000).toFixed(0)} s\n`);
}
const app = await page.evaluate(() => JSON.parse(localStorage.getItem("smearsense-scale-v1")));
const text = await page.$eval("#calib", (el) => el.textContent);
await close();

const log = JSON.parse(await readFile(logPath, "utf8")).calibration["test_only/nmaist_tanzania"];
const perFactor = Object.keys(log.probe).map((factor, k) => {
  const sides = app.sides[k] || [];
  return {
    factor,
    python: [log.probe[factor].white_cells, log.probe[factor].median_side_px],
    app: [sides.length, Math.round(10 * median(sides)) / 10],
  };
});
const chosen = app.k == null ? null : 2 ** (-app.k / 2);
const agree = chosen !== null && Math.abs(chosen - log.factor) < 1e-9;
console.log(JSON.stringify({
  python_factor: log.factor, app_factor: chosen, agree, flagged: app.flagged, fields: app.fields,
  minutes: (Date.now() - start) / 60000, calibration_text: text, per_factor: perFactor,
  errors: logs.filter((l) => /error/i.test(l)),
}, null, 1));
process.exit(agree ? 0 : 1);

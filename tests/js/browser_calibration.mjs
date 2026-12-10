// The app's microscope calibration against smearsense/scale.py on the same photos.
//
//   node tests/js/browser_calibration.mjs <built site> <puppeteer-core dir> <browser exe> <probe folder> <SCALE_LOG.json>
//
// The probe folder holds the 32 NM-AIST photos scale.py probed, in its order (order.json). They are
// photographed into the app one by one; after the 32nd the app must lock the factor scale.py chose,
// with white cell counts and medians per factor close to the log's (the browser decodes and
// resizes images with its own code, so small differences are expected).
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { readFile, stat, mkdtemp } from "node:fs/promises";
import { spawn } from "node:child_process";
import { createRequire } from "node:module";

const [site, pptrDir, exe, probeDir, logPath] = process.argv.slice(2);
const require = createRequire(path.join(path.resolve(pptrDir), "x.js"));
const puppeteer = require("puppeteer-core");
const MIME = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
  ".json": "application/json", ".css": "text/css", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
  ".webmanifest": "application/manifest+json", ".onnx": "application/octet-stream" };
const server = http.createServer(async (req, res) => {
  let p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (p.endsWith("/")) p += "index.html";
  const file = path.join(site, p);
  try {
    const s = await stat(file);
    res.writeHead(200, { "Content-Type": MIME[path.extname(file).toLowerCase()] || "application/octet-stream", "Content-Length": s.size });
    res.end(await readFile(file));
  } catch { res.writeHead(404); res.end(); }
});
await new Promise((r) => server.listen(0, r));
const url = `http://127.0.0.1:${server.address().port}/scan/?backend=wasm`;

const profile = await mkdtemp(path.join(os.tmpdir(), "smearsense-edge-"));
const port = 9300 + Math.floor(Math.random() * 500);
const edge = spawn(exe, ["--headless=new", `--user-data-dir=${profile}`, `--remote-debugging-port=${port}`,
  "--no-first-run", "--no-default-browser-check", "about:blank"], { stdio: "ignore" });
let browser;
for (let i = 0; i < 60 && !browser; i++) {
  try { browser = await puppeteer.connect({ browserURL: `http://127.0.0.1:${port}`, protocolTimeout: 1800000 }); }
  catch { await new Promise((r) => setTimeout(r, 500)); }
}
const page = await browser.newPage();
const logs = [];
page.on("console", (m) => logs.push(`${m.type()}: ${m.text()}`));
page.on("dialog", async (d) => { if (d.type() === "confirm") await d.accept(); else { logs.push(`dialog: ${d.message()}`); await d.dismiss(); } });
await page.goto(url, { waitUntil: "load" });
await page.waitForFunction(() => !document.getElementById("slide").classList.contains("hidden"), { timeout: 600000 });

const order = JSON.parse(await readFile(path.join(probeDir, "order.json"), "utf8"));
const input = await page.$("#photo");
const t0 = Date.now();
for (const [i, [name]] of order.entries()) {
  await input.uploadFile(path.resolve(probeDir, name));
  await page.waitForFunction((k) => JSON.parse(localStorage.getItem("smearsense-slide-v2") || "{\"fields\":[]}").fields.length >= k
    && document.getElementById("busy").classList.contains("hidden"), { timeout: 900000, polling: 1000 }, i + 1);
  process.stderr.write(`${i + 1}/${order.length} ${((Date.now() - t0) / 1000).toFixed(0)} s\n`);
}
const app = await page.evaluate(() => JSON.parse(localStorage.getItem("smearsense-scale-v1")));
const calib = await page.evaluate(() => document.getElementById("calib").textContent);
await browser.close(); edge.kill(); server.close();

const log = JSON.parse(await readFile(logPath, "utf8")).calibration["test_only/nmaist_tanzania"];
const factors = Object.keys(log.probe);
const med = (v) => { const s = [...v].sort((a, b) => a - b), m = s.length >> 1; return s.length ? (s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2) : 0; };
const rows = factors.map((f, k) => ({ factor: f, python: [log.probe[f].white_cells, log.probe[f].median_side_px],
  app: [(app.sides[k] || []).length, Math.round(10 * med(app.sides[k] || [])) / 10] }));
const chosen = app.k == null ? null : 2 ** (-app.k / 2);
console.log(JSON.stringify({ python_factor: log.factor, app_factor: chosen, agree: chosen !== null && Math.abs(chosen - log.factor) < 1e-9,
  flagged: app.flagged, fields: app.fields, minutes: (Date.now() - t0) / 60000, calibration_text: calib, per_factor: rows,
  errors: logs.filter((l) => /error|dialog/i.test(l)) }, null, 1));
process.exit(chosen !== null && Math.abs(chosen - log.factor) < 1e-9 ? 0 : 1);

// End-to-end check of the built phone app in a real browser engine.
//
//   node tests/js/browser_app.mjs <built site folder> <puppeteer-core module dir> <browser exe> [fields] [auto|webgpu|wasm]
//
// Serves the site locally, opens scan/ headless, waits for the model to load, reads the
// sample fields through the app's own buttons, and prints the per-field counts, the
// backend and the time per field as JSON, for comparison with the Python pipeline.
import http from "node:http";
import { readFile, stat } from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";

const [site, pptrDir, exe, nArg, backendArg] = process.argv.slice(2);
const require = createRequire(path.join(path.resolve(pptrDir), "x.js"));
const puppeteer = require("puppeteer-core");
const N = Number(nArg || 2);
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
  } catch {
    res.writeHead(404);
    res.end();
  }
});
await new Promise((r) => server.listen(0, r));
const url = `http://127.0.0.1:${server.address().port}/scan/${backendArg ? `?backend=${backendArg}` : ""}`;

import os from "node:os";
import { mkdtemp } from "node:fs/promises";
import { spawn } from "node:child_process";
// Edge is started with its own fresh profile and a debugging port, then driven over it
// (launching through a pipe exits at once on this Windows Edge build).
const profile = await mkdtemp(path.join(os.tmpdir(), "smearsense-edge-"));
const port = 9300 + Math.floor(Math.random() * 500);
const edge = spawn(exe, [`--headless=new`, `--user-data-dir=${profile}`, `--remote-debugging-port=${port}`,
  "--no-first-run", "--no-default-browser-check", "--enable-unsafe-webgpu", "about:blank"], { stdio: "ignore" });
let browser;
for (let i = 0; i < 60 && !browser; i++) {
  try { browser = await puppeteer.connect({ browserURL: `http://127.0.0.1:${port}`, protocolTimeout: 1800000 }); }
  catch { await new Promise((r) => setTimeout(r, 500)); }
}
if (!browser) throw new Error("could not connect to the browser");
const page = await browser.newPage();
const logs = [];
page.on("console", (m) => logs.push(`${m.type()}: ${m.text()}`));
page.on("pageerror", (e) => logs.push(`pageerror: ${e.message}`));
// An app alert would hold a headless page forever: record its text and close it.
page.on("dialog", async (d) => { logs.push(`dialog error: ${d.message()}`); process.stderr.write(`dialog: ${d.message()}
`); await d.dismiss(); });
await page.goto(url, { waitUntil: "load" });
await page.waitForFunction(() => !document.getElementById("slide").classList.contains("hidden"), { timeout: 600000 });
const info = await page.evaluate(() => ({ isolated: window.crossOriginIsolated, threads: window.ort.env.wasm.numThreads,
  backend: document.getElementById("aboutBtn") && window.__backend }));
process.stderr.write(`loaded: ${JSON.stringify(info)}
`);
const times = [];
for (let i = 0; i < N; i++) {
  const t0 = Date.now();
  await page.click("#sampleBtn");
  // Poll rather than block, so a stall shows where the app stopped and what the console said.
  for (;;) {
    const st = await page.evaluate(() => ({
      n: JSON.parse(localStorage.getItem("smearsense-slide-v2") || "{\"fields\":[]}").fields.length,
      busy: document.getElementById("busyText")?.textContent || "",
      notice: document.getElementById("notice")?.classList.contains("hidden") ? "" : document.getElementById("notice")?.textContent }));
    if (st.n >= i + 1) break;
    if (st.notice || logs.some((l) => l.startsWith("dialog"))) {
      console.log(JSON.stringify({ url, ...info, failed: true, logs }, null, 1));
      await browser.close(); edge.kill(); server.close(); process.exit(1);
    }
    const waited = (Date.now() - t0) / 1000;
    process.stderr.write(`field ${i + 1}: ${waited.toFixed(0)} s, ${st.busy}
`);
    if (waited > 900) {
      console.log(JSON.stringify({ url, ...info, stalled: st, logs }, null, 1));
      await browser.close(); edge.kill(); server.close(); process.exit(1);
    }
    await new Promise((r) => setTimeout(r, 15000));
  }
  times.push((Date.now() - t0) / 1000);
}
const result = await page.evaluate(() => ({
  fields: JSON.parse(localStorage.getItem("smearsense-slide-v2")).fields.map(({ thumb, byFactor, boxes, ...f }) => f),
  calibration: document.getElementById("calib").textContent,
  scale: (({ sides, ...c }) => ({ ...c, white_cells: Object.fromEntries(Object.entries(sides).map(([k, v]) => [k, v.length])) }))(
    JSON.parse(localStorage.getItem("smearsense-scale-v1") || "{\"sides\":{}}")),
  chip: document.getElementById("chip").textContent,
  verdict: document.getElementById("verdictText").textContent,
  why: document.getElementById("why").textContent,
}));
await page.screenshot({ path: path.join(site, "..", "app_screenshot.png"), fullPage: true });
await browser.close();
edge.kill();
server.close();
console.log(JSON.stringify({ url, ...info, seconds_per_field: times, ...result, errors: logs.filter((l) => /error/i.test(l)) }, null, 1));

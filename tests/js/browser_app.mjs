// End-to-end check of the built phone app in a real browser engine.
//
//   node tests/js/browser_app.mjs <built site folder> <puppeteer-core module dir> <browser exe> [auto|webgpu|wasm]
//
// Serves the site locally, opens scan/ headless, waits for the model to load, reads both
// sample slides through the app's own buttons, and prints the per-field counts, the
// backend and the time per field as JSON, for comparison with the Python pipeline.
import http from "node:http";
import { readFile, stat } from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";

const [site, pptrDir, exe, backendArg] = process.argv.slice(2);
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
page.on("dialog", async (d) => {
  if (d.type() === "confirm") { await d.accept(); return; } // "New slide?"
  logs.push(`dialog error: ${d.message()}`); process.stderr.write(`dialog: ${d.message()}
`); await d.dismiss();
});
await page.goto(url, { waitUntil: "load" });
await page.waitForFunction(() => !document.getElementById("slide").classList.contains("hidden"), { timeout: 600000 });
const info = await page.evaluate(() => ({ isolated: window.crossOriginIsolated, threads: window.ort.env.wasm.numThreads,
  backend: document.getElementById("aboutBtn") && window.__backend }));
process.stderr.write(`loaded: ${JSON.stringify(info)}
`);
const KEY = "smearsense-slide-v2";
const slides = [];
for (const [button, status] of [["#sampleInf", "infected"], ["#sampleUninf", "uninfected"]]) {
  const expected = await page.evaluate((st) => fetch("model/model.json").then((r) => r.json())
    .then((m) => m.samples.filter((x) => x.status === st).length), status);
  const t0 = Date.now();
  await page.click(button);
  // Poll rather than block, so a stall shows where the app stopped and what the console said.
  for (;;) {
    const st = await page.evaluate((key) => ({
      n: JSON.parse(localStorage.getItem(key) || "{\"fields\":[]}").fields.length,
      idle: document.getElementById("busy").classList.contains("hidden"),
      busy: document.getElementById("busyText")?.textContent || "",
      notice: document.getElementById("notice")?.classList.contains("hidden") ? "" : document.getElementById("notice")?.textContent }), KEY);
    if (st.n >= expected && st.idle) break;
    const waited = (Date.now() - t0) / 1000;
    process.stderr.write(`${status}: field ${st.n + 1} of ${expected}, ${waited.toFixed(0)} s, ${st.busy}
`);
    if (st.notice || logs.some((l) => l.startsWith("dialog error")) || waited > 2400) {
      console.log(JSON.stringify({ url, ...info, failed: true, stalled: st, logs }, null, 1));
      await browser.close(); edge.kill(); server.close(); process.exit(1);
    }
    await new Promise((r) => setTimeout(r, 5000));
  }
  slides.push(await page.evaluate((key, secs) => ({
    seconds: secs,
    slide: JSON.parse(localStorage.getItem(key)).id,
    fields: JSON.parse(localStorage.getItem(key)).fields.map(({ thumb, byFactor, boxes, ...f }) => f),
    calibration: document.getElementById("calib").textContent,
    chip: document.getElementById("chip").textContent,
    verdict: document.getElementById("verdictText").textContent,
    why: document.getElementById("why").textContent,
  }), KEY, (Date.now() - t0) / 1000));
  await page.screenshot({ path: path.join(site, "..", `app_screenshot_${status}.png`), fullPage: true });
}
const result = { slides };
await browser.close();
edge.kill();
server.close();
console.log(JSON.stringify({ url, ...info, ...result, errors: logs.filter((l) => /error/i.test(l)) }, null, 1));

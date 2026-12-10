// node tests/js/screenshot_site.mjs <built site> <puppeteer-core dir> <browser exe> <out.png> [en|zh]
// Serves the site locally and saves a full-page screenshot of the project page.
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { readFile, stat, mkdtemp } from "node:fs/promises";
import { spawn } from "node:child_process";
import { createRequire } from "node:module";

const [site, pptrDir, exe, out, lang = "en"] = process.argv.slice(2);
const puppeteer = createRequire(path.join(path.resolve(pptrDir), "x.js"))("puppeteer-core");
const MIME = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".css": "text/css",
  ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg" };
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
const profile = await mkdtemp(path.join(os.tmpdir(), "smearsense-edge-"));
const port = 9300 + Math.floor(Math.random() * 500);
const edge = spawn(exe, ["--headless=new", `--user-data-dir=${profile}`, `--remote-debugging-port=${port}`, "--no-first-run", "about:blank"], { stdio: "ignore" });
let browser;
for (let i = 0; i < 60 && !browser; i++) {
  try { browser = await puppeteer.connect({ browserURL: `http://127.0.0.1:${port}` }); } catch { await new Promise((r) => setTimeout(r, 500)); }
}
const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 900 });
await page.evaluateOnNewDocument((l) => localStorage.setItem("smearsense-lang", l), lang);
await page.goto(`http://127.0.0.1:${server.address().port}/`, { waitUntil: "networkidle0" });
await page.screenshot({ path: out, fullPage: true });
await browser.close(); edge.kill(); server.close();

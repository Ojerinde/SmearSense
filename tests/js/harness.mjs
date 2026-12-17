// Shared by the browser tests: a static server for the built site and a headless Edge driven over CDP.
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { readFile, stat, mkdtemp, rm } from "node:fs/promises";
import { spawn } from "node:child_process";
import { createRequire } from "node:module";

const MIME = {
  ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
  ".json": "application/json", ".css": "text/css", ".svg": "image/svg+xml", ".png": "image/png",
  ".jpg": "image/jpeg", ".webmanifest": "application/manifest+json",
};

export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function serve(site) {
  const server = http.createServer(async (req, res) => {
    let urlPath = decodeURIComponent(new URL(req.url, "http://x").pathname);
    if (urlPath.endsWith("/")) urlPath += "index.html";
    const file = path.join(site, urlPath);
    try {
      const info = await stat(file);
      const type = MIME[path.extname(file).toLowerCase()] || "application/octet-stream";
      res.writeHead(200, { "Content-Type": type, "Content-Length": info.size });
      res.end(await readFile(file));
    } catch {
      res.writeHead(404);
      res.end();
    }
  });
  await new Promise((resolve) => server.listen(0, resolve));
  return server;
}

// Edge gets a fresh profile and a debugging port; launching it through a pipe exits at once on Windows.
export async function open(site, pptrDir, exe) {
  const puppeteer = createRequire(path.join(path.resolve(pptrDir), "x.js"))("puppeteer-core");
  const server = await serve(site);
  const profile = await mkdtemp(path.join(os.tmpdir(), "smearsense-edge-"));
  const port = 9300 + Math.floor(Math.random() * 500);
  const edge = spawn(exe, ["--headless=new", `--user-data-dir=${profile}`, `--remote-debugging-port=${port}`,
    "--no-first-run", "--no-default-browser-check", "--enable-unsafe-webgpu", "about:blank"], { stdio: "ignore" });

  let browser;
  for (let i = 0; i < 60 && !browser; i++) {
    try {
      browser = await puppeteer.connect({ browserURL: `http://127.0.0.1:${port}`, protocolTimeout: 1800000 });
    } catch {
      await sleep(500);
    }
  }
  if (!browser) throw new Error("could not connect to the browser");

  const page = await browser.newPage();
  const logs = [];
  page.on("console", (m) => logs.push(`${m.type()}: ${m.text()}`));
  page.on("pageerror", (e) => logs.push(`pageerror: ${e.message}`));
  page.on("dialog", (d) => (d.type() === "confirm" ? d.accept() : d.dismiss()));

  const close = async () => {
    await browser.close();
    edge.kill();
    server.close();
    await sleep(1000);
    await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 500 }).catch(() => {});
  };
  return { base: `http://127.0.0.1:${server.address().port}`, page, logs, close };
}

export async function waitForModel(page) {
  await page.waitForFunction(() => !document.getElementById("slide").classList.contains("hidden"),
    { timeout: 600000 });
}

export const readSlide = (page) => page.evaluate(
  () => JSON.parse(localStorage.getItem("smearsense-slide-v2") || "{\"fields\":[]}"));

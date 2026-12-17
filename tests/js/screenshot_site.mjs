// Full-page screenshot of a page of the built site.
//
//   node tests/js/screenshot_site.mjs <built site> <puppeteer-core dir> <browser exe> <out.png> [page] [width] [en|zh]
import { open, sleep } from "./harness.mjs";

const [site, pptrDir, exe, out, route = "/", width = "1280", lang = "en"] = process.argv.slice(2);
const { base, page, close } = await open(site, pptrDir, exe);
await page.setViewport({ width: Number(width), height: 900 });
await page.evaluateOnNewDocument((l) => localStorage.setItem("smearsense-lang", l), lang);
await page.goto(`${base}${route}`, { waitUntil: "networkidle0" });
// Scroll through once so every section's entrance animation has run.
const height = await page.evaluate(() => document.body.scrollHeight);
for (let y = 0; y < height; y += 500) {
  await page.evaluate((top) => window.scrollTo(0, top), y);
  await sleep(250);
}
await sleep(4000);
await page.evaluate(() => window.scrollTo(0, 0));
await page.screenshot({ path: out, fullPage: true });
await close();

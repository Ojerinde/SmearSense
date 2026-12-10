// End-to-end check of the built phone app: reads both sample slides and prints counts, backend and time.
//
//   node tests/js/browser_app.mjs <built site> <puppeteer-core dir> <browser exe> [auto|webgpu|wasm]
import path from "node:path";
import { open, readSlide, sleep, waitForModel } from "./harness.mjs";

const [site, pptrDir, exe, backend] = process.argv.slice(2);
const { base, page, logs, close } = await open(site, pptrDir, exe);
const url = `${base}/scan/${backend ? `?backend=${backend}` : ""}`;
await page.goto(url, { waitUntil: "load" });
await waitForModel(page);
const env = await page.evaluate(() => ({ isolated: window.crossOriginIsolated, threads: window.ort.env.wasm.numThreads }));

const textOf = (id) => page.$eval(`#${id}`, (el) => el.textContent);
const slides = [];
for (const [button, status] of [["#sampleInf", "infected"], ["#sampleUninf", "uninfected"]]) {
  const expected = await page.evaluate((st) => fetch("model/model.json").then((r) => r.json())
    .then((m) => m.samples.filter((s) => s.status === st).length), status);
  const start = Date.now();
  await page.click(button);
  for (;;) {
    const done = (await readSlide(page)).fields.length;
    const idle = await page.$eval("#busy", (el) => el.classList.contains("hidden"));
    const notice = await page.$eval("#notice", (el) => (el.classList.contains("hidden") ? "" : el.textContent));
    if (done >= expected && idle) break;
    const waited = (Date.now() - start) / 1000;
    process.stderr.write(`${status}: field ${done + 1} of ${expected}, ${waited.toFixed(0)} s\n`);
    if (notice || waited > 2400) {
      console.log(JSON.stringify({ url, failed: true, notice, logs }, null, 1));
      await close();
      process.exit(1);
    }
    await sleep(5000);
  }
  const slide = await readSlide(page);
  slides.push({
    seconds: (Date.now() - start) / 1000,
    slide: slide.id,
    fields: slide.fields.map(({ thumb, byFactor, boxes, ...field }) => field),
    calibration: await textOf("calib"),
    chip: await textOf("chip"),
    verdict: await textOf("verdictText"),
    why: await textOf("why"),
  });
  await page.screenshot({ path: path.join(site, "..", `app_screenshot_${status}.png`), fullPage: true });
}

await close();
console.log(JSON.stringify({ url, ...env, slides, errors: logs.filter((l) => /error/i.test(l)) }, null, 1));

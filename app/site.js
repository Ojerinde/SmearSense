import { choose, factorOf, MIN_WBC } from "./scan/scale.js";

const root = document.documentElement;
const $ = (id) => document.getElementById(id);
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const svgNs = "http://www.w3.org/2000/svg";
const renderers = [];
let lang = localStorage.getItem("smearsense-lang") || (navigator.language.startsWith("zh") ? "zh" : "en");

const zh = () => lang === "zh";
const pick = (en, cn) => (zh() ? cn : en);
const fetchJson = (url) => fetch(url).then((r) => (r.ok ? r.json() : null)).catch(() => null);

function svg(tag, attrs, text) {
  const el = document.createElementNS(svgNs, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text != null) el.textContent = text;
  return el;
}

function whenSeen(el, callback, threshold = 0.25) {
  if (!el) return;
  const observer = new IntersectionObserver((entries) => {
    if (!entries.some((e) => e.isIntersecting)) return;
    observer.disconnect();
    callback(el);
  }, { threshold });
  observer.observe(el);
}

function countUp(el) {
  const target = Number(el.dataset.count);
  const decimals = Number(el.dataset.decimals || 0);
  const format = (v) => v.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  if (reduced) return;
  const start = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - start) / 1400);
    el.textContent = format(target * (1 - (1 - t) ** 3));
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function setLang(next) {
  lang = next;
  root.dataset.lang = lang;
  root.lang = zh() ? "zh-CN" : "en";
  $("lang").textContent = zh() ? "English" : "中文";
  localStorage.setItem("smearsense-lang", lang);
  document.querySelectorAll(`video[lang]:not([lang="${lang}"])`).forEach((video) => video.pause());
  renderers.forEach((render) => render());
}

function hero(figures) {
  const { size, parasites, white_cells: whiteCells } = figures.hero;
  const layer = $("heroBoxes");
  layer.setAttribute("viewBox", `0 0 ${size[0]} ${size[1]}`);
  const boxes = [...parasites.map((b) => ["par", b]), ...whiteCells.map((b) => ["wbc", b])];
  const rects = boxes.map(([cls, [x1, y1, x2, y2]]) => {
    const pad = cls === "par" ? 12 : 0;
    const rect = svg("rect", { class: cls, x: x1 - pad, y: y1 - pad, width: x2 - x1 + 2 * pad, height: y2 - y1 + 2 * pad,
      rx: 16, "vector-effect": "non-scaling-stroke", "stroke-width": 1.8 });
    rect.dataset.at = (x1 + x2) / 2 / size[0];
    layer.append(rect);
    return rect;
  });
  const sweep = document.querySelector(".sweep");
  const sweepMs = 3200;
  let timers = [];

  function play() {
    timers.forEach(clearTimeout);
    timers = [];
    const tally = { par: 0, wbc: 0 };
    $("heroPar").textContent = $("heroWbc").textContent = "0";
    rects.forEach((r) => r.classList.remove("on"));
    sweep.classList.remove("run");
    void sweep.offsetWidth;
    sweep.style.setProperty("--sweep-ms", `${sweepMs}ms`);
    sweep.classList.add("run");
    for (const rect of rects) {
      const delay = reduced ? 0 : Number(rect.dataset.at) * sweepMs;
      timers.push(setTimeout(() => {
        rect.classList.add("on");
        const cls = rect.classList.contains("par") ? "par" : "wbc";
        tally[cls] += 1;
        $(cls === "par" ? "heroPar" : "heroWbc").textContent = tally[cls];
      }, delay));
    }
  }
  $("heroReplay").onclick = play;
  whenSeen($("heroScan"), play, 0.4);
}

function dots() {
  const box = $("dots");
  const cells = Array.from({ length: 100 }, () => box.appendChild(document.createElement("span")));
  whenSeen(box, () => cells.slice(0, 47).forEach((c, i) => setTimeout(() => c.classList.add("on"), reduced ? 0 : i * 28)));
}

function tiles(figures) {
  const names = {
    lacuna_ghana: ["Ghana", "加纳"],
    nlm_bangladesh: ["Bangladesh", "孟加拉国"],
    nmaist_tanzania: ["Tanzania", "坦桑尼亚"],
  };
  const tilePx = figures.tile_px;
  const box = $("tiles");
  const render = () => {
    box.innerHTML = figures.tiles.map((t) => `
      <figure class="tile">
        <img src="assets/${t.file}" alt="" loading="lazy" width="480" height="480">
        <figcaption>${pick(...names[t.source])}
          <div class="bar"><i data-w="${Math.min(100, (100 * t.wbc_px) / tilePx)}"></i></div>
          <b>${t.wbc_px} px</b>
        </figcaption>
      </figure>`).join("") + `<p class="tile-note muted">${pick(
      `One labelled white cell from each site, in the same ${tilePx} px window.`,
      `每个站点一个已标注的白细胞，处于同样的 ${tilePx} 像素窗口中。`)}</p>`;
    if (box.closest(".reveal").classList.contains("in")) grow();
  };
  const grow = () => box.querySelectorAll(".bar i").forEach((i) => { i.style.width = `${i.dataset.w}%`; });
  renderers.push(render);
  render();
  whenSeen(box, grow);
}

function stepper() {
  const tabs = [...document.querySelectorAll(".step-tabs button")];
  const panels = [...document.querySelectorAll(".step-panels figure")];
  const stepMs = 5000;
  let current = 0;
  let timer = null;
  const show = (i, auto) => {
    current = i;
    tabs.forEach((t, j) => {
      t.setAttribute("aria-selected", String(j === i));
      t.classList.remove("timing");
    });
    panels.forEach((p, j) => p.classList.toggle("on", j === i));
    clearTimeout(timer);
    if (!auto || reduced) return;
    void tabs[i].offsetWidth;
    tabs[i].style.setProperty("--step-ms", `${stepMs}ms`);
    tabs[i].classList.add("timing");
    timer = setTimeout(() => show((current + 1) % tabs.length, true), stepMs);
  };
  tabs.forEach((t, i) => { t.onclick = () => show(i, false); });
  show(0, false);
  whenSeen(document.querySelector(".stepper"), () => show(0, true), 0.5);
}

function ruler(model) {
  const { stats } = model.sample_calibration;
  const ref = model.wbc_scale;
  const [lo, hi] = ref.range_px;
  const [chosen] = choose(stats, ref);
  const chart = $("rulerChart");
  const input = $("rulerInput");
  const x = (px) => 40 + (px / 200) * 460;
  const line = (x1, y1, x2, y2, extra = {}) => svg("line", { x1, y1, x2, y2, stroke: "#c9dde4", ...extra });

  chart.append(
    svg("rect", { x: x(lo), y: 20, width: x(hi) - x(lo), height: 140, fill: "#e6f2f5" }),
    line(x(lo), 20, x(lo), 160, { stroke: "#0b3c49", "stroke-dasharray": "4 4" }),
    line(x(hi), 20, x(hi), 160, { stroke: "#0b3c49", "stroke-dasharray": "4 4" }),
    line(40, 160, 500, 160),
  );
  for (const px of [0, 50, 100, 150, 200]) {
    chart.append(line(x(px), 160, x(px), 166), svg("text", { x: x(px), y: 184, "text-anchor": "middle" }, px));
  }
  const bandLabel = svg("text", { x: (x(lo) + x(hi)) / 2, y: 38, "text-anchor": "middle" });
  const cell = svg("circle", { class: "cell", cx: x(stats[0][1]), cy: 92, r: 20 });
  const nucleus = svg("circle", { class: "cell", cx: x(stats[0][1]), cy: 92, r: 10, fill: "#ffffff66" });
  chart.append(bandLabel, cell, nucleus);

  const render = () => {
    const k = Number(input.value);
    const [n, px] = stats[k] || [0, 0];
    const factor = factorOf(k);
    const enough = n >= MIN_WBC;
    const r = Math.max(4, (px / 200) * 60);
    for (const c of [cell, nucleus]) c.style.cx = `${x(px || 0)}px`;
    cell.style.r = `${r}px`;
    nucleus.style.r = `${r * 0.45}px`;
    cell.setAttribute("fill", k === chosen ? "#006c88" : enough ? "#8cc3d1" : "#dbe7eb");
    bandLabel.textContent = pick("validated range", "验证范围");
    $("rulerFactor").textContent = `×${factor.toFixed(2).replace(/\.?0+$/, "")}`;
    const cells = pick(`${n} white cells, median ${Math.round(px)} px.`, `${n} 个白细胞，中位尺寸 ${Math.round(px)} 像素。`);
    let verdict;
    if (!enough) verdict = pick(`Fewer than ${MIN_WBC} white cells: too few to measure.`, `白细胞少于 ${MIN_WBC} 个，无法测量。`);
    else if (k === chosen) verdict = pick("Closest to the validated range: the app keeps this size.", "最接近验证范围：应用保留这一尺寸。");
    else if (px > hi) verdict = pick("Larger than the model has seen.", "大于模型见过的尺寸。");
    else if (px < lo) verdict = pick("Smaller than the model has seen.", "小于模型见过的尺寸。");
    else verdict = pick("Inside the range, but not the closest.", "在范围内，但不是最接近的。");
    const state = k === chosen ? "ok" : "out";
    $("rulerReadout").innerHTML = `${cells}<br><span class="${state}">${verdict}</span>`;
  };
  input.max = String(Object.keys(stats).filter((k) => stats[k][0] > 0).length - 1);
  input.oninput = render;
  renderers.push(render);
  render();
  if (!reduced) {
    whenSeen($("ruler"), () => {
      let k = 0;
      const timer = setInterval(() => {
        input.value = String(++k);
        render();
        if (k >= chosen) clearInterval(timer);
      }, 650);
      input.addEventListener("pointerdown", () => clearInterval(timer), { once: true });
    }, 0.6);
  }
}

function siteBars(results) {
  const box = $("siteBars");
  const track = (cls, v) => `<div class="track ${cls}"><i data-w="${100 * v}"></i><em data-w="${100 * v}">${v.toFixed(2)}</em></div>`;
  const grow = () => box.querySelectorAll("[data-w]").forEach((el) => {
    el.style[el.tagName === "I" ? "width" : "left"] = `${el.dataset.w}%`;
  });
  const render = () => {
    box.innerHTML = results.held_out.map((s) => `
      <div class="row"><span>${pick(s.name, s.name_zh)}</span>${track("wbc", s.wbc_f1)}${track("par", s.parasite_f1)}</div>`).join("");
    if (box.closest(".reveal").classList.contains("in")) grow();
  };
  renderers.push(render);
  render();
  whenSeen(box, grow);
}

function slope(results) {
  const chart = $("slope");
  const rows = results.nmaist_auc;
  const mean = (key) => rows.reduce((s, r) => s + r[key], 0) / rows.length;
  const [left, right] = [120, 340];
  const y = (v) => 230 - ((v - 0.4) / 0.6) * 200;
  const draw = (before, after, cls) => chart.append(svg("path", { class: `${cls} draw`, d: `M${left} ${y(before)} L${right} ${y(after)}` }));
  const before = mean("before");
  const after = mean("after");
  document.querySelectorAll(".aucBefore").forEach((el) => { el.textContent = before.toFixed(2); });
  document.querySelectorAll(".aucAfter").forEach((el) => { el.textContent = after.toFixed(2); });

  const render = () => {
    chart.replaceChildren();
    chart.append(svg("line", { x1: 60, x2: 400, y1: y(0.5), y2: y(0.5), stroke: "#dbe7eb", "stroke-dasharray": "4 4" }),
      svg("text", { x: 400, y: y(0.5) - 6, "text-anchor": "end" }, pick("0.5 = chance", "0.5 = 随机")));
    for (const [px, label] of [[left, pick("before", "校准前")], [right, pick("after calibration", "校准后")]]) {
      chart.append(svg("line", { x1: px, x2: px, y1: 20, y2: 232, stroke: "#dbe7eb" }),
        svg("text", { x: px, y: 252, "text-anchor": "middle" }, label));
    }
    rows.forEach((r) => draw(r.before, r.after, "model"));
    draw(before, after, "mean");
    for (const r of rows) {
      chart.append(svg("circle", { cx: left, cy: y(r.before), r: 4, fill: "#8cc3d1" }),
        svg("circle", { cx: right, cy: y(r.after), r: 4, fill: "#8cc3d1" }));
    }
    chart.append(svg("circle", { cx: left, cy: y(before), r: 7, fill: "#006c88" }),
      svg("circle", { cx: right, cy: y(after), r: 7, fill: "#006c88" }),
      svg("text", { class: "big", x: left - 16, y: y(before) + 8, "text-anchor": "end" }, before.toFixed(2)),
      svg("text", { class: "big", x: right + 16, y: y(after) + 8 }, after.toFixed(2)),
      svg("text", { x: right + 16, y: y(after) + 28 }, pick("mean of 4", "4 个模型均值")));
  };
  renderers.push(render);
  render();
  whenSeen(chart, () => chart.classList.add("in"), 0.4);
}

function table(results) {
  const pct = (v) => (v ? `${Math.round(100 * v[0])}%` : "–");
  const interval = (v) => (v ? `<span class="ci">${Math.round(100 * v[1])}–${Math.round(100 * v[2])}</span>` : "");
  const auc = (v) => (v ? v[0].toFixed(2) : "–");
  const render = () => {
    const head = pick(["Test set", "Uninfected / infected", "Method", "Sensitivity", "Specificity", "AUC"],
      ["测试集", "阴性 / 阳性", "方法", "灵敏度", "特异度", "AUC"]);
    const rows = results.sets.flatMap((set) => set.rows.map((row, i) => {
      const lead = i === 0
        ? `<td rowspan="${set.rows.length}">${pick(set.name, set.name_zh)}</td>
           <td rowspan="${set.rows.length}" class="num">${set.negatives} / ${set.positives}</td>`
        : "";
      return `<tr>${lead}<td>${pick(row.arm, row.arm_zh)}</td>
        <td class="num">${pct(row.sensitivity)}${interval(row.sensitivity)}</td>
        <td class="num">${pct(row.specificity)}${interval(row.specificity)}</td>
        <td class="num">${auc(row.auc)}</td></tr>`;
    }));
    $("results").innerHTML =
      `<table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
    $("checks").innerHTML = (results.checks || []).map((c) => `<li>${pick(c.en, c.zh)}</li>`).join("");
  };
  renderers.push(render);
  render();
}

function loso() {
  const sources = [["Colombia", "哥伦比亚"], ["Ghana", "加纳"], ["Bangladesh", "孟加拉国"], ["Tanzania", "坦桑尼亚"]];
  const box = $("loso");
  const render = () => {
    const head = [...sources.map((s) => pick(...s)), "NM-AIST"].map((s) => `<span class="head">${s}</span>`);
    const rows = sources.map((s, row) => `<span>${pick(`without ${s[0]}`, `不含${s[1]}`)}</span>${
      sources.map((_, col) => `<i class="${col === row ? "held" : "train"}" style="transition-delay:${(row * 5 + col) * 40}ms"></i>`).join("")
    }<i class="only" style="transition-delay:${(row * 5 + 4) * 40}ms"></i>`);
    box.innerHTML = `<span></span>${head.join("")}${rows.join("")}`;
  };
  renderers.push(render);
  render();
}

function reveal() {
  document.querySelectorAll(".reveal").forEach((el) => whenSeen(el, () => el.classList.add("in"), 0.15));
  document.querySelectorAll("[data-count]").forEach((el) => whenSeen(el, countUp, 0.6));
}

async function main() {
  $("lang").onclick = () => setLang(zh() ? "en" : "zh");
  setLang(lang);
  dots();
  stepper();
  loso();
  reveal();
  const [figures, model, results] = await Promise.all(
    [fetchJson("assets/figures.json"), fetchJson("scan/model/model.json"), fetchJson("results.json")]);
  if (figures) hero(figures);
  if (figures) tiles(figures);
  if (model?.sample_calibration) ruler(model);
  if (results) {
    siteBars(results);
    slope(results);
    table(results);
  }
}

main();

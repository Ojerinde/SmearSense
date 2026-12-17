import { decide, WHO_NEGATIVE_FIELDS, WHO_WBC_COUNT } from "./decision.js";
import { Detector, PARASITE, WBC } from "./detector.js";
import { choose, factorOf, MIN_WBC, N_FACTORS, PROBE_FIELDS, statsOf } from "./scale.js";

const THUMB_SIZE = 360;
const NO_WBC_FIELDS = 5;
const SLIDE_KEY = "smearsense-slide-v2";
const SCALE_KEY = "smearsense-scale-v1";
const LANG_KEY = "smearsense-lang";

const TEXT = {
  en: {
    about: "About",
    loading: "Loading the model",
    loadNote: "About 40 MB, once. Then it works offline.",
    slideId: "Slide or patient code",
    addField: "Photograph a field",
    trySample: "Try a sample:",
    infectedSample: "infected",
    uninfectedSample: "uninfected",
    noFields: "No fields yet",
    fields: "fields",
    parasite: "parasite",
    parasites: "parasites",
    wbc: "white cell",
    wbcs: "white cells",
    density: "parasites/µL",
    wbcGoal: "White cells, of 200",
    fieldGoal: "Fields, of 100",
    export: "Save report",
    newSlide: "New slide",
    reading: (p) => `Reading the field… ${p}%`,
    aboutTitle: "How SmearSense decides",
    close: "Close",
    infected: "Parasites detected",
    refer: "Refer to a microscopist",
    pending: "Below the cut-off so far",
    negative: "Negative",
    pendingNote: (n) => `WHO requires 100 fields before a negative (${n} so far).`,
    provisional: "Density is final after 200 white cells.",
    why: (n, f, c, k) => `${n} parasites in ${f} fields, cut-off ${c}. Confidence ${k}%.`,
    failed: "could not be read",
    remove: "Remove",
    field: "Field",
    noWbc: (n) => `No white cells in ${n} fields: check focus and magnification.`,
    calibrating: (n, total) => `Calibrating to this microscope: field ${n} of ${total}.`,
    calibrated: (r) => `Calibrated to this microscope (×${r}).`,
    calibratedSample: (r) => `Sample fields use NM-AIST's calibration (×${r}).`,
    calibrationFailed: "Calibration failed: no white cells measured.",
    recalibrate: "Recalibrate",
    otherSize: "Different photo size from calibration.",
    sampleSlide: (status) => `Sample, ${status} smear (NM-AIST)`,
    guide1: "Try a sample, or photograph a field at 100× oil through the eyepiece.",
    guide2: `The first ${PROBE_FIELDS} fields calibrate the app to your microscope.`,
    guide3: "Keep adding fields: 200 white cells for a density, 100 fields before a negative.",
  },
  zh: {
    about: "说明",
    loading: "正在加载模型",
    loadNote: "约 40 MB，仅需一次，之后可离线使用。",
    slideId: "玻片或患者编号",
    addField: "拍摄一个视野",
    trySample: "试用示例：",
    infectedSample: "阳性",
    uninfectedSample: "阴性",
    noFields: "尚无视野",
    fields: "视野",
    parasite: "疟原虫",
    parasites: "疟原虫",
    wbc: "白细胞",
    wbcs: "白细胞",
    density: "原虫/µL",
    wbcGoal: "白细胞，共需 200",
    fieldGoal: "视野，共需 100",
    export: "保存报告",
    newSlide: "新玻片",
    reading: (p) => `正在分析视野… ${p}%`,
    aboutTitle: "SmearSense 如何判断",
    close: "关闭",
    infected: "检出疟原虫",
    refer: "请转交镜检人员",
    pending: "目前低于阈值",
    negative: "阴性",
    pendingNote: (n) => `WHO 要求检满 100 个视野才能判阴性（目前 ${n} 个）。`,
    provisional: "计满 200 个白细胞后密度为最终结果。",
    why: (n, f, c, k) => `${f} 个视野共 ${n} 个原虫，阈值 ${c}。置信度 ${k}%。`,
    failed: "无法读取",
    remove: "删除",
    field: "视野",
    noWbc: (n) => `${n} 个视野中均无白细胞：请检查对焦和放大倍数。`,
    calibrating: (n, total) => `正在校准此显微镜：第 ${n}/${total} 个视野。`,
    calibrated: (r) => `已校准此显微镜（×${r}）。`,
    calibratedSample: (r) => `示例视野使用 NM-AIST 的校准（×${r}）。`,
    calibrationFailed: "校准失败：未测得白细胞。",
    recalibrate: "重新校准",
    otherSize: "照片尺寸与校准时不同。",
    sampleSlide: (status) => `示例，${status === "infected" ? "阳性" : "阴性"}涂片（NM-AIST）`,
    guide1: "先试用示例，或在 100 倍油镜下通过目镜拍摄一个视野。",
    guide2: `前 ${PROBE_FIELDS} 个视野用于将应用校准到您的显微镜。`,
    guide3: "继续添加视野：计满 200 个白细胞得到密度，满 100 个视野才判阴性。",
  },
};

const $ = (id) => document.getElementById(id);
let lang = localStorage.getItem(LANG_KEY) || (navigator.language.startsWith("zh") ? "zh" : "en");
let model;
let detector;
let calibrations;
let calibration;
let slide = { ...emptySlide(), ...readStore(SLIDE_KEY) };

function tr(key, ...args) {
  const value = TEXT[lang][key] ?? TEXT.en[key];
  return typeof value === "function" ? value(...args) : value;
}

function readStore(key) {
  try {
    return JSON.parse(localStorage.getItem(key));
  } catch {
    return null;
  }
}

function writeStore(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Storage full: the slide still works for this session.
  }
}

function escapeHtml(text) {
  const entities = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  return String(text).replace(/[&<>"']/g, (c) => entities[c]);
}

function emptySlide(profile = "camera", id = "") {
  return { id, profile, fields: [] };
}

function startSlide(profile, id = "") {
  slide = emptySlide(profile, id);
  $("slideId").value = id;
  calibration = calibrations[profile];
  writeStore(SLIDE_KEY, slide);
  render();
}

function emptyCalibration() {
  return { model: model.onnx_sha256, k: null, flagged: false, fields: 0, sides: {}, size: null };
}

function sampleCalibration() {
  const preset = model.sample_calibration;
  if (!preset) return emptyCalibration();
  return { preset: true, k: preset.k, flagged: preset.flagged, fields: preset.probe_images, stats: preset.stats, size: preset.photo_size };
}

function loadCalibrations() {
  const saved = readStore(SCALE_KEY);
  const camera = saved && saved.model === model.onnx_sha256 ? saved : emptyCalibration();
  calibrations = { camera, sample: sampleCalibration() };
  calibration = calibrations[slide.profile || "camera"];
}

const calibrationStats = (c) => c.stats || statsOf(c.sides);

// The factor fields are counted at: the locked one, or the provisional choice while probing.
function countingFactor() {
  return calibration.k ?? choose(calibrationStats(calibration), model.wbc_scale)[0];
}

function totals() {
  return slide.fields.reduce((t, f) => ({ par: t.par + f.nPar, wbc: t.wbc + f.nWbc }), { par: 0, wbc: 0 });
}

function calibrationText() {
  if (calibration.k == null) return tr("calibrating", calibration.fields + 1, PROBE_FIELDS);
  if (calibration.flagged) return tr("calibrationFailed");
  const factor = factorOf(calibration.k).toFixed(2);
  return calibration.preset ? tr("calibratedSample", factor) : tr("calibrated", factor);
}

function renderVerdict(par, wbc, n) {
  const chip = $("chip");
  if (!n) {
    chip.dataset.state = "empty";
    chip.textContent = tr("noFields");
    $("verdictText").textContent = "";
    $("why").textContent = "";
    $("density").textContent = "–";
    return;
  }
  const d = decide(par, wbc, n, model);
  const density = d.density_per_ul == null ? "–" : Math.round(d.density_per_ul).toLocaleString();
  $("density").textContent = d.infected ? density : "–";
  let state = "negative";
  let note = "";
  if (d.refer) {
    state = "refer";
  } else if (d.infected) {
    state = "infected";
    note = wbc < WHO_WBC_COUNT ? tr("provisional") : "";
  } else if (n < WHO_NEGATIVE_FIELDS) {
    state = "pending";
    note = tr("pendingNote", n);
  }
  chip.dataset.state = state;
  chip.textContent = tr(state);
  $("verdictText").textContent = note;
  $("why").textContent = tr("why", par, n, d.cutoff_count.toFixed(1), Math.round(100 * d.confidence));
}

function boxesSvg(field) {
  const rects = (field.boxes || []).map(([label, x1, y1, x2, y2]) => {
    const pad = label === PARASITE ? 3 : 0;
    const cls = label === PARASITE ? "par" : "wbc";
    return `<rect class="${cls}" x="${x1 - pad}" y="${y1 - pad}" width="${x2 - x1 + 2 * pad}" height="${y2 - y1 + 2 * pad}"/>`;
  });
  return `<svg viewBox="0 0 ${field.tw} ${field.th}" aria-hidden="true">${rects.join("")}</svg>`;
}

function fieldCard(field, i) {
  const card = document.createElement("div");
  card.className = "fieldcard";
  card.innerHTML = `
    <div class="thumb"><img src="${field.thumb}" alt="${tr("field")} ${i + 1}">${boxesSvg(field)}</div>
    <div class="info">
      <b>${tr("field")} ${i + 1}</b>
      <span class="muted small">${escapeHtml(field.name)}</span>
      <span><i class="dot par"></i>${field.nPar} ${tr(field.nPar === 1 ? "parasite" : "parasites")}</span>
      <span><i class="dot wbc"></i>${field.nWbc} ${tr(field.nWbc === 1 ? "wbc" : "wbcs")}</span>
      ${field.otherSize ? `<span class="small warn">${tr("otherSize")}</span>` : ""}
    </div>`;
  const remove = document.createElement("button");
  remove.className = "link small";
  remove.textContent = tr("remove");
  remove.onclick = () => {
    slide.fields.splice(i, 1);
    writeStore(SLIDE_KEY, slide);
    render();
  };
  card.querySelector(".info").append(remove);
  return card;
}

function render() {
  if (!model) return;
  const { par, wbc } = totals();
  const n = slide.fields.length;
  $("nFields").textContent = n;
  $("nPar").textContent = par;
  $("nWbc").textContent = wbc;
  $("wbcBar").style.width = `${Math.min(100, (100 * wbc) / WHO_WBC_COUNT)}%`;
  $("fieldBar").style.width = `${Math.min(100, (100 * n) / WHO_NEGATIVE_FIELDS)}%`;
  renderVerdict(par, wbc, n);
  const noWbc = n >= NO_WBC_FIELDS && wbc === 0 ? `${tr("noWbc", n)} ` : "";
  $("calib").textContent = noWbc + calibrationText();
  $("recalBtn").classList.toggle("hidden", slide.profile === "sample");
  $("guide").classList.toggle("hidden", n > 0);
  $("fieldsList").replaceChildren(...slide.fields.map(fieldCard).reverse());
}

function applyLang() {
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = tr(el.dataset.i18n); });
  $("lang").textContent = lang === "zh" ? "English" : "中文";
  render();
}

function thumbnail(bitmap) {
  const scale = Math.min(1, THUMB_SIZE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return { thumb: canvas.toDataURL("image/jpeg", 0.7), tw: canvas.width, th: canvas.height, scale };
}

async function readAt(bitmap, k, thumbScale, onTile) {
  const f = factorOf(k);
  const image = k === 0 ? bitmap : await createImageBitmap(bitmap, {
    resizeWidth: Math.max(1, Math.round(bitmap.width * f)),
    resizeHeight: Math.max(1, Math.round(bitmap.height * f)),
    resizeQuality: "high",
  });
  try {
    const dets = await detector.detect(image, model.thresholds, onTile);
    const wbcs = dets.filter((d) => d.label === WBC);
    return {
      nPar: dets.length - wbcs.length,
      nWbc: wbcs.length,
      sides: wbcs.map((d) => Math.sqrt((d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))),
      boxes: dets.map((d) => [d.label, ...d.box.map((v) => Math.round((10 * v * thumbScale) / f) / 10)]),
    };
  } finally {
    if (k !== 0) image.close();
  }
}

function useFactor(field, k) {
  const result = field.byFactor?.[k];
  if (result) Object.assign(field, { k, nPar: result.nPar, nWbc: result.nWbc, boxes: result.boxes });
}

function addToProbe(byFactor) {
  for (const [k, result] of Object.entries(byFactor)) (calibration.sides[k] ||= []).push(...result.sides);
  calibration.fields += 1;
  if (calibration.fields >= PROBE_FIELDS) {
    const [k, flagged] = choose(statsOf(calibration.sides), model.wbc_scale);
    Object.assign(calibration, { k, flagged });
  }
  writeStore(SCALE_KEY, calibrations.camera);
}

function showProgress(p) {
  $("tileBar").style.width = `${Math.round(100 * p)}%`;
  $("busyText").textContent = tr("reading", Math.round(100 * p));
}

async function readField(blob, name) {
  $("busy").classList.remove("hidden");
  $("notice").classList.add("hidden");
  showProgress(0);
  try {
    const bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
    const factors = calibration.k == null ? [...Array(N_FACTORS).keys()] : [calibration.k];
    const weights = factors.map((k) => factorOf(k) ** 2);
    const total = weights.reduce((a, b) => a + b, 0);
    const { thumb, tw, th, scale } = thumbnail(bitmap);
    const byFactor = {};
    let done = 0;
    for (const [i, k] of factors.entries()) {
      byFactor[k] = await readAt(bitmap, k, scale, (p) => showProgress((done + p * weights[i]) / total));
      done += weights[i];
    }
    calibration.size ||= [bitmap.width, bitmap.height];
    const otherSize = bitmap.width !== calibration.size[0] || bitmap.height !== calibration.size[1];
    if (calibration.k == null) addToProbe(byFactor);
    for (const result of Object.values(byFactor)) delete result.sides;
    slide.fields.push({ name, width: bitmap.width, height: bitmap.height, thumb, tw, th, otherSize, byFactor });
    bitmap.close();
    const k = countingFactor();
    for (const field of slide.fields) {
      useFactor(field, k);
      if (calibration.k != null) field.byFactor = { [k]: field.byFactor?.[k] };
    }
    writeStore(SLIDE_KEY, slide);
    render();
  } catch (e) {
    console.error(e);
    $("notice").textContent = `${name}: ${tr("failed")} (${e.message})`;
    $("notice").classList.remove("hidden");
  } finally {
    $("busy").classList.add("hidden");
  }
}

async function photographFields(files) {
  if (slide.profile === "sample") startSlide("camera");
  for (const file of files) await readField(file, file.name);
}

async function sampleSlide(status) {
  if (slide.fields.length && !confirm(`${tr("newSlide")}?`)) return;
  startSlide("sample", tr("sampleSlide", status));
  for (const sample of model.samples.filter((s) => s.status === status)) {
    const blob = await (await fetch(`samples/${sample.file}`)).blob();
    await readField(blob, sample.file);
  }
}

function exportReport() {
  const { par, wbc } = totals();
  const stats = calibrationStats(calibration);
  const report = {
    app: "SmearSense",
    model: { version: model.version, onnx_sha256: model.onnx_sha256, recipe: model.recipe },
    slide: slide.id || null,
    created: new Date().toISOString(),
    backend: detector.backend,
    fields: slide.fields.map(({ thumb, tw, th, boxes, byFactor, ...field }) => field),
    totals: { parasites: par, white_cells: wbc },
    calibration: {
      profile: slide.profile,
      factor: calibration.k == null ? null : factorOf(calibration.k),
      flagged: calibration.flagged,
      probe_fields: calibration.fields,
      white_cells: Object.fromEntries(Object.entries(stats).map(([k, [n, m]]) => [factorOf(k).toFixed(4), { n, median_side_px: m }])),
      validated_range_px: model.wbc_scale.range_px,
    },
    decision: decide(par, wbc, slide.fields.length, model),
    constants: {
      rule: model.rule, thresholds: model.thresholds, slide_cutoff: model.slide_cutoff,
      temperature: model.temperature, refer_below_confidence: model.refer_below_confidence,
    },
    notice: "Research prototype. Not a medical device.",
  };
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 1)], { type: "application/json" }));
  link.download = `smearsense_${(slide.id || "slide").replace(/[^\w.-]+/g, "_")}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function aboutHtml() {
  const [lo, hi] = model.wbc_scale.range_px.map(Math.round);
  const footer = `${escapeHtml(model.version)} · ${escapeHtml(model.onnx_sha256.slice(0, 12))} · ${escapeHtml(detector.backend)}`;
  const en = `
    <p>A detector trained on public thick-film data from ${model.trained_on.length} countries finds parasites and
    white blood cells in each field. Counts add up over the slide.</p>
    <p><b>Scale.</b> The first ${PROBE_FIELDS} fields are read at nine sizes. The size whose white cells match the
    validated ${lo} to ${hi} px (at least ${MIN_WBC} cells) is kept for this microscope.</p>
    <p><b>Infected</b> at ${model.slide_cutoff.toFixed(2)} or more parasites per field. <b>Refer</b> when the call is
    not confident. <b>Negative</b> only after 100 fields, as WHO requires. Density is parasites per white cell × 8,000/µL.</p>
    <p class="muted small">${footer}</p>
    <p class="warn">Research prototype. Not for diagnosis.</p>`;
  const zh = `
    <p>检测器由来自 ${model.trained_on.length} 个国家的公开厚血膜数据训练，在每个视野中检测疟原虫和白细胞，计数逐视野累加。</p>
    <p><b>尺度</b>：前 ${PROBE_FIELDS} 个视野按九种尺寸读取，保留白细胞大小与验证范围（${lo}–${hi} 像素，至少 ${MIN_WBC} 个细胞）一致的尺寸。</p>
    <p>每视野原虫数达到 ${model.slide_cutoff.toFixed(2)} 判为<b>阳性</b>；置信度不足时<b>转诊</b>；检满 100 个视野才判<b>阴性</b>。密度 = 原虫/白细胞 × 8000/µL。</p>
    <p class="muted small">${footer}</p>
    <p class="warn">研究原型，不得用于诊断。</p>`;
  return lang === "zh" ? zh : en;
}

// The service worker adds the isolation headers threaded WebAssembly needs; the first visit reloads through it.
async function isolate() {
  if (!("serviceWorker" in navigator)) return true;
  const registration = await navigator.serviceWorker.register("sw.js").catch(() => null);
  if (!registration || window.crossOriginIsolated || sessionStorage.getItem("coi-reloaded")) return true;
  await navigator.serviceWorker.ready;
  sessionStorage.setItem("coi-reloaded", "1");
  location.reload();
  return false;
}

async function main() {
  if (!(await isolate())) return;
  applyLang();
  model = await (await fetch("model/model.json")).json();
  const ort = window.ort;
  ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href;
  ort.env.wasm.numThreads = window.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const prefer = new URLSearchParams(location.search).get("backend") || "auto";
  const onProgress = (p) => { $("loadBar").style.width = `${Math.round(100 * p)}%`; };
  detector = await Detector.load(ort, `model/${model.onnx}`, onProgress, prefer);
  window.__backend = detector.backend;
  loadCalibrations();
  $("loading").classList.add("hidden");
  $("slide").classList.remove("hidden");
  $("slideId").value = slide.id;
  render();
}

$("lang").onclick = () => {
  lang = lang === "zh" ? "en" : "zh";
  localStorage.setItem(LANG_KEY, lang);
  applyLang();
};
$("aboutBtn").onclick = () => {
  if (!detector) return;
  $("aboutBody").innerHTML = aboutHtml();
  $("about").showModal();
};
$("photo").onchange = (e) => {
  photographFields([...e.target.files]);
  e.target.value = "";
};
$("sampleInf").onclick = () => sampleSlide("infected");
$("sampleUninf").onclick = () => sampleSlide("uninfected");
$("exportBtn").onclick = () => slide.fields.length && exportReport();
$("newBtn").onclick = () => {
  if (!slide.fields.length || confirm(`${tr("newSlide")}?`)) startSlide("camera");
};
$("slideId").oninput = (e) => {
  slide.id = e.target.value;
  writeStore(SLIDE_KEY, slide);
};
$("recalBtn").onclick = () => {
  calibrations.camera = emptyCalibration();
  writeStore(SCALE_KEY, calibrations.camera);
  calibration = calibrations[slide.profile];
  render();
};

main().catch((e) => {
  console.error(e);
  $("loadNote").textContent = `Error: ${e.message}`;
});

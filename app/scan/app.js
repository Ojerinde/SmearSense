// SmearSense scan: the phone app. Everything runs on the phone; no image leaves it.
import { decide, WHO_WBC_COUNT } from "./decision.js";
import { Detector, PARASITE, WBC } from "./detector.js";
import { choose, statsOf, factorOf, N_FACTORS, MIN_WBC, PROBE_FIELDS } from "./scale.js";

const WHO_NEGATIVE_FIELDS = 100; // WHO, as stated by CDC DPDx: at least 100 fields before calling a thick film negative
const THUMB = 360;
const NO_WBC_FIELDS = 5;
const STORE = "smearsense-slide-v2"; // v2: fields keep their boxes per scale factor
const SCALE_STORE = "smearsense-scale-v1"; // calibration of this phone and microscope, kept across slides

const T = {
  en: {
    prototype: "Research prototype", about: "About", loading: "Loading the model on this phone",
    loadNote: "About 40 MB, once. After that the app works with no internet.",
    slideId: "Slide or patient code (stays on this phone)", addField: "Photograph a field",
    howTo: "Thick film, Giemsa, 100x oil. Hold the phone to the eyepiece and photograph one field at a time.",
    noFields: "No fields yet", fields: "fields", parasites: "parasites", wbcs: "white cells", densityUnit: "parasites/µL",
    wbcGoal: "White cells counted (WHO counts against 200)", fieldGoal: "Fields examined (WHO: 100 before a negative)",
    export: "Save report", newSlide: "New slide", reading: "Reading the field…", aboutTitle: "How SmearSense decides",
    close: "Close", infected: "Malaria parasites detected", refer: "Uncertain: refer to a microscopist",
    negativeSoFar: "Below the cut-off so far", negative: "Negative after 100 fields",
    tInfected: (d) => `More parasites than the validated cut-off for this many fields. Estimated density ${d} parasites/µL.`,
    tDensityProvisional: "Density becomes final once 200 white cells are counted.",
    tRefer: "The evidence is too close to the limit for the app to be confident. A microscopist should read this slide.",
    tNegSoFar: (n) => `Keep photographing fields: WHO requires at least 100 fields before a thick film is called negative (${n} so far).`,
    tNegative: "Below the cut-off over 100 fields.",
    why: (n, f, c, k) => `${n} parasites in ${f} fields; the cut-off for ${f} fields is ${c}. Confidence ${k}%.`,
    tile: (i) => `Reading the field… ${i}%`, failed: "This photo could not be read.",
    sampleNote: "Sample fields come from public datasets the app was never trained on.",
    remove: "Remove", field: "Field",
    noWbc: (n) => `No white cells in ${n} fields: check that this is a thick film at 100x oil and in focus.`,
    rescaled: (r) => `Read at ×${r} of the photo's size.`,
    calibrating: (n, need) => `Calibrating to this microscope from white cell size: field ${n} of ${need}. Until then each field is read at nine sizes and the counts are provisional.`,
    calibratedSample: (r, px, n) => `Sample fields use the calibration of the NM-AIST microscope, chosen by the same procedure from ${n} of its photos: ×${r} (white cells ${px} px).`,
    sampleInfected: "Sample slide: infected smear", sampleUninfected: "Sample slide: uninfected smear",
    sampleSlide: (st) => `Sample (${st === "infected" ? "infected" : "uninfected"} smear, NM-AIST)`,
    calibrated: (r, px) => `Calibrated to this microscope: fields are read at ×${r} (white cells ${px} px, as validated).`,
    calibratedSame: (px) => `Calibrated to this microscope: no resizing needed (white cells ${px} px, as validated).`,
    calibrationFailed: (n) => `White cells could not be measured in ${n} fields, so the size could not be calibrated. Check that this is a thick film at 100x oil and in focus.`,
    recalibrate: "Recalibrate (new microscope or zoom)",
    otherSize: (w, h) => `This photo's size differs from the calibration photos (${w} × ${h}): it may be another camera setting. Recalibrate if the setup changed.`,
  },
  zh: {
    prototype: "研究原型", about: "说明", loading: "正在本机加载模型",
    loadNote: "约 40 MB，仅需一次。之后无需联网即可使用。",
    slideId: "玻片或患者编号（仅保存在本机）", addField: "拍摄一个视野",
    howTo: "厚血膜，吉姆萨染色，100 倍油镜。将手机贴近目镜，每次拍摄一个视野。",
    noFields: "尚无视野", fields: "视野", parasites: "疟原虫", wbcs: "白细胞", densityUnit: "原虫/µL",
    wbcGoal: "已计数白细胞（WHO 以 200 个白细胞为计数基准）", fieldGoal: "已检视野（WHO：判阴性前需 100 个视野）",
    export: "保存报告", newSlide: "新玻片", reading: "正在分析视野…", aboutTitle: "SmearSense 如何判断",
    close: "关闭", infected: "检出疟原虫", refer: "不确定：请转交镜检人员",
    negativeSoFar: "目前低于阈值", negative: "100 个视野后判为阴性",
    tInfected: (d) => `原虫数超过该视野数对应的验证阈值。估计密度 ${d} 原虫/µL。`,
    tDensityProvisional: "计满 200 个白细胞后，密度结果才为最终结果。",
    tRefer: "证据接近判定界限，软件无法确定。请由镜检人员阅片。",
    tNegSoFar: (n) => `请继续拍摄：WHO 要求至少检查 100 个视野才能判定厚血膜为阴性（目前 ${n} 个）。`,
    tNegative: "100 个视野内均低于阈值。",
    why: (n, f, c, k) => `${f} 个视野中 ${n} 个原虫；${f} 个视野的阈值为 ${c}。置信度 ${k}%。`,
    tile: (i) => `正在分析视野… ${i}%`, failed: "无法读取这张照片。",
    sampleNote: "示例视野来自模型从未训练过的公开数据集。",
    remove: "删除", field: "视野",
    noWbc: (n) => `${n} 个视野中均未发现白细胞：请确认为 100 倍油镜下对焦清晰的厚血膜。`,
    rescaled: (r) => `按照片尺寸的 ×${r} 读取。`,
    calibrating: (n, need) => `正在根据白细胞大小校准此显微镜：第 ${n}/${need} 个视野。校准完成前，每个视野按九种尺寸读取，计数为暂定结果。`,
    calibratedSample: (r, px, n) => `示例视野使用 NM-AIST 显微镜的校准结果，由同一流程从其 ${n} 张照片选出：×${r}（白细胞 ${px} 像素）。`,
    sampleInfected: "示例玻片：阳性涂片", sampleUninfected: "示例玻片：阴性涂片",
    sampleSlide: (st) => `示例（${st === "infected" ? "阳性" : "阴性"}涂片，NM-AIST）`,
    calibrated: (r, px) => `已校准此显微镜：视野按 ×${r} 读取（白细胞 ${px} 像素，与验证一致）。`,
    calibratedSame: (px) => `已校准此显微镜：无需缩放（白细胞 ${px} 像素，与验证一致）。`,
    calibrationFailed: (n) => `${n} 个视野中无法测量白细胞，尺寸无法校准。请确认为 100 倍油镜下对焦清晰的厚血膜。`,
    recalibrate: "重新校准（更换显微镜或变焦）",
    otherSize: (w, h) => `此照片尺寸与校准照片（${w} × ${h}）不同，可能是另一种拍摄设置。如设置已改变，请重新校准。`,
  },
};

let lang = localStorage.getItem("smearsense-lang") || (navigator.language.startsWith("zh") ? "zh" : "en");
const tr = (k, ...a) => { const v = T[lang][k] ?? T.en[k]; return typeof v === "function" ? v(...a) : v; };
const $ = (id) => document.getElementById(id);

function applyLang() {
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = tr(el.dataset.i18n); });
  $("lang").textContent = lang === "zh" ? "English" : "中文";
  render();
}

let model, detector;
let slide = load();
// Calibrations: "camera" for this phone's own microscope, probed from its first fields, and "sample"
// for the bundled NM-AIST fields, preset from the same procedure run on that microscope's photos.
let scales = null, scale = null; // set in main(), once the model (and its validated white cell sizes) is known
function useProfile() { scale = scales[slide.profile || "camera"]; }

function load() {
  try { return JSON.parse(localStorage.getItem(STORE)) || fresh(); } catch { return fresh(); }
}
function fresh() { return { id: "", fields: [] }; }
function save() {
  try { localStorage.setItem(STORE, JSON.stringify(slide)); } catch { /* storage full: the slide still works this session */ }
}

// Calibration: k is the locked factor index (null while probing); sides[k] pools the white cell
// sides at factor k over the probe fields. It is tied to the model, whose validation fixed the range.
// size: the photo size of the first calibration field; another size is another camera setting.
function freshScale() { return { model: model.onnx_sha256, k: null, flagged: false, fields: 0, sides: {}, size: null }; }
function loadScale() {
  try {
    const s = JSON.parse(localStorage.getItem(SCALE_STORE));
    if (s && s.model === model.onnx_sha256) return s;
  } catch { /* fall through */ }
  return freshScale();
}
function sampleScale() {
  const c = model.sample_calibration;
  return c ? { preset: true, k: c.k, flagged: c.flagged, fields: c.probe_images, stats: c.stats, size: c.photo_size } : freshScale();
}
const scaleStats = (sc) => sc.stats || statsOf(sc.sides);
function saveScale() {
  try { localStorage.setItem(SCALE_STORE, JSON.stringify(scales.camera)); } catch { /* storage full */ }
}
function useFactor(field, k) {
  const r = field.byFactor?.[k];
  if (!r) return;
  Object.assign(field, { k, rescaled: Number(factorOf(k).toFixed(3)), nPar: r.nPar, nWbc: r.nWbc, boxes: r.boxes });
}
// The factor current fields are counted at: the locked one, or while probing the rule's
// provisional choice on the cells measured so far.
function currentK() {
  return scale.k ?? choose(scaleStats(scale), model.wbc_scale)[0];
}

function totals() {
  return slide.fields.reduce((t, f) => ({ par: t.par + f.nPar, wbc: t.wbc + f.nWbc }), { par: 0, wbc: 0 });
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
  const chip = $("chip");
  if (!n) {
    chip.dataset.state = "empty";
    chip.textContent = tr("noFields");
    $("verdictText").textContent = "";
    $("why").textContent = "";
    $("density").textContent = "–";
  } else {
    const d = decide(par, wbc, slide.fields.length, model);
    const dens = d.density_per_ul == null ? "–" : Math.round(d.density_per_ul).toLocaleString();
    $("density").textContent = d.infected ? dens : "–";
    if (d.refer) {
      chip.dataset.state = "refer";
      chip.textContent = tr("refer");
      $("verdictText").textContent = tr("tRefer");
    } else if (d.infected) {
      chip.dataset.state = "infected";
      chip.textContent = tr("infected");
      $("verdictText").textContent = tr("tInfected", dens) + (wbc < WHO_WBC_COUNT ? " " + tr("tDensityProvisional") : "");
    } else if (n < WHO_NEGATIVE_FIELDS) {
      chip.dataset.state = "pending";
      chip.textContent = tr("negativeSoFar");
      $("verdictText").textContent = tr("tNegSoFar", n);
    } else {
      chip.dataset.state = "negative";
      chip.textContent = tr("negative");
      $("verdictText").textContent = tr("tNegative");
    }
    $("why").textContent = tr("why", par, n, d.cutoff_count.toFixed(1), Math.round(100 * d.confidence));
  }
  // A single field at 100x often holds no white cell; none over several fields points to the wrong slide or focus.
  $("calib").textContent = (n >= NO_WBC_FIELDS && wbc === 0 ? tr("noWbc", n) + " " : "") + calibrationText();
  $("recalBtn").classList.toggle("hidden", slide.profile === "sample");
  const list = $("fieldsList");
  list.replaceChildren(...slide.fields.map((f, i) => {
    const card = document.createElement("div");
    card.className = "card fieldcard";
    const img = document.createElement("div");
    img.className = "thumb";
    img.innerHTML = `<img src="${f.thumb}" alt="${tr("field")} ${i + 1}"><svg viewBox="0 0 ${f.tw} ${f.th}" aria-hidden="true">${
      (f.boxes || []).map(([l, x1, y1, x2, y2]) => {
        const pad = l === PARASITE ? 3 : 0; // parasites are small at thumbnail scale
        return `<rect class="${l === PARASITE ? "par" : "wbc"}" x="${x1 - pad}" y="${y1 - pad}" width="${x2 - x1 + 2 * pad}" height="${y2 - y1 + 2 * pad}"/>`;
      }).join("")}</svg>`;
    const info = document.createElement("div");
    info.innerHTML = `<b>${tr("field")} ${i + 1}</b><span class="muted small">${escapeHtml(f.name)}</span>
      <span><i class="dot par"></i>${f.nPar} ${tr("parasites")} &nbsp; <i class="dot wbc"></i>${f.nWbc} ${tr("wbcs")}</span>
      ${f.rescaled && f.rescaled !== 1 ? `<span class="muted small">${tr("rescaled", f.rescaled)}</span>` : ""}
      ${f.otherSize ? `<span class="small warnline">${tr("otherSize", scale.size[0], scale.size[1])}</span>` : ""}`;
    const rm = document.createElement("button");
    rm.className = "ghost small";
    rm.textContent = tr("remove");
    rm.onclick = () => { slide.fields.splice(i, 1); save(); render(); };
    info.append(rm);
    card.append(img, info);
    return card;
  }).reverse());
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function calibrationText() {
  if (!scale) return "";
  const st = scaleStats(scale);
  if (scale.k == null) return tr("calibrating", scale.fields + 1, PROBE_FIELDS);
  if (scale.flagged) return tr("calibrationFailed", scale.fields);
  const px = Math.round(st[scale.k]?.[1] || 0);
  if (scale.preset) return tr("calibratedSample", factorOf(scale.k).toFixed(2), px, scale.fields);
  return scale.k === 0 ? tr("calibratedSame", px) : tr("calibrated", factorOf(scale.k).toFixed(2), px);
}

// The photo, shrunk for the field list; boxes are drawn over it at render time, so a field read
// during calibration shows the boxes of whichever factor the calibration settles on.
function thumbnail(bitmap) {
  const s = Math.min(1, THUMB / Math.max(bitmap.width, bitmap.height));
  const c = document.createElement("canvas");
  c.width = Math.round(bitmap.width * s);
  c.height = Math.round(bitmap.height * s);
  c.getContext("2d").drawImage(bitmap, 0, 0, c.width, c.height);
  return { thumb: c.toDataURL("image/jpeg", 0.7), tw: c.width, th: c.height, s };
}

// Detections at factor f, summarised: counts, white cell sides in the pixels the detector saw
// (as smearsense/scale.py measures them), and boxes in thumbnail pixels.
async function readAt(bitmap, k, s, onTile) {
  const f = factorOf(k);
  const img = k === 0 ? bitmap : await createImageBitmap(bitmap, {
    resizeWidth: Math.max(1, Math.round(bitmap.width * f)), resizeHeight: Math.max(1, Math.round(bitmap.height * f)),
    resizeQuality: "high" });
  try {
    const dets = await detector.detect(img, model.thresholds, onTile);
    const wbc = dets.filter((d) => d.label === WBC);
    return {
      nPar: dets.length - wbc.length, nWbc: wbc.length,
      sides: wbc.map((d) => Math.sqrt((d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))),
      boxes: dets.map((d) => [d.label, ...d.box.map((v) => Math.round((10 * v * s) / f) / 10)]),
    };
  } finally {
    if (k !== 0) img.close();
  }
}

async function readField(blob, name) {
  $("busy").classList.remove("hidden");
  $("notice").classList.add("hidden");
  $("tileBar").style.width = "0%";
  try {
    let bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
    const progress = (p) => {
      $("tileBar").style.width = `${Math.round(100 * p)}%`;
      $("busyText").textContent = tr("tile", Math.round(100 * p));
    };
    // Probing reads every factor; tile counts, and so time, scale with the factor squared.
    const ks = scale.k == null ? [...Array(N_FACTORS).keys()] : [scale.k];
    const weight = ks.map((k) => factorOf(k) ** 2), total = weight.reduce((a, b) => a + b, 0);
    const { thumb, tw, th, s } = thumbnail(bitmap);
    const byFactor = {};
    let done = 0;
    for (const [j, k] of ks.entries()) {
      byFactor[k] = await readAt(bitmap, k, s, (p) => progress((done + p * weight[j]) / total));
      done += weight[j];
    }
    const field = { name, width: bitmap.width, height: bitmap.height, thumb, tw, th, byFactor,
      native: byFactor[0] ? { nPar: byFactor[0].nPar, nWbc: byFactor[0].nWbc } : null };
    scale.size ||= [bitmap.width, bitmap.height];
    field.otherSize = bitmap.width !== scale.size[0] || bitmap.height !== scale.size[1];
    if (scale.k == null) { // every field joins the probe, as in scale.py; a size change is only flagged
      for (const k of ks) (scale.sides[k] ||= []).push(...byFactor[k].sides);
      scale.fields += 1;
      const [k, flagged] = choose(statsOf(scale.sides), model.wbc_scale);
      if (scale.fields >= PROBE_FIELDS) Object.assign(scale, { k, flagged }); // one choice, from the full probe, as validated
      saveScale();
    }
    for (const r of Object.values(byFactor)) delete r.sides;
    slide.fields.push(field);
    // Every field of the slide is counted at the same factor: the locked one, or the provisional one.
    const k = currentK();
    for (const f of slide.fields) {
      useFactor(f, k);
      if (scale.k != null) f.byFactor = { [scale.k]: f.byFactor?.[scale.k] }; // keep only what is used
    }
    bitmap.close();
    save();
    render();
  } catch (e) {
    console.error(e);
    $("notice").textContent = `${name}: ${tr("failed")} (${e.message})`;
    $("notice").classList.remove("hidden");
  } finally {
    $("busy").classList.add("hidden");
  }
}

async function processFiles(files) {
  cameraSlide();
  for (const f of files) await readField(f, f.name);
}

// A sample slide: the bundled NM-AIST fields of one smear status, read as one slide. NM-AIST
// publishes photos without slide identifiers, so these are fields of that status, not one patient.
async function sampleSlide(status) {
  if (slide.fields.length && !confirm(tr("newSlide") + "?")) return;
  slide = { ...fresh(), id: tr("sampleSlide", status), profile: "sample" };
  $("slideId").value = slide.id;
  useProfile();
  save();
  render();
  for (const s of (model.samples || []).filter((x) => x.status === status)) {
    const blob = await (await fetch(`samples/${s.file}`)).blob();
    await readField(blob, `${s.source}: ${s.file}`);
  }
}

// A photographed field never joins a sample slide.
function cameraSlide() {
  if (slide.profile === "sample") { slide = fresh(); $("slideId").value = ""; useProfile(); save(); render(); }
}

function exportReport() {
  const { par, wbc } = totals();
  const d = slide.fields.length ? decide(par, wbc, slide.fields.length, model) : null;
  const report = {
    app: "SmearSense scan", model: { version: model.version, onnx_sha256: model.onnx_sha256, recipe: model.recipe },
    slide: slide.id || null, created: new Date().toISOString(), backend: detector.backend,
    fields: slide.fields.map(({ thumb, tw, th, boxes, byFactor, ...f }) => f), totals: { parasites: par, white_cells: wbc },
    calibration: { profile: slide.profile || "camera", factor: scale.k == null ? null : factorOf(scale.k), flagged: scale.flagged,
      probe_fields: scale.fields,
      white_cells: Object.fromEntries(Object.entries(scaleStats(scale)).map(([k, [n, m]]) => [factorOf(k).toFixed(4), { n, median_side_px: m }])),
      validated_range_px: model.wbc_scale.range_px },
    decision: d, who_negative_fields: WHO_NEGATIVE_FIELDS, constants: {
      rule: model.rule, thresholds: model.thresholds, slide_cutoff: model.slide_cutoff, temperature: model.temperature,
      refer_below_confidence: model.refer_below_confidence },
    notice: "Research prototype. Not a medical device. Not for diagnosis.",
  };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 1)], { type: "application/json" }));
  a.download = `smearsense_${(slide.id || "slide").replace(/[^\w.-]+/g, "_")}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function aboutHtml() {
  const m = model;
  const en = `
    <p>The phone finds parasites and white blood cells in each photographed field with a detector trained on
    public thick-film datasets from ${m.trained_on.length} countries. Counts add up across the fields of the slide.</p>
    <p><b>Scale.</b> A different microscope or phone zoom changes the size of everything in the picture. The app
    calibrates once per microscope from the white blood cells it finds: the first ${PROBE_FIELDS} fields are read at nine sizes,
    and the size whose white cells match those the model was validated on
    (${Math.round(m.wbc_scale.range_px[0])} to ${Math.round(m.wbc_scale.range_px[1])} px, at least ${MIN_WBC} cells) is kept for
    every field after. Counts before then are provisional.</p>
    <p><b>Infected</b> is called when the slide holds at least ${m.slide_cutoff.toFixed(2)} predicted parasites per field,
    the cut-off chosen on the validation slides.</p>
    <p><b>Refer</b> is shown when the call is not confident enough, set so that at most 10% of infected slides are
    missed without referral on the validation sites (conformal risk control).</p>
    <p><b>Negative</b> is only called after 100 fields, as WHO requires for thick films. Density is parasites per
    white cell times 8,000 per µL (WHO MM-SOP-09).</p>
    <p class="muted small">Model ${escapeHtml(m.version)} · ONNX SHA-256
    ${escapeHtml(m.onnx_sha256.slice(0, 16))}… · running on ${escapeHtml(detector.backend)}.</p>
    <p class="warn">Research prototype, not a medical device. It must not be used to diagnose or treat anyone.</p>`;
  const zh = `
    <p>手机在每个拍摄视野中检测疟原虫和白细胞，检测模型由来自 ${m.trained_on.length} 个国家的公开厚血膜数据训练。整张玻片的计数逐视野累加。</p>
    <p><b>尺度</b>：不同显微镜或手机变焦会改变图中所有物体的大小。软件按每台显微镜校准一次：前 ${PROBE_FIELDS} 个视野按九种尺寸读取，并保留白细胞大小与模型验证时（${Math.round(m.wbc_scale.range_px[0])}–${Math.round(m.wbc_scale.range_px[1])} 像素，至少 ${MIN_WBC} 个细胞）一致的尺寸用于之后的所有视野。此前的计数为暂定结果。</p>
    <p><b>阳性</b>：玻片每视野预测原虫数达到 ${m.slide_cutoff.toFixed(2)}（在验证玻片上选定的阈值）。</p>
    <p><b>转诊</b>：当判断置信度不足时提示转交镜检人员，阈值保证在验证站点上未转诊而漏检的阳性玻片不超过 10%（保形风险控制）。</p>
    <p><b>阴性</b>：按 WHO 对厚血膜的要求，检满 100 个视野后才判阴性。密度 = 每个白细胞对应的原虫数 × 8000/µL（WHO MM-SOP-09）。</p>
    <p class="muted small">模型 ${escapeHtml(m.version)} · ONNX SHA-256 ${escapeHtml(m.onnx_sha256.slice(0, 16))}… · 运行于 ${escapeHtml(detector.backend)}</p>
    <p class="warn">研究原型，非医疗器械，不得用于诊断或治疗。</p>`;
  return (lang === "zh" ? zh : en) + `<p class="muted small">${tr("sampleNote")}</p>`;
}

async function main() {
  if ("serviceWorker" in navigator) {
    const reg = await navigator.serviceWorker.register("sw.js").catch(() => null);
    // The service worker adds the cross-origin isolation headers multithreaded WebAssembly needs;
    // the first visit reloads once so that the page is served through it.
    if (reg && !window.crossOriginIsolated && !sessionStorage.getItem("coi-reloaded")) {
      await navigator.serviceWorker.ready;
      sessionStorage.setItem("coi-reloaded", "1");
      location.reload();
      return;
    }
  }
  applyLang();
  model = await (await fetch("model/model.json")).json();
  const ort = window.ort;
  ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href;
  ort.env.wasm.numThreads = window.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const prefer = new URLSearchParams(location.search).get("backend") || "auto";
  detector = await Detector.load(ort, `model/${model.onnx}`, (p) => { $("loadBar").style.width = `${Math.round(100 * p)}%`; }, prefer);
  window.__backend = detector.backend;
  $("loading").classList.add("hidden");
  $("slide").classList.remove("hidden");
  $("slideId").value = slide.id;
  scales = { camera: loadScale(), sample: sampleScale() };
  useProfile();
  render();
}

$("lang").onclick = () => { lang = lang === "zh" ? "en" : "zh"; localStorage.setItem("smearsense-lang", lang); applyLang(); };
$("aboutBtn").onclick = () => { if (model && detector) { $("aboutBody").innerHTML = aboutHtml(); $("about").showModal(); } };
$("photo").onchange = (e) => { processFiles([...e.target.files]); e.target.value = ""; };
$("sampleInf").onclick = () => sampleSlide("infected");
$("sampleUninf").onclick = () => sampleSlide("uninfected");
$("exportBtn").onclick = () => slide.fields.length && exportReport();
$("newBtn").onclick = () => { if (!slide.fields.length || confirm(tr("newSlide") + "?")) { slide = fresh(); $("slideId").value = ""; useProfile(); save(); render(); } };
$("slideId").oninput = (e) => { slide.id = e.target.value; save(); };
$("recalBtn").onclick = () => { if (scales) { scales.camera = freshScale(); saveScale(); useProfile(); render(); } };

main().catch((e) => {
  console.error(e);
  $("loadNote").textContent = `Error: ${e.message}`;
});

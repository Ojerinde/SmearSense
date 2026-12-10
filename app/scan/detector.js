// SmearSense detector in the browser: ONNX Runtime Web, on WebGPU where the phone has it
// and WebAssembly otherwise. Mirrors smearsense/predict.py: 640 px tiles at the photo's
// native resolution with 20% overlap (slicing-aided inference, Akyon et al. ICIP 2022),
// tiles smaller than 640 px padded with black (never stretched), boxes shifted back to
// the photo and merged per class by non-maximum suppression at IoU 0.5. Thresholding
// before suppression keeps the same boxes as thresholding after it, because a box is only
// ever suppressed by a higher-scoring one.

export const TILE = 640, OVERLAP = 0.2, MERGE_IOU = 0.5;
export const PARASITE = 0, WBC = 1;

export function grid(width, height, tile = TILE, overlap = OVERLAP) {
  const starts = (n) => {
    if (n <= tile) return [0];
    const step = Math.max(1, Math.round(tile * (1 - overlap)));
    const k = Math.ceil((n - tile) / step) + 1;
    return [...new Set(Array.from({ length: k }, (_, i) => Math.min(i * step, n - tile)))].sort((a, b) => a - b);
  };
  const out = [];
  for (const y of starts(height)) for (const x of starts(width)) out.push([x, y, Math.min(tile, width), Math.min(tile, height)]);
  return out;
}

function iou(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 0 ? inter / ua : 0;
}

export function nms(dets, iouThr = MERGE_IOU) {
  const out = [];
  for (const label of [PARASITE, WBC]) {
    const d = dets.filter((x) => x.label === label).sort((a, b) => b.score - a.score);
    const kept = [];
    for (const x of d) if (kept.every((k) => iou(k.box, x.box) <= iouThr)) kept.push(x);
    out.push(...kept);
  }
  return out;
}

export class Detector {
  // prefer: "auto" (WebGPU on a hardware adapter, else WebAssembly), "webgpu" or "wasm".
  static async load(ort, modelUrl, onProgress = () => {}, prefer = "auto") {
    const res = await fetch(modelUrl);
    if (!res.ok) throw new Error(`model not found: ${modelUrl}`);
    const total = Number(res.headers.get("content-length")) || 0;
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      onProgress(total ? got / total : 0);
    }
    const bytes = new Uint8Array(got);
    let o = 0;
    for (const c of chunks) { bytes.set(c, o); o += c.length; }
    // WebGPU when the phone offers a hardware adapter; otherwise WebAssembly in ONNX Runtime's
    // worker (proxy), so the page stays responsive while a field is read. A software fallback
    // adapter counts as no GPU: it runs on the CPU, on the page's own thread. The choice is made
    // before the runtime initialises, because its settings cannot change afterwards.
    let gpu = false;
    if (prefer !== "wasm") {
      try {
        const adapter = navigator.gpu && (await navigator.gpu.requestAdapter());
        gpu = !!adapter && (prefer === "webgpu" || !(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter));
      } catch { gpu = false; }
    }
    let session, backend;
    if (gpu) {
      try {
        session = await ort.InferenceSession.create(bytes, { executionProviders: ["webgpu"], graphOptimizationLevel: "all" });
        backend = "webgpu";
      } catch (e) {
        console.warn("WebGPU unavailable:", e);
      }
    }
    if (!session) {
      if (!gpu) ort.env.wasm.proxy = true;
      session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      backend = ort.env.wasm.proxy ? "wasm (worker)" : "wasm";
    }
    if (!session) throw new Error("no ONNX Runtime backend could load the model");
    return new Detector(ort, session, backend);
  }

  constructor(ort, session, backend) {
    this.ort = ort;
    this.session = session;
    this.backend = backend;
    this.canvas = document.createElement("canvas");
    this.canvas.width = this.canvas.height = TILE;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
  }

  _tensor(source, x, y, tw, th) {
    const ctx = this.ctx;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, TILE, TILE);
    ctx.drawImage(source, x, y, tw, th, 0, 0, tw, th); // native scale, padded
    const px = ctx.getImageData(0, 0, TILE, TILE).data;
    // A new buffer for every tile: in worker mode ONNX Runtime transfers the buffer to its worker,
    // which leaves the sender's copy empty.
    const plane = TILE * TILE, a = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      a[i] = px[4 * i] / 255;
      a[plane + i] = px[4 * i + 1] / 255;
      a[2 * plane + i] = px[4 * i + 2] / 255;
    }
    return new this.ort.Tensor("float32", a, [1, 3, TILE, TILE]);
  }

  // Detections on a whole field photo, at or above the class thresholds.
  async detect(source, thresholds, onTile = () => {}) {
    const width = source.width, height = source.height;
    const windows = grid(width, height);
    const floor = { [PARASITE]: thresholds.parasite, [WBC]: thresholds.wbc };
    const dets = [];
    for (let t = 0; t < windows.length; t++) {
      const [x, y, tw, th] = windows[t];
      // Both inputs are built per tile, because worker mode transfers (empties) their buffers.
      const sizes = new this.ort.Tensor("int64", BigInt64Array.from([BigInt(TILE), BigInt(TILE)]), [1, 2]);
      const out = await this.session.run({ images: this._tensor(source, x, y, tw, th), orig_target_sizes: sizes });
      const labels = out.labels.data, boxes = out.boxes.data, scores = out.scores.data;
      for (let i = 0; i < scores.length; i++) {
        const label = Number(labels[i]);
        if (!(label in floor) || scores[i] < floor[label]) continue;
        const x1 = Math.min(Math.max(boxes[4 * i], 0), tw), y1 = Math.min(Math.max(boxes[4 * i + 1], 0), th);
        const x2 = Math.min(Math.max(boxes[4 * i + 2], 0), tw), y2 = Math.min(Math.max(boxes[4 * i + 3], 0), th);
        if (x2 - x1 < 1 || y2 - y1 < 1) continue;
        dets.push({ label, score: scores[i], box: [x1 + x, y1 + y, x2 + x, y2 + y] });
      }
      onTile((t + 1) / windows.length);
    }
    return nms(dets);
  }
}

// Tiled detection in the browser, as smearsense/predict.py does it.

export const TILE = 640;
export const OVERLAP = 0.2;
export const MERGE_IOU = 0.5;
export const PARASITE = 0;
export const WBC = 1;

export function grid(width, height, tile = TILE, overlap = OVERLAP) {
  const starts = (n) => {
    if (n <= tile) return [0];
    const step = Math.max(1, Math.round(tile * (1 - overlap)));
    const count = Math.ceil((n - tile) / step) + 1;
    const positions = Array.from({ length: count }, (_, i) => Math.min(i * step, n - tile));
    return [...new Set(positions)].sort((a, b) => a - b);
  };
  const windows = [];
  for (const y of starts(height)) {
    for (const x of starts(width)) windows.push([x, y, Math.min(tile, width), Math.min(tile, height)]);
  }
  return windows;
}

function iou(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

export function nms(dets, iouThreshold = MERGE_IOU) {
  const kept = [];
  for (const label of [PARASITE, WBC]) {
    const ranked = dets.filter((d) => d.label === label).sort((a, b) => b.score - a.score);
    const keep = [];
    for (const d of ranked) if (keep.every((k) => iou(k.box, d.box) <= iouThreshold)) keep.push(d);
    kept.push(...keep);
  }
  return kept;
}

async function download(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`model not found: ${url}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(total ? received / total : 0);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}

// A software WebGPU adapter runs on the page's own thread, so it counts as no GPU.
async function hasGpu(prefer) {
  if (prefer === "wasm" || !navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return !!adapter && (prefer === "webgpu" || !(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter));
  } catch {
    return false;
  }
}

export class Detector {
  static async load(ort, modelUrl, onProgress = () => {}, prefer = "auto") {
    const bytes = await download(modelUrl, onProgress);
    const options = { graphOptimizationLevel: "all" };
    const gpu = await hasGpu(prefer);
    if (gpu) {
      try {
        const session = await ort.InferenceSession.create(bytes, { ...options, executionProviders: ["webgpu"] });
        return new Detector(ort, session, "webgpu");
      } catch (e) {
        console.warn("WebGPU unavailable:", e);
      }
    }
    ort.env.wasm.proxy = !gpu;
    const session = await ort.InferenceSession.create(bytes, { ...options, executionProviders: ["wasm"] });
    return new Detector(ort, session, gpu ? "wasm" : "wasm (worker)");
  }

  constructor(ort, session, backend) {
    this.ort = ort;
    this.session = session;
    this.backend = backend;
    this.canvas = document.createElement("canvas");
    this.canvas.width = this.canvas.height = TILE;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
  }

  // Inputs are built per tile: in worker mode ONNX Runtime transfers, and so empties, their buffers.
  inputs(source, x, y, w, h) {
    this.ctx.fillStyle = "#000";
    this.ctx.fillRect(0, 0, TILE, TILE);
    this.ctx.drawImage(source, x, y, w, h, 0, 0, w, h);
    const rgba = this.ctx.getImageData(0, 0, TILE, TILE).data;
    const plane = TILE * TILE;
    const pixels = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      pixels[i] = rgba[4 * i] / 255;
      pixels[plane + i] = rgba[4 * i + 1] / 255;
      pixels[2 * plane + i] = rgba[4 * i + 2] / 255;
    }
    return {
      images: new this.ort.Tensor("float32", pixels, [1, 3, TILE, TILE]),
      orig_target_sizes: new this.ort.Tensor("int64", BigInt64Array.from([BigInt(TILE), BigInt(TILE)]), [1, 2]),
    };
  }

  async detect(source, thresholds, onTile = () => {}) {
    const windows = grid(source.width, source.height);
    const floor = { [PARASITE]: thresholds.parasite, [WBC]: thresholds.wbc };
    const dets = [];
    for (const [t, [x, y, w, h]] of windows.entries()) {
      const out = await this.session.run(this.inputs(source, x, y, w, h));
      const labels = out.labels.data;
      const boxes = out.boxes.data;
      const scores = out.scores.data;
      for (let i = 0; i < scores.length; i++) {
        const label = Number(labels[i]);
        if (!(label in floor) || scores[i] < floor[label]) continue;
        const clamp = (v, max) => Math.min(Math.max(v, 0), max);
        const [x1, y1] = [clamp(boxes[4 * i], w), clamp(boxes[4 * i + 1], h)];
        const [x2, y2] = [clamp(boxes[4 * i + 2], w), clamp(boxes[4 * i + 3], h)];
        if (x2 - x1 < 1 || y2 - y1 < 1) continue;
        dets.push({ label, score: scores[i], box: [x1 + x, y1 + y, x2 + x, y2 + y] });
      }
      onTile((t + 1) / windows.length);
    }
    return nms(dets);
  }
}

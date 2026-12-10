// SmearSense service worker: keeps the app, the runtime and the model on the phone so that it works
// offline, and serves every response with the cross-origin isolation headers that multithreaded
// WebAssembly needs (the approach of coi-serviceworker, for hosts that cannot set headers).
const CACHE = "smearsense-__BUILD__";
const CORE = ["./", "index.html", "app.js", "decision.js", "detector.js", "scale.js", "style.css", "icon.svg",
  "manifest.webmanifest", "model/model.json", "vendor/ort.all.min.js"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(CORE)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys()
    .then((keys) => Promise.all(keys.filter((k) => k.startsWith("smearsense-") && k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

function isolated(res) {
  if (!res || res.status === 0 || res.type === "opaque") return res;
  const h = new Headers(res.headers);
  h.set("Cross-Origin-Embedder-Policy", "require-corp");
  h.set("Cross-Origin-Opener-Policy", "same-origin");
  h.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET" || new URL(req.url).origin !== location.origin) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const hit = await cache.match(req, { ignoreSearch: true });
    if (hit) return isolated(hit);
    try {
      const res = await fetch(req);
      if (res.ok) cache.put(req, res.clone()); // the model, runtime and samples are cached on first use
      return isolated(res);
    } catch (err) {
      const fallback = await cache.match("index.html");
      if (req.mode === "navigate" && fallback) return isolated(fallback);
      throw err;
    }
  })());
});

"use strict";
/* Spotlight Fund service worker: cache the app shell + AI model so repeat
   visits load fast and the diagnosis works offline. Versioned cache. */
const CACHE = "spotlight-fund-v5";
const CORE = [
  "./", "./index.html", "./styles.css?v=5", "./app.js?v=5",
  "./model_meta.json", "./manifest.webmanifest", "./icon.svg", "./og.svg",
  "./model/model.onnx.b64.part01", "./model/model.onnx.b64.part02",
  "./model/model.onnx.b64.part03", "./model/model.onnx.b64.part04",
  "./model/model.onnx.b64.part05", "./model/model.onnx.b64.part06",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE)
      .then((cache) => cache.addAll(CORE))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  const isCDN = url.hostname === "cdn.jsdelivr.net";   // ONNX Runtime script + WASM
  if (url.origin !== self.location.origin && !isCDN) return;
  event.respondWith(
    caches.match(req, { ignoreSearch: false }).then((hit) => {
      const network = fetch(req).then((res) => {
        if (res && (res.ok || res.type === "opaque")) {
          const copy = res.clone();
          caches.open(CACHE).then((cache) => cache.put(req, copy));
        }
        return res;
      }).catch(() => hit);
      // cache-first for speed/offline; refresh in the background
      return hit || network;
    })
  );
});

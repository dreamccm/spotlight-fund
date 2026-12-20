"use strict";
/* Spotlight Fund service worker: cache the app shell + AI model so repeat
   visits load fast and the diagnosis works offline.

   Update strategy (so a new deploy is not stuck behind the cache):
   - Page shell (navigations, index.html, app.js, styles.css, manifest):
     network-first, falling back to cache when offline. A fresh deploy is
     picked up on the next visit, not the one after.
   - Model parts, metadata, icons, CDN runtime: stale-while-revalidate —
     served from cache immediately, refreshed in the background.
   Bump CACHE and the ?v= query in index.html/CORE together on each deploy. */
const CACHE = "spotlight-fund-v13";
const CORE = [
  "./", "./index.html", "./styles.css?v=13", "./app.js?v=13",
  "./model_meta.json", "./manifest.webmanifest", "./icon.svg",
  "./og.png", "./apple-touch-icon.png", "./icon-192.png", "./icon-512.png",
  "./model/model.onnx.b64.part01", "./model/model.onnx.b64.part02",
  "./model/model.onnx.b64.part03", "./model/model.onnx.b64.part04",
  "./model/model.onnx.b64.part05", "./model/model.onnx.b64.part06",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE)
      // Cache each asset independently: one missing file must not
      // block the whole offline install.
      .then((cache) => Promise.allSettled(CORE.map((u) => cache.add(u))))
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

function putInCache(req, res) {
  if (res && res.ok) {
    const copy = res.clone();
    caches.open(CACHE).then((cache) => cache.put(req, copy));
  }
  return res;
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  const isCDN = url.hostname === "cdn.jsdelivr.net";   // ONNX Runtime script + WASM
  if (url.origin !== self.location.origin && !isCDN) return;

  const isShell = req.mode === "navigate" ||
    /\/(index\.html|app\.js|styles\.css|manifest\.webmanifest)$/.test(url.pathname);

  if (isShell && !isCDN) {
    // Network-first: fresh deploys win; cache is the offline fallback.
    event.respondWith(
      fetch(req)
        .then(async (res) => {
          if (res.ok) return putInCache(req, res);
          // HTTP error from the network: prefer the cached shell if we have one.
          const hit = await caches.match(req, { ignoreSearch: true });
          return hit || res;
        })
        .catch(() => caches.match(req, { ignoreSearch: true })
          .then((hit) => hit || caches.match("./index.html")))
    );
    return;
  }

  // Stale-while-revalidate for model/metadata/icons/CDN runtime.
  event.respondWith(
    caches.match(req).then((hit) => {
      const network = fetch(req)
        .then((res) => putInCache(req, res))
        .catch(() => hit);
      return hit || network;
    })
  );
});

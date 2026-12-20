const CACHE_NAME = "luminous-shell-v64";
const RUNTIME_CACHE = "luminous-runtime-v1";

// Start navigation network work while the service worker is activating.
self.addEventListener("activate", event => {
  event.waitUntil(self.registration.navigationPreload?.enable().catch(() => undefined));
});
const APP_FILES = ["./", "./index.html", "./manifest.webmanifest", "./icon.svg", "./local-ai-worker.js"];

self.addEventListener("install", event => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then(cache => cache.addAll(APP_FILES))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(
        keys
          .filter(key => key.startsWith("luminous-shell-") && key !== CACHE_NAME)
          .map(key => caches.delete(key))
      ))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", event => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== "GET") return;

  // Cache the WebLLM JavaScript runtime after its first successful download.
  // Model artifacts are managed separately by WebLLM's browser cache.
  if (url.origin === "https://esm.run") {
    event.respondWith(
      caches.open(RUNTIME_CACHE).then(async cache => {
        const cached = await cache.match(request);
        if (cached) return cached;
        const response = await fetch(request);
        if (response.ok) await cache.put(request, response.clone());
        return response;
      })
    );
    return;
  }
  if (url.origin !== self.location.origin) return;

  if (request.mode === "navigate") {
    // Serve the cached app shell immediately, then refresh it in the background.
    // The versioned shell cache is refreshed on each service-worker deployment.
    const networkPromise = (async () => {
      const preloaded = await event.preloadResponse;
      return preloaded || fetch(request);
    })();
    event.waitUntil(
      networkPromise.then(response => {
        if (!response.ok) return;
        return caches.open(CACHE_NAME).then(cache => cache.put("./index.html", response.clone()));
      }).catch(() => undefined)
    );
    event.respondWith(
      caches.match("./index.html")
        .then(cached => cached || networkPromise)
        .catch(() => caches.match("./"))
    );
    return;
  }

  event.respondWith(
    caches.match(request).then(cached => cached || fetch(request).then(response => {
      if (response.ok) {
        const copy = response.clone();
        caches.open(CACHE_NAME).then(cache => cache.put(request, copy));
      }
      return response;
    }))
  );
});

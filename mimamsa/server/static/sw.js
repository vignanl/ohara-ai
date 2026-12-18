const CACHE = "mimamsa-v1";
const SHELL = ["/", "/app.js", "/manifest.json"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)));
  self.skipWaiting();
});

self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then(keys =>
    Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))
  ));
  self.clients.claim();
});

self.addEventListener("fetch", (e) => {
  // Only cache GET requests for the app shell; pass API calls through
  if (e.request.url.includes("/api/")) return;
  if (e.request.method !== "GET") return;

  e.respondWith(
    caches.match(e.request).then(cached => cached || fetch(e.request))
  );
});

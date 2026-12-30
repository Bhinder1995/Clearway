/* ClearWay Offline PWA Service Worker
 * - Caches the app shell for instant offline launch on highways with no signal.
 * - Caches TensorFlow.js / WASM / COCO-SSD CDN assets once downloaded so
 *   on-device AI hazard detection continues working completely offline.
 */
const SHELL_CACHE = 'clearway-shell-v3';
const AI_CACHE = 'clearway-ai-v1';

const SHELL_ASSETS = [
  './',
  './index.html',
  './styles.css',
  './shaders.js',
  './renderer.js',
  './engine.js',
  './detector.js',
  './app.js',
  './manifest.json'
];

const AI_HOSTS = [
  'cdn.jsdelivr.net',
  'tfhub.dev',
  'storage.googleapis.com'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(SHELL_CACHE)
      .then((cache) => cache.addAll(SHELL_ASSETS))
      .then(() => self.skipWaiting())
      .catch(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((k) => k !== SHELL_CACHE && k !== AI_CACHE)
          .map((k) => caches.delete(k))
      )
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  let url;
  try {
    url = new URL(req.url);
  } catch {
    return;
  }

  // AI / TF.js / WASM / Model CDN assets: cache-first so offline AI works after 1 online load
  if (AI_HOSTS.some((h) => url.hostname.endsWith(h))) {
    event.respondWith(
      caches.open(AI_CACHE).then(async (cache) => {
        const hit = await cache.match(req);
        if (hit) return hit;
        const res = await fetch(req);
        if (res && (res.ok || res.type === 'opaque')) {
          cache.put(req, res.clone()).catch(() => {});
        }
        return res;
      })
    );
    return;
  }

  // Google Fonts: stale-while-revalidate
  if (url.hostname === 'fonts.googleapis.com' || url.hostname === 'fonts.gstatic.com') {
    event.respondWith(
      caches.open(SHELL_CACHE).then(async (cache) => {
        const hit = await cache.match(req);
        const net = fetch(req)
          .then((res) => {
            if (res && res.ok) cache.put(req, res.clone()).catch(() => {});
            return res;
          })
          .catch(() => hit);
        return hit || net;
      })
    );
    return;
  }

  // Same-origin app shell: network-first (gets updates immediately) with offline cache fallback
  if (url.origin === self.location.origin) {
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res && res.ok) {
            const copy = res.clone();
            caches.open(SHELL_CACHE).then((c) => c.put(req, copy)).catch(() => {});
          }
          return res;
        })
        .catch(() => caches.match(req).then((r) => r || caches.match('./index.html')))
    );
  }
});

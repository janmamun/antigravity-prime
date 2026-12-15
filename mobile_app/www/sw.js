/* x.ANTIGRAVITY PRIME V18 — Network-First PWA Service Worker */
const CACHE_NAME = 'vexor-v18-prime-v11';
const STATIC_ASSETS = [
  './',
  './index.html',
  './privacy.html',
  './support.html',
  './styles.css',
  './app.js',
  './assets/lightweight-charts.min.js',
  './manifest.json',
  './assets/icon.svg',
  './assets/icon-192.png',
  './assets/icon-512.png',
  './assets/icon-1024.png'
];

self.addEventListener('install', (event) => {
  self.skipWaiting();
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(STATIC_ASSETS)).catch(() => {})
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return;
  if (url.pathname.includes('/ws/')) return;

  // Network-first strategy for both live API telemetry and fresh app assets,
  // falling back cleanly to cached snapshot if offline.
  event.respondWith(
    fetch(req)
      .then((res) => {
        if (res && res.ok) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, copy)).catch(() => {});
        }
        return res;
      })
      .catch(async () => {
        const cached = await caches.match(req);
        if (cached) return cached;
        if (req.mode === 'navigate') {
          const shell = await caches.match('./index.html');
          if (shell) return shell;
        }
        return new Response(
          JSON.stringify({ offline: true, error: 'Network unavailable — cached telemetry required' }),
          { status: 503, headers: { 'Content-Type': 'application/json' } }
        );
      })
  );
});

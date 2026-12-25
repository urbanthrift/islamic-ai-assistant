const VERSION = 'deenai-v18';
const SHELL = ['./', './index.html', './manifest.webmanifest', './icon-192.png', './icon-512.png'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(VERSION).then(c => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys().then(keys => Promise.all(keys.filter(k => k !== VERSION).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;               // chat POSTs go straight to the network
  const url = new URL(req.url);
  if (url.hostname.endsWith('onrender.com')) return; // never cache the AI backend
  if (url.pathname.endsWith('.mp3')) return;        // skip large audio

  // Pages: network first, fall back to cache when offline
  if (req.mode === 'navigate') {
    e.respondWith(fetch(req).then(r => {
      const copy = r.clone(); caches.open(VERSION).then(c => c.put('./index.html', copy)); return r;
    }).catch(() => caches.match('./index.html')));
    return;
  }

  if (url.pathname.endsWith('/hijri.json') || url.pathname.endsWith('/store.json') || url.pathname.endsWith('/support.json') || url.pathname.endsWith('/sponsors.json')) {
    e.respondWith(fetch(req).then(r => { const c = r.clone(); caches.open(VERSION).then(x => x.put(req, c)); return r; }).catch(() => caches.match(req, { ignoreSearch: true })));
    return;
  }

  // Same-origin files and Quran/prayer API GETs: cache, refresh in background
  const cacheable = url.origin === location.origin || url.hostname === 'api.alquran.cloud' || url.hostname === 'api.aladhan.com';
  if (!cacheable) return;
  e.respondWith(
    caches.match(req).then(hit => {
      const net = fetch(req).then(r => {
        if (r && r.ok) { const copy = r.clone(); caches.open(VERSION).then(c => c.put(req, copy)); }
        return r;
      }).catch(() => hit);
      return hit || net;
    })
  );
});

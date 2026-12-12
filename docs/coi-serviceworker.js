// Zero-dependency COOP/COEP Service Worker (credentialless) for GitHub Pages.
// Enables window.crossOriginIsolated + SharedArrayBuffer for multi-worker WASM without breaking HuggingFace CORS fetches!
'use strict';

if (typeof window === 'undefined') {
  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
  self.addEventListener('fetch', (e) => {
    const req = e.request;
    if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
    if (new URL(req.url).origin !== self.location.origin) return;
    e.respondWith(
      fetch(req).then((resp) => {
        if (!resp || resp.status === 0 || resp.type === 'opaque') return resp;
        const headers = new Headers(resp.headers);
        headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        return new Response(resp.body, {
          status: resp.status,
          statusText: resp.statusText,
          headers,
        });
      }).catch(() => fetch(req))
    );
  });
}

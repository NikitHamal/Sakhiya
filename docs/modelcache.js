/* Persistent on-device model cache: keeps downloaded ONNX models across refreshes
   in Cache Storage, and lets the UI list, remove or clear them. */
(function () {
  const NAME = "sakhiya-models-v2";
  const supported = typeof caches !== "undefined";
  const open = () => caches.open(NAME);

  async function persist() {
    try { if (navigator.storage && navigator.storage.persist) await navigator.storage.persist(); } catch (e) {}
  }
  async function persisted() {
    try { return !!(navigator.storage && navigator.storage.persisted && await navigator.storage.persisted()); } catch (e) { return false; }
  }

  async function evictOlder(c, url) {
    try {   // drop older revisions of the same file (same path, different ?r=)
      const base = typeof location !== "undefined" && location.href ? location.href : "http://local/";
      const u = new URL(url, base);
      for (const req of await c.keys()) { const k = new URL(req.url, base); if (k.origin === u.origin && k.pathname === u.pathname && k.search !== u.search) await c.delete(req); }
    } catch (e) {}
  }

  async function store(c, url, buf, r) {
    try {
      await c.put(url, new Response(buf, { headers: {
        "content-length": String(buf.byteLength),
        "content-type": (r.headers && r.headers.get && r.headers.get("content-type")) || "application/octet-stream"
      } }));
      await evictOlder(c, url);
      persist();
    } catch (e) {}
  }

  // The shared engine requests bare paths. Resolve them against the active config
  // before looking in Cache Storage, using the same key as Sakhiya.warm().
  const revisions = new Map();
  function registerModel(base, rev) {
    if (rev) revisions.set(new URL(base, location.href).href, rev);
  }
  async function readResponse(r, url, onProgress) {
    const cl = r.headers && r.headers.get ? r.headers.get("content-length") : null;
    const total = cl && /^\d+$/.test(cl.trim()) ? Number(cl) : 0;
    const report = (loaded, cached) => {
      if (!onProgress) return;
      try { onProgress({ loaded, total, cached, url }); } catch (_) {}
    };
    if (onProgress && r.body && typeof r.body.getReader === "function") {
      const reader = r.body.getReader();
      const chunks = [];
      let loaded = 0;
      report(0, false);
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.byteLength) {
          chunks.push(value);
          loaded += value.byteLength;
          report(loaded, false);
        }
      }
      const out = new Uint8Array(loaded);
      let offset = 0;
      for (const chunk of chunks) { out.set(chunk, offset); offset += chunk.byteLength; }
      return out.buffer;
    }
    const buf = await r.arrayBuffer();
    if (onProgress) {
      try { onProgress({ loaded: buf.byteLength, total: total || buf.byteLength, cached: false, url }); } catch (_) {}
    }
    return buf;
  }

  function get(url, warming = false, onProgress = null) {
    if (typeof warming === "function") { onProgress = warming; warming = false; }
    else { warming = !!warming; onProgress = typeof onProgress === "function" ? onProgress : null; }
    const key = new URL(url, location.href);
    if (/\/model\.[^/]+$/.test(key.pathname) && !key.search) {
      const rev = revisions.get(new URL('.', key).href);
      if (rev) key.searchParams.set('r', rev);
    }
    const load = async () => {
      let c;
      if (supported) {
        try {
          c = await open();
          const hit = await c.match(key.href);
          if (hit) {
            if (warming) return undefined;
            const buf = await hit.arrayBuffer();
            if (onProgress) {
              try { onProgress({ loaded: buf.byteLength, total: buf.byteLength, cached: true, url: key.href }); } catch (_) {}
            }
            return buf;
          }
        } catch (_) { c = null; }
      }
      const r = await fetch(key.href, warming ? { mode: 'cors', priority: 'low' } : {});
      if (!r.ok) throw new Error('HTTP ' + r.status + ' ' + key.href);
      const buf = await readResponse(r, key.href, warming ? null : onProgress);
      if (c) await store(c, key.href, buf, r);
      return buf;
    };
    // The idle page and the synthesis worker share this lock across contexts.
    return navigator.locks && supported ? navigator.locks.request('sakhiya:' + key.origin + key.pathname, load) : load();
  }
  async function warm(url) {
    try { await get(url, true); } catch (_) {}
  }
  async function list() {                        // [{url: pathname, bytes}]
    if (!supported) return [];
    const c = await open(), out = [];
    for (const req of await c.keys()) {
      const res = await c.match(req);
      let bytes = res ? Number(res.headers.get("content-length")) || 0 : 0;
      if (res && !bytes) { try { bytes = (await res.clone().blob()).size; } catch (e) {} }
      out.push({ url: req.url, bytes });
    }
    return out;
  }

  async function cachedBytes(matcher) {
    const match = typeof matcher === "function"
      ? f => !!matcher(f.url, f)
      : Array.isArray(matcher)
        ? f => matcher.some(p => typeof p === "string" && p.length > 0 && f.url.includes(p))
        : f => f.url.includes(matcher);
    return (await list()).filter(match).reduce((n, f) => n + f.bytes, 0);
  }
  async function remove(url) { if (supported) { const c = await open(); await c.delete(url); } }
  async function clear() { if (supported) await caches.delete(NAME); }

  window.MC = { supported, registerModel, get, warm, list, cachedBytes, remove, clear, persist, persisted };
})();

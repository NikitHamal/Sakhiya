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

  const baseHref = () => (typeof self !== "undefined" && self.SAKHIYA_BASE) || (typeof location !== "undefined" && /^https?:/.test(location.href) ? location.href : "http://local/");

  async function evictOlder(c, url) {
    try {   // drop older revisions of the same file (same path, different ?r=)
      const base = baseHref();
      const u = new URL(url, base);
      for (const req of await c.keys()) { const k = new URL(req.url, base); if (k.pathname === u.pathname && k.search !== u.search) await c.delete(req); }
    } catch (e) {}
  }

  async function store(c, url, buf, r) {
    try {
      await c.put(url, new Response(buf, { headers: {
        "content-length": String(buf.byteLength),
        "content-type": (r.headers && r.headers.get && r.headers.get("content-type")) || "application/octet-stream"
      } }));
      persist();
    } catch (e) {}
  }

  async function get(url) {                       // bytes for url, stored after the first download
    if (!supported) { const r = await fetch(url); if (!r.ok) throw new Error("HTTP " + r.status + " " + url); return r.arrayBuffer(); }
    const c = await open();
    const hit = await c.match(url);
    if (hit) return hit.arrayBuffer();
    const r = await fetch(url);
    if (!r.ok) throw new Error("HTTP " + r.status + " " + url);
    const buf = await r.arrayBuffer();
    await evictOlder(c, url);
    await store(c, url, buf, r);
    return buf;
  }

  async function warm(url) {                      // low-priority prefetch into Cache Storage; silent on errors
    try {
      if (!supported) { await fetch(url, { mode: "cors", priority: "low" }); return; }
      const c = await open();
      if (await c.match(url)) return;
      const r = await fetch(url, { mode: "cors", priority: "low" });
      if (!r.ok) return;
      const buf = await r.arrayBuffer();
      await evictOlder(c, url);
      await store(c, url, buf, r);
    } catch (e) {}
  }

  async function list() {                        // [{url: pathname, bytes}]
    if (!supported) return [];
    const c = await open(), out = [];
    for (const req of await c.keys()) {
      const res = await c.match(req);
      let bytes = res ? Number(res.headers.get("content-length")) || 0 : 0;
      if (res && !bytes) { try { bytes = (await res.clone().blob()).size; } catch (e) {} }
      out.push({ url: new URL(req.url).pathname, bytes });
    }
    return out;
  }

  async function cachedBytes(prefix) { return (await list()).filter(f => f.url.includes(prefix)).reduce((n, f) => n + f.bytes, 0); }
  async function remove(url) {
    if (!supported) return;
    const c = await open();
    const base = baseHref();
    let target = url, targetPath = url;
    try {
      const u = new URL(url, base);
      target = u.href;
      targetPath = u.pathname;
    } catch (e) {}
    try { await c.delete(target, { ignoreSearch: true }); } catch (e) {}
    try {
      for (const req of await c.keys()) {
        if (new URL(req.url, base).pathname === targetPath) await c.delete(req);
      }
    } catch (e) {}
  }
  async function clear() { if (supported) await caches.delete(NAME); }

  window.MC = { supported, get, warm, list, cachedBytes, remove, clear, persist, persisted };
})();

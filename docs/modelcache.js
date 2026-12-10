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

  async function get(url) {                       // bytes for url, stored after the first download
    if (!supported) { const r = await fetch(url); if (!r.ok) throw new Error("HTTP " + r.status + " " + url); return r.arrayBuffer(); }
    const c = await open();
    const hit = await c.match(url);
    if (hit) return hit.arrayBuffer();
    const r = await fetch(url);
    if (!r.ok) throw new Error("HTTP " + r.status + " " + url);
    const buf = await r.arrayBuffer();
    try {   // drop older revisions of the same file (same path, different ?r=)
      const u = new URL(url, location.href);
      for (const req of await c.keys()) { const k = new URL(req.url); if (k.pathname === u.pathname && k.search !== u.search) await c.delete(req); }
    } catch (e) {}
    try {
      await c.put(url, new Response(buf, { headers: {
        "content-length": String(buf.byteLength),
        "content-type": r.headers.get("content-type") || "application/octet-stream"
      } }));
      persist();
    } catch (e) {}
    return buf;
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
  async function remove(url) { if (supported) { const c = await open(); await c.delete(url); } }
  async function clear() { if (supported) await caches.delete(NAME); }

  window.MC = { supported, get, list, cachedBytes, remove, clear, persist, persisted };
})();

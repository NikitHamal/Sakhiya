// Context-aware Roman -> Devanagari front-end: ensemble char transformer + context re-ranker + subword LM
// (~20 MB, lazy-loaded the first time Roman text is typed).
// Falls back to the lexicon/rule converter in g2p.js if the engine cannot load.
(() => {
  let eng = null, state = "idle";
  const listeners = new Set(), progressListeners = new Set();
  SK.onRomanState = f => listeners.add(f);
  SK.onRomanProgress = f => progressListeners.add(f);
  const set = s => { state = s; listeners.forEach(f => { try { f(s); } catch (_) {} }); };
  const emitProgress = p => { progressListeners.forEach(f => { try { f(p); } catch (_) {} }); };
  function engine() {
    if (!eng) eng = (async () => {
      if (!window.ort) throw new Error("onnxruntime-web not ready");
      set("loading"); const root = self.SAKHIYA_BASE || ""; const { Transliterator } = await import(root ? root + "translit/tlm.js" : "./translit/tlm.js");
      const base = root + "translit";
      const files = new Map();
      const reportFile = (n, p) => {
        files.set(n, { loaded: p.loaded || 0, total: p.total || 0 });
        let loaded = 0, total = 0, known = true;
        for (const fp of files.values()) {
          loaded += fp.loaded;
          if (fp.total > 0) total += fp.total;
          else known = false;
        }
        emitProgress({ file: n, loaded, total: known ? total : 0, cached: !!p.cached });
      };
      const loader = async n => {
        const url = base + "/" + n + (n.endsWith(".onnx") ? "?r=kv1" : "");
        const onProgress = p => reportFile(n, p);
        if (window.MC) {
          const buf = await window.MC.get(url, false, onProgress);
          return n.endsWith(".onnx") ? new Uint8Array(buf) : new TextDecoder().decode(buf);
        }
        const r = await fetch(url);
        if (!r.ok) throw new Error("HTTP " + r.status + " " + url);
        if (progressListeners.size && r.body && typeof r.body.getReader === "function") {
          const cl = r.headers && r.headers.get ? r.headers.get("content-length") : null;
          const total = cl && /^\d+$/.test(cl.trim()) ? Number(cl) : 0;
          const reader = r.body.getReader(), chunks = [];
          let loaded = 0;
          onProgress({ loaded: 0, total, cached: false, url });
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            if (value && value.byteLength) {
              chunks.push(value);
              loaded += value.byteLength;
              onProgress({ loaded, total, cached: false, url });
            }
          }
          const out = new Uint8Array(loaded);
          let offset = 0;
          for (const chunk of chunks) { out.set(chunk, offset); offset += chunk.byteLength; }
          return n.endsWith(".onnx") ? out : new TextDecoder().decode(out);
        }
        const buf = await r.arrayBuffer();
        onProgress({ loaded: buf.byteLength, total: buf.byteLength, cached: false, url });
        return n.endsWith(".onnx") ? new Uint8Array(buf) : new TextDecoder().decode(buf);
      };
      const T = await Transliterator.create({ ort: window.ort, base, loader, sessionOptions: { executionProviders: ["wasm"], graphOptimizationLevel: "all" } });
      set("ready"); return T;
    })().catch(e => { console.warn("roman engine unavailable, using lexicon fallback:", e); set("fallback"); eng = null; return null; });
    return eng;
  }
  SK.normalizeAsync = async (text, lang) => {
    if (lang === "sa" && window.SA) return window.SA.iastToDeva(text.normalize("NFC"));
    let t = SK.expand(SK.spellSigns ? SK.spellSigns(text, true) : text);
    if (!/[A-Za-z]/.test(t)) return SK.normalize(t, lang);
    if (lang.startsWith("thr")) t = t.replace(/[A-Za-z][A-Za-z'~]*/g, m => SK.strong(m, lang) ?? m);
    if (SK.englishToDeva && /[A-Za-z]/.test(t)) {
      if (SK.needsEnglish(t)) await SK.loadEnLexicon((self.SAKHIYA_BASE || "") + "data/en_lexicon.v1.bin.gz");
      t = SK.englishToDeva(t);
    }
    if (/[A-Za-z]/.test(t)) {
      const T = await engine();
      if (T) { try { t = await T.transliterate(t, { lang: "ne", mode: "byakaran" }); } catch (e) { console.warn("transliterate failed", e); } }
    }
    return SK.normalize(t, lang);
  };
  SK.romanState = () => state;
})();

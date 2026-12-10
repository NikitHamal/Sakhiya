// Context-aware Roman -> Devanagari front-end: v6_pro char transformer + context re-ranker
// (~14.5 MB, lazy-loaded the first time Roman text is typed).
// Falls back to the lexicon/rule converter in g2p.js if the engine cannot load.
(() => {
  let eng = null, state = "idle";
  const listeners = new Set(); SK.onRomanState = f => listeners.add(f);
  const set = s => { state = s; listeners.forEach(f => f(s)); };
  const PRO_FILES = new Set(["encoder.int8.onnx", "decoder.int8.onnx", "vocab.json", "config.json"]);
  const ACTIVE_FILES = new Set(["v6_pro/encoder.int8.onnx", "v6_pro/decoder.int8.onnx", "v6_pro/vocab.json", "v6_pro/config.json", "ctx.int8.onnx", "ctx_vocab.txt", "lex_ne.tsv", "lex_hi.tsv", "direct_ne.tsv"]);
  async function readRev(base) {
    try {
      const r = await fetch(base + "/v6_pro/config.json", { cache: "no-cache" });
      if (r.ok) { const cfg = await r.json(); return cfg && cfg.translit_rev ? String(cfg.translit_rev) : ""; }
    } catch (e) {}
    return "";
  }
  async function pruneLegacy(base) {
    if (!window.MC || !window.MC.supported) return;
    try {
      const href = self.SAKHIYA_BASE || (typeof location !== "undefined" && /^https?:/.test(location.href) ? location.href : "http://local/");
      const prefix = new URL(base + "/", href).pathname;
      for (const f of await window.MC.list()) {
        if (f.url.startsWith(prefix) && !ACTIVE_FILES.has(f.url.slice(prefix.length))) await window.MC.remove(f.url);
      }
    } catch (e) {}
  }
  function engine() {
    if (!eng) eng = (async () => {
      if (!window.ort) throw new Error("onnxruntime-web not ready");
      set("loading");
      const root = self.SAKHIYA_BASE || "";
      const base = root + "translit";
      const rev = await readRev(base);
      const q = rev ? "?r=" + encodeURIComponent(rev) : "";
      const { Transliterator } = await import((root ? root + "translit/tlm.js" : "./translit/tlm.js") + q);
      const loader = async n => {
        const rel = PRO_FILES.has(n) ? "v6_pro/" + n : n;
        const url = base + "/" + rel + q;
        if (window.MC) {
          const buf = await window.MC.get(url);
          return n.endsWith(".onnx") ? new Uint8Array(buf) : new TextDecoder().decode(buf);
        }
        const r = await fetch(url);
        if (!r.ok) throw new Error("HTTP " + r.status + " " + url);
        return n.endsWith(".onnx") ? new Uint8Array(await r.arrayBuffer()) : await r.text();
      };
      const T = await Transliterator.create({ ort: window.ort, base, loader, sessionOptions: { executionProviders: ["wasm"], graphOptimizationLevel: "all" } });
      await pruneLegacy(base);
      set("ready"); return T;
    })().catch(e => { console.warn("roman engine unavailable, using lexicon fallback:", e); set("fallback"); eng = null; return null; });
    return eng;
  }
  SK.normalizeAsync = async (text, lang) => {
    if (lang === "sa" && window.SA) return window.SA.iastToDeva(text.normalize("NFC"));
    let t = SK.expand(text);
    if (!/[A-Za-z]/.test(t)) return SK.normalize(t, lang);
    if (lang.startsWith("thr")) t = t.replace(/[A-Za-z][A-Za-z'~]*/g, m => SK.strong(m, lang) ?? m);
    if (/[A-Za-z]/.test(t)) {
      const T = await engine();
      if (T) { try { t = await T.transliterate(t, { lang: "ne", mode: "byakaran" }); } catch (e) { console.warn("transliterate failed", e); } }
    }
    return SK.normalize(t, lang);
  };
  SK.romanState = () => state;
})();

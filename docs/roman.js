// Context-aware Roman -> Devanagari front-end: ensemble char transformer + context re-ranker + subword LM
// (~20 MB, lazy-loaded the first time Roman text is typed).
// Falls back to the lexicon/rule converter in g2p.js if the engine cannot load.
(() => {
  let eng = null, engProfile = null, state = "idle";
  const listeners = new Set(); SK.onRomanState = f => listeners.add(f);
  const set = s => { state = s; listeners.forEach(f => f(s)); };
  const activeProfile = () => {
    const p = SK.translitProfile !== undefined ? SK.translitProfile : (typeof self !== "undefined" ? self.SAKHIYA_TRANSLIT_PROFILE : undefined);
    return p === undefined ? "full" : p;
  };
  SK.setTranslitProfile = p => {
    SK.translitProfile = p;
    if (engProfile !== null && engProfile !== p) { eng = null; engProfile = null; state = "idle"; }
  };
  function engine() {
    const profile = activeProfile();
    if (profile === "none" || profile === false) { set("fallback"); return Promise.resolve(null); }
    if (eng && engProfile === profile) return eng;
    engProfile = profile;
    eng = (async () => {
      if (!window.ort) throw new Error("onnxruntime-web not ready");
      set("loading"); const root = self.SAKHIYA_BASE || ""; const { Transliterator } = await import(root ? root + "translit/tlm.js" : "./translit/tlm.js");
      const base = root + "translit";
      const loader = async n => {
        const url = base + "/" + n;
        if (window.MC) {
          const buf = await window.MC.get(url);
          return n.endsWith(".onnx") ? new Uint8Array(buf) : new TextDecoder().decode(buf);
        }
        const r = await fetch(url);
        if (!r.ok) throw new Error("HTTP " + r.status + " " + url);
        return n.endsWith(".onnx") ? new Uint8Array(await r.arrayBuffer()) : await r.text();
      };
      const T = await Transliterator.create({ ort: window.ort, base, loader, profile, sessionOptions: { executionProviders: ["wasm"], graphOptimizationLevel: "all" } });
      set("ready"); return T;
    })().catch(e => { console.warn("roman engine unavailable, using lexicon fallback:", e); set("fallback"); eng = null; engProfile = null; return null; });
    return eng;
  }
  SK.normalizeAsync = async (text, lang) => {
    if (lang === "sa" && window.SA) return window.SA.iastToDeva(text.normalize("NFC"));
    let t = SK.expand(text);
    if (!/[A-Za-z]/.test(t)) return SK.normalize(t, lang);
    if (lang && lang.startsWith("thr")) {
      if (SK.loadTharu) await SK.loadTharu();
      t = t.replace(/[A-Za-z][A-Za-z'~]*/g, m => SK.strong(m, lang) ?? m);
    }
    if (/[A-Za-z]/.test(t)) {
      const T = await engine();
      let failed = !T;
      if (T) {
        try { t = await T.transliterate(t, { lang: "ne", mode: "byakaran" }); }
        catch (e) { console.warn("transliterate failed", e); failed = true; }
      }
      if (failed && SK.loadRoman) await SK.loadRoman();
    }
    return SK.normalize(t, lang);
  };
  SK.romanState = () => state;
})();

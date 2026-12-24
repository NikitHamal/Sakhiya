/* Sakhiya Studio. UI only: synthesis runs in a Web Worker through sakhiya.js. */
const $ = s => document.querySelector(s), el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h !== undefined) e.innerHTML = h; return e; };
const st = { tier: "sakhiya-laya" };
const lastTierByLang = { ne: "sakhiya-laya", en: "sakhiya-laya-en" };
const DEVA_RE = /[\u0900-\u097F]/;
const EN_TOKEN_RE = /[A-Za-z0-9]/;
let TIERS = [], voice = null, voiceTier = null, loading = null, playback = null, speakGen = 0, studioResetHook = null;
const PRESETS = [
["Greeting", "नमस्ते! म सखिया हुँ। आज तपाईंको दिन कस्तो बित्यो? आफ्नो मनपर्ने कथा यहाँ लेख्नुहोस् र मेरो आवाजमा सुन्नुहोस्।", "ne"],
["Romanized Nepali", "namaste, tapai lai kasto chha? ma aaja ghar jadai chhu.", "ne"],
["समाचार · बुलेटिन","नमस्ते सबैजनालाई। म सखिया तपाईंको समाचार वाचक। आजको विशेष प्राविधिक बुलेटिनमा हामी विश्वभर भइरहेका कृत्रिम बुद्धिमत्ता अर्थात एआईका नवीनतम उपलब्धिहरू, नेपाली प्रविधि क्षेत्रको तीव्र विकास र मोबाइल एप्लिकेसन निर्माणमा आएका नयाँ परिवर्तनहरूबारे विस्तृत चर्चा गर्नेछौँ। प्रविधिको दुनियाँ हरेक दिन नयाँ मोड लिइरहेको छ र त्यसको प्रत्यक्ष प्रभाव हाम्रो दैनिक जीवन, शिक्षा र व्यवसायमा पर्न थालेको छ।","ne"],
["समाचार · एआई","दोस्रो समाचार नयाँ पुस्ताका एआई मोडेलहरू बारे छ। गुगलले जेमिनाई फोर नियोन नाम गरेको अत्यन्तै छरितो र शक्तिशाली नयाँ एआई मोडेल सार्वजनिक गरेको छ। जटिल तर्क गर्न लामो कोड लेख्न र धेरै चरण भएका अनुसन्धानात्मक कामहरू छिटो सम्पन्न गर्न यो मोडेल विशेष रूपमा तयार पारिएको बताइएको छ। यस्तै ओपन एआईले पनि जीपीटी सिक्स पोइन्ट टु नाम गरेका नयाँ संस्करणहरू ल्याउँदै प्रयोगकर्ताको तर्फबाट सुरक्षित रूपमा अनलाइन किनमेल गर्न मिल्ने च्याटजिपिटी वालेट सुविधा सुरु गर्ने घोषणा गरेको छ।","ne"],
["समाचार · सेयर बजार","पहिलो समाचार कृत्रिम बुद्धिमत्ता बृहत र विश्व सेयर बजारसँग सम्बन्धित छ। प्रसिद्ध एआई अनुसन्धान कम्पनी एन्थ्रोपिकको सेयर बजारमा कारोबार खुलेको पहिलो दिनमै १७ प्रतिशतले उल्लेखनीय वृद्धि भएको छ। तर लगानीकर्ताहरूको नाफा सुरक्षित गर्ने होडबाजीका कारण अर्को दिन करिब १४ प्रतिशतले गिरावट आयो जसले गर्दा अन्य प्रमुख प्रविधि कम्पनीहरूको सेयर मूल्यमा समेत ठूलो उतारचढाव देखिएको छ। विश्लेषकहरूका अनुसार एआई पूर्वाधारमा भइरहेको अर्बौँ डलरको लगानीले आगामी त्रैमासिकमा बजारलाई थप संवेदनशील बनाउने निश्चित छ।","ne"],
["समाचार · जलविद्युत","नेपाल विद्युत प्राधिकरणले आगामी वर्षायाममा थप चार सय पचास मेगावाट स्वच्छ जलविद्युत ऊर्जा छिमेकी मुलुकहरूमा निर्यात गर्ने महत्त्वाकांक्षी योजना सार्वजनिक गरेको छ।","ne"],
["समाचार · बैंकिङ","नेपाल राष्ट्र बैंकका अनुसार पछिल्लो एक वर्षमा मोबाइल बैंकिङ र क्यूआर कोडमार्फत हुने डिजिटल कारोबारमा उल्लेखनीय वृद्धि भएसँगै साइबर सुरक्षामा विशेष सतर्कता अपनाइएको छ।","ne"],
["समाचार · मौसम","पश्चिमी वायुको सामान्य प्रभावका कारण आज काठमाडौँ उपत्यका लगायत पहाडी भूभागमा मौसम आंशिक बदली रहे पनि आन्तरिक तथा अन्तर्राष्ट्रिय हवाई उडानहरू नियमित रूपमा सञ्चालन भइरहेका छन्।","ne"],
["English · Greeting","Hello! I'm Sakhiya Laya, a compact English voice running right in your browser. Type any sentence here and press Speak to hear it.","en"],
["English · Demo","On-device speech synthesis doesn't need a server. In 2026, a 5.2 megabyte model can speak naturally right on your laptop or phone!","en"]];
// Multipliers on each model's recommended delivery (1.00 = recommended).
const SLIDERS = [["speed", "Speed", .7, 1.5, .01, 1, "×"], ["pause", "Pauses", .3, 2.5, .01, 1, "×"], ["expression", "Expressiveness", .5, 1.8, .01, 1, "×"], ["pitch", "Pitch", -.6, .6, .01, 0, ""], ["energy", "Loudness", .6, 1.5, .01, 1, "×"]];
const put = (id, t) => { const e = $(id), n = e.lastElementChild; if (n) n.textContent = t; e.hidden = !t; };
const fmtSize = b => b < 1e6 ? Math.round(b / 1000) + " KB" : (b / 1e6).toFixed(b < 1e8 ? 1 : 0) + " MB";
const fmtParams = n => n >= 995e3 ? (n / 1e6).toFixed(n < 1e6 ? 2 : 1) + " M" : Math.round(n / 1e3) + " K";
const fmtBytes = b => b < 1024 ? b + " B" : b < 1048576 ? (b / 1024).toFixed(0) + " KB" : (b / 1048576).toFixed(1) + " MB";
const ALL_CONTROLS = SLIDERS.map(([k]) => k);
const tier = () => TIERS.find(t => t.id === st.tier) || TIERS[0];
const supportedControls = () => {
  const t = tier();
  return Array.isArray(t?.supported_controls) ? new Set(t.supported_controls) : new Set(ALL_CONTROLS);
};
const controlHintText = supported => {
  const missing = SLIDERS.filter(([k]) => !supported.has(k));
  if (!missing.length) return "";
  const missKeys = new Set(missing.map(([k]) => k));
  const parts = [];
  if (missKeys.has("expression")) parts.push("Expressiveness works on Sakhiya Laya and Sakhiya 2.");
  if (missKeys.has("pitch")) parts.push("Pitch works on Sakhiya 2.");
  const other = missing.filter(([k]) => k !== "expression" && k !== "pitch").map(([, label]) => label);
  if (other.length) parts.push(`${other.join(", ")} not supported on ${tier()?.label || "this model"}.`);
  return parts.join(" ");
};
function syncControlCapabilities() {
  const supported = supportedControls();
  const hint = $("#controlHint");
  const hintText = controlHintText(supported);
  if (hint) {
    hint.textContent = hintText;
    hint.hidden = !hintText;
  }
  SLIDERS.forEach(([k, , , , , , u]) => {
    const r = $("#r_" + k), v = $("#v_" + k);
    if (!r || !v) return;
    const on = supported.has(k);
    r.disabled = !on;
    if (!on && hintText) r.setAttribute("aria-describedby", "controlHint");
    else r.removeAttribute("aria-describedby");
    const row = r.closest(".slider-row");
    if (row) row.classList.toggle("is-disabled", !on);
    v.textContent = on ? (+r.value).toFixed(2) + u : "Not supported";
  });
}
const sliderValues = () => {
  const supported = supportedControls(), v = {};
  SLIDERS.forEach(([k]) => { if (supported.has(k)) v[k] = +$("#r_" + k).value; });
  return v;
};
const resetSliders = () => {
  const supported = supportedControls();
  SLIDERS.forEach(([k, , , , , d, u]) => {
    const r = $("#r_" + k);
    if (!supported.has(k)) { $("#v_" + k).textContent = "Not supported"; return; }
    r.value = d;
    $("#v_" + k).textContent = (+r.value).toFixed(2) + u;
  });
};

/* ---- models kept on this device ---- */
const tierPrefixes = t => {
  const out = [];
  if (window.Sakhiya && typeof Sakhiya.resolveModelUrls === "function") {
    const base = typeof location !== "undefined" && location.href ? new URL("./", location.href).href : Sakhiya.base;
    for (const u of Sakhiya.resolveModelUrls(base, t.id)) {
      if (u && !out.includes(u)) out.push(u);
    }
  }
  const local = "/" + t.dir.replace(/\/$/, "") + "/";
  if (!out.includes(local)) out.push(local);
  return out;
};
const tierForUrl = url => TIERS.find(x => tierPrefixes(x).some(p => url.includes(p))) || null;
async function renderStorage() {
  const box = $("#storage"), tot = $("#storageTotal"); if (!box) return;
  if (!window.MC || !MC.supported) { box.innerHTML = '<p class="muted">This browser cannot keep models between visits.</p>'; tot.textContent = ""; return; }
  const files = await MC.list(), groups = new Map();
  for (const f of files) {
    const t = tierForUrl(f.url), key = t ? t.id : "other", g = groups.get(key) || { label: t ? t.label : "Other files", bytes: 0, files: [] };
    g.bytes += f.bytes; g.files.push(f.url); groups.set(key, g);
  }
  const total = files.reduce((n, f) => n + f.bytes, 0);
  tot.textContent = total ? fmtBytes(total) : "";
  if (!groups.size) { box.innerHTML = '<p class="muted">Nothing stored yet. A model is kept after its first use.</p>'; return; }
  box.innerHTML = "";
  for (const g of groups.values()) {
    const row = el("div", "row", `<span class="ms i-memory" aria-hidden="true"></span><span class="tx"><b>${g.label}</b><small>${fmtBytes(g.bytes)}</small></span><button class="icon-bt" aria-label="Remove ${g.label}"><span class="ms i-delete" aria-hidden="true"></span></button>`);
    row.querySelector("button").onclick = async () => { for (const u of g.files) await MC.remove(u); renderStorage(); };
    box.appendChild(row);
  }
}

function lastTierForLang(lang) {
  const want = lang === "en" ? "en" : "ne";
  const remembered = lastTierByLang[want];
  if (remembered && TIERS.some(t => t.id === remembered && (t.lang || "ne") === want)) return remembered;
  const fallbackId = want === "en" ? "sakhiya-laya-en" : "sakhiya-laya";
  if (TIERS.some(t => t.id === fallbackId)) return fallbackId;
  const firstMatch = TIERS.find(t => (t.lang || "ne") === want);
  return firstMatch ? firstMatch.id : (TIERS[0] ? TIERS[0].id : fallbackId);
}

function updateLangNotice(forceNoEnglish = false) {
  const notice = $("#langNotice"), noticeTx = $("#langNoticeText"), ta = $("#text");
  if (!notice || !ta) return;
  const t = tier();
  const lang = (t && t.lang) || "ne";
  const cur = ta.value.trim();
  const hasDeva = DEVA_RE.test(cur);
  const noEnTokens = cur.length > 0 && !EN_TOKEN_RE.test(cur);
  if (lang === "en" && (hasDeva || (forceNoEnglish && noEnTokens))) {
    if (noticeTx) {
      const label = (t && t.label) || "Sakhiya Laya EN";
      noticeTx.textContent = hasDeva
        ? `${label} speaks English text. Your Nepali draft is preserved.`
        : `${label} speaks English text. Switch to a Nepali voice or enter English text.`;
    }
    notice.hidden = false;
  } else {
    notice.hidden = true;
  }
}

function syncTierLang(t, opts = {}) {
  const ta = $("#text");
  if (!ta || !t) return;
  const lang = t.lang || "ne";
  lastTierByLang[lang] = t.id;
  ta.lang = lang;
  ta.placeholder = lang === "en" ? "Type or paste English text here…" : "यहाँ नेपाली लेख्नुहोस्…";
  if (!opts.preserveText) {
    const cur = ta.value.trim();
    const isNePreset = PRESETS.some(p => p[2] !== "en" && p[1].trim() === cur);
    const isEnPreset = PRESETS.some(p => p[2] === "en" && p[1].trim() === cur);
    if (lang === "en" && (!cur || isNePreset)) {
      const enSample = PRESETS.find(p => p[2] === "en");
      if (enSample) { ta.value = enSample[1]; ta.dispatchEvent(new Event("input")); }
    } else if (lang !== "en" && (!cur || isEnPreset)) {
      ta.value = PRESETS[0][1];
      ta.dispatchEvent(new Event("input"));
    }
  }
  updateLangNotice();
}

function selectTier(id, opts = {}) {
  const t = TIERS.find(x => x.id === id);
  if (!t) return null;
  resetStudio();
  st.tier = t.id;
  const box = $("#tiers");
  if (box) {
    [...box.children].forEach(c => c.setAttribute("aria-checked", String(c.dataset.id === t.id)));
  }
  put("#mdl", voiceTier === t.id ? t.label + " ready" : "Ready to load " + t.label);
  syncControlCapabilities();
  syncTierLang(t, opts);
  return t;
}

/* ---- model picker and model list ---- */
function renderTiers() {
  const box = $("#tiers"); box.innerHTML = "";
  TIERS.forEach(t => {
    const b = el("button", "tier", `<span class="radio"></span><span class="tx"><b>${t.label}</b><small>${fmtSize(t.int8_bytes)}</small></span>`);
    b.dataset.id = t.id; b.type = "button"; b.setAttribute("role", "radio"); b.setAttribute("aria-checked", String(st.tier === t.id));
    b.onclick = () => selectTier(t.id);
    box.appendChild(b);
  });
  syncControlCapabilities();
  const list = $("#modelList"); if (!list) return; list.innerHTML = "";
  TIERS.forEach(t => {
    const gguf = t.artifacts && t.artifacts.gguf_file;
    const parts = (t.artifacts && Array.isArray(t.artifacts.parts)) ? t.artifacts.parts : [];
    const listId = `onnx-${t.id}`;
    const dlAction = gguf
      ? `<a class="btn text" href="${t.dir}${gguf}" download="${t.id}.gguf"><span class="ms i-download" aria-hidden="true"></span>Save GGUF</a>`
      : `<button type="button" class="btn text onnx-toggle" aria-expanded="false" aria-controls="${listId}"><span class="ms i-download" aria-hidden="true"></span>Save ONNX (${parts.length} files)<span class="ms i-expand_more" aria-hidden="true"></span></button>`;
    const onnxFiles = !gguf && parts.length
      ? `<div class="onnx-files" id="${listId}" hidden>${[...parts, "config.json"].map(f =>
          `<a class="onnx-file" href="${t.dir}${f}" download="${f}"><code>${f}</code><span class="ms i-download" aria-hidden="true"></span></a>`
        ).join("")}</div>`
      : "";
    const c = el("div", "card", `<div class="card-h"><span class="ms i-memory" aria-hidden="true"></span><h2>${t.label}</h2><span class="count">${fmtSize(t.int8_bytes)}</span></div>
      <p>${t.desc}</p><p class="muted">${fmtParams(t.params)} parameters · 24 kHz · runs on CPU in the browser</p>
      <div class="actions"><button type="button" class="btn tonal" data-try="${t.id}"><span class="ms i-play_arrow" aria-hidden="true"></span>Try it</button><span class="grow"></span>${dlAction}</div>${onnxFiles}`);
    c.querySelector("[data-try]").onclick = () => { selectTier(t.id); renderStorage(); location.hash = "#studio"; };
    const toggle = c.querySelector(".onnx-toggle");
    if (toggle) {
      const panel = c.querySelector(".onnx-files");
      toggle.onclick = () => {
        const open = toggle.getAttribute("aria-expanded") === "true";
        toggle.setAttribute("aria-expanded", String(!open));
        panel.hidden = open;
      };
    }
    list.appendChild(c);
  });
}

/* ---- loading and speaking ---- */
function status(t) { put("#mdl", t); }
async function getVoice(opts = {}) {
  const t = tier();
  if (voice && voiceTier === t.id) return voice;
  if (loading && loading.id === t.id) return loading.p;
  stopPlayback();
  const reqGen = opts && typeof opts.gen === "number" ? opts.gen : null;
  const allowGoLabel = !opts || opts.updateGo !== false;
  const isCurrentTier = () => st.tier === t.id;
  const canUpdateGo = () => allowGoLabel && isCurrentTier() && (reqGen === null || (reqGen === speakGen && $("#go").classList.contains("busy")));
  const cached = window.MC && MC.supported ? await MC.cachedBytes(tierPrefixes(t)) : 0;
  if (isCurrentTier()) {
    status(cached ? t.label + " · loading from this device…" : "downloading " + fmtSize(t.int8_bytes) + "…");
    if (canUpdateGo()) $("#golbl").textContent = cached ? "Loading model…" : "Downloading model…";
  }
  const onStatus = (s, d) => {
    if (!isCurrentTier()) return;
    if (s === "runtime") {
      status("starting engine…");
    } else if (s === "model") {
      const initializing = d && (
        d.phase === "initializing"
        || (!d.phase && (d.cached || (d.total > 0 && d.loaded >= d.total)))
        || (d.cached && (!d.parts || d.part >= d.parts))
      );
      if (initializing) {
        status(`${t.label} · initializing…`);
        if (canUpdateGo()) $("#golbl").textContent = "Loading model…";
      } else if (d && d.loaded > 0) {
        if (d.total > 0) {
          status(`${t.label} · ${fmtSize(d.loaded)} / ${fmtSize(d.total)}`);
        } else {
          status(`${t.label} · downloading ${fmtSize(d.loaded)}…`);
        }
      } else {
        status(cached ? `${t.label} · loading from this device…` : `downloading ${t.label} (${fmtSize(t.int8_bytes)})…`);
      }
    } else if (s === "roman" && d) {
      if (d.state === "loading") {
        if (d.loaded > 0 && d.total > 0 && d.loaded <= d.total) {
          status(`Roman transliterator · ${fmtSize(d.loaded)} / ${fmtSize(d.total)}`);
        } else if (d.loaded > 0) {
          status(`Roman transliterator · ${fmtSize(d.loaded)}…`);
        } else {
          status("loading Roman transliterator…");
        }
      } else if (d.state === "ready") {
        status(`${t.label} · ready · Roman ready`);
        renderStorage();
      } else if (d.state === "fallback") {
        status(`${t.label} · ready · Roman lexicon fallback`);
      }
    }
  };
  const canSwitch = voice && !voice._disposed && typeof voice.switchModel === "function";
  if (canSwitch) voiceTier = null;
  const req = canSwitch
    ? voice.switchModel({ model: t.id, expectedBytes: t.int8_bytes, onStatus })
    : Sakhiya.load({ model: t.id, base: new URL("./", location.href).href, expectedBytes: t.int8_bytes, onStatus });
  const p = req
    .then(v => {
      if (!loading || loading.p === p) {
        voice = v;
        voiceTier = t.id;
        loading = null;
        if (isCurrentTier()) {
          status(`${t.label} · ready` + (v.info && v.info.loadMs ? ` · ${(v.info.loadMs / 1000).toFixed(1)} s` : ""));
        }
      } else if (!canSwitch && v !== voice && typeof v.dispose === "function") {
        v.dispose();
      }
      renderStorage();
      return v;
    }, e => {
      if (!loading || loading.p === p) { voiceTier = null; loading = null; }
      throw e;
    });
  loading = { id: t.id, p };
  return p;
}
function isPlaybackActive(pb) { return !!(pb && (pb.active || pb.playing)); }
function setBusy(on, label) {
  const b = $("#go");
  b.classList.toggle("busy", on);
  $("#golbl").textContent = label;
  b.setAttribute("aria-label", on ? `${label} (click to cancel)` : label);
  if (on) b.title = "Click or press Ctrl+Enter to cancel";
  else b.removeAttribute("title");
}
function stopPlayback() { if (playback) { playback.stop(); playback = null; } }
function cancelPendingSpeak() {
  speakGen++;
  stopPlayback();
  setBusy(false, "Speak");
  const icon = $("#go .ms");
  if (icon) icon.className = "ms i-play_arrow";
}
function resetStudio() {
  cancelPendingSpeak();
  const dl = $("#dl");
  if (dl) { dl.hidden = true; dl.removeAttribute("href"); }
  const player = $("#player");
  if (player) player.hidden = true;
  const preview = $("#devaPreview");
  if (preview) {
    preview.hidden = true;
    const pt = $("#devaPreviewText");
    if (pt) { pt.textContent = ""; pt.removeAttribute("title"); }
  }
  if (typeof studioResetHook === "function") studioResetHook();
}
async function speak() {
  if (isPlaybackActive(playback) || $("#go").classList.contains("busy")) {
    cancelPendingSpeak();
    return null;
  }
  const text = $("#text").value.trim(); if (!text) { $("#msg").textContent = "Type or paste some text first."; return null; }
  const activeLang = (tier() && tier().lang) || "ne";
  if (activeLang === "en" && !EN_TOKEN_RE.test(text)) {
    $("#msg").textContent = "";
    updateLangNotice(true);
    return null;
  }
  const gen = ++speakGen, reqTier = st.tier;
  $("#msg").textContent = ""; $("#dl").hidden = true; setBusy(true, "Starting…");
  const icon = $("#go .ms");
  if (icon) icon.className = "ms i-stop";
  try {
    const v = await getVoice({ gen });
    if (gen !== speakGen || st.tier !== reqTier) return null;
    const t0 = performance.now(), opts = Object.assign({ lang: activeLang }, sliderValues());
    const pb = playback = v.play(text, opts);
    pb.on("start", () => {
      if (gen !== speakGen || st.tier !== reqTier) return;
      setBusy(false, "Stop");
      $("#go .ms").className = "ms i-stop";
      put("#rtf", "first audio in " + ((performance.now() - t0) / 1000).toFixed(1) + " s");
      $("#dl").hidden = false;
    });
    pb.on("chunk", e => {
      if (gen !== speakGen || st.tier !== reqTier) return;
      $("#msg").textContent = e.total > 1 ? `Sentence ${e.index + 1} of ${e.total} ready` : "";
    });
    pb.on("end", () => {
      if (playback === pb) playback = null;
      if (gen !== speakGen) return;
      setBusy(false, "Speak");
      $("#go .ms").className = "ms i-play_arrow";
      $("#msg").textContent = "";
    });
    pb.on("error", e => {
      if (playback === pb) playback = null;
      if (gen !== speakGen) return;
      if (activeLang === "en" && e && /speaks English text/i.test(String(e.message || ""))) {
        $("#msg").textContent = "";
        updateLangNotice(true);
      } else {
        $("#msg").textContent = "Error: " + e.message;
      }
      setBusy(false, "Speak"); $("#go .ms").className = "ms i-play_arrow";
    });
    return pb;
  } catch (e) {
    if (gen !== speakGen || st.tier !== reqTier) return null;
    if (activeLang === "en" && e && /speaks English text/i.test(String(e.message || ""))) {
      $("#msg").textContent = "";
      updateLangNotice(true);
    } else {
      $("#msg").textContent = "Error: " + e.message;
    }
    console.error(e); setBusy(false, "Speak"); $("#go .ms").className = "ms i-play_arrow";
    return null;
  }
}
async function download() {   // full-length WAV, rendered in the worker
  const a = $("#dl"); if (a.dataset.busy) return;
  const text = $("#text").value.trim();
  if (!text) { $("#msg").textContent = "Type or paste some text first."; return; }
  const activeLang = (tier() && tier().lang) || "ne";
  if (activeLang === "en" && !EN_TOKEN_RE.test(text)) { updateLangNotice(true); return; }
  a.dataset.busy = "1"; const lab = a.lastChild; const old = lab.textContent; lab.textContent = "Preparing…";
  try { const v = await getVoice({ updateGo: false }), r = await v.speak($("#text").value, Object.assign({ lang: activeLang }, sliderValues())); const u = r.url(), l = document.createElement("a"); l.href = u; l.download = "sakhiya.wav"; document.body.appendChild(l); l.click(); l.remove(); setTimeout(() => URL.revokeObjectURL(u), 20000); }
  catch (e) { $("#msg").textContent = "Error: " + e.message; }
  finally { lab.textContent = old; delete a.dataset.busy; }
}

function init() {
  const ta = $("#text"), count = () => $("#count").textContent = ta.value.length;
  ta.value = PRESETS[0][1]; count(); ta.oninput = count;
  const examples = $('.examples');
  const replaceText = text => {
    resetStudio();
    ta.value = text;
    ta.dispatchEvent(new Event('input'));
    examples.open = false;
    ta.focus();
  };
  const P = $('#presets');
  PRESETS.forEach(([name, text, presetLang]) => {
    const button = el('button', 'chip', name);
    button.onclick = () => {
      const targetLang = presetLang === 'en' ? 'en' : 'ne';
      const curTier = tier();
      if (curTier && (curTier.lang || 'ne') !== targetLang) {
        selectTier(lastTierForLang(targetLang), { preserveText: true });
      }
      replaceText(text);
    };
    P.appendChild(button);
  });
  const switchNeBtn = $('#switchNeVoice');
  if (switchNeBtn) {
    switchNeBtn.onclick = () => {
      $('#msg').textContent = '';
      selectTier(lastTierForLang('ne'), { preserveText: true });
      ta.focus();
    };
  }
  const tryEnBtn = $('#tryEnExample');
  if (tryEnBtn) {
    tryEnBtn.onclick = () => {
      const enSample = PRESETS.find(p => p[2] === 'en');
      if (enSample) {
        $('#msg').textContent = '';
        replaceText(enSample[1]);
      }
    };
  }
  document.addEventListener('click', e => {
    if (!examples.contains(e.target)) examples.open = false;
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && examples.open) {
      examples.open = false;
      examples.querySelector('summary').focus();
    }
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && $('#studio').classList.contains('on')) {
      e.preventDefault();
      $('#go').click();
    }
  });
  ta.addEventListener('input', () => { $('#msg').textContent = ''; updateLangNotice(); });
  $('#clearText').onclick = () => replaceText('');
  $('#tiers').onkeydown = e => {
    const step = { ArrowDown: 1, ArrowUp: -1, ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const choices = [...e.currentTarget.children];
    const next = choices[(choices.indexOf(e.target) + step + choices.length) % choices.length];
    next.focus();
    next.click();
  };
  SLIDERS.forEach(([k, n, lo, hi, step, def, u]) => { const w = el("div", "slider-row", `<label for="r_${k}">${n}<b id="v_${k}">${def}${u}</b></label><input type="range" id="r_${k}" min="${lo}" max="${hi}" step="${step}" value="${def}">`); $(k === "speed" || k === "pause" ? "#primarySliders" : "#sliders").appendChild(w); w.querySelector("input").oninput = e => $("#v_" + k).textContent = (+e.target.value).toFixed(2) + u; });
  $("#reset").onclick = resetSliders; resetSliders();
  $("#go").onclick = speak; $("#dl").onclick = e => { e.preventDefault(); download(); };
  $("#clearModels").onclick = async () => { if (window.MC) { await MC.clear(); renderStorage(); } };
  fetch("tiers.json").then(r => r.json()).then(j => {
    const canonical = j.manifest_v1 && Array.isArray(j.manifest_v1.models) ? j.manifest_v1.models : null;
    if (canonical) {
      if (j.manifest_v1.default_model) st.tier = j.manifest_v1.default_model;
      TIERS = canonical.map(m => ({
        id: m.id,
        label: m.label,
        dir: m.dir,
        lang: (m.voices && m.voices[0] && m.voices[0].language) || "ne",
        desc: m.desc,
        params: m.artifacts?.params ?? 0,
        int8_bytes: m.size?.bytes ?? m.size?.int8_bytes ?? 0,
        supported_controls: m.supported_controls,
        artifacts: m.artifacts || { gguf_file: null, parts: null }
      }));
    } else {
      TIERS = (j.tiers || []).map(t => ({
        ...t,
        artifacts: { gguf_file: t.gguf_file ?? null, parts: t.parts ?? null }
      }));
    }
    renderTiers(); renderStorage(); Sakhiya.warm(st.tier);
  }).catch(() => { $("#msg").textContent = "Could not load the model list."; });
}
init();

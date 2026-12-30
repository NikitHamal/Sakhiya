/* Sakhiya Studio. UI only: synthesis runs in a Web Worker through sakhiya.js. */
const $ = s => document.querySelector(s), el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h !== undefined) e.innerHTML = h; return e; };
const st = { tier: "sakhiya-laya" };
const lastTierByLang = { ne: "sakhiya-laya", en: "sakhiya-laya-en", "ne-en": "sakhiya-laya-bi" };
const DEVA_RE = /[\u0900-\u097F]/;
const EN_TOKEN_RE = /[A-Za-z0-9]/;
const DRAFT_STORAGE_KEY = "sakhiya-studio-draft-v1";
const FAVORITES_STORAGE_KEY = "sakhiya-voice-favorites-v1";
const DRAFT_SAVE_DEBOUNCE_MS = 200;
const MAX_IMPORT_BYTES = 1024 * 1024;
const ALLOWED_IMPORT_EXT_RE = /\.(txt|md|markdown)$/i;
const MARKDOWN_IMPORT_EXT_RE = /\.(md|markdown)$/i;
const IMPORT_UNSUPPORTED_MSG = "Only UTF-8 .txt and .md files up to 1 MB are supported.";
const BREAK_TAG_RE = /<break\s+time\s*=\s*(?:"\s*(?:\d+(?:\.\d+)?|\.\d+)\s*(?:ms|s)\s*"|'\s*(?:\d+(?:\.\d+)?|\.\d+)\s*(?:ms|s)\s*')\s*\/>/gi;
const VOICE_TAG_RE = /\[voice\s*:\s*([^\]]+)\]/gi;
const VOICE_TAG_LEAD_RE = /^\s*\[voice\s*:\s*([^\]]+)\]/i;
const stripBreakTags = s => String(s || "").replace(BREAK_TAG_RE, "").replace(VOICE_TAG_RE, "");
const hasVoiceTag = s => { VOICE_TAG_RE.lastIndex = 0; return VOICE_TAG_RE.test(String(s || "")); };
const MODEL_ALIASES = {
  v2b: "sakhiya-2",
  "micro-am2": "sakhiya-2-lite",
  nano: "sakhiya-2-nano",
  femto: "sakhiya-2-femto",
  "sakhiya-studio-mini": "sakhiya-laya"
};
function resolveVoiceTagId(rawId) {
  const key = String(rawId || "").trim().toLowerCase();
  if (!key) return null;
  if (MODEL_ALIASES[key]) return MODEL_ALIASES[key];
  const models = (typeof window !== "undefined" && window.Sakhiya && window.Sakhiya.models) ? window.Sakhiya.models : null;
  if (models && models[key]) return key;
  if (Array.isArray(TIERS) && TIERS.some(t => t.id === key)) return key;
  return null;
}
function validVoiceTagIds() {
  if (Array.isArray(TIERS) && TIERS.length) return TIERS.map(t => t.id);
  const models = (typeof window !== "undefined" && window.Sakhiya && window.Sakhiya.models) ? window.Sakhiya.models : null;
  if (models) return Object.keys(models).filter(id => !MODEL_ALIASES[id]);
  return ["sakhiya-laya", "sakhiya-laya-v2", "sakhiya-laya-en", "sakhiya-laya-bi", "sakhiya-2-lite", "sakhiya-2-lite-bi", "sakhiya-2", "sakhiya-2-nano", "sakhiya-2-femto"];
}
function validateVoiceTags(text) {
  const src = String(text || "");
  if (!hasVoiceTag(src)) return { ok: true, invalid: [], models: [] };
  const invalid = [], invalidSeen = new Set();
  const models = [], modelSeen = new Set();
  VOICE_TAG_RE.lastIndex = 0;
  let m;
  while ((m = VOICE_TAG_RE.exec(src)) !== null) {
    const raw = String(m[1] || "").trim();
    const resolved = resolveVoiceTagId(raw);
    if (!resolved) {
      const k = raw.toLowerCase();
      if (!invalidSeen.has(k)) { invalidSeen.add(k); invalid.push(raw); }
    } else if (!modelSeen.has(resolved)) {
      modelSeen.add(resolved);
      models.push(resolved);
    }
  }
  if (invalid.length) {
    const tags = invalid.map(id => `[voice:${id}]`).join(", ");
    const valid = validVoiceTagIds().join(", ");
    return {
      ok: false,
      invalid,
      models,
      message: `Unknown voice tag${invalid.length > 1 ? "s" : ""}: ${tags}. Valid voices: ${valid}.`
    };
  }
  return { ok: true, invalid: [], models };
}
function findLastVoiceTagBefore(text, pos) {
  const prefix = String(text || "").slice(0, Math.max(0, pos));
  VOICE_TAG_RE.lastIndex = 0;
  let m, last = null;
  while ((m = VOICE_TAG_RE.exec(prefix)) !== null) {
    last = String(m[1] || "").trim();
  }
  return last;
}
let TIERS = [], voice = null, voiceTier = null, loading = null, playback = null;
let tiersLoaded = false, initialDraft = null, draftSaveTimer = null;
let favoriteTiers = new Set();
const voiceFilterState = { filter: "all", query: "" };
const modelFilterState = { filter: "all", query: "" };
let goSelectionSnapshot = null, sawGoPointerDown = false, nextSpeakForceFull = false;

function getTextSelection(ta = $("#text")) {
  if (!ta || typeof ta.selectionStart !== "number" || typeof ta.selectionEnd !== "number") return null;
  const start = Math.min(ta.selectionStart, ta.selectionEnd);
  const end = Math.max(ta.selectionStart, ta.selectionEnd);
  if (end <= start) return null;
  const full = String(ta.value || "");
  const raw = full.slice(start, end);
  const stripped = stripBreakTags(raw);
  if (!stripped.trim()) return null;
  const leadingVoice = VOICE_TAG_LEAD_RE.test(raw) ? null : findLastVoiceTagBefore(full, start);
  const speakText = leadingVoice ? `[voice:${leadingVoice}] ${raw}` : raw;
  return { start, end, text: raw, speakText, leadingVoice, selectedChars: stripped.length };
}

function captureGoSelection() {
  const ta = $("#text");
  const sel = getTextSelection(ta);
  goSelectionSnapshot = sel ? { ...sel, value: String(ta ? ta.value : "") } : null;
}

function clearGoSelectionSnapshot() {
  goSelectionSnapshot = null;
  sawGoPointerDown = false;
}

function consumeForceFull() {
  const v = nextSpeakForceFull;
  nextSpeakForceFull = false;
  return v;
}

function resolveActiveSelection({ forceFull = false, consumeSnapshot = false } = {}) {
  if (forceFull) {
    if (consumeSnapshot) clearGoSelectionSnapshot();
    return null;
  }
  const ta = $("#text");
  const live = getTextSelection(ta);
  if (live) {
    if (consumeSnapshot) clearGoSelectionSnapshot();
    return live;
  }
  const curValue = String(ta ? ta.value : "");
  const snap = goSelectionSnapshot && goSelectionSnapshot.value === curValue ? goSelectionSnapshot : null;
  if (consumeSnapshot) clearGoSelectionSnapshot();
  return snap;
}

function idleSpeakLabel() {
  return getTextSelection() ? "Speak selection" : "Speak";
}

function syncSelectionUi() {
  const ta = $("#text");
  const countEl = $("#count");
  const goBtn = $("#go");
  const goLbl = $("#golbl");
  const sel = getTextSelection(ta);
  if (ta && countEl) {
    const totalChars = stripBreakTags(ta.value).length;
    countEl.textContent = sel ? `${sel.selectedChars} / ${totalChars}` : totalChars;
    if (countEl.parentElement) {
      countEl.parentElement.title = sel ? "Selected / total characters" : "Characters";
    }
  }
  const isBusy = !!(goBtn && goBtn.classList && goBtn.classList.contains("busy"));
  const isPlaying = !!(playback && playback.playing);
  if (goBtn && !isBusy && !isPlaying) {
    const label = sel ? "Speak selection" : "Speak";
    if (goLbl) goLbl.textContent = label;
    goBtn.setAttribute("aria-label", label);
    goBtn.title = sel ? "Ctrl + Enter (Ctrl + Shift + Enter for full text)" : "Ctrl + Enter";
  }
  updateLangNotice();
}
const CLIP_KEY_BY_TIER = {
  "sakhiya-laya": "sakhiya-laya",
  "sakhiya-laya-v2": "sakhiya-laya-v2",
  "sakhiya-laya-en": "sakhiya-laya-en",
  "sakhiya-laya-bi": "sakhiya-laya-bi",
  "sakhiya-2": "v2b",
  "sakhiya-2-lite": "micro-am2",
  "sakhiya-2-lite-bi": "sakhiya-2-lite-bi",
  "sakhiya-2-nano": "nano",
  "sakhiya-2-femto": "femto"
};
const PREVIEW_AUDIO_V = "96";
let previewManifest = null, previewManifestFailed = false, previewManifestPromise = null;
let previewAudio = null, previewTierId = null, previewState = "idle", previewGen = 0;
const previewFailedTiers = new Set();
const previewStopHooks = new Set();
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
["English · Demo","On-device speech synthesis doesn't need a server. In 2026, a 5.2 megabyte model can speak naturally right on your laptop or phone!","en"],
["Bilingual · Everyday","नमस्ते! आजको team meeting 3 PM मा छ, कृपया Zoom link र agenda पठाइदिनुहोला।","ne-en"],
["Bilingual · Tech","Sakhiya ले browser भित्रै Nepali र English speech चलाउँछ, no server and no API key required!","ne-en"],
["Dialogue · Bilingual","[voice:sakhiya-laya] नमस्ते! आजको सखिया पोडकास्टमा स्वागत छ। <break time=\"0.5s\" />\n[voice:sakhiya-laya-en] Thanks for having me! Everything you are hearing right now runs locally in your browser.\n[voice:sakhiya-laya] हो, कुनै सर्भर बिना नै दुवै भाषामा सजिलै संवाद बनाउन सकिन्छ।","multi"]];
// Multipliers on each model's recommended delivery (1.00 = recommended).
const SLIDERS = [["speed", "Speed", .7, 1.5, .01, 1, "×"], ["pause", "Pauses", .3, 2.5, .01, 1, "×"], ["expression", "Expressiveness", .5, 1.8, .01, 1, "×"], ["pitch", "Pitch", -.6, .6, .01, 0, ""], ["energy", "Loudness", .6, 1.5, .01, 1, "×"]];
// One Material shape per voice, drawn to the model's download size.
const SHAPES = ["cookie9", "sunny", "burst", "cookie4", "pentagon", "pill", "oval"];
const shapeFor = t => `<i class="sh-${SHAPES[Math.max(0, TIERS.indexOf(t)) % SHAPES.length]}" style="--s:${Math.round(12 + 36 * Math.min(1, Math.sqrt((t.int8_bytes || 0) / 10.5e6)))}px"></i>`;
const langName = l => l === "en" ? "English" : l === "ne-en" ? "Nepali and English" : "Nepali";
const langBadge = l => l === "en" ? "EN" : l === "ne-en" ? "NE/EN" : "NE";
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
  if (missKeys.has("pitch")) parts.push("Pitch works on Sakhiya Laya and Sakhiya 2.");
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
    v.textContent = on ? (+r.value).toFixed(2) + u : "Off";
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
    if (!supported.has(k)) { $("#v_" + k).textContent = "Off"; return; }
    r.value = d;
    $("#v_" + k).textContent = (+r.value).toFixed(2) + u;
  });
};

/* ---- studio draft persistence ---- */
function readDraft() {
  try {
    if (typeof localStorage === "undefined" || !localStorage) return null;
    const raw = localStorage.getItem(DRAFT_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const out = {};
    if (typeof parsed.text === "string") out.text = parsed.text;
    if (typeof parsed.tier === "string" && parsed.tier) out.tier = parsed.tier;
    if (parsed.sliders && typeof parsed.sliders === "object" && !Array.isArray(parsed.sliders)) {
      const sliders = {};
      SLIDERS.forEach(([k, , lo, hi]) => {
        const val = parsed.sliders[k];
        if (typeof val === "number" && Number.isFinite(val)) {
          sliders[k] = Math.max(lo, Math.min(hi, val));
        }
      });
      out.sliders = sliders;
    }
    return out;
  } catch (_) {
    return null;
  }
}
function saveDraft() {
  try {
    if (typeof localStorage === "undefined" || !localStorage) return;
    const ta = $("#text");
    const sliders = {};
    SLIDERS.forEach(([k, , lo, hi]) => {
      const r = $("#r_" + k);
      if (!r) return;
      const num = Number(r.value);
      if (Number.isFinite(num)) sliders[k] = Math.max(lo, Math.min(hi, num));
    });
    const payload = {
      text: ta ? ta.value : "",
      tier: tiersLoaded ? st.tier : ((initialDraft && initialDraft.tier) || st.tier),
      sliders
    };
    localStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(payload));
  } catch (_) {}
}
function scheduleDraftSave() {
  if (draftSaveTimer) clearTimeout(draftSaveTimer);
  draftSaveTimer = setTimeout(() => {
    draftSaveTimer = null;
    saveDraft();
  }, DRAFT_SAVE_DEBOUNCE_MS);
}
function flushDraftSave() {
  if (draftSaveTimer) {
    clearTimeout(draftSaveTimer);
    draftSaveTimer = null;
  }
  saveDraft();
}
function applySavedSliders(sliders) {
  if (!sliders || typeof sliders !== "object") return;
  SLIDERS.forEach(([k, , lo, hi, , , u]) => {
    const val = sliders[k];
    if (typeof val !== "number" || !Number.isFinite(val)) return;
    const clamped = Math.max(lo, Math.min(hi, val));
    const r = $("#r_" + k), v = $("#v_" + k);
    if (r) r.value = String(clamped);
    if (v) v.textContent = clamped.toFixed(2) + u;
  });
}

/* ---- voice favorites persistence and filtering ---- */
function readFavorites() {
  const out = new Set();
  try {
    if (typeof localStorage === "undefined" || !localStorage) return out;
    const raw = localStorage.getItem(FAVORITES_STORAGE_KEY);
    if (!raw) return out;
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return out;
    for (const id of parsed) {
      if (typeof id === "string" && id.trim()) out.add(id.trim());
    }
  } catch (_) {}
  return out;
}
function saveFavorites() {
  try {
    if (typeof localStorage === "undefined" || !localStorage) return;
    localStorage.setItem(FAVORITES_STORAGE_KEY, JSON.stringify([...favoriteTiers]));
  } catch (_) {}
}
function pruneUnknownFavorites() {
  if (!TIERS.length || !favoriteTiers.size) return;
  const known = new Set(TIERS.map(t => t.id));
  for (const id of [...favoriteTiers]) {
    if (!known.has(id)) favoriteTiers.delete(id);
  }
}
function filterVoices(tiers, { filter = "all", query = "", favorites = favoriteTiers } = {}) {
  const list = Array.isArray(tiers) ? tiers : [];
  const favSet = favorites instanceof Set
    ? favorites
    : new Set(Array.isArray(favorites) ? favorites : []);
  const mode = String(filter || "all");
  const q = String(query || "").trim().toLowerCase();
  const favs = [];
  const rest = [];
  for (const t of list) {
    if (!t || !t.id) continue;
    const lang = tierLang(t);
    const isFav = favSet.has(t.id);
    if (mode === "favorites" && !isFav) continue;
    if ((mode === "ne" || mode === "en" || mode === "ne-en") && lang !== mode) continue;
    if (q) {
      const hay = `${t.label || ""} ${t.id || ""} ${langName(lang)} ${langBadge(lang)} ${t.desc || ""}`.toLowerCase();
      if (!hay.includes(q)) continue;
    }
    if (isFav) favs.push(t);
    else rest.push(t);
  }
  return [...favs, ...rest];
}
function syncFilterChips(container, attr, activeValue) {
  if (!container || typeof container.querySelectorAll !== "function") return;
  for (const btn of container.querySelectorAll(`[${attr}]`)) {
    const val = btn.getAttribute(attr);
    btn.setAttribute("aria-pressed", String(val === activeValue));
  }
}
function resetVoiceFilters() {
  voiceFilterState.filter = "all";
  voiceFilterState.query = "";
  const search = $("#voiceSearch");
  if (search) search.value = "";
  syncFilterChips($("#voiceControls"), "data-voice-filter", "all");
  renderVoiceMenu();
  const box = $("#tiers");
  const target = (box && (box.querySelector('.opt[aria-current="true"], .opt[aria-checked="true"]') || box.querySelector(".opt"))) || search;
  if (target && typeof target.focus === "function") target.focus();
}
function resetModelFilters() {
  modelFilterState.filter = "all";
  modelFilterState.query = "";
  const search = $("#modelSearch");
  if (search) search.value = "";
  syncFilterChips($("#modelControls"), "data-model-filter", "all");
  renderModelList();
  const list = $("#modelList");
  const target = search || (list && list.querySelector('button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'));
  if (target && typeof target.focus === "function") target.focus();
}
function toggleFavorite(id, focusRoot = null) {
  if (!id || !TIERS.some(t => t.id === id)) return false;
  let prevIdx = -1;
  if (focusRoot && typeof focusRoot.querySelectorAll === "function") {
    const prevBtns = Array.from(focusRoot.querySelectorAll("[data-fav]"));
    prevIdx = prevBtns.findIndex(b => (b.dataset && b.dataset.fav === id) || (typeof b.getAttribute === "function" && b.getAttribute("data-fav") === id));
  }
  if (favoriteTiers.has(id)) favoriteTiers.delete(id);
  else favoriteTiers.add(id);
  saveFavorites();
  renderVoiceMenu();
  renderModelList();
  if (focusRoot && typeof focusRoot.querySelector === "function") {
    let target = focusRoot.querySelector(`[data-fav="${id}"]`);
    if (!target && typeof focusRoot.querySelectorAll === "function") {
      const remaining = Array.from(focusRoot.querySelectorAll("[data-fav]"));
      if (remaining.length) {
        const idx = prevIdx >= 0 ? Math.min(prevIdx, remaining.length - 1) : 0;
        target = remaining[idx];
      }
    }
    if (!target) {
      target = focusRoot.querySelector("[data-reset-voice-filters], [data-reset-model-filters]");
    }
    if (!target) {
      target = focusRoot.id === "modelList" ? $("#modelSearch") : $("#voiceSearch");
    }
    if (target && typeof target.focus === "function") target.focus();
  }
  return favoriteTiers.has(id);
}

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
    const row = el("div", "row", `<span class="grow">${g.label}</span><small class="muted">${fmtBytes(g.bytes)}</small><button type="button" class="icon-btn xs" aria-label="Remove ${g.label}" title="Remove"><span class="ms i-delete" aria-hidden="true"></span></button>`);
    row.querySelector("button").onclick = async () => { for (const u of g.files) await MC.remove(u); renderStorage(); };
    box.appendChild(row);
  }
}

function tierLang(t) {
  return (t && t.lang) || "ne";
}

function tierSupportsLang(t, targetLang) {
  if (targetLang === "multi") return true;
  const cap = tierLang(t);
  if (cap === "ne-en") return targetLang === "ne" || targetLang === "en" || targetLang === "ne-en";
  return cap === targetLang;
}

function htmlLangFor(lang, text = "") {
  if (lang === "en") return "en";
  if (lang === "ne") return "ne";
  const s = String(text || "");
  if (DEVA_RE.test(s)) return "ne";
  if (EN_TOKEN_RE.test(s)) return "en";
  return "ne";
}

function lastTierForLang(lang) {
  const want = lang === "en" ? "en" : lang === "ne-en" ? "ne-en" : "ne";
  const remembered = lastTierByLang[want];
  if (remembered && TIERS.some(t => t.id === remembered && tierLang(t) === want)) return remembered;
  const fallbackId = want === "en" ? "sakhiya-laya-en" : want === "ne-en" ? "sakhiya-laya-bi" : "sakhiya-laya";
  if (TIERS.some(t => t.id === fallbackId)) return fallbackId;
  const firstMatch = TIERS.find(t => tierLang(t) === want);
  return firstMatch ? firstMatch.id : (TIERS[0] ? TIERS[0].id : fallbackId);
}

function updateLangNotice(forceNoEnglish = false, textOverride = null) {
  const notice = $("#langNotice"), noticeTx = $("#langNoticeText"), ta = $("#text");
  if (!notice || !ta) return;
  const t = tier();
  const lang = (t && t.lang) || "ne";
  const sel = getTextSelection(ta);
  const source = typeof textOverride === "string"
    ? textOverride
    : ((sel && (sel.speakText || sel.text)) ?? ta.value);
  if (hasVoiceTag(source)) {
    notice.hidden = true;
    return;
  }
  const cur = stripBreakTags(source).trim();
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
  const lang = tierLang(t);
  lastTierByLang[lang] = t.id;
  if (!opts.preserveText) {
    const cur = ta.value.trim();
    const curPreset = PRESETS.find(p => p[1].trim() === cur);
    const curPresetLang = curPreset ? (curPreset[2] || "ne") : null;
    if (!cur || (curPresetLang && !tierSupportsLang(t, curPresetLang))) {
      const sample = PRESETS.find(p => (p[2] || "ne") === lang) || PRESETS[0];
      if (sample) { ta.value = sample[1]; ta.dispatchEvent(new Event("input")); }
    }
  }
  ta.lang = htmlLangFor(lang, ta.value);
  ta.placeholder = lang === "en"
    ? "Type or paste English text here…"
    : lang === "ne-en"
      ? "नेपाली वा English यहाँ लेख्नुहोस्…"
      : "यहाँ नेपाली लेख्नुहोस्…";
  updateLangNotice();
}

function selectTier(id, opts = {}) {
  const t = TIERS.find(x => x.id === id);
  if (!t) return null;
  stopVoicePreview();
  stopPlayback();
  st.tier = t.id;
  const box = $("#tiers");
  if (box) {
    const hasQsa = typeof box.querySelectorAll === "function";
    const rows = hasQsa ? [...box.querySelectorAll('[role="row"]')] : [...box.children];
    rows.forEach(r => {
      if (typeof r.setAttribute === "function") r.setAttribute("aria-selected", String(Boolean(r.dataset && r.dataset.id === t.id)));
    });
    const optsEls = hasQsa ? [...box.querySelectorAll(".opt")] : [];
    optsEls.forEach(c => {
      if (c.dataset && c.dataset.id === t.id) c.setAttribute("aria-current", "true");
      else if (typeof c.removeAttribute === "function") c.removeAttribute("aria-current");
    });
  }
  paintVoice(t);
  put("#mdl", voiceTier === t.id ? t.label + " ready" : "");
  syncControlCapabilities();
  syncTierLang(t, opts);
  if (!opts.skipSave) flushDraftSave();
  return t;
}

/* ---- inline voice previews (prebuilt Compare MP3 clips) ---- */
function previewSentenceForLang(lang) {
  if (lang === "en") return "en_greet";
  if (lang === "ne-en") return "bi_office";
  return "greet";
}
function resolvePreviewClip(t, manifest = previewManifest) {
  if (!t || !manifest || !manifest.clips) return null;
  const clipKey = CLIP_KEY_BY_TIER[t.id] || t.id;
  const modelClips = manifest.clips[clipKey];
  if (!modelClips || typeof modelClips !== "object") return null;
  const speakerKey = Object.keys(modelClips)[0];
  const bySent = speakerKey ? modelClips[speakerKey] : null;
  if (!bySent || typeof bySent !== "object") return null;
  const sentId = previewSentenceForLang(tierLang(t));
  const clip = bySent[sentId];
  return clip && clip.file ? clip : null;
}
function resolvePreviewUrl(t, manifest = previewManifest) {
  const clip = resolvePreviewClip(t, manifest);
  if (!clip) return null;
  const meta = (clip.v != null && clip.v !== "")
    ? clip.v
    : (manifest && manifest.version != null && manifest.version !== ""
      ? manifest.version
      : (clip.dur != null ? clip.dur : ""));
  const ver = meta !== "" ? `${PREVIEW_AUDIO_V}-${meta}` : PREVIEW_AUDIO_V;
  return "compare/" + clip.file + "?v=" + encodeURIComponent(ver);
}
function isPreviewUnavailable(t) {
  if (!t) return true;
  if (previewFailedTiers.has(t.id)) return true;
  if (previewManifestFailed) return true;
  if (previewManifest) return !resolvePreviewClip(t, previewManifest);
  return false;
}
function previewButtons() {
  if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") return [];
  return [...document.querySelectorAll("[data-preview]")];
}
function syncVoicePreviewButtons() {
  for (const btn of previewButtons()) {
    const id = btn.dataset ? btn.dataset.preview : btn.getAttribute("data-preview");
    const t = TIERS.find(x => x.id === id);
    const label = (t && t.label) || id || "voice";
    const unavailable = isPreviewUnavailable(t);
    const isActive = !unavailable && previewTierId === id && (previewState === "loading" || previewState === "playing");
    const isLoading = isActive && previewState === "loading";
    const isPlaying = isActive && previewState === "playing";
    btn.disabled = unavailable;
    btn.classList.toggle("is-loading", isLoading);
    btn.classList.toggle("is-playing", isPlaying);
    btn.classList.toggle("on", isActive);
    btn.setAttribute("aria-pressed", String(isActive));
    if (isLoading) btn.setAttribute("aria-busy", "true");
    else btn.removeAttribute("aria-busy");
    const ariaLabel = unavailable
      ? `Preview unavailable for ${label}`
      : isLoading
        ? `Loading ${label} preview`
        : isPlaying
          ? `Stop ${label} preview`
          : `Preview ${label} voice`;
    btn.setAttribute("aria-label", ariaLabel);
    btn.title = unavailable ? "Preview unavailable" : (isActive ? "Stop preview" : "Preview voice");
    const icon = typeof btn.querySelector === "function" ? btn.querySelector(".ms") : null;
    if (icon) icon.className = "ms " + (isActive ? "i-stop" : "i-play_arrow");
    const lbl = typeof btn.querySelector === "function" ? btn.querySelector(".preview-lbl") : null;
    if (lbl) lbl.textContent = unavailable ? "Unavailable" : isLoading ? "Loading…" : isPlaying ? "Stop" : "Preview";
  }
}
function ensurePreviewManifest() {
  if (previewManifest) return Promise.resolve(previewManifest);
  if (previewManifestFailed) return Promise.resolve(null);
  if (previewManifestPromise) return previewManifestPromise;
  previewManifestPromise = fetch("compare/manifest.json")
    .then(r => {
      if (!r || !r.ok) throw new Error("manifest_unavailable");
      return r.json();
    })
    .then(data => {
      if (!data || typeof data !== "object" || !data.clips) throw new Error("manifest_invalid");
      previewManifest = data;
      previewManifestFailed = false;
      previewManifestPromise = null;
      syncVoicePreviewButtons();
      return previewManifest;
    })
    .catch(() => {
      previewManifestFailed = true;
      previewManifestPromise = null;
      syncVoicePreviewButtons();
      return null;
    });
  return previewManifestPromise;
}
function stopVoicePreview() {
  previewGen++;
  const audio = previewAudio;
  previewAudio = null;
  if (audio) {
    try {
      audio.onplaying = null;
      audio.onended = null;
      audio.onerror = null;
      audio.pause();
      audio.currentTime = 0;
    } catch (_) {}
  }
  if (previewTierId !== null || previewState !== "idle") {
    previewTierId = null;
    previewState = "idle";
    syncVoicePreviewButtons();
  }
}
async function toggleVoicePreview(id) {
  const t = TIERS.find(x => x.id === id);
  if (!t || isPreviewUnavailable(t)) return;
  if (previewTierId === id && (previewState === "loading" || previewState === "playing")) {
    stopVoicePreview();
    return;
  }
  stopVoicePreview();
  stopPlayback();
  for (const fn of previewStopHooks) {
    try { fn(); } catch (_) {}
  }
  const gen = ++previewGen;
  previewTierId = id;
  previewState = "loading";
  syncVoicePreviewButtons();
  const manifest = await ensurePreviewManifest();
  if (gen !== previewGen) return;
  const url = resolvePreviewUrl(t, manifest);
  if (!url || typeof Audio !== "function") {
    previewTierId = null;
    previewState = "idle";
    syncVoicePreviewButtons();
    return;
  }
  const audio = new Audio(url);
  previewAudio = audio;
  audio.onplaying = () => {
    if (gen !== previewGen || previewAudio !== audio) return;
    previewState = "playing";
    syncVoicePreviewButtons();
  };
  audio.onended = () => {
    if (gen !== previewGen || previewAudio !== audio) return;
    previewAudio = null;
    previewTierId = null;
    previewState = "idle";
    syncVoicePreviewButtons();
  };
  audio.onerror = () => {
    if (gen !== previewGen || previewAudio !== audio) return;
    previewAudio = null;
    previewTierId = null;
    previewState = "idle";
    previewFailedTiers.add(id);
    syncVoicePreviewButtons();
  };
  try {
    const playPromise = audio.play();
    if (playPromise && typeof playPromise.then === "function") {
      await playPromise;
    }
    if (gen !== previewGen || previewAudio !== audio) return;
    if (!audio.paused && !audio.ended) {
      previewState = "playing";
      syncVoicePreviewButtons();
    }
  } catch (err) {
    if (gen !== previewGen || previewAudio !== audio) return;
    previewAudio = null;
    previewTierId = null;
    previewState = "idle";
    if (err && err.name !== "AbortError" && err.name !== "NotAllowedError") {
      previewFailedTiers.add(id);
    }
    syncVoicePreviewButtons();
  }
}
if (typeof window !== "undefined") {
  window.SakhiyaVoicePreview = {
    stop: stopVoicePreview,
    toggle: toggleVoicePreview,
    ensureManifest: ensurePreviewManifest,
    resolveClipUrl: id => resolvePreviewUrl(TIERS.find(x => x.id === id)),
    registerStopOtherAudio: fn => { if (typeof fn === "function") previewStopHooks.add(fn); }
  };
  window.SakhiyaVoicePicker = {
    STORAGE_KEY: FAVORITES_STORAGE_KEY,
    filterVoices,
    langBadge,
    readFavorites,
    saveFavorites,
    toggleFavorite,
    resetVoiceFilters,
    resetModelFilters,
    getFavorites: () => [...favoriteTiers],
  };
}

/* ---- model picker and model list ---- */
function paintVoice(t) {
  if (!t) return;
  $("#voiceName").textContent = t.label;
  $("#voiceMeta").textContent = langName(t.lang) + ", " + fmtSize(t.int8_bytes);
  $("#voiceShape").innerHTML = shapeFor(t);
}
function emptyFilterMessage(state) {
  if (state.filter === "favorites" && !String(state.query || "").trim()) {
    return "No favorite voices yet. Star a voice to pin it here.";
  }
  return "No voices match your filters.";
}
function renderVoiceMenu() {
  const box = $("#tiers");
  if (!box) return;
  box.innerHTML = "";
  const matched = filterVoices(TIERS, {
    filter: voiceFilterState.filter,
    query: voiceFilterState.query,
    favorites: favoriteTiers,
  });
  if (!matched.length) {
    const empty = el("div", "voice-empty");
    empty.setAttribute("role", "status");
    const msg = el("p", "small muted", emptyFilterMessage(voiceFilterState));
    const resetBtn = el("button", "btn xs tonal", "Reset filters");
    resetBtn.type = "button";
    resetBtn.dataset.resetVoiceFilters = "1";
    resetBtn.setAttribute("data-reset-voice-filters", "1");
    resetBtn.onclick = () => resetVoiceFilters();
    empty.appendChild(msg);
    empty.appendChild(resetBtn);
    box.appendChild(empty);
    syncVoicePreviewButtons();
    return;
  }
  matched.forEach(t => {
    const lang = tierLang(t);
    const badge = langBadge(lang);
    const isFav = favoriteTiers.has(t.id);
    const active = st.tier === t.id;
    const row = el("div", "tier-row");
    row.dataset.id = t.id;
    row.setAttribute("role", "row");
    row.setAttribute("aria-selected", String(active));
    const voiceCell = el("div", "tier-cell tier-cell-voice");
    voiceCell.setAttribute("role", "gridcell");
    const b = el("button", "opt", `<span class="ms i-check" aria-hidden="true"></span><span class="tier-label">${t.label}</span><span class="voice-lang-badge" data-lang="${lang}">${badge}</span><small>${fmtSize(t.int8_bytes)}</small>`);
    b.dataset.id = t.id; b.type = "button";
    if (active) b.setAttribute("aria-current", "true");
    b.onclick = () => selectTier(t.id);
    voiceCell.appendChild(b);
    const favCell = el("div", "tier-cell tier-cell-fav");
    favCell.setAttribute("role", "gridcell");
    const fav = el("button", "icon-btn xs voice-fav-btn", `<span class="ms ${isFav ? "i-star_f" : "i-star"}" aria-hidden="true"></span>`);
    fav.type = "button";
    fav.dataset.fav = t.id;
    fav.setAttribute("data-fav", t.id);
    fav.classList.toggle("on", isFav);
    fav.setAttribute("aria-pressed", String(isFav));
    fav.setAttribute("aria-label", isFav ? `Remove ${t.label} from favorites` : `Save ${t.label} to favorites`);
    fav.title = isFav ? "Remove from favorites" : "Save to favorites";
    fav.onclick = () => toggleFavorite(t.id, box);
    favCell.appendChild(fav);
    const previewCell = el("div", "tier-cell tier-cell-preview");
    previewCell.setAttribute("role", "gridcell");
    const p = el("button", "icon-btn xs voice-preview-btn", '<span class="ms i-play_arrow" aria-hidden="true"></span>');
    p.type = "button";
    p.dataset.preview = t.id;
    p.setAttribute("aria-pressed", "false");
    p.setAttribute("aria-label", `Preview ${t.label} voice`);
    p.title = "Preview voice";
    p.onclick = () => toggleVoicePreview(t.id);
    previewCell.appendChild(p);
    row.appendChild(voiceCell);
    row.appendChild(favCell);
    row.appendChild(previewCell);
    box.appendChild(row);
  });
  syncVoicePreviewButtons();
}
function renderModelList() {
  const list = $("#modelList");
  if (!list) { syncVoicePreviewButtons(); return; }
  list.innerHTML = "";
  const matched = filterVoices(TIERS, {
    filter: modelFilterState.filter,
    query: modelFilterState.query,
    favorites: favoriteTiers,
  });
  if (!matched.length) {
    const empty = el("div", "pane voice-empty model-empty");
    empty.setAttribute("role", "status");
    const msg = el("p", "small muted", emptyFilterMessage(modelFilterState));
    const resetBtn = el("button", "btn xs tonal", "Reset filters");
    resetBtn.type = "button";
    resetBtn.dataset.resetModelFilters = "1";
    resetBtn.setAttribute("data-reset-model-filters", "1");
    resetBtn.onclick = () => resetModelFilters();
    empty.appendChild(msg);
    empty.appendChild(resetBtn);
    list.appendChild(empty);
    syncVoicePreviewButtons();
    return;
  }
  matched.forEach(t => {
    const lang = tierLang(t);
    const badge = langBadge(lang);
    const isFav = favoriteTiers.has(t.id);
    const gguf = t.artifacts && t.artifacts.gguf_file;
    const parts = (t.artifacts && Array.isArray(t.artifacts.parts)) ? t.artifacts.parts : [];
    const listId = `onnx-${t.id}`;
    const dlAction = gguf
      ? `<a class="btn xs" href="${t.dir}${gguf}" download="${t.id}.gguf"><span class="ms i-download" aria-hidden="true"></span>Save GGUF</a>`
      : `<button type="button" class="btn xs onnx-toggle" aria-expanded="false" aria-controls="${listId}"><span class="ms i-download" aria-hidden="true"></span>Save ONNX (${parts.length} files)<span class="ms i-expand_more" aria-hidden="true"></span></button>`;
    const onnxFiles = !gguf && parts.length
      ? `<div class="onnx-files" id="${listId}" hidden>${[...parts, "config.json"].map(f =>
          `<a class="onnx-file" href="${t.dir}${f}" download="${f}"><span>${f}</span><span class="ms i-download" aria-hidden="true"></span></a>`
        ).join("")}</div>`
      : "";
    const favLabel = isFav ? `Remove ${t.label} from favorites` : `Save ${t.label} to favorites`;
    const favTitle = isFav ? "Remove from favorites" : "Save to favorites";
    const c = el("article", "pane model", `<div class="model-h"><span class="shape" aria-hidden="true">${shapeFor(t)}</span><div><h2>${t.label}</h2><p class="small muted model-lang-row"><span class="voice-lang-badge" data-lang="${lang}">${badge}</span><span>${langName(t.lang)}</span></p></div><span class="count">${fmtSize(t.int8_bytes)}</span><button type="button" class="icon-btn xs voice-fav-btn${isFav ? " on" : ""}" data-fav="${t.id}" aria-pressed="${isFav}" aria-label="${favLabel}" title="${favTitle}"><span class="ms ${isFav ? "i-star_f" : "i-star"}" aria-hidden="true"></span></button></div>
      <p class="muted">${String(t.desc || "").replace(/\s*\([\d.]+ [KM]B\)/, "")}</p>
      <div class="actions"><button type="button" class="btn xs tonal" data-try="${t.id}"><span class="ms i-play_arrow" aria-hidden="true"></span>Try it</button><button type="button" class="btn xs quiet voice-preview-btn" data-preview="${t.id}" aria-pressed="false" aria-label="Preview ${t.label} voice" title="Preview voice"><span class="ms i-play_arrow" aria-hidden="true"></span><span class="preview-lbl">Preview</span></button>${dlAction}<span class="small muted params">${fmtParams(t.params)} parameters</span></div>${onnxFiles}`);
    c.dataset.id = t.id;
    const favBtn = c.querySelector("[data-fav]");
    if (favBtn) favBtn.onclick = () => toggleFavorite(t.id, list);
    const tryBtn = c.querySelector("[data-try]");
    if (tryBtn) tryBtn.onclick = () => { selectTier(t.id); renderStorage(); location.hash = "#studio"; };
    const previewBtn = c.querySelector("[data-preview]");
    if (previewBtn) previewBtn.onclick = () => toggleVoicePreview(t.id);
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
  syncVoicePreviewButtons();
}
function renderTiers() {
  renderVoiceMenu();
  paintVoice(tier());
  syncControlCapabilities();
  renderModelList();
}

/* ---- loading and speaking ---- */
function status(t) { put("#mdl", t); }
function loadProgress(d) {   // wavy bar under the status: null hides it, no total means still going
  const w = $("#loadWave"); if (!w) return;
  w.hidden = !d;
  if (!d) return;
  if (d.total > 0 && d.loaded < d.total) { w.value = d.loaded / d.total; w.playing = true; } else w.indeterminate = true;
}
async function getVoice() {
  const t = tier();
  if (voice && voiceTier === t.id) return voice;
  if (loading && loading.id === t.id) return loading.p;
  stopPlayback();
  const cached = window.MC && MC.supported ? await MC.cachedBytes(tierPrefixes(t)) : 0;
  status(cached ? t.label + ", loading from this device…" : "Downloading " + fmtSize(t.int8_bytes) + "…");
  loadProgress({});
  $("#golbl").textContent = cached ? "Loading model…" : "Downloading model…";
  const onStatus = (s, d) => {
    if (s === "model") loadProgress(d || {});
    if (s === "runtime") {
      status("Starting engine…");
    } else if (s === "model") {
      const initializing = d && (
        d.phase === "initializing"
        || (!d.phase && (d.cached || (d.total > 0 && d.loaded >= d.total)))
        || (d.cached && (!d.parts || d.part >= d.parts))
      );
      if (initializing) {
        status(`${t.label}, starting…`);
        $("#golbl").textContent = "Loading model…";
      } else if (d && d.loaded > 0) {
        if (d.total > 0) {
          status(`${t.label}, ${fmtSize(d.loaded)} / ${fmtSize(d.total)}`);
        } else {
          status(`${t.label}, downloading ${fmtSize(d.loaded)}…`);
        }
      } else {
        status(cached ? `${t.label}, loading from this device…` : `Downloading ${t.label} (${fmtSize(t.int8_bytes)})…`);
      }
    } else if (s === "roman" && d) {
      if (d.state === "loading") {
        if (d.loaded > 0 && d.total > 0 && d.loaded <= d.total) {
          status(`Roman transliterator, ${fmtSize(d.loaded)} / ${fmtSize(d.total)}`);
        } else if (d.loaded > 0) {
          status(`Roman transliterator, ${fmtSize(d.loaded)}…`);
        } else {
          status("Loading Roman transliterator…");
        }
      } else if (d.state === "ready") {
        status(`${t.label} and Roman input ready`);
        renderStorage();
      } else if (d.state === "fallback") {
        status(`${t.label} ready, Roman input by word list`);
      }
    }
  };
  const studioPronunciations = window.SakhiyaDictionary && typeof window.SakhiyaDictionary.getActiveRules === "function"
    ? window.SakhiyaDictionary.getActiveRules()
    : [];
  const canSwitch = voice && !voice._disposed && typeof voice.switchModel === "function";
  if (canSwitch) voiceTier = null;
  const req = canSwitch
    ? voice.switchModel({ model: t.id, expectedBytes: t.int8_bytes, onStatus })
    : Sakhiya.load({ model: t.id, base: new URL("./", location.href).href, expectedBytes: t.int8_bytes, pronunciations: studioPronunciations, onStatus });
  const p = req
    .then(v => {
      voice = v; loadProgress(null);
      if (!loading || loading.p === p) {
        voiceTier = t.id;
        loading = null;
        status(`${t.label} ready` + (v.info && v.info.loadMs ? ` in ${(v.info.loadMs / 1000).toFixed(1)} s` : ""));
      }
      renderStorage();
      return v;
    }, e => {
      if (!loading || loading.p === p) { voiceTier = null; loading = null; loadProgress(null); }
      throw e;
    });
  loading = { id: t.id, p };
  return p;
}
function setBusy(on, label) { const b = $("#go"); b.classList.toggle("busy", on); $("#golbl").textContent = label; $("#go").setAttribute("aria-label", label); }
function stopPlayback() { if (playback) { playback.stop(); playback = null; } }
async function speak(opts = {}) {
  stopVoicePreview();
  const forceFull = !!opts.forceFull || consumeForceFull();
  if (playback && playback.playing) {
    clearGoSelectionSnapshot();
    stopPlayback();
    setBusy(false, idleSpeakLabel());
    const icon = $("#go .ms");
    if (icon) icon.className = "ms i-play_arrow";
    return;
  }
  const hasExplicitText = typeof opts.text === "string";
  const sel = hasExplicitText ? null : resolveActiveSelection({ forceFull, consumeSnapshot: true });
  const rawTarget = hasExplicitText ? opts.text : (sel ? (sel.speakText || sel.text) : ($("#text")?.value || ""));
  const text = rawTarget.trim();
  if (!text) { $("#msg").textContent = "Type or paste some text first."; return; }
  const voiceCheck = validateVoiceTags(text);
  if (!voiceCheck.ok) {
    $("#msg").textContent = voiceCheck.message;
    return;
  }
  const activeLang = (tier() && tier().lang) || "ne";
  const spoken = stripBreakTags(text).trim();
  if (!hasVoiceTag(text) && activeLang === "en" && spoken.length > 0 && !EN_TOKEN_RE.test(spoken)) {
    $("#msg").textContent = "";
    updateLangNotice(true, text);
    return;
  }
  $("#msg").textContent = ""; $("#dl").hidden = true; setBusy(true, "Starting…");
  try {
    const v = await getVoice();
    const t0 = performance.now(), playOpts = Object.assign({ lang: activeLang }, sliderValues());
    const pb = playback = v.play(text, playOpts);
    pb.on("start", () => { setBusy(false, "Stop"); $("#go .ms").className = "ms i-stop"; put("#rtf", "First audio in " + ((performance.now() - t0) / 1000).toFixed(1) + " s"); $("#dl").hidden = false; });
    pb.on("chunk", e => { $("#msg").textContent = e.total > 1 ? `Sentence ${e.index + 1} of ${e.total} ready` : ""; });
    pb.on("end", () => { if (playback === pb) playback = null; setBusy(false, idleSpeakLabel()); $("#go .ms").className = "ms i-play_arrow"; $("#msg").textContent = ""; });
    pb.on("error", e => {
      if (activeLang === "en" && e && /speaks English text/i.test(String(e.message || ""))) {
        $("#msg").textContent = "";
        updateLangNotice(true, text);
      } else {
        $("#msg").textContent = "Error: " + e.message;
      }
      setBusy(false, idleSpeakLabel()); $("#go .ms").className = "ms i-play_arrow";
    });
  } catch (e) {
    if (activeLang === "en" && e && /speaks English text/i.test(String(e.message || ""))) {
      $("#msg").textContent = "";
      updateLangNotice(true, text);
    } else {
      $("#msg").textContent = "Error: " + e.message;
    }
    console.error(e); setBusy(false, idleSpeakLabel()); $("#go .ms").className = "ms i-play_arrow";
  }
}
function makeWavFilename(modelId, dateInput) {
  if (window.SakhiyaHistory && typeof SakhiyaHistory.makeFilename === "function") {
    return SakhiyaHistory.makeFilename(modelId, dateInput);
  }
  const d = dateInput instanceof Date ? dateInput : new Date(dateInput || Date.now());
  const pad = n => String(n).padStart(2, "0");
  const slug = String(modelId || "").trim().toLowerCase().replace(/^sakhiya-/, "").replace(/[^a-z0-9-]+/g, "-").replace(/-+/g, "-").replace(/^-|-$/g, "") || "voice";
  const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  return `sakhiya-${slug}-${stamp}.wav`;
}
async function download() {   // full-length WAV, rendered in the worker
  const a = $("#dl"); if (a.dataset.busy) return;
  const text = $("#text").value.trim();
  const voiceCheck = validateVoiceTags(text);
  if (!voiceCheck.ok) { $("#msg").textContent = voiceCheck.message; return; }
  const activeLang = (tier() && tier().lang) || "ne";
  const spoken = stripBreakTags(text).trim();
  if (!hasVoiceTag(text) && activeLang === "en" && spoken.length > 0 && !EN_TOKEN_RE.test(spoken)) { updateLangNotice(true); return; }
  a.dataset.busy = "1"; const lab = a.lastChild; const old = lab.textContent; lab.textContent = "Preparing…";
  try { const t = tier(), v = await getVoice(), r = await v.speak($("#text").value, Object.assign({ lang: activeLang }, sliderValues())); const u = r.url(), l = document.createElement("a"); l.href = u; l.download = makeWavFilename(t && t.id); document.body.appendChild(l); l.click(); l.remove(); setTimeout(() => URL.revokeObjectURL(u), 20000); }
  catch (e) { $("#msg").textContent = "Error: " + e.message; }
  lab.textContent = old; delete a.dataset.busy;
}

function stripMarkdownForSpeech(text) {
  let out = String(text || "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  out = out.replace(/^---[ \t]*\n(?:[\s\S]*?\n)?(?:---|\.\.\.)[ \t]*(?:\n|$)/, "");
  const rawLines = out.split("\n");
  const proseLines = [];
  let fenceChar = "", fenceLen = 0;
  for (let i = 0; i < rawLines.length; i++) {
    const line = rawLines[i];
    if (!fenceChar) {
      const open = line.match(/^[ \t]{0,3}(`{3,}|~{3,})/);
      if (open && !(open[1][0] === "`" && line.slice(open[0].length).includes("`"))) {
        fenceChar = open[1][0];
        fenceLen = open[1].length;
        if (proseLines.length && proseLines[proseLines.length - 1] !== "") proseLines.push("");
        continue;
      }
      proseLines.push(line);
    } else {
      const close = line.match(/^[ \t]{0,3}(`{3,}|~{3,})[ \t]*$/);
      if (close && close[1][0] === fenceChar && close[1].length >= fenceLen) {
        fenceChar = "";
        fenceLen = 0;
      }
    }
  }
  out = proseLines.join("\n");
  const preservedTags = [];
  out = out.replace(BREAK_TAG_RE, m => {
    const idx = preservedTags.length;
    preservedTags.push(m);
    return `\uE000SB${idx}\uE001`;
  });
  out = out.replace(VOICE_TAG_RE, m => {
    const idx = preservedTags.length;
    preservedTags.push(m);
    return `\uE000SB${idx}\uE001`;
  });
  out = out.replace(/^[ \t]{0,3}\[[^\]]+\]:[ \t]*\S+(?:[ \t]+(?:"[^"\n]*"|'[^'\n]*'|\([^)\n]*\)))?[ \t]*$/gm, "");
  out = out.split("\n").map(line => {
    let s = line.replace(/^[ \t]{0,3}(?:>[ \t]?)+/, "");
    if (/^[ \t]{0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,}|={3,}[ \t]*)$/.test(s)) {
      return "";
    }
    if (/^[ \t]{0,3}#{1,6}[ \t]+/.test(s)) {
      s = s.replace(/^[ \t]{0,3}#{1,6}[ \t]+/, "").replace(/[ \t]+#+[ \t]*$/, "");
    } else {
      s = s.replace(/^[ \t]*[-*+][ \t]+(?:\[[ xX]\][ \t]+)?/, "");
      s = s.replace(/^[ \t]*\d+[.)][ \t]+/, "");
    }
    return s;
  }).join("\n");
  const linkTarget = "\\(\\s*(?:<[^>\\n]+>|(?:\\([^()\\n]*\\)|[^()\\s\\n])+)(?:\\s+(?:\"[^\"\\n]*\"|'[^'\\n]*'|\\([^)\\n]*\\)))?\\s*\\)";
  out = out.replace(new RegExp("!\\[([^\\]]*)\\]" + linkTarget, "g"), (_, alt) => alt.trim());
  out = out.replace(/!\[([^\]]*)\]\[[^\]]*\]/g, (_, alt) => alt.trim());
  out = out.replace(new RegExp("\\[([^\\]]*)\\]" + linkTarget, "g"), (_, label) => label);
  out = out.replace(/\[([^\]]+)\]\[[^\]]*\]/g, (_, label) => label);
  out = out.replace(/<https?:\/\/[^>\s]+>/gi, "");
  out = out.replace(/~~([^\n~](?:[^\n~]*[^\n~])?)~~/g, "$1");
  for (let pass = 0; pass < 2; pass++) {
    out = out.replace(/\*\*\*([^\n*\s](?:[^\n*]*[^\n*\s])?)\*\*\*/g, "$1");
    out = out.replace(/(?<![\p{L}\p{M}\p{N}_])___([^\n_\s](?:[^\n_]*[^\n_\s])?)___(?![\p{L}\p{M}\p{N}_])/gu, "$1");
    out = out.replace(/\*\*([^\n*\s](?:[^\n*]*[^\n*\s])?)\*\*/g, "$1");
    out = out.replace(/(?<![\p{L}\p{M}\p{N}_])__([^\n_\s](?:[^\n_]*[^\n_\s])?)__(?![\p{L}\p{M}\p{N}_])/gu, "$1");
    out = out.replace(/(?<!\*)\*([^\n*\s](?:[^\n*]*[^\n*\s])?)\*(?!\*)/g, "$1");
    out = out.replace(/(?<![\p{L}\p{M}\p{N}_])_([^\n_\s](?:[^\n_]*[^\n_\s])?)_(?![\p{L}\p{M}\p{N}_])/gu, "$1");
  }
  out = out.replace(/(`+)([^`\n]+?)\1/g, (_, _ticks, code) =>
    code.length >= 2 && code.startsWith(" ") && code.endsWith(" ") && /[^ ]/.test(code) ? code.slice(1, -1) : code
  );
  out = out.replace(/\\([\\`*_{}[\]()#+\-.!~>])/g, "$1");
  out = out
    .split("\n")
    .map(l => l.replace(/[ \t]{2,}/g, " ").trim())
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  if (preservedTags.length) {
    out = out.replace(/\uE000SB(\d+)\uE001/g, (_, idx) => preservedTags[Number(idx)] || "");
  }
  return out;
}
function normalizeImportedText(raw, fileName = "") {
  const normalized = String(raw || "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  if (MARKDOWN_IMPORT_EXT_RE.test(String(fileName || "").trim())) {
    return stripMarkdownForSpeech(normalized);
  }
  return normalized;
}
function validateImportFile(file) {
  if (!file || typeof file !== "object") {
    return { ok: false, error: IMPORT_UNSUPPORTED_MSG };
  }
  const name = typeof file.name === "string" ? file.name.trim() : "";
  if (!ALLOWED_IMPORT_EXT_RE.test(name)) {
    return { ok: false, error: IMPORT_UNSUPPORTED_MSG };
  }
  if (typeof file.size === "number") {
    if (file.size === 0) {
      return { ok: false, error: "The selected file is empty." };
    }
    if (file.size > MAX_IMPORT_BYTES) {
      return { ok: false, error: "File is too large. " + IMPORT_UNSUPPORTED_MSG };
    }
  }
  return { ok: true, name };
}
async function readImportFileText(file) {
  const check = validateImportFile(file);
  if (!check.ok) return check;
  let raw = "";
  try {
    if (typeof file.arrayBuffer === "function" && typeof TextDecoder === "function") {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      if (bytes.byteLength === 0) {
        return { ok: false, error: "The selected file is empty." };
      }
      if (bytes.byteLength > MAX_IMPORT_BYTES) {
        return { ok: false, error: "File is too large. " + IMPORT_UNSUPPORTED_MSG };
      }
      if (bytes.includes(0)) {
        return { ok: false, error: IMPORT_UNSUPPORTED_MSG };
      }
      raw = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    } else if (typeof file.text === "function") {
      raw = await file.text();
    } else if (typeof FileReader === "function") {
      raw = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ""));
        reader.onerror = () => reject(reader.error || new Error("Could not read file."));
        reader.readAsText(file, "utf-8");
      });
    } else {
      return { ok: false, error: "Could not read the selected file." };
    }
  } catch (_) {
    return { ok: false, error: IMPORT_UNSUPPORTED_MSG };
  }
  if (raw.includes("\0")) {
    return { ok: false, error: IMPORT_UNSUPPORTED_MSG };
  }
  if (typeof TextEncoder === "function" && new TextEncoder().encode(raw).byteLength > MAX_IMPORT_BYTES) {
    return { ok: false, error: "File is too large. " + IMPORT_UNSUPPORTED_MSG };
  }
  const rawText = normalizeImportedText(raw);
  if (!rawText.trim()) {
    return { ok: false, error: "The selected file is empty." };
  }
  const isMarkdown = MARKDOWN_IMPORT_EXT_RE.test(check.name);
  const text = isMarkdown ? normalizeImportedText(raw, check.name) : rawText;
  if (!text.trim()) {
    return {
      ok: false,
      error: `No speakable text found after cleaning Markdown in ${check.name}.`,
      name: check.name,
      text: "",
      rawText,
      isMarkdown: true,
      emptyAfterStrip: true,
    };
  }
  return {
    ok: true,
    name: check.name,
    text,
    rawText,
    isMarkdown,
    markdownCleaned: isMarkdown && text !== rawText,
  };
}
function hasDraggedFiles(dt) {
  if (!dt) return false;
  if (dt.types) {
    const types = Array.isArray(dt.types) ? dt.types : Array.from(dt.types);
    if (types.includes("Files")) return true;
  }
  return !!(dt.files && dt.files.length > 0);
}

function init() {
  initialDraft = readDraft();
  favoriteTiers = readFavorites();
  const hasSavedText = !!(initialDraft && typeof initialDraft.text === "string");
  const ta = $("#text"), count = () => syncSelectionUi();
  ta.value = hasSavedText ? initialDraft.text : PRESETS[0][1]; count(); ta.oninput = count;
  const examples = $('.examples');
  const clearNotice = $('#clearNotice');
  const clearNoticeText = $('#clearNoticeText');
  const keepRawBtn = $('#keepRawImport');
  const undoClearBtn = $('#undoClear');
  let undoSnapshot = null;
  let rawImportState = null;
  const showClearBanner = (message = 'Text cleared.', canUndo = true, canKeepRaw = false) => {
    if (clearNoticeText) clearNoticeText.textContent = message;
    if (keepRawBtn) keepRawBtn.hidden = !canKeepRaw;
    if (undoClearBtn) undoClearBtn.hidden = !canUndo;
    if (clearNotice) clearNotice.hidden = false;
  };
  const hideClearBanner = () => {
    rawImportState = null;
    if (keepRawBtn) keepRawBtn.hidden = true;
    if (clearNotice) clearNotice.hidden = true;
  };
  const replaceText = text => {
    stopPlayback();
    examples.open = false;
    let sawInput = false;
    const onInput = () => { sawInput = true; };
    ta.addEventListener('input', onInput);
    ta.focus();
    if (typeof ta.select === 'function') ta.select();
    else if (typeof ta.setSelectionRange === 'function') ta.setSelectionRange(0, ta.value.length);
    let inserted = false;
    if (typeof document.execCommand === 'function') {
      try {
        inserted = !!document.execCommand('insertText', false, text);
      } catch (_) {
        inserted = false;
      }
    }
    if (!inserted || ta.value !== text) {
      ta.value = text;
    }
    if (typeof ta.removeEventListener === 'function') ta.removeEventListener('input', onInput);
    if (!sawInput) ta.dispatchEvent(new Event('input'));
  };
  const P = $('#presets');
  PRESETS.forEach(([name, text, presetLang]) => {
    const button = el('button', 'opt', name);
    button.type = 'button';
    button.setAttribute('role', 'menuitem');
    button.onclick = () => {
      const prev = ta.value;
      if (prev && prev !== text) undoSnapshot = prev;
      const targetLang = presetLang === 'multi' ? 'multi' : presetLang === 'en' ? 'en' : presetLang === 'ne-en' ? 'ne-en' : 'ne';
      const curTier = tier();
      if (targetLang !== 'multi' && curTier && !tierSupportsLang(curTier, targetLang)) {
        selectTier(lastTierForLang(targetLang), { preserveText: true });
      }
      replaceText(text);
      flushDraftSave();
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
        const prev = ta.value;
        if (prev && prev !== enSample[1]) undoSnapshot = prev;
        $('#msg').textContent = '';
        replaceText(enSample[1]);
        flushDraftSave();
      }
    };
  }
  document.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && $('#studio').classList.contains('on')) {
      e.preventDefault();
      nextSpeakForceFull = !!e.shiftKey;
      try {
        $('#go').click();
      } finally {
        nextSpeakForceFull = false;
      }
    }
  });
  const onTextSelectionEvent = () => {
    clearGoSelectionSnapshot();
    syncSelectionUi();
  };
  if (typeof ta.addEventListener === 'function') {
    ta.addEventListener('select', onTextSelectionEvent);
    ta.addEventListener('keyup', onTextSelectionEvent);
    ta.addEventListener('mouseup', onTextSelectionEvent);
    ta.addEventListener('focus', syncSelectionUi);
  }
  document.addEventListener('selectionchange', () => {
    if (document.activeElement === ta) clearGoSelectionSnapshot();
    syncSelectionUi();
  });
  const goBtn = $("#go");
  if (goBtn && typeof goBtn.addEventListener === 'function') {
    goBtn.addEventListener('pointerdown', () => {
      sawGoPointerDown = true;
      captureGoSelection();
    });
    goBtn.addEventListener('mousedown', () => {
      if (!sawGoPointerDown) captureGoSelection();
    });
  }
  ta.addEventListener('input', () => {
    clearGoSelectionSnapshot();
    $('#msg').textContent = '';
    hideClearBanner();
    const curTier = tier();
    if (curTier) ta.lang = htmlLangFor(tierLang(curTier), ta.value);
    syncSelectionUi();
    scheduleDraftSave();
  });
  $('#clearText').onclick = () => {
    const prev = ta.value;
    if (!prev) { ta.focus(); return; }
    undoSnapshot = prev;
    replaceText('');
    flushDraftSave();
    showClearBanner('Text cleared.', true);
  };
  if (undoClearBtn) {
    undoClearBtn.onclick = () => {
      if (undoSnapshot === null) return;
      const restored = undoSnapshot;
      undoSnapshot = null;
      hideClearBanner();
      replaceText(restored);
      flushDraftSave();
    };
  }
  if (keepRawBtn) {
    keepRawBtn.onclick = () => {
      if (!rawImportState) return;
      const { name, rawText, applyUndoOnRaw } = rawImportState;
      rawImportState = null;
      if (applyUndoOnRaw) {
        const prev = ta.value;
        undoSnapshot = prev.length > 0 ? prev : null;
      }
      const canUndo = undoSnapshot !== null;
      const msg = $('#msg');
      if (msg) msg.textContent = '';
      replaceText(rawText);
      flushDraftSave();
      showClearBanner(`Kept raw Markdown from ${name}.`, canUndo, false);
    };
  }
  const importBtn = $('#importFile');
  const importInput = $('#importFileInput');
  const editorPane = typeof ta.closest === 'function' ? (ta.closest('.editor') || $('.editor')) : $('.editor');
  const importLocalFile = async file => {
    rawImportState = null;
    if (keepRawBtn) keepRawBtn.hidden = true;
    const res = await readImportFileText(file);
    if (!res.ok) {
      const msg = $('#msg');
      if (msg) msg.textContent = res.error;
      if (res.emptyAfterStrip && res.rawText) {
        rawImportState = { name: res.name, rawText: res.rawText, applyUndoOnRaw: true };
        showClearBanner(`No speakable text in ${res.name} after cleaning Markdown.`, false, true);
      }
      return false;
    }
    const prev = ta.value;
    const hasPrev = prev.length > 0;
    undoSnapshot = hasPrev ? prev : null;
    replaceText(res.text);
    flushDraftSave();
    if (res.markdownCleaned) {
      rawImportState = { name: res.name, rawText: res.rawText, applyUndoOnRaw: false };
      showClearBanner(`Imported ${res.name} (Markdown syntax cleaned).`, hasPrev, true);
    } else {
      showClearBanner(`Imported ${res.name}.`, hasPrev, false);
    }
    return true;
  };
  if (importBtn && importInput) {
    importBtn.onclick = () => importInput.click();
    importInput.addEventListener('change', async () => {
      const file = importInput.files && importInput.files[0];
      importInput.value = '';
      if (!file) return;
      await importLocalFile(file);
    });
  }
  const dropZone = editorPane || ta;
  if (dropZone && typeof dropZone.addEventListener === 'function') {
    let dragDepth = 0;
    const setDragState = on => {
      if (editorPane && editorPane.classList) editorPane.classList.toggle('is-dragover', on);
      if (ta && ta.classList) ta.classList.toggle('is-dragover', on);
    };
    dropZone.addEventListener('dragenter', e => {
      if (!hasDraggedFiles(e.dataTransfer)) return;
      e.preventDefault();
      dragDepth++;
      setDragState(true);
    });
    dropZone.addEventListener('dragover', e => {
      if (!hasDraggedFiles(e.dataTransfer)) return;
      e.preventDefault();
      if (e.dataTransfer) {
        try { e.dataTransfer.dropEffect = 'copy'; } catch (_) {}
      }
      setDragState(true);
    });
    dropZone.addEventListener('dragleave', e => {
      if (dragDepth > 0) dragDepth--;
      if (dragDepth === 0) setDragState(false);
    });
    dropZone.addEventListener('drop', async e => {
      const files = e.dataTransfer && e.dataTransfer.files;
      const isFileDrop = hasDraggedFiles(e.dataTransfer) || !!(files && files.length > 0);
      dragDepth = 0;
      setDragState(false);
      if (!isFileDrop) return;
      e.preventDefault();
      const file = files && files[0];
      if (!file) return;
      await importLocalFile(file);
    });
  }
  SLIDERS.forEach(([k, n, lo, hi, step, def, u]) => { const w = el("div", "slider-row", `<label for="r_${k}">${n}</label><span class="m3-slider"><input type="range" id="r_${k}" min="${lo}" max="${hi}" step="${step}" value="${def}"></span><b id="v_${k}">${def}${u}</b>`); $("#primarySliders").appendChild(w); w.querySelector("input").oninput = e => { $("#v_" + k).textContent = (+e.target.value).toFixed(2) + u; flushDraftSave(); }; });
  $("#reset").onclick = () => { resetSliders(); flushDraftSave(); };
  resetSliders();
  if (initialDraft && initialDraft.sliders) applySavedSliders(initialDraft.sliders);
  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("pagehide", () => {
      stopVoicePreview();
      flushDraftSave();
    });
  }
  const voiceMenu = $("#voiceMenu");
  if (voiceMenu && typeof voiceMenu.addEventListener === "function") {
    voiceMenu.addEventListener("toggle", () => {
      if (voiceMenu.open) ensurePreviewManifest();
      else stopVoicePreview();
    });
  }
  const voiceSearch = $("#voiceSearch");
  if (voiceSearch && typeof voiceSearch.addEventListener === "function") {
    voiceSearch.addEventListener("input", () => {
      voiceFilterState.query = String(voiceSearch.value || "");
      renderVoiceMenu();
    });
  }
  const voiceControls = $("#voiceControls");
  if (voiceControls && typeof voiceControls.addEventListener === "function") {
    voiceControls.addEventListener("click", e => {
      const btn = e && e.target && typeof e.target.closest === "function" ? e.target.closest("[data-voice-filter]") : null;
      if (!btn) return;
      voiceFilterState.filter = btn.getAttribute("data-voice-filter") || "all";
      syncFilterChips(voiceControls, "data-voice-filter", voiceFilterState.filter);
      renderVoiceMenu();
    });
  }
  const modelSearch = $("#modelSearch");
  if (modelSearch && typeof modelSearch.addEventListener === "function") {
    modelSearch.addEventListener("input", () => {
      modelFilterState.query = String(modelSearch.value || "");
      renderModelList();
    });
  }
  const modelControls = $("#modelControls");
  if (modelControls && typeof modelControls.addEventListener === "function") {
    modelControls.addEventListener("click", e => {
      const btn = e && e.target && typeof e.target.closest === "function" ? e.target.closest("[data-model-filter]") : null;
      if (!btn) return;
      modelFilterState.filter = btn.getAttribute("data-model-filter") || "all";
      syncFilterChips(modelControls, "data-model-filter", modelFilterState.filter);
      renderModelList();
    });
  }
  if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
    document.addEventListener("sknav", e => {
      stopVoicePreview();
      if (e && e.detail === "models") ensurePreviewManifest();
    });
  }
  if (typeof location !== "undefined" && location.hash === "#models") {
    ensurePreviewManifest();
  }
  $("#go").onclick = () => speak(); $("#dl").onclick = e => { e.preventDefault(); download(); };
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
    tiersLoaded = true;
    pruneUnknownFavorites();
    if (initialDraft && initialDraft.tier && TIERS.some(t => t.id === initialDraft.tier)) {
      st.tier = initialDraft.tier;
    }
    renderTiers();
    syncTierLang(tier(), { preserveText: true });
    renderStorage();
    Sakhiya.warm(st.tier);
  }).catch(() => { $("#msg").textContent = "Could not load the model list."; });
}
init();

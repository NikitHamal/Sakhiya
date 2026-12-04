/* Sakhiya Studio: model + voice pickers and live on-device synthesis. The engine lives in tts.js. */
const $ = s => document.querySelector(s), el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h !== undefined) e.innerHTML = h; return e; };
window.$ = $;
const tts = new SakhiyaWeb();
const st = { lang: "auto", voice: "sakhiya", tier: "sakhiya_new_v2b" };
window.st = st;
let TIERS = { tiers: [] }, CFG = null;
const LANGS = [];   // Nepali only: no language picker
const SHORT = {
  sakhiya_v3_polished: "Experimental · expressive polish (9.7M)",
  sakhiya_v3: "Experimental · single-voice baseline (9.7M)",
  sakhiya_new_v2b: "Recommended · natural tempo, pauses and emphasis",
  sakhiya_micro1m_a2: "Experimental · 1M params, full-band anchors",
  sakhiya_pico1m_b: "Experimental · smallest, 1M params",
  sakhiya_new_v2c: "Experimental · 9.7M, 8-style",
  sakhiya_new_v2: "Clear short phrases and questions"
};
const VOICE_FALLBACK = { sakhiya: ["सखिया", "Sakhiya", "f"] };
const PRESETS = [
["समाचार · बुलेटिन","नमस्ते सबैजनालाई। म सखिया तपाईंको समाचार वाचक। आजको विशेष प्राविधिक बुलेटिनमा हामी विश्वभर भइरहेका कृत्रिम बुद्धिमत्ता अर्थात एआईका नवीनतम उपलब्धिहरू, नेपाली प्रविधि क्षेत्रको तीव्र विकास र मोबाइल एप्लिकेसन निर्माणमा आएका नयाँ परिवर्तनहरूबारे विस्तृत चर्चा गर्नेछौँ। प्रविधिको दुनियाँ हरेक दिन नयाँ मोड लिइरहेको छ र त्यसको प्रत्यक्ष प्रभाव हाम्रो दैनिक जीवन, शिक्षा र व्यवसायमा पर्न थालेको छ।","ne"],
["समाचार · एआई","दोस्रो समाचार नयाँ पुस्ताका एआई मोडेलहरू बारे छ। गुगलले जेमिनाई फोर नियोन नाम गरेको अत्यन्तै छरितो र शक्तिशाली नयाँ एआई मोडेल सार्वजनिक गरेको छ। जटिल तर्क गर्न लामो कोड लेख्न र धेरै चरण भएका अनुसन्धानात्मक कामहरू छिटो सम्पन्न गर्न यो मोडेल विशेष रूपमा तयार पारिएको बताइएको छ। यस्तै ओपन एआईले पनि जीपीटी सिक्स पोइन्ट टु नाम गरेका नयाँ संस्करणहरू ल्याउँदै प्रयोगकर्ताको तर्फबाट सुरक्षित रूपमा अनलाइन किनमेल गर्न मिल्ने च्याटजिपिटी वालेट सुविधा सुरु गर्ने घोषणा गरेको छ।","ne"],
["समाचार · सेयर बजार","पहिलो समाचार कृत्रिम बुद्धिमत्ता बृहत र विश्व सेयर बजारसँग सम्बन्धित छ। प्रसिद्ध एआई अनुसन्धान कम्पनी एन्थ्रोपिकको सेयर बजारमा कारोबार खुलेको पहिलो दिनमै १७ प्रतिशतले उल्लेखनीय वृद्धि भएको छ। तर लगानीकर्ताहरूको नाफा सुरक्षित गर्ने होडबाजीका कारण अर्को दिन करिब १४ प्रतिशतले गिरावट आयो जसले गर्दा अन्य प्रमुख प्रविधि कम्पनीहरूको सेयर मूल्यमा समेत ठूलो उतारचढाव देखिएको छ। विश्लेषकहरूका अनुसार एआई पूर्वाधारमा भइरहेको अर्बौँ डलरको लगानीले आगामी त्रैमासिकमा बजारलाई थप संवेदनशील बनाउने निश्चित छ।","ne"],
["समाचार · जलविद्युत","नेपाल विद्युत प्राधिकरणले आगामी वर्षायाममा थप चार सय पचास मेगावाट स्वच्छ जलविद्युत ऊर्जा छिमेकी मुलुकहरूमा निर्यात गर्ने महत्त्वाकांक्षी योजना सार्वजनिक गरेको छ।","ne"],
["समाचार · बैंकिङ","नेपाल राष्ट्र बैंकका अनुसार पछिल्लो एक वर्षमा मोबाइल बैंकिङ र क्यूआर कोडमार्फत हुने डिजिटल कारोबारमा उल्लेखनीय वृद्धि भएसँगै साइबर सुरक्षामा विशेष सतर्कता अपनाइएको छ।","ne"],
["समाचार · मौसम","पश्चिमी वायुको सामान्य प्रभावका कारण आज काठमाडौँ उपत्यका लगायत पहाडी भूभागमा मौसम आंशिक बदली रहे पनि आन्तरिक तथा अन्तर्राष्ट्रिय हवाई उडानहरू नियमित रूपमा सञ्चालन भइरहेका छन्।","ne"]];
// Sliders are multipliers on the build's recommended delivery (1.00 = recommended).
const SLIDERS = [["rate", "Speed", .7, 1.5, .01, 1, "×"], ["pause_scale", "Pauses", .3, 2.5, .01, 1, "×"], ["pitch_scale", "Expressiveness", .5, 1.8, .01, 1, "×"], ["pitch_shift", "Pitch", -.6, .6, .01, 0, ""], ["energy_scale", "Projection", .6, 1.6, .01, 1, "×"]];
const put = (id, t) => { const n = $(id).lastElementChild; if (n) n.textContent = t; };
const fmtMb = m => m < 1 ? Math.round(m * 1000) + " KB" : m.toFixed(m < 10 ? 1 : 0) + " MB";
const fmtBytes = b => b < 1024 ? b + " B" : b < 1048576 ? (b / 1024).toFixed(0) + " KB" : (b / 1048576).toFixed(1) + " MB";
function tierForUrl(url) { const t = TIERS.tiers.find(x => url.includes("/" + x.dir.replace(/\/$/, "") + "/")); return t || null; }
async function refreshTierBadges(files) {
  if (!window.MC || !MC.supported) return;
  files = files || await MC.list();
  document.querySelectorAll("#tiers .tier").forEach(b => {
    const t = TIERS.tiers.find(x => x.id === b.dataset.id);
    const s = b.querySelector(".saved");
    if (s) s.hidden = !(t && files.some(f => f.url.includes("/" + t.dir.replace(/\/$/, "") + "/")));
  });
}
async function renderStorage() {   // list the models kept on this device, with per-model removal
  const box = $("#storage"), tot = $("#storageTotal"); if (!box) return;
  if (!window.MC || !MC.supported) { box.innerHTML = '<p class="muted">This browser cannot keep models between visits.</p>'; if (tot) tot.textContent = ""; return; }
  const files = await MC.list(), groups = new Map();
  await refreshTierBadges(files);
  for (const f of files) {
    const t = tierForUrl(f.url), key = t ? t.id : "other", g = groups.get(key) || { label: t ? t.label : "Other files", bytes: 0, files: [] };
    g.bytes += f.bytes; g.files.push(f.url); groups.set(key, g);
  }
  const total = files.reduce((n, f) => n + f.bytes, 0);
  if (tot) tot.textContent = total ? fmtBytes(total) : "";
  if (!groups.size) { box.innerHTML = '<p class="muted">No models stored yet. They are kept automatically after the first use.</p>'; return; }
  box.innerHTML = "";
  for (const g of groups.values()) {
    const row = el("div", "row", `<span class="ms">memory</span><span class="tx"><b>${g.label}</b><small>${fmtBytes(g.bytes)} · ${g.files.length} file${g.files.length > 1 ? "s" : ""}</small></span><button class="icon-btn" aria-label="Remove ${g.label}"><span class="ms">delete</span></button>`);
    row.querySelector("button").onclick = async () => { for (const u of g.files) await MC.remove(u); renderStorage(); };
    box.appendChild(row);
  }
  const kept = await MC.persisted();
  box.appendChild(el("p", "muted", kept ? "Kept on this device until you remove them." : "Stored on this device; the browser may clear them if storage runs low."));
}

function radio(box, items, key, cb) {   // items: [value, innerHTML]
  box.innerHTML = "";
  items.forEach(([v, h]) => { const b = el("button", "chip", h); b.type = "button"; b.setAttribute("role", "radio"); b.setAttribute("aria-checked", String(st[key] === v)); b.onclick = () => { st[key] = v; [...box.children].forEach(c => c.setAttribute("aria-checked", String(c === b))); cb && cb(v); }; box.appendChild(b); });
}
function setSliders() { SLIDERS.forEach(([k, , , , , d, u]) => { const r = $("#r_" + k); r.value = d; $("#v_" + k).textContent = (+r.value).toFixed(2) + u; }); }
function syncChantControls() { document.querySelectorAll("#sliders [data-only=sa]").forEach(w => w.hidden = st.lang === "ne"); }
const tier = () => TIERS.tiers.find(t => t.id === st.tier) || TIERS.tiers[0] || { dir: "models_sakhiya_new2b/", variant: "tiny" };
function renderVoices(cfg) {
  const box = $("#voices"), card = $("#voicecard"); box.innerHTML = "";
  let sp = cfg && cfg.speakers ? cfg.speakers.map(s => ({ name: s.name, label: s.label || s.name, g: s.gender || "f" })) : [];
  if (cfg && cfg.lock_voice) sp = sp.filter(s => s.name === (cfg.default_speaker || "sakhiya")).slice(0, 1);
  card.hidden = sp.length < 2;
  if (!sp.some(s => s.name === st.voice)) st.voice = (cfg && cfg.default_speaker) || (sp[0] && sp[0].name) || "sakhiya";
  sp.forEach(s => {
    const nm = (s.label || s.name).split(" · "), b = el("button", "voice", `<span class="av">${(nm[0] || "S")[0]}</span><b>${nm[nm.length - 1]}</b><small>${s.g === "m" ? "Male" : "Female"}</small>`);
    b.type = "button"; b.dataset.g = s.g; b.setAttribute("role", "radio"); b.setAttribute("aria-checked", String(st.voice === s.name));
    b.onclick = () => { st.voice = s.name; [...box.children].forEach(c => c.setAttribute("aria-checked", String(c === b))); }; box.appendChild(b);
  });
}
function setLangs(c) { const L = c && c.bilingual ? [["auto", "Auto · EN + नेपाली"], ["en", "English"], ["ne", "नेपाली"]] : LANGS; if (!L.some(x => x[0] === st.lang)) st.lang = "auto"; radio($("#langs"), L, "lang", syncChantControls); }
const TAGS = [["<laugh>", "😄 laugh"], ["<chuckle>", "🙂 chuckle"], ["<sigh>", "😮‍💨 sigh"], ["<hmm>", "🤔 hmm"], ["<uhhuh>", "👍 uh-huh"], ["<surprise>", "😲 surprise"], ["<huh>", "❓ huh"]];
function renderTags(c) {   // v22: expressive tag chips, only for builds whose symbol table has the tag tokens
  const bar = $("#tagbar"); if (!bar) return; const on = !!(c && c.symbols && c.symbols.includes("<laugh>")); bar.hidden = !on; bar.innerHTML = ""; if (!on) return;
  TAGS.forEach(([t, l]) => { const b = el("button", "tagchip", l); b.type = "button"; b.title = "insert " + t; b.onclick = () => { const ta = $("#text"), a = ta.selectionStart || 0, z = ta.selectionEnd || a; ta.value = ta.value.slice(0, a) + (a && !/\s$/.test(ta.value.slice(0, a)) ? " " : "") + t + " " + ta.value.slice(z); ta.focus(); }; bar.appendChild(b); });
}
function loadVoices() { const t = tier(); fetch(t.dir + "config.json").then(r => r.json()).then(c => { CFG = c; renderVoices(c); setLangs(c); renderTags(c); }).catch(() => renderVoices(null)); }
function renderTiers() {
  const box = $("#tiers"); box.innerHTML = "";
  TIERS.tiers.forEach(t => {
    const b = el("button", "tier", `<span class="radio"></span><span class="tx"><b>${t.label}</b><small>${SHORT[t.id] || t.desc.split(" · ")[0]}</small></span><span class="ms saved" title="Saved on this device" hidden>check_circle</span><span class="mb">${fmtMb(t.mb)}</span>`);
    b.dataset.id = t.id;
    b.type = "button"; b.disabled = !t.ready; b.setAttribute("role", "radio"); b.setAttribute("aria-checked", String(st.tier === t.id));
    b.onclick = () => { st.tier = t.id; [...box.children].forEach(c => c.setAttribute("aria-checked", String(c === b))); put("#mdl", "loads on next Speak"); loadVoices(); };
    box.appendChild(b);
  });
  const ts = $("#tierstate"); if (ts) ts.innerHTML = TIERS.tiers.map(t => `<p><b>${t.label}</b> · ${fmtMb(t.mb)} · ${SHORT[t.id] || ""}</p>`).join("");
}
function init() {
  $("#text").value = PRESETS[0][1]; $("#count").textContent = $("#text").value.length; $("#text").oninput = e => $("#count").textContent = e.target.value.length;
  radio($("#langs"), LANGS, "lang", syncChantControls);
  const P = $("#presets"); PRESETS.forEach(([n, t, l]) => { const b = el("button", "chip", n); b.type = "button"; b.onclick = () => { $("#text").value = t; $("#count").textContent = t.length; st.lang = l; radio($("#langs"), LANGS, "lang", syncChantControls); syncChantControls(); }; P.appendChild(b); });
  SLIDERS.forEach(([k, n, lo, hi, step, def, u, only]) => { const w = el("div", "", `<label for="r_${k}">${n}<b id="v_${k}">${def}${u}</b></label><input type="range" id="r_${k}" min="${lo}" max="${hi}" step="${step}" value="${def}">`); if (only) w.dataset.only = only; $("#sliders").appendChild(w); w.querySelector("input").oninput = e => $("#v_" + k).textContent = (+e.target.value).toFixed(2) + u; });
  $("#reset").onclick = setSliders;
  const cm = $("#clearModels"); if (cm) cm.onclick = async () => { if (window.MC) { await MC.clear(); renderStorage(); } };
  setSliders(); syncChantControls(); renderTiers(); loadVoices(); renderStorage();
  fetch("tiers.json", { cache: "no-cache" }).then(r => r.json()).then(j => { TIERS = j; if (!TIERS.tiers.some(t => t.id === st.tier)) st.tier = TIERS.tiers[0].id; renderTiers(); loadVoices(); renderStorage(); }).catch(() => {});
  const th = $("#theme"); th.onclick = () => { const n = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = n; try { localStorage.setItem("theme", n); } catch (e) {} };
}
async function boot() {
  const t = tier();
  const cached = window.MC && MC.supported ? await MC.cachedBytes("/" + t.dir.replace(/\/$/, "") + "/") : 0;
  if (tts.variant !== t.variant || tts.base !== t.dir || !tts.cfg) { put("#mdl", cached ? `${t.label} · loading from this device…` : `downloading ${t.mb || 31} MB…`); $("#golbl").textContent = cached ? "Loading model…" : "Downloading model…"; await new Promise(r => setTimeout(r, 20)); }
  await (SK.F || SK.load()); await tts.init(t.variant, t.dir);
  put("#mdl", `${t.label} · ${t.mb ? fmtMb(t.mb) : ""} ready` + (cached ? " · from device" : "") + (tts.loadMs ? ` · ${(tts.loadMs / 1000).toFixed(1)} s` : ""));
  renderStorage();
}
function tone(prop, fb) { const v = getComputedStyle(document.documentElement).getPropertyValue(prop).trim() || fb, m = /^#?([0-9a-f]{6})$/i.exec(v); return m ? [0, 2, 4].map(i => parseInt(m[1].slice(i, i + 2), 16)) : [0, 88, 223]; }
function drawWave(w) {
  const c = $("#wavc"), g = c.getContext("2d"), p = tone("--md-primary", "#0058df"); c.width = (c.clientWidth || 300) * 2; c.height = 128; g.clearRect(0, 0, c.width, c.height);
  g.fillStyle = `rgb(${p})`; const n = c.width, s = Math.max(1, Math.floor(w.length / n));
  for (let x = 0; x < n; x++) { let m = 0; for (let i = 0; i < s; i += 8) m = Math.max(m, Math.abs(w[x * s + i] || 0)); g.fillRect(x, 64 - m * 60, 1, Math.max(2, m * 120)); }
}
function drawMel(parts) {
  const c = $("#mel"), g = c.getContext("2d"), F = parts.reduce((n, p) => n + p.F, 0), M = parts[0] && parts[0].F ? Math.round(parts[0].d.length / parts[0].F) || 80 : 80, p = tone("--md-primary", "#0058df"), b = tone("--md-surface-container-low", "#f0f4fe");
  c.width = Math.max(F, 10); c.height = M; const im = g.createImageData(c.width, M); let x0 = 0;
  for (const q of parts) { for (let f = 0; f < q.F; f++) for (let m = 0; m < M; m++) { const v = Math.pow(Math.max(0, Math.min(1, (q.d[m * q.F + f] + 9) / 8.5)), 1.4), i = (((M - 1 - m) * c.width) + x0 + f) * 4; for (let k = 0; k < 3; k++) im.data[i + k] = b[k] + (p[k] - b[k]) * v; im.data[i + 3] = 255; } x0 += q.F; }
  g.putImageData(im, 0, 0);
}
async function speak() {
  const btn = $("#go"); btn.disabled = true; btn.classList.add("busy"); $("#golbl").textContent = "Speaking…"; await new Promise(r => setTimeout(r, 30));
  try {
    await boot();
    const spkId = (tts.cfg.spk2id || {})[st.voice] ?? Number(tts.cfg.default_spk || 0);
    const chant = st.lang === "sa", base = Object.assign({}, STYLES[chant ? "vedic_chant" : "neutral"]);
    const o = { lang: st.lang, spk: spkId, style: chant ? "vedic_chant" : "neutral" }, v = {}; SLIDERS.forEach(([k]) => v[k] = +$("#r_" + k).value);
    // Builds with per-token controls (v2b family) are tuned for a faster 1.12 base tempo; older builds keep 1.0.
    const ctl = tts.sess && tts.sess.single && tts.sess.single.inputNames && tts.sess.single.inputNames.includes("dur_mult");
    o.rate = (chant ? base.rate : (tts.cfg.base_rate ?? (ctl ? 1.12 : 1.0))) * v.rate; o.pause_scale = base.pause_scale * v.pause_scale; o.pitch_scale = base.pitch_scale * v.pitch_scale;
    o.pitch_shift = (ctl ? -0.02 : base.pitch_shift) + v.pitch_shift; o.energy_scale = base.energy_scale * v.energy_scale;
    if (window.StudioV6 && window.StudioV6.cartridge && window.StudioV6.cartridge() && window.StudioV6.cartridge().contour) o.contour = window.StudioV6.cartridge().contour;
    const r = await tts.say($("#text").value, o);
    const url = URL.createObjectURL(wavBlob(r.wav, r.sr));
    $("#player").src = url; $("#player").play(); $("#dl").href = url; $("#dl").hidden = false;
    drawWave(r.wav); if (r.mel) drawMel(r.mel); else { const c = $("#mel"), g = c.getContext("2d"); g.clearRect(0, 0, c.width, c.height); }
    put("#rtf", `RTF ${r.rtf.toFixed(2)} · ${(r.wav.length / r.sr).toFixed(1)} s in ${(r.ms / 1000).toFixed(1)} s`);
    $("#norm").textContent = "Normalised: " + r.norm; $("#ph").textContent = r.phones; $("#msg").textContent = "";
  } catch (e) { $("#msg").textContent = "Error: " + e.message; console.error(e); }
  btn.disabled = false; btn.classList.remove("busy"); $("#golbl").textContent = "Speak";
}
init(); $("#go").onclick = speak;

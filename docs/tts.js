// Sakhiya in-browser synthesis: onnxruntime-web (WASM, CPU only) + iSTFT. No server involved.
const ORT_URL = self.SAKHIYA_ORT || "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
async function modelBytes(url, onProgress) {   // served from the persistent on-device cache when available
  if (window.MC) return new Uint8Array(await window.MC.get(url, false, onProgress));
  const r = await fetch(url); if (!r.ok) throw new Error("HTTP " + r.status + " " + url);
  if (onProgress && r.body && typeof r.body.getReader === "function") {
    const cl = r.headers && r.headers.get ? r.headers.get("content-length") : null;
    const total = cl && /^\d+$/.test(cl.trim()) ? Number(cl) : 0;
    const reader = r.body.getReader(), chunks = [];
    let loaded = 0;
    try { onProgress({ loaded: 0, total, cached: false, url }); } catch (_) {}
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength) {
        chunks.push(value);
        loaded += value.byteLength;
        try { onProgress({ loaded, total, cached: false, url }); } catch (_) {}
      }
    }
    const out = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) { out.set(chunk, offset); offset += chunk.byteLength; }
    return out;
  }
  const buf = await r.arrayBuffer();
  if (onProgress) { try { onProgress({ loaded: buf.byteLength, total: buf.byteLength, cached: false, url }); } catch (_) {} }
  return new Uint8Array(buf);
}
async function createSessionWithFallback(bytes, label) {
  try { return await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }); }
  catch (err) {
    console.warn(`ORT session create with graphOptimizationLevel="all" failed for ${label}; retrying with "basic":`, err && err.message ? err.message : err);
    return await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "basic" });
  }
}
function resolveUrl(base, rel) {
  if (/^https?:\/\//i.test(base)) return new URL(rel, base).href;
  if (typeof location !== "undefined" && location.href) return new URL(rel, new URL(base, location.href)).href;
  const p = new URL(rel, "http://local/" + base.replace(/^\/+/, "")).pathname;
  return base.startsWith("/") ? p : p.replace(/^\/+/, "");
}
function isBilingualConfig(c) {
  if (!c) return false;
  if (c.lang === "ne-en") return true;
  if (c.vocab === "bi79" || c.vocab === "bi81") return true;
  if (Array.isArray(c.symbols) && c.symbols.length >= 79 && c.symbols[1] === "|") return true;
  return false;
}
const LAYA_NE_MAX_WORDS = 14;
const LAYA_MAX_FRAMES = 750;
const LAYA_CROSSFADE_MS = 15;
const NEPALI_CLAUSE_MARKERS = new Set([
  "र", "तर", "अनि", "वा", "अथवा", "कि", "किनभने", "किनकि", "तथा", "एवं",
  "पनि", "भने", "तैपनि", "यद्यपि", "जब", "जसले", "जसको", "जसबाट", "जसमा",
  "जहाँ", "त्यसैले", "त्यसकारण", "अतः", "साथै", "बरु", "नत्र", "नत्रभने",
  "यदि", "ताकि", "जबकि", "जसरी", "त्यसपछि", "यसैले", "यसकारण", "अर्थात्",
]);
const NON_NUMERIC_COMMA_RE = /(?<![0-9०-९])\s*,\s*|\s*,\s*(?![0-9०-९])/;

function splitNepaliClauseWithKind(text, maxWords = LAYA_NE_MAX_WORDS) {
  const ws = String(text || "").trim().split(/\s+/).filter(Boolean);
  if (ws.length <= maxWords) return ws.length ? [{ text: ws.join(" "), afterPunct: false }] : [];
  const out = [];
  let pos = 0;
  while (pos < ws.length) {
    const rem = ws.length - pos;
    if (rem <= maxWords) {
      out.push({ text: ws.slice(pos).join(" "), afterPunct: false });
      break;
    }
    const k = Math.ceil(rem / maxWords);
    const ideal = Math.round(rem / k);
    const minTail = rem >= 8 ? 4 : 1;
    const maxIdx = Math.min(maxWords, rem - minTail);
    const minIdx = Math.min(maxIdx, Math.max(minTail, rem - (k - 1) * maxWords));
    let bestIdx = Math.max(minIdx, Math.min(maxIdx, ideal));
    let bestRank = 3; // 1 = comma/clause punctuation, 2 = Nepali conjunction/marker, 3 = midpoint
    let bestDist = Infinity;
    for (let idx = minIdx; idx <= maxIdx; idx++) {
      const prevWord = ws[pos + idx - 1];
      const nextWord = ws[pos + idx];
      const prevClean = prevWord.replace(/^["'“‘(\[]+|["'”’)\]]+$/g, "");
      const nextClean = nextWord.replace(/^["'“‘(\[]+|["'”’)\],;—–:]+$/g, "");
      const isNumericComma = /[0-9०-९],$/.test(prevClean) && /^[0-9०-९]/.test(nextClean);
      let rank = 3;
      if (/[,;—–:]$/.test(prevClean) && !isNumericComma) {
        rank = 1;
      } else if (NEPALI_CLAUSE_MARKERS.has(nextClean)) {
        rank = 2;
      }
      const dist = Math.abs(idx - ideal);
      if (rank < bestRank || (rank === bestRank && dist < bestDist)) {
        bestRank = rank;
        bestDist = dist;
        bestIdx = idx;
      }
    }
    out.push({ text: ws.slice(pos, pos + bestIdx).join(" "), afterPunct: bestRank === 1 });
    pos += bestIdx;
  }
  return out;
}

function splitNepaliClause(text, maxWords = LAYA_NE_MAX_WORDS) {
  return splitNepaliClauseWithKind(text, maxWords).map(p => p.text);
}

function planNepaliLayaChunks(sentChunks, { isBi = false, evalClean = false, disableCap = false, maxWords = LAYA_NE_MAX_WORDS } = {}) {
  const clauseRe = isBi ? /[A-Za-z0-9\u0900-\u097F]/ : /[\u0900-\u097F]/;
  const chunks = [];
  for (const sc of sentChunks) {
    const scWords = sc.text.trim().split(/\s+/).filter(Boolean);
    if (disableCap || scWords.length <= maxWords) {
      chunks.push({
        text: sc.text,
        gapMs: sc.gapMs,
        rateMult: sc.rateMult,
        forcedSplit: false,
      });
      continue;
    }
    const rawParts = splitNepaliClauseWithKind(sc.text, maxWords);
    const parts = rawParts.filter(p => clauseRe.test(p.text));
    const finalParts = parts.length ? parts : [{ text: sc.text, afterPunct: false }];
    for (let pi = 0; pi < finalParts.length; pi++) {
      const part = finalParts[pi];
      const isLast = pi === finalParts.length - 1;
      if (isLast) {
        chunks.push({
          text: part.text,
          gapMs: sc.gapMs,
          rateMult: sc.rateMult,
          forcedSplit: false,
        });
      } else if (part.afterPunct) {
        chunks.push({
          text: part.text,
          gapMs: 75,
          rateMult: sc.rateMult,
          forcedSplit: false,
        });
      } else {
        chunks.push({
          text: part.text,
          gapMs: 0,
          rateMult: sc.rateMult,
          forcedSplit: true,
        });
      }
    }
  }
  return chunks;
}

function predictLayaDurs(ids, durLog, pauseLogit, speed, { phoneSet, edgeSet, commaId, commaMin, maxLog, symMap, c, hid, from, to, chunkSpeed, vowelSet }) {
  const durs = new Array(ids.length);
  let T = 0;
  for (let i = 0; i < ids.length; i++) {
    const clamped = Math.max(0, Math.min(maxLog, durLog[i]));
    let fr = Math.max(1, Math.round(Math.expm1(clamped) / speed));
    const present = phoneSet.has(ids[i]) || edgeSet.has(ids[i]) || (pauseLogit[i] > 0);
    if (!present) fr = 0;
    if (commaId >= 0 && ids[i] === commaId && i > 0 && i < ids.length - 2) fr = Math.max(fr, commaMin);
    durs[i] = fr;
    T += fr;
  }
  if (!hid) {   // a word-ending छ was recorded about 14% longer than other word endings, and it is in most Nepali sentences
    const chh = symMap.get("tsʰ"), short = symMap.get("ʌ"), by = Number(typeof c.final_chha === "number" ? c.final_chha : 0.86);
    for (let i = 0; i + 1 < ids.length; i++) {
      if (ids[i] !== chh || ids[i + 1] !== short || phoneSet.has(ids[i + 2])) continue;
      for (const k of [i, i + 1]) { const d = Math.max(1, Math.round(durs[k] * by)); T += d - durs[k]; durs[k] = d; }
    }
  }
  if (hid && hid.least) {   // hold the vowels of a letter until it is long enough to be heard
    const least = Math.max(14, Math.round(hid.least / Math.max(0.7, chunkSpeed)));
    const isV = i => vowelSet.has(ids[i]);
    let all = 0, vowels = 0;
    for (let i = from; i < to; i++) { all += durs[i]; if (isV(i)) vowels += durs[i]; }
    const by = vowels ? Math.min(3, (vowels + Math.max(0, least - all)) / vowels) : 1;
    for (let i = from; i < to; i++) if (isV(i)) { const d = Math.round(durs[i] * by); T += d - durs[i]; durs[i] = d; }
  }
  return { durs, T };
}

function partitionTokenRangesByFrames(ids, durs, maxFrames, wordSepId, phoneSet, edgeSet) {
  const n = ids.length;
  let totalT = 0;
  for (let i = 0; i < n; i++) totalT += durs[i];
  if (totalT <= maxFrames || n <= 2) return [[0, n]];
  const pref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + durs[i];
  const isWordBoundaryAfter = (idx) => {
    if (idx <= 0 || idx >= n) return false;
    const prev = ids[idx - 1];
    if (edgeSet && edgeSet.has(prev)) return false;
    if (wordSepId >= 0 && prev === wordSepId) return true;
    if (phoneSet && !phoneSet.has(prev)) return true;
    return false;
  };
  const ranges = [];
  let start = 0;
  while (start < n) {
    const remT = pref[n] - pref[start];
    if (remT <= maxFrames) {
      ranges.push([start, n]);
      break;
    }
    const k = Math.ceil(remT / maxFrames);
    const targetT = remT / k;
    let maxEnd = start + 1;
    while (maxEnd < n && (pref[maxEnd + 1] - pref[start]) <= maxFrames) maxEnd++;
    if (maxEnd <= start) maxEnd = start + 1;
    let bestWordEnd = -1, bestWordDist = Infinity;
    let bestAnyEnd = maxEnd, bestAnyDist = Infinity;
    for (let idx = start + 1; idx <= maxEnd; idx++) {
      const segT = pref[idx] - pref[start];
      if (segT <= 0) continue;
      const dist = Math.abs(segT - targetT);
      if (isWordBoundaryAfter(idx) && dist < bestWordDist) {
        bestWordDist = dist;
        bestWordEnd = idx;
      }
      if (dist < bestAnyDist) {
        bestAnyDist = dist;
        bestAnyEnd = idx;
      }
    }
    const chosen = bestWordEnd > start ? bestWordEnd : bestAnyEnd;
    ranges.push([start, chosen]);
    start = chosen;
  }
  return ranges;
}

function concatLayaSegments(segments, sr, xfMs = LAYA_CROSSFADE_MS) {
  if (!segments.length) return new Float32Array(0);
  const xfLen = Math.round((xfMs * sr) / 1000);
  let total = 0;
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    let overlap = 0;
    if (i > 0) {
      const prev = segments[i - 1];
      if (prev.crossfadeAfter && prev.gap === 0) {
        const m = Math.min(xfLen, prev.wav.length, seg.wav.length);
        if (m >= 8) overlap = m;
      }
    }
    total += seg.wav.length - overlap + seg.gap;
  }
  const wav = new Float32Array(Math.max(0, total));
  let off = 0;
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    let overlap = 0;
    if (i > 0) {
      const prev = segments[i - 1];
      if (prev.crossfadeAfter && prev.gap === 0) {
        const m = Math.min(xfLen, prev.wav.length, seg.wav.length);
        if (m >= 8) overlap = m;
      }
    }
    if (overlap > 0) {
      const base = off - overlap;
      const denom = overlap - 1;
      for (let k = 0; k < overlap; k++) {
        const t = (Math.PI * 0.5 * k) / denom;
        wav[base + k] = wav[base + k] * Math.cos(t) + seg.wav[k] * Math.sin(t);
      }
      wav.set(seg.wav.subarray(overlap), off);
      off += seg.wav.length - overlap;
    } else {
      wav.set(seg.wav, off);
      off += seg.wav.length;
    }
    off += seg.gap;
  }
  return wav;
}
const STYLES = {
  neutral: { style_id: 0, rate: 0.96, pitch_shift: 0.0, pitch_scale: 1.12, energy_scale: 1.0, pause_scale: 1.0 },
  news: { style_id: 0, rate: 0.96, pitch_shift: -0.03, pitch_scale: 1.12, energy_scale: 1.06, pause_scale: 1.0 },
  conversational: { style_id: 1, rate: 1.00, pitch_shift: 0.04, pitch_scale: 1.32, energy_scale: 1.02, pause_scale: 0.88 },
  storytelling: { style_id: 2, rate: 0.90, pitch_shift: 0.02, pitch_scale: 1.32, energy_scale: 1.04, pause_scale: 1.35 },
  warm_soft: { style_id: 3, rate: 0.96, pitch_shift: -0.03, pitch_scale: 1.18, energy_scale: 0.92, pause_scale: 1.15 },
  slow_clear: { style_id: 3, rate: 0.78, pitch_shift: 0.0, pitch_scale: 1.0, energy_scale: 1.0, pause_scale: 1.3 },
  expressive: { style_id: 4, rate: 1.00, pitch_shift: 0.08, pitch_scale: 1.32, energy_scale: 1.08, pause_scale: 0.92 },
  vedic_chant: { style_id: 5, rate: 0.90, pitch_shift: 0.0, pitch_scale: 0.92, energy_scale: 1.04, pause_scale: 1.28 },
  chant: { style_id: 5, rate: 0.90, pitch_shift: 0.0, pitch_scale: 0.92, energy_scale: 1.04, pause_scale: 1.28 },  // Sanskrit recitation: flat tonic, measured laya, pada pauses
};
const TAG_ALIASES = {
  "<laugh>": "<laugh>", "<laughter>": "<laugh>",
  "<chuckle>": "<chuckle>", "<snicker>": "<chuckle>",
  "<sigh>": "<sigh>", "<hmm>": "<hmm>", "<uhhuh>": "<uhhuh>",
  "<surprise>": "<surprise>", "<gasp>": "<surprise>", "<huh>": "<huh>",
};
const TAG_RE = /(<(?:laugh|laughter|chuckle|snicker|sigh|hmm|uhhuh|surprise|gasp|huh)>)/i;
class FFT {  // radix-2 complex FFT used for the inverse real FFT of every vocoder frame
  constructor(n) { this.n = n; this.cos = new Float32Array(n / 2); this.sin = new Float32Array(n / 2); this.rev = new Uint32Array(n);
    for (let i = 0; i < n / 2; i++) { this.cos[i] = Math.cos(2 * Math.PI * i / n); this.sin[i] = Math.sin(2 * Math.PI * i / n); }
    const bits = Math.log2(n); for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); this.rev[i] = r; } }
  transform(re, im) {  // forward-style butterflies with +i twiddles (== unnormalised inverse DFT)
    const n = this.n, rev = this.rev;
    for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let size = 2; size <= n; size <<= 1) { const half = size >> 1, step = n / size;
      for (let i = 0; i < n; i += size) for (let j = 0, k = 0; j < half; j++, k += step) { const a = i + j, b = a + half, wr = this.cos[k], wi = this.sin[k];
        const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr; re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti; } } }
}
const EQ_PTS = [1.018, 1.215, 1.468, 1.438, 1.096, 1.1, 1.166, 1.158, 1.207, 1.25, 1.291, 1.326, 1.366, 1.382, 1.437, 1.443, 1.454, 1.449, 1.46, 1.46, 1.502, 1.569, 1.684, 1.793, 2.042, 2.219, 2.358, 2.451, 2.468, 2.49, 2.38, 2.251, 2.15, 2.146, 2.076, 2.151, 2.275, 2.267, 2.5, 2.646, 2.889, 2.923, 3.031, 3.137, 3.198, 3.008, 2.876, 2.936, 2.67, 2.499, 2.42, 2.424, 2.236, 2.278, 2.231, 2.166, 2.255, 2.239, 2.313, 2.3, 2.407, 2.306, 2.294, 2.108, 2.0, 1.964, 1.87, 1.858, 1.843, 1.916, 1.799, 1.786, 1.788, 1.745, 1.729, 1.708, 1.677, 1.664, 1.626, 1.62, 1.615, 1.654, 1.661, 1.661, 1.723, 1.877, 1.897, 1.886, 2.044, 2.266, 2.216, 2.202, 2.213, 2.487, 2.362, 2.283, 2.365, 2.484, 2.205, 2.1, 1.99, 1.898, 1.77, 1.678, 1.668, 1.724, 1.649, 1.665, 1.644, 1.554, 1.486, 1.577, 1.599, 1.603, 1.692, 1.715, 1.624, 1.685, 1.706, 1.687, 1.768, 1.921, 1.894, 2.153, 2.443, 2.527, 2.228, 1.863, 1.317];
class SakhiyaWeb {
  constructor() {
    this.sess = {}; this.cfg = null; this.fft = new FFT(1024); this.fft64 = new FFT(64);
    this.win = Float32Array.from({ length: 1024 }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / 1024));
    this.win64 = Float32Array.from({ length: 64 }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / 64));
    this.eq = Float32Array.from({ length: 513 }, (_, k) => { const x = k * (EQ_PTS.length - 1) / 512, i = Math.min(EQ_PTS.length - 2, x | 0), f = x - i; return Math.pow(EQ_PTS[i] * (1 - f) + EQ_PTS[i + 1] * f, 0.78); });
    this.variant = null;
    this.streamLaya = true;
  }
  _masterChunk(wav, evalClean) {
    if (evalClean) {
      for (let i = 0; i < wav.length; i++) wav[i] = Math.max(-1, Math.min(1, wav[i]));
      return wav;
    }
    let pk = 1e-4;
    for (let i = 0; i < wav.length; i++) { const a = Math.abs(wav[i]); if (a > pk) pk = a; }
    const sc = 0.90 / pk;
    for (let i = 0; i < wav.length; i++) wav[i] = Math.max(-1, Math.min(1, wav[i] * sc));
    if (wav.length > 256) for (let i = 0; i < 128; i++) { const w = 0.5 - 0.5 * Math.cos(Math.PI * i / 128); wav[i] *= w; wav[wav.length - 1 - i] *= w; }
    return wav;
  }
  audioContract(sr, evalClean, scope = "chunk") {
    if (window.SK && window.SK.audioContract) return window.SK.audioContract(sr, evalClean, scope);
    return {
      schema_version: "audio-contract.v1",
      sample_rate_hz: sr,
      channels: 1,
      amplitude_range: [-1, 1],
      eval_clean: !!evalClean,
      scope,
      peak_norm: evalClean ? null : (scope === "chunk" ? 0.90 : 0.89),
      rms_leveling_target: evalClean ? null : (scope === "long_form" ? 0.085 : null),
      room_tone_db: evalClean ? null : (scope === "long_form" ? -62 : null),
      breath_noise: !evalClean && scope === "long_form",
    };
  }
  _ola64(re, im, T, evalClean = false) {
    const N = 64, H = 16, L = (T - 1) * H + N, y = new Float32Array(L), env = new Float32Array(L), a = new Float32Array(N), b = new Float32Array(N);
    for (let t = 0; t < T; t++) {
      for (let k = 0; k <= 32; k++) { a[k] = re[k * T + t]; b[k] = im[k * T + t]; }
      a[0] = re[t]; b[0] = 0; b[32] = 0; for (let k = 1; k < 32; k++) { a[N - k] = a[k]; b[N - k] = -b[k]; }
      this.fft64.transform(a, b);
      for (let n = 0; n < N; n++) { const w = this.win64[n]; y[t * H + n] += (a[n] / N) * w; env[t * H + n] += w * w; }
    }
    const p = (N - H) / 2, out = new Float32Array(L - 2 * p);
    for (let i = 0; i < out.length; i++) out[i] = y[i + p] / Math.max(env[i + p], 1e-8);
    return this._masterChunk(out, evalClean);
  }
  _ensureOrt() {
    if (this._ortP) return this._ortP;
    const p = (async () => {
      if (!window.ort) {
        const url = ORT_URL + "ort.wasm.min.js";
        if (typeof importScripts === "function") {
          try {
            if (typeof fetch === "function") {
              const r = await fetch(url);
              if (r && r.ok) {
                if (typeof r.arrayBuffer === "function") await r.arrayBuffer();
                else if (typeof r.text === "function") await r.text();
              }
            }
          } catch (_) {}
          importScripts(url);
        } else {
          await new Promise((res, rej) => { const s = document.createElement("script"); s.src = url; s.onload = res; s.onerror = rej; document.head.appendChild(s); });
        }
      }
      ort.env.wasm.wasmPaths = ORT_URL;
      ort.env.wasm.numThreads = (self.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined")
        ? Math.min(4, (self.navigator && self.navigator.hardwareConcurrency) || 2)
        : 1;
    })().catch(err => {
      if (this._ortP === p) this._ortP = null;
      throw err;
    });
    this._ortP = p;
    return p;
  }
  async _loadParts(urls, onProgress, expectedTotal = 0) {
    const parts = urls.length;
    if (typeof onProgress !== "function") {
      return Promise.all(urls.map(u => modelBytes(u, null)));
    }
    const files = urls.map(() => ({ loaded: 0, total: 0, cached: false, done: false }));
    let maxLoaded = 0;
    let lastLoaded = -1, lastTotal = -1, lastCached = false, lastPhase = "";
    const emit = (payload) => {
      try { onProgress(payload); } catch (_) {}
    };
    const emitProgress = (url, phase) => {
      let loaded = 0, knownSum = 0, allKnown = true, allCached = true, doneCount = 0;
      for (const f of files) {
        loaded += f.loaded;
        if (f.total > 0) knownSum += f.total;
        else if (f.done) knownSum += f.loaded;
        else allKnown = false;
        if (!f.cached) allCached = false;
        if (f.done) doneCount++;
      }
      if (loaded > maxLoaded) maxLoaded = loaded;
      else loaded = maxLoaded;
      const total = phase === "initializing"
        ? Math.max(knownSum, loaded)
        : (expectedTotal > 0
          ? Math.max(expectedTotal, knownSum, loaded)
          : (allKnown ? Math.max(knownSum, loaded) : 0));
      const cached = phase === "initializing" ? allCached : false;
      if (loaded === lastLoaded && total === lastTotal && cached === lastCached && phase === lastPhase) return;
      lastLoaded = loaded;
      lastTotal = total;
      lastCached = cached;
      lastPhase = phase;
      const payload = {
        loaded,
        total,
        cached,
        part: phase === "initializing" ? parts : Math.min(parts, doneCount + 1),
        parts,
        phase,
      };
      if (url) payload.url = url;
      emit(payload);
    };
    const out = await Promise.all(urls.map((url, i) =>
      modelBytes(url, p => {
        if (!p) return;
        const f = files[i];
        const pLoaded = Math.max(0, Number(p.loaded) || 0);
        const pTotal = Math.max(0, Number(p.total) || 0);
        if (pLoaded > f.loaded) f.loaded = pLoaded;
        if (pTotal > f.total) f.total = pTotal;
        if (f.total > 0 && f.loaded > f.total) f.total = f.loaded;
        if (p.cached) f.cached = true;
        emitProgress(p.url || url, "downloading");
      }).then(bytes => {
        const f = files[i];
        f.done = true;
        if (bytes.byteLength > f.loaded) f.loaded = bytes.byteLength;
        if (f.total < f.loaded) f.total = f.loaded;
        return bytes;
      })
    ));
    emitProgress(null, "initializing");
    return out;
  }
  async disposeSessions() {
    const sess = this.sess;
    this.sess = {};
    this._vocoderUrl = null;
    if (!sess) return;
    const disposed = new Set();
    for (const k of Object.keys(sess)) {
      const h = sess[k];
      if (!h || disposed.has(h)) continue;
      disposed.add(h);
      try {
        if (h._isGGUF && typeof h.dispose === "function") await h.dispose();
        else if (typeof h.release === "function") await h.release();
        else if (typeof h.dispose === "function") await h.dispose();
      } catch (_) {}
    }
  }
  async init(variant = "fp16", base = "models/", onProgress = null, expectedTotal = 0) {
    if (this.base !== base) { await this.disposeSessions(); this.base = base; this.cfg = null; this.variant = null; }
    this.cfg = this.cfg || await (await fetch(base + "config.json", { cache: "no-cache" })).json();
    this.bi = isBilingualConfig(this.cfg); this.tag = !!(this.cfg.symbols && this.cfg.single_graph && this.cfg.symbols.includes("<laugh>")); this.symIdx = (this.bi || this.tag) ? new Map(this.cfg.symbols.map((p, i) => [p, i])) : null;
    if (this.variant === variant) return;
    await this.disposeSessions();
    const prevVoc = this.sess.vocoder, prevVocUrl = this._vocoderUrl;
    const suf = variant === "tiny" ? ".int8.onnx" : (variant === "fp16" ? ".fp16.onnx" : ".onnx"), t0 = performance.now();
    if (this.cfg && this.cfg.laya_sf) {
      const encF = this.cfg.enc_file || "laya_enc.int8.onnx";
      const decF = this.cfg.dec_file || "laya_dec.int8.onnx";
      const cv = this.cfg.model_rev ? ("?rev=" + this.cfg.model_rev) : "?v=106";
      const encUrl = base + encF + cv, decUrl = base + decF + cv;
      let lexP = null;
      let biLexP = null, biLexUrl = null;
      if (this.bi && typeof SK !== "undefined" && SK && typeof SK.loadEnLexicon === "function") {
        biLexUrl = (typeof self !== "undefined" && self.SAKHIYA_BASE)
          ? (self.SAKHIYA_BASE + "data/en_lexicon.v2.bin.gz")
          : resolveUrl(base, "../../data/en_lexicon.v2.bin.gz");
        biLexP = SK.loadEnLexicon(biLexUrl);
        this._biLexPromise = biLexP;
      } else if (this.cfg.lang === "en" && typeof SK !== "undefined" && SK && typeof SK.loadEnLexicon === "function") {
        const lexUrl = (typeof self !== "undefined" && self.SAKHIYA_BASE)
          ? (self.SAKHIYA_BASE + "data/en_lexicon.v2.bin.gz")
          : resolveUrl(base, "../../data/en_lexicon.v2.bin.gz");
        lexP = SK.loadEnLexicon(lexUrl);
      }
      if (this.cfg.gguf_file && window.SakhiyaGGUF && typeof window.SakhiyaGGUF.createLayaSession === "function") {
        const ggufUrl = base + this.cfg.gguf_file + cv;
        try {
          const bytesP = modelBytes(ggufUrl, onProgress, expectedTotal);
          const preloadP = typeof window.SakhiyaGGUF.preloadLaya === "function" ? window.SakhiyaGGUF.preloadLaya() : null;
          if (preloadP && typeof preloadP.catch === "function") preloadP.catch(() => {});
          const bytes = await bytesP;
          if (preloadP) await preloadP;
          this.sess.laya_gguf = await window.SakhiyaGGUF.createLayaSession(bytes);
          if (lexP) await lexP;
          if (biLexP) {
            this._biLexUrl = biLexUrl;
            let timer = null;
            await Promise.race([
              biLexP,
              new Promise(res => { timer = setTimeout(res, 250); }),
            ]).catch(() => {});
            if (timer !== null) clearTimeout(timer);
          }
          this.laya = true;
          this.studio = false;
          this.variant = variant;
          this.loadMs = performance.now() - t0;
          return;
        } catch (err) {
          console.warn(`Laya GGUF load failed for ${ggufUrl}, falling back to ONNX:`, err && err.message ? err.message : err);
          if (this.sess.laya_gguf) {
            try { await this.sess.laya_gguf.dispose(); } catch (_) {}
            delete this.sess.laya_gguf;
          }
        }
      }
      const [, [encBytes, decBytes]] = await Promise.all([
        this._ensureOrt(),
        this._loadParts([encUrl, decUrl], onProgress, expectedTotal),
      ]);
      this.sess.c_enc = await createSessionWithFallback(encBytes, encUrl);
      this.sess.c_dec = await createSessionWithFallback(decBytes, decUrl);
      if (lexP) await lexP;
      if (biLexP) {
        this._biLexUrl = biLexUrl;
        let timer = null;
        await Promise.race([
          biLexP,
          new Promise(res => { timer = setTimeout(res, 250); }),
        ]).catch(() => {});
        if (timer !== null) clearTimeout(timer);
      }
      this.laya = true;
      this.studio = false;
      this.variant = variant;
      this.loadMs = performance.now() - t0;
      return;
    }
    this.laya = false;
    if (this.cfg && this.cfg.studio_flow) {
      const bbF = this.cfg.backbone_file || "mini_backbone.int8.onnx";
      const cfmF = this.cfg.cfm_file || "mini_cfm_4step.fp16.onnx";
      const vocF = this.cfg.vocos_file || "mini_vocos.fp16.onnx";
      const sv = this.cfg.model_rev ? ("?rev=" + this.cfg.model_rev) : "?v=101";
      const bbUrl = base + bbF + sv, cfmUrl = base + cfmF + sv, vocUrl = base + vocF + sv;
      const [, [bbBytes, cfmBytes, vocBytes]] = await Promise.all([
        this._ensureOrt(),
        this._loadParts([bbUrl, cfmUrl, vocUrl], onProgress, expectedTotal),
      ]);
      this.sess.s_bb = await createSessionWithFallback(bbBytes, bbUrl);
      this.sess.s_cfm = await createSessionWithFallback(cfmBytes, cfmUrl);
      this.sess.s_voc = await createSessionWithFallback(vocBytes, vocUrl);
      this.studio = true;
      this.variant = variant;
      this.loadMs = performance.now() - t0;
      return;
    }
    this.studio = false;
    if (this.cfg && this.cfg.single_graph) {
      if (window.SakhiyaGGUF) {
        const ggufUrl = base + "model.q8_0.gguf";
        try {
          const bytesP = modelBytes(ggufUrl, onProgress);
          const preloadP = typeof window.SakhiyaGGUF.preload === "function" ? window.SakhiyaGGUF.preload() : null;
          if (preloadP && typeof preloadP.catch === "function") preloadP.catch(() => {});
          const bytes = await bytesP;
          if (preloadP) await preloadP;
          this.sess.single = await window.SakhiyaGGUF.createSession(bytes);
          this.variant = variant; this.loadMs = performance.now() - t0; return;
        } catch (err) {
          console.warn(`GGUF load failed for ${ggufUrl}, falling back to ONNX:`, err && err.message ? err.message : err);
        }
      }
      await this._ensureOrt();
      const order = variant === "tiny" ? [".int8.onnx", ".fp16.onnx", ".onnx"] : (variant === "fp16" ? [".fp16.onnx", ".onnx", ".int8.onnx"] : [".onnx", ".fp16.onnx", ".int8.onnx"]);
      let loaded = null;
      for (const ext of order) {
        const url = base + "model" + ext;
        let bytes;
        try { bytes = await modelBytes(url, onProgress); }
        catch (_) { continue; }
        try { loaded = await createSessionWithFallback(bytes, url); break; }
        catch (err) { console.warn(`Failed to load ${url}:`, err && err.message ? err.message : err); }
      }
      if (!loaded) throw new Error("Failed to load single-graph model from " + base);
      this.sess.single = loaded;
      this.variant = variant; this.loadMs = performance.now() - t0; return;
    }
    await this._ensureOrt();
    for (const n of ["encoder", "decoder"]) {
      const url = base + n + suf;
      let loaded = null;
      try { loaded = await createSessionWithFallback(await modelBytes(url), url); }
      catch (_) {
        const fbUrl = base + n + ".onnx";
        loaded = await createSessionWithFallback(await modelBytes(fbUrl), fbUrl);
      }
      this.sess[n] = loaded;
    }
    const vocRel = (this.cfg && this.cfg.vocoder_url) || ("vocoder" + suf);
    const vocUrl = resolveUrl(base, vocRel);
    if (prevVoc && prevVocUrl === vocUrl) {
      this.sess.vocoder = prevVoc; this._vocoderUrl = prevVocUrl;
    } else if (this.cfg && this.cfg.vocoder_url) {
      this.sess.vocoder = await createSessionWithFallback(await modelBytes(vocUrl), vocUrl);
      this._vocoderUrl = vocUrl;
    } else {
      const vocFallbacks = [vocUrl];
      if (suf !== ".int8.onnx") vocFallbacks.push(resolveUrl(base, "vocoder.int8.onnx"));
      if (suf !== ".onnx") vocFallbacks.push(resolveUrl(base, "vocoder.onnx"));
      let loadedVoc = null, loadedUrl = null, lastErr = null;
      for (const u of vocFallbacks) {
        try { loadedVoc = await createSessionWithFallback(await modelBytes(u), u); loadedUrl = u; break; }
        catch (e) { lastErr = e; }
      }
      if (!loadedVoc) throw lastErr || new Error("Failed to load vocoder from " + base);
      this.sess.vocoder = loadedVoc; this._vocoderUrl = loadedUrl;
    }
    if (!this.sess.sanskrit) {
      try {
        const url = base + "sanskrit.onnx";
        this.sess.sanskrit = await createSessionWithFallback(await modelBytes(url), url);
      } catch (_) { this.sess.sanskrit = null; }
    }
    this.variant = variant; this.loadMs = performance.now() - t0;
  }
  _computeMel(wav) {
    const F = Math.max(1, (wav.length / 256) | 0), mel = new Float32Array(80 * F), sre = new Float32Array(513 * F), sim = new Float32Array(513 * F);
    this._stft(wav, F, sre, sim);
    for (let m = 0; m < 80; m++) { const k0 = Math.floor(Math.pow(m / 80, 1.6) * 480) + 2, k1 = Math.max(k0 + 1, Math.floor(Math.pow((m + 1) / 80, 1.6) * 480) + 2);
      for (let f = 0; f < F; f++) { let e = 1e-5; for (let k = k0; k < k1; k++) e += Math.hypot(sre[k * F + f], sim[k * F + f]); mel[m * F + f] = Math.log(e / (k1 - k0)) - 2.2; } }
    return { mel, F };
  }
  async chunkSanskrit(text, o) {
    const s = window.SA.phonemizeSlp1(text), T = s.ids.length, sv = o.svara ?? 1.0;
    const i64 = a => new ort.Tensor("int64", BigInt64Array.from(a.map(BigInt)), [1, a.length]);
    const f1 = v => new ort.Tensor("float32", Float32Array.of(v), [1]);
    const vId = [1, 6, 20, 21].includes(Number(o.spk)) ? 1 : 0;
    const pAdd = Float32Array.from(s.off.map(v => v * 0.125 * sv));
    const r = await this.sess.sanskrit.run({
      tokens: i64(s.ids), weight: i64(s.weight), voice: new ort.Tensor("int64", BigInt64Array.of(BigInt(vId)), [1]),
      speed: f1(o.rate), pitch_shift: f1(o.pitch_shift * 0.12), pitch_range: f1(o.pitch_scale),
      pitch_add: new ort.Tensor("float32", pAdd, [1, T])
    });
    const out = this._masterChunk(new Float32Array(r.audio.data), !!o.eval_clean);
    const { mel, F } = (o && o.includeMel === true) ? this._computeMel(out) : { mel: null, F: 0 };
    return { mel, F, wav: out, phs: s.syms.join(" ") };
  }
  _olaUnitPhasorNoise64(T, seed = 0) {
    // 0-MB Overlap-Add-consistent unit-phasor STFT noise N_hat(t, f) = STFT_64(eps) / (|STFT_64(eps)| + 1e-8)
    // Uses nonlinear fract(sin(n * 12.9898 + 78.233) * 43758.5453) PRNG matching StudioVocoder100Mel.
    const N = 64, H = 16, L = (T - 1) * H + N, eps = new Float32Array(L);
    for (let n = 0; n < L; n++) {
      const idx = seed === 0 ? n : (n + seed * 1013);
      const raw = Math.sin(idx * 12.9898 + 78.233) * 43758.5453;
      eps[n] = (raw - Math.floor(raw)) * 2.0 - 1.0;
    }
    const re = new Float32Array(33 * T), im = new Float32Array(33 * T), a = new Float32Array(N), b = new Float32Array(N);
    for (let t = 0; t < T; t++) {
      for (let n = 0; n < N; n++) { a[n] = eps[t * H + n] * this.win64[n]; b[n] = 0; }
      this.fft64.transform(a, b);
      for (let k = 0; k <= 32; k++) {
        const rk = a[k], ik = -b[k], mag = Math.hypot(rk, ik) + 1e-8;
        re[k * T + t] = rk / mag; im[k * T + t] = ik / mag;
      }
    }
    return { re, im };
  }
  async chunk(ph, o) {
    const S = (this.bi || this.tag) ? this.cfg.symbols : SK.F.symbols, ids = BigInt64Array.from(this._enc(ph).map(BigInt));
    const isGGUF = !!(this.sess.single && this.sess.single._isGGUF);
    const mk = (dt, data, dims) => isGGUF ? { data } : new ort.Tensor(dt, data, dims);
    const f32 = v => mk("float32", Float32Array.of(v), []);
    if (this.sess.single) {
      if (this.sess.single.inputNames && this.sess.single.inputNames.includes("tokens") && this.sess.single.inputNames.includes("stress")) {
        const vowSet = new Set(["ʌ", "a", "i", "u", "e", "o", "ɛ", "ɔ", "ʌ̃", "ã", "ĩ", "ũ", "ẽ", "õ", "ɛ̃", "ɔ̃", "ã", "ĩ", "ũ", "ẽ", "õ"]);
        const nasalVow = new Set(["ʌ̃", "ã", "ĩ", "ũ", "ẽ", "õ", "ɛ̃", "ɔ̃", "ã", "ĩ", "ũ", "ẽ", "õ"]);
        const bndSet = new Set(["<s>", "</s>", "|", ",", ".", "?", "!", ";", "<breath>"]);
        const phV = ["<s>"];
        for (const p of ph) if (p !== "<s>" && p !== "</s>") phV.push(p);
        phV.push("</s>");
        const idsV = BigInt64Array.from(this._enc(phV).map(BigInt));
        const stressV = new BigInt64Array(idsV.length);
        let firstVow = true;
        if (o.vstress && o.vstress.length === idsV.length) { for (let i = 0; i < idsV.length; i++) stressV[i] = BigInt(o.vstress[i]); }
        else for (let i = 0; i < phV.length; i++) {
          const p = phV[i];
          if (bndSet.has(p)) { firstVow = true; stressV[i] = 0n; }
          else if (vowSet.has(p)) {
            if (p.includes("\u0303") || nasalVow.has(p)) stressV[i] = 2n;
            else if (firstVow) { stressV[i] = 1n; firstVow = false; }
            else stressV[i] = 0n;
          } else if (i + 1 < phV.length && phV[i + 1] === p) {
            stressV[i] = 2n;
          } else stressV[i] = 0n;
        }
        let vId = ([1, 6, 20, 21].includes(Number(o.spk)) || /^(1|m|male|m_sagar|sagar)$/i.test(String(o.spk))) ? 1n : 0n;
        if (this.cfg && Number(this.cfg.voca_voices || 2) >= 3 && /^(2|s|sakhiya|s_sakhiya)$/i.test(String(o.spk))) vId = 2n;
        const ctlFeeds = {};
        if (this.sess.single.inputNames.includes("dur_mult")) {
          const L = idsV.length, vp = o.vplan && o.vplan.dm.length === L ? o.vplan : null;
          ctlFeeds.dur_mult = mk("float32", Float32Array.from(vp ? vp.dm : new Array(L).fill(1)), [1, L]);
          ctlFeeds.pitch_add = mk("float32", Float32Array.from(vp ? vp.pa : new Array(L).fill(0)), [1, L]);
          ctlFeeds.energy_add = mk("float32", Float32Array.from(vp ? vp.ea : new Array(L).fill(0)), [1, L]);
        }
        const r = await this.sess.single.run(Object.assign({
          tokens: mk("int64", idsV, [1, idsV.length]),
          stress: mk("int64", stressV, [1, stressV.length]),
          voice: mk("int64", BigInt64Array.of(vId), [1]),
          speed: mk("float32", Float32Array.of(Math.max(0.5, Number(o.rate || 1.0))), [1]),
          pitch_shift: mk("float32", Float32Array.of(Number(o.pitch_shift || 0.0)), [1]),
          pitch_range: mk("float32", Float32Array.of(Number(o.pitch_scale || 1.0)), [1]),
        }, ctlFeeds));
        const wav = this._masterChunk(new Float32Array((r.audio || r.wav).data), !!o.eval_clean);
        const { mel, F } = (o && o.includeMel === true) ? this._computeMel(wav) : { mel: null, F: 0 };
        return { mel, F, wav };
      }
      const isNews = /news/.test(String((this.cfg && (this.cfg.arch || this.cfg.tier)) || ""));
      const phNorm = ph.map((p, idx) => (p === "<breath>" || (isNews && o.lang !== "sa" && p === "," && idx > 0 && idx < ph.length - 1)) ? ";" : p);
      const phS = (phNorm.length && phNorm[0] === "|") ? phNorm : ["|", ...phNorm];
      const idsS = BigInt64Array.from(SK.encode(phS).map(BigInt));
      const keep = ph.map(p => S.indexOf(p) >= 0), rate = o.rate || 1, basePitch = o.pitch_shift || 0, svDepth = o.svara ?? 1;
      const svScale = (o.lang === "sa" ? (o.has_vedic_marks ? 0.65 : 0.52) : 0.35) * svDepth;
      const dmBase = o.lang === "sa" ? (o.dm || ph.map(() => 1)).filter((_, i) => keep[i]).map(v => (0.75 + 0.25 * Math.min(1.35, Math.max(0.85, v))) / rate) : [0.94 / rate];
      const dmArr = (o.lang === "sa" && dmBase.length === ids.length) ? [0.88 / rate, ...dmBase] : dmBase;
      const offBase = o.lang === "sa" ? (o.off || ph.map(() => 0)).filter((_, i) => keep[i]).map(v => basePitch + v * svScale) : [basePitch + 0.04];
      const offArr = (o.lang === "sa" && offBase.length === ids.length) ? [basePitch, ...offBase] : offBase;
      const r = await this.sess.single.run({
        ids: new ort.Tensor("int64", idsS, [1, idsS.length]),
        lang: new ort.Tensor("int64", BigInt64Array.of(o.lang === "sa" ? 1n : 0n), [1]),
        dur_scale: new ort.Tensor("float32", Float32Array.from(dmArr), [dmArr.length]),
        pitch_shift: new ort.Tensor("float32", Float32Array.from(offArr), [offArr.length]),
      });
      const wav = this._masterChunk(new Float32Array(r.wav.data), !!o.eval_clean);
      const { mel, F } = (o && o.includeMel === true) ? this._computeMel(wav) : { mel: null, F: 0 };
      return { mel, F, wav };
    }
    const i64 = v => new ort.Tensor("int64", BigInt64Array.of(BigInt(v)), [1]);
    const isV2 = /^sakhiya-(v2|v3|v4|v6|v15|one|nano|atom|pico)/.test(String((this.cfg && this.cfg.arch) || ""));
    const lock = !!(o.lock_voice ?? (this.cfg && this.cfg.lock_voice)), effLang = (isV2 && (String(o.lang) !== "sa" || lock)) ? "ne" : o.lang;
    const feeds = { ids: new ort.Tensor("int64", ids, [1, ids.length]), spk: i64(o.spk), lang: i64((this.cfg.lang2id || SK.F.lang2id)[effLang] ?? 0), pitch_shift: f32(o.pitch_shift), pitch_scale: f32(o.pitch_scale), energy_scale: f32(o.energy_scale) };
    if (this.sess.encoder.inputNames.includes("pitch_add")) {   // Sanskrit svara + laya melody: per-phone pitch offsets
      const svScale = isV2 ? (o.lang === "sa" ? (o.has_vedic_marks ? 0.52 : 0.48) : 1.15) : 1.12;
      const keep = ph.map(p => S.indexOf(p) >= 0), off = (o.off || ph.map(() => 0)).filter((_, i) => keep[i]).map(v => v * svScale * (o.svara ?? 1)); o._dm = (o.dm || ph.map(() => 1)).filter((_, i) => keep[i]);
      feeds.pitch_add = new ort.Tensor("float32", Float32Array.from(off), [1, off.length]);
    }
    if (this.sess.encoder.inputNames.includes("style")) {
      feeds.style = i64(o.style_id ?? 0);
    }
    if (this.sess.encoder.inputNames.includes("contour")) {
      const L = ids.length, cArr = new Float32Array(L * 3);
      const cObj = o.contour || (typeof window !== "undefined" && window.StudioV6 && window.StudioV6.cartridge && window.StudioV6.cartridge() && window.StudioV6.cartridge().contour);
      if (cObj && Array.isArray(cObj.f0) && cObj.f0.length > 0) {
        const nC = cObj.f0.length;
        for (let i = 0; i < L; i++) {
          const idx = Math.min(nC - 1, Math.max(0, Math.round(i * (nC - 1) / Math.max(1, L - 1))));
          cArr[i * 3 + 0] = Number(cObj.f0[idx] || 0);
          cArr[i * 3 + 1] = Number((cObj.en && cObj.en[idx]) || 0);
          cArr[i * 3 + 2] = Number((cObj.dur && cObj.dur[idx]) || 0);
        }
      } else if (Array.isArray(cObj) && cObj.length > 0 && Array.isArray(cObj[0])) {
        const nC = cObj.length;
        for (let i = 0; i < L; i++) {
          const idx = Math.min(nC - 1, Math.max(0, Math.round(i * (nC - 1) / Math.max(1, L - 1))));
          cArr[i * 3 + 0] = Number(cObj[idx][0] || 0);
          cArr[i * 3 + 1] = Number(cObj[idx][1] || 0);
          cArr[i * 3 + 2] = Number(cObj[idx][2] || 0);
        }
      }
      feeds.contour = new ort.Tensor("float32", cArr, [1, L, 3]);
    }
    const e = await this.sess.encoder.run(feeds);
    const T = ids.length, d = e.x.dims[2], ld = e.logdur.data, xs = e.x.data, pause = new Set(["|", ...SK.F.punct].map(p => S.indexOf(p)));
    const phValid = ph.filter(p => S.indexOf(p) >= 0), pSet = new Set(["|", ",", ".", "?", "!", ";"]), dur = new Int32Array(T); let F = 0;
    for (let t = 0; t < T; t++) {
      let v = Math.max(Math.exp(ld[t]) - 1, 1) * (o._dm && o._dm[t] ? o._dm[t] : 1);
      if (pause.has(Number(ids[t]))) v *= o.pause_scale;
      let d = Math.max(Math.round(v / o.rate), 1);
      const p = phValid[t];
      if (!pSet.has(p)) d = Math.max(d, 3);
      if (p === "h" && (t + 1 === T || pSet.has(phValid[t + 1]))) d = Math.min(d, 6);
      dur[t] = d;
    }
    for (let t = 0; t + 1 < T; t++) {
      if (t >= 1 && phValid[t] === "|" && phValid[t - 1] === phValid[t + 1] && ["a","i","u","e","o","ʌ"].includes(phValid[t - 1])) {
        if (t >= 2 && phValid[t - 2] === "|") {
          dur[t - 2] = 12;
          for (let b = 0; b < 100; b++) xs[(t - 2) * d + b] = xs[(T - 1) * d + b];
        }
        dur[t - 1] = Math.max(19, dur[t - 1]); dur[t] = 7; dur[t + 1] = Math.max(18, dur[t + 1]);
        for (let b = 0; b < 100; b++) {
          const vNext = xs[(t + 1) * d + b], vSil = xs[(T - 1) * d + b];
          xs[(t - 1) * d + b] = vNext;
          xs[t * d + b] = 0.45 * vNext + 0.55 * vSil;
        }
      }
      if (o.lang === "sa" && phValid[t] === "o" && phValid[t + 1] === "m" && (t === 0 || ["|", ",", ";", "."].includes(phValid[t - 1]))) {
        dur[t] = Math.min(44, Math.max(34, dur[t]));
        dur[t + 1] = Math.min(22, Math.max(16, dur[t + 1]));
        if (t + 2 < T && phValid[t + 2] === ",") dur[t + 2] = Math.min(22, Math.max(14, dur[t + 2]));
      }
      if (t >= 1 && t + 2 < T && (phValid[t - 1] === "|" || phValid[t - 1] === ",") && (phValid[t + 2] === "|" || phValid[t + 2] === ",") && ["r","t̪","n","m","h","tsʰ"].includes(phValid[t]) && ["ʌ","o"].includes(phValid[t + 1])) {
        dur[t] = Math.min(9, Math.max(5, dur[t]));
        dur[t + 1] = Math.min(11, Math.max(6, dur[t + 1]));
      }
    }
    for (let t = 0; t < T; t++) F += dur[t];
    if (!o.is_last && T > 0) { F -= dur[T - 1]; dur[T - 1] = Math.max(1, Math.round(7 * o.pause_scale)); F += dur[T - 1]; }
    const xe = new Float32Array(F * d); let f = 0; for (let t = 0; t < T; t++) for (let k = 0; k < dur[t]; k++, f++) xe.set(xs.subarray(t * d, (t + 1) * d), f * d);
    const mel = (await this.sess.decoder.run({ x: new ort.Tensor("float32", xe, [1, F, d]) })).mel;
    const sp = await this.sess.vocoder.run({ mel });
    let wav;
    if (sp.wav) {
      wav = this._masterChunk(new Float32Array(sp.wav.data), !!o.eval_clean);
    } else {
      wav = sp.real.dims[1] === 33 ? this._ola64(sp.real.data, sp.imag.data, sp.real.dims[2], !!o.eval_clean) : this.istft(sp.real.data, sp.imag.data, F, !!o.eval_clean);
    }
    return { mel: mel.data, F, wav };
  }
  _ola(re, im, T) {
    const N = 1024, H = 256, L = (T - 1) * H + N, y = new Float32Array(L), env = new Float32Array(L), a = new Float32Array(N), b = new Float32Array(N);
    for (let t = 0; t < T; t++) {
      for (let k = 0; k <= 512; k++) { a[k] = re[k * T + t]; b[k] = im[k * T + t]; }
      a[0] = re[t]; b[0] = 0; b[512] = 0; for (let k = 1; k < 512; k++) { a[N - k] = a[k]; b[N - k] = -b[k]; }
      this.fft.transform(a, b);
      for (let n = 0; n < N; n++) { const w = this.win[n]; y[t * H + n] += (a[n] / N) * w; env[t * H + n] += w * w; }
    }
    const p = (N - H) / 2, out = new Float32Array(L - 2 * p);
    for (let i = 0; i < out.length; i++) out[i] = y[i + p] / Math.max(env[i + p], 1e-8);
    return out;
  }
  _stft(w, T, sre, sim) {
    const N = 1024, H = 256, p = (N - H) / 2, wl = w.length, a = new Float32Array(N), b = new Float32Array(N);
    for (let t = 0; t < T; t++) {
      for (let n = 0; n < N; n++) { let idx = t * H + n - p; if (idx < 0) idx = -idx; else if (idx >= wl) idx = 2 * wl - 2 - idx; a[n] = (w[idx] || 0) * this.win[n]; b[n] = 0; }
      this.fft.transform(a, b);
      for (let k = 0; k <= 512; k++) { sre[k * T + t] = a[k]; sim[k * T + t] = -b[k]; }
    }
  }
  istft(re, im, T, evalClean = false) {  // Voicedness-gated consistent-phase harmonic reconstruction (identical to sakhiya.vocoder.istft_same)
    const w0 = this._ola(re, im, T), nBins = 513, tot = nBins * T;
    if (w0.length < 1024) { return this._masterChunk(w0, evalClean); }
    const sre = new Float32Array(tot), sim = new Float32Array(tot), pRe = new Float32Array(tot), pIm = new Float32Array(tot), mc = new Float32Array(tot), mbCol = new Float32Array(nBins), mpCol = new Float32Array(nBins);
    this._stft(w0, T, sre, sim); pRe.set(sre); pIm.set(sim);
    for (let t = 0; t < T; t++) {
      let sumMb = 1e-6, sumLow = 0;
      for (let k = 0; k < nBins; k++) { const idx = k * T + t, m0 = Math.hypot(re[idx], im[idx]), mr = Math.hypot(sre[idx], sim[idx]), wm = k < 160 ? 0.35 : 0.22, v = wm * m0 + (1 - wm) * mr; mbCol[k] = v; sumMb += v; if (k >= 4 && k < 84) sumLow += v; }
      const vo = Math.max(0, Math.min(1, (sumLow / sumMb - 0.35) / 0.35)), ct = 1.14 + 0.34 * vo; let sumMp = 1e-6;
      for (let k = 0; k < nBins; k++) { const p = Math.pow(Math.max(mbCol[k], 1e-5), ct); mpCol[k] = p; sumMp += p; }
      const norm = sumMb / sumMp;
      for (let k = 0; k < nBins; k++) { const idx = k * T + t, m = mpCol[k] * norm * this.eq[k], ang = Math.atan2(sim[idx], sre[idx]); mc[idx] = m; sre[idx] = m * Math.cos(ang); sim[idx] = m * Math.sin(ang); }
    }
    for (let it = 0; it < 2; it++) {
      const wi = this._ola(sre, sim, T); this._stft(wi, T, sre, sim);
      for (let i = 0; i < tot; i++) { const cr = sre[i], ci = sim[i], er = cr + 0.27 * (cr - pRe[i]), ei = ci + 0.27 * (ci - pIm[i]), ang = Math.atan2(ei, er), m = mc[i]; pRe[i] = cr; pIm[i] = ci; sre[i] = m * Math.cos(ang); sim[i] = m * Math.sin(ang); }
    }
    const out = this._ola(sre, sim, T);
    return this._masterChunk(out, evalClean);
  }
  stitch(wavs, sr, xfMs = 25, edgeMs = 90) {   // port of sakhiya.onnx_tts.stitch: deterministic 256-sample edge trim + equal-power crossfade
    const clips = wavs.map(w => (w.length > 8192 ? w.slice(512, w.length - 1024) : w));
    const n = Math.floor(xfMs * sr / 1000); let out = clips[0] || new Float32Array(0);
    for (const w of clips.slice(1)) { const m = Math.min(n, out.length, w.length); if (m < 8) { const o2 = new Float32Array(out.length + w.length); o2.set(out); o2.set(w, out.length); out = o2; continue; }
      const o2 = new Float32Array(out.length + w.length - m); o2.set(out.subarray(0, out.length - m)); for (let i = 0; i < m; i++) { const t = Math.PI / 2 * i / (m - 1); o2[out.length - m + i] = out[out.length - m + i] * Math.cos(t) + w[i] * Math.sin(t); } o2.set(w.subarray(m), out.length); out = o2; }
    return out;
  }
  async sayMixed(text, opt) {
    const t0 = performance.now(), segs = window.MIX.route(text, opt.tharu || "thr_dangaura"), res = [];
    for (const [L, seg] of segs) res.push(await this.say(seg, Object.assign({}, opt, { lang: L })));
    let sr = res[0].sr; const ws = res.map(r => { if (r.sr === sr) return r.wav; const o = new Float32Array(Math.floor(r.wav.length * sr / r.sr)); for (let i = 0; i < o.length; i++) { const x = i * r.sr / sr, i0 = Math.floor(x), f = x - i0; o[i] = r.wav[i0] * (1 - f) + (r.wav[Math.min(i0 + 1, r.wav.length - 1)]) * f; } return o; });
    const wav = this.stitch(ws, sr), ms = performance.now() - t0;
    return { wav, sr, ms, rtf: ms / 1000 / (wav.length / sr), norm: res.map(r => r.norm).join(" "), phones: res.map(r => r.phones).join(" | "), mel: res.flatMap(r => r.mel), segments: segs.map(x => ({ lang: x[0], text: x[1] })) };
  }
  _enc(ph) { return (this.bi || this.tag) ? ph.map(p => this.symIdx.get(p)).filter(i => i !== undefined) : SK.encode(ph); }
  async sayTags(text, opt = {}) {   // v22: inline <laugh> <chuckle> <sigh> <hmm> <uhhuh> <surprise> <huh> + aliases; speech runs through the normal path, each tag is its own [<s> tag </s>] item (also a trained sample type)
    const sr = this.cfg.sample_rate, t0 = performance.now(), parts = String(text).split(TAG_RE).filter(x => x && x.trim()), ws = [], phs = [];
    for (const p of parts) {
      const m = /^<(laugh|laughter|chuckle|snicker|sigh|hmm|uhhuh|surprise|gasp|huh)>$/i.exec(p.trim());
      if (m) {
        const rawTag = "<" + m[1].toLowerCase() + ">", aliases = (typeof window !== "undefined" && window.SK && window.SK.TAG_ALIASES) || TAG_ALIASES;
        const sym = aliases[rawTag] || rawTag, o = Object.assign({ lang: "ne", spk: Number((this.cfg && this.cfg.default_spk) || 2) }, STYLES[opt.style || "neutral"], opt, { is_last: false });
        const r = await this.chunk(["<s>", sym, "</s>"], o); ws.push(r.wav); phs.push(sym);
      } else { const r = await this.say(p, Object.assign({}, opt, { _notags: true })); ws.push(r.wav); phs.push(r.phones); }
    }
    const wav = ws.length > 1 ? this.stitch(ws, sr) : (ws[0] || new Float32Array(0)), ms = performance.now() - t0;
    return { wav, sr, ms, rtf: ms / 1000 / Math.max(wav.length / sr, 1e-3), norm: text, phones: phs.join(" | "), mel: [] };
  }
  async sayBi(text, opt = {}) {   // v20: one graph, one voice, Nepali + English + code-switching inside a sentence (port of sakhiya.voca.frontend.phonemize_bilingual)
    const o = Object.assign({ lang: "auto", spk: Number((this.cfg && this.cfg.default_spk) || 2) }, STYLES[opt.style || "neutral"], opt), sr = this.cfg.sample_rate, t0 = performance.now();
    if (o.lang !== "en" && o.lang !== "ne") o.lang = "auto";
    if (opt._long !== false && SK.sayLong && /(?:[।॥?!\n]|\.(?=\s))/.test(String(text).trim().replace(/[।॥.?!]+$/, ""))) return SK.sayLong(this, text, Object.assign({}, opt, { lang: o.lang }));
    const words = String(text).trim().split(/\s+/), parts = []; let cur = [];
    for (let i = 0; i < words.length; i++) { cur.push(words[i]); if (cur.length >= 30 && /[,;]$/.test(words[i]) && words.length - i > 6) { parts.push(cur.join(" ")); cur = []; } }
    if (cur.length) parts.push(cur.join(" "));
    const outs = [], phs = [];
    for (let i = 0; i < parts.length; i++) {
      const vo = SK.vocaSymbolsBi(parts[i], o.lang, this.cfg.symbols); phs.push(vo.sym.join(" "));
      const vplan = (o.plan === true && vo.words && SK.planTokens) ? SK.planTokens(vo.sym, vo.words, o.plan_index || 0) : null;   // neutral per-token controls by default: that is what the bilingual teacher was evaluated with
      outs.push(await this.chunk(vo.sym, Object.assign({}, o, { vstress: vo.stress, vplan: vplan ? { dm: vplan.dm, pa: vplan.pa, ea: vplan.ea } : null, is_last: i === parts.length - 1 })));
    }
    const wav = outs.length > 1 ? this.stitch(outs.map(c => c.wav), sr) : (outs[0] ? outs[0].wav : new Float32Array(0)), ms = performance.now() - t0;
    return { wav, sr, ms, rtf: ms / 1000 / Math.max(wav.length / sr, 1e-3), norm: text, phones: phs.join(" | "), mel: outs.filter(c => c.mel).map(c => ({ d: c.mel, F: c.F })), audio_contract: this.audioContract(sr, !!o.eval_clean, "chunk") };
  }
  _istftCenter(re, im, T) {
    const N = 1024, H = 256, L = (T - 1) * H + N;
    const y = new Float32Array(L), env = new Float32Array(L);
    const a = new Float32Array(N), b = new Float32Array(N);
    const win = this.win;
    for (let t = 0; t < T; t++) {
      for (let k = 0; k <= 512; k++) { a[k] = re[k * T + t]; b[k] = im[k * T + t]; }
      a[0] = re[t]; b[0] = 0; b[512] = 0;
      for (let k = 1; k < 512; k++) { a[N - k] = a[k]; b[N - k] = -b[k]; }
      this.fft.transform(a, b);
      const off = t * H;
      for (let n = 0; n < N; n++) { const w = win[n]; y[off + n] += (a[n] / N) * w; env[off + n] += w * w; }
    }
    const p = N >> 1, out = new Float32Array(Math.max(0, L - 2 * p));
    for (let i = 0; i < out.length; i++) out[i] = y[i + p] / Math.max(env[i + p], 1e-8);
    return out;
  }
  _trimEdges(w, sr = 24000, threshDb = -42, padMs = 18) {
    if (w.length < 480) return w;
    const hop = 120, n = Math.floor((w.length - hop) / hop);
    if (n < 2) return w;
    const rms = new Float32Array(n); let peak = 1e-6;
    for (let i = 0; i < n; i++) {
      let s = 0; const b0 = i * hop;
      for (let j = 0; j < hop; j++) s += w[b0 + j] * w[b0 + j];
      rms[i] = Math.sqrt(s / hop); if (rms[i] > peak) peak = rms[i];
    }
    const thr = peak * Math.pow(10, threshDb / 20);
    let i0 = 0, i1 = n - 1;
    while (i0 < n && rms[i0] <= thr) i0++;
    while (i1 > i0 && rms[i1] <= thr) i1--;
    const pad = Math.floor(padMs * sr / 1000);
    const s0 = Math.max(0, i0 * hop - pad), s1 = Math.min(w.length, (i1 + 1) * hop + pad);
    return w.slice(s0, s1);
  }
  _roomNoise(n, seed, lp) {
    const o = new Float32Array(n); let s = seed >>> 0 || 1, y = 0;
    for (let i = 0; i < n; i++) { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; const x = (s / 2147483648) - 1; y += lp * (x - y); o[i] = y; }
    return o;
  }
  _cleanFloor(wav, sr, threshDb = -36, ratio = 3.0) {
    const n = wav.length;
    if (!n) return;
    const cell = Math.max(1, Math.round(sr * 0.001));
    const cells = Math.ceil(n / cell);
    const half = Math.max(1, Math.round(sr * 0.020 / cell) >> 1);
    const pref = new Float64Array(cells + 1);
    for (let c = 0; c < cells; c++) {
      const s0 = c * cell, s1 = s0 + cell < n ? s0 + cell : n;
      let e = 0;
      for (let i = s0; i < s1; i++) { const x = wav[i]; e += x * x; }
      pref[c + 1] = pref[c] + e / (s1 - s0);
    }
    const gArr = new Float32Array(cells);
    for (let c = 0; c < cells; c++) {
      const a = c > half ? c - half : 0, b = c + half < cells ? c + half : cells;
      const rms = Math.sqrt((pref[b] - pref[a]) / Math.max(1, b - a));
      const db = 20 * Math.log10(rms + 1e-7);
      if (db < threshDb) {
        const attenDb = Math.min(36, (threshDb - db) * (ratio - 1));
        gArr[c] = Math.pow(10, -attenDb / 20);
      } else {
        gArr[c] = 1.0;
      }
    }
    const sHalf = Math.max(1, Math.round(sr * 0.008 / cell) >> 1);
    const gPref = new Float64Array(cells + 1);
    for (let c = 0; c < cells; c++) gPref[c + 1] = gPref[c] + gArr[c];
    for (let c = 0; c < cells; c++) {
      const a = c > sHalf ? c - sHalf : 0, b = c + sHalf < cells ? c + sHalf : cells;
      gArr[c] = (gPref[b] - gPref[a]) / Math.max(1, b - a);
    }
    const invCell = 1 / cell, last = cells - 1;
    for (let i = 0; i < n; i++) {
      const u = (i + 0.5) * invCell - 0.5;
      if (u <= 0) {
        wav[i] *= gArr[0];
      } else if (u >= last) {
        wav[i] *= gArr[last];
      } else {
        const k = u | 0, f = u - k;
        wav[i] *= gArr[k] + f * (gArr[k + 1] - gArr[k]);
      }
    }
  }
  // hisses: [start, end) sample ranges of s, sh and ch. They are quiet by nature, so they are left out of the measuring
  // and take the gain of the speech beside them; otherwise the hiss of छ is turned up against its vowel.
  _levelSpeech(wav, sr, hisses = []) {
    const n = wav.length;
    if (!n) return;
    let pk = 1e-6;
    for (let i = 0; i < n; i++) { const a = Math.abs(wav[i]); if (a > pk) pk = a; }
    const pre = 0.90 / pk;
    for (let i = 0; i < n; i++) wav[i] *= pre;
    const cell = Math.max(1, Math.round(sr * 0.001));
    const cells = Math.ceil(n / cell);
    const half = Math.max(1, Math.round(sr * 0.140 / cell) >> 1);
    const isHiss = new Uint8Array(cells);
    for (const [a, b] of hisses) {
      const s0 = a > 0 ? a : 0, s1 = b < n ? b : n;
      if (s0 < s1) isHiss.fill(1, Math.floor(s0 / cell), Math.min(cells, Math.ceil(s1 / cell)));
    }
    const pref = new Float64Array(cells + 1);
    const count = new Uint32Array(cells + 1);
    for (let c = 0; c < cells; c++) {
      if (isHiss[c]) {
        pref[c + 1] = pref[c];
        count[c + 1] = count[c];
      } else {
        const s0 = c * cell, s1 = s0 + cell < n ? s0 + cell : n;
        let e = 0;
        for (let i = s0; i < s1; i++) { const x = wav[i]; e += x * x; }
        pref[c + 1] = pref[c] + e;
        count[c + 1] = count[c] + (s1 - s0);
      }
    }
    const gArr = new Float32Array(cells);
    for (let c = 0; c < cells; c++) {
      const a = c > half ? c - half : 0, b = c + half < cells ? c + half : cells;
      const rms = Math.sqrt((pref[b] - pref[a]) / Math.max(1, count[b] - count[a]));
      const db = 20 * Math.log10(rms + 1e-7);
      let gainDb = 0.0;
      if (db > -44.0 && db < -19.0) {
        const fade = db < -36.0 ? (db + 44.0) / 8.0 : 1.0;
        const lift = Math.min(5.5, (-19.0 - db) * 0.42);
        gainDb = lift * fade;
      } else if (db > -13.5) {
        gainDb = -(db + 13.5) * 0.45;
      }
      gArr[c] = Math.pow(10, gainDb / 20);
    }
    for (let a = 0; a < cells; a++) {
      if (!isHiss[a]) continue;
      let b = a;
      while (b < cells && isHiss[b]) b++;
      const before = a > 0 ? gArr[a - 1] : Infinity, after = b < cells ? gArr[b] : Infinity, g = Math.min(before, after);
      gArr.fill(g === Infinity ? 1 : g, a, b);
      a = b;
    }
    const sHalf = Math.max(1, Math.round(sr * 0.060 / cell) >> 1);
    const gPref = new Float64Array(cells + 1);
    for (let c = 0; c < cells; c++) gPref[c + 1] = gPref[c] + gArr[c];
    for (let c = 0; c < cells; c++) {
      const a = c > sHalf ? c - sHalf : 0, b = c + sHalf < cells ? c + sHalf : cells;
      gArr[c] = (gPref[b] - gPref[a]) / Math.max(1, b - a);
    }
    const invCell = 1 / cell, last = cells - 1;
    for (let i = 0; i < n; i++) {
      const u = (i + 0.5) * invCell - 0.5;
      if (u <= 0) {
        wav[i] *= gArr[0];
      } else if (u >= last) {
        wav[i] *= gArr[last];
      } else {
        const k = u | 0, f = u - k;
        wav[i] *= gArr[k] + f * (gArr[k + 1] - gArr[k]);
      }
    }
  }
  // The last step for every voice (nvda/engine/vocoder.c does the same). What tells one consonant from another sits above
  // 2 kHz, where these voices are soft and small speakers in a noisy room lose it. A shelf lifts it by 6 dB. A hiss is all
  // treble and would stick out, so no moment gets louder than it was.
  clearSpeech(wav, sr) {
    const shelf = (hz, db) => {
      const A = Math.pow(10, db / 40), w = 2 * Math.PI * hz / sr, k = Math.cos(w);
      const q = Math.sqrt(A) * Math.sin(w) * Math.sqrt((A + 1 / A) * (1 / 0.7 - 1) + 2), a0 = (A + 1) - (A - 1) * k + q;
      return [A * ((A + 1) + (A - 1) * k + q) / a0, -2 * A * ((A - 1) + (A + 1) * k) / a0, A * ((A + 1) + (A - 1) * k - q) / a0,
        2 * ((A - 1) - (A + 1) * k) / a0, ((A + 1) - (A - 1) * k - q) / a0, 0, 0];
    };
    const filters = [shelf(1900, 6), shelf(8500, -5)];
    let was = 0, now = 0; // power over 3.5 ms, before and after
    for (let i = 0; i < wav.length; i++) {
      const x = wav[i];
      let y = x;
      for (const c of filters) {
        const v = y;
        y = c[0] * v + c[5];
        c[5] = c[1] * v - c[3] * y + c[6];
        c[6] = c[2] * v - c[4] * y;
      }
      was += (x * x - was) * 0.012;
      now += (y * y - now) * 0.012;
      const loud = (was + 1e-12) / (now + 1e-12);
      if (loud < 1) y *= Math.sqrt(loud * Math.sqrt(loud));
      const a = Math.abs(y);
      wav[i] = a <= 0.75 ? y : Math.sign(y) * (0.75 + 0.15 * Math.tanh((a - 0.75) / 0.15));
    }
    return wav;
  }

  // Sibilants from the harmonic+noise vocoder carry a lot of energy at 8-12 kHz, close to
  // Nyquist, which sounds harsh and buzzy on f/s/sh even though the level is not high.
  // Dynamic de-esser: split at 5 kHz, watch the HF envelope, pull HF down only while a
  // fricative is actually loud, then a gentle HF shelf so the top octave sits back.
  // Vowels keep their 2-4 kHz presence, so clarity stays.
  _deess(wav, sr) {
    const n = wav.length;
    if (!n) return wav;
    const MAXRED = 0.45, THRESH_DB = -28, FC = 5000;
    // RBJ biquad lowpass, Q = 1/sqrt(2)
    const w0 = 2 * Math.PI * FC / sr, cw = Math.cos(w0), alpha = Math.sin(w0) / (2 * Math.SQRT1_2);
    const a0 = 1 + alpha;
    const b0 = (1 - cw) / 2 / a0, b1 = (1 - cw) / a0, b2 = b0;
    const a1 = -2 * cw / a0, a2 = (1 - alpha) / a0;
    const shelf = (hz, db) => {
      if (hz >= sr * 0.5) return [1, 0, 0, 0, 0];
      const A = Math.pow(10, db / 40), w = 2 * Math.PI * hz / sr, k = Math.cos(w);
      const q = Math.sqrt(A) * Math.sin(w) * Math.sqrt((A + 1 / A) * (1 / 0.7 - 1) + 2), s0 = (A + 1) - (A - 1) * k + q;
      return [A * ((A + 1) + (A - 1) * k + q) / s0, -2 * A * ((A - 1) + (A + 1) * k) / s0, A * ((A + 1) + (A - 1) * k - q) / s0,
        2 * ((A - 1) - (A + 1) * k) / s0, ((A + 1) - (A - 1) * k - q) / s0];
    };
    const [s1b0, s1b1, s1b2, s1a1, s1a2] = shelf(7000, -2.5);
    const [s2b0, s2b1, s2b2, s2a1, s2a2] = shelf(10500, -3.5);
    let s1z1 = 0, s1z2 = 0, s2z1 = 0, s2z2 = 0;
    const atk = 1 - Math.exp(-1 / (0.001 * sr)), rel = 1 - Math.exp(-1 / (0.070 * sr));
    const cell = Math.max(1, Math.round(sr * 0.001));
    const smoothK = -2 * Math.PI * 120 / sr;
    const smoothCell = 1 - Math.exp(smoothK * cell);
    const hfBuf = new Float64Array(cell);
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0, env = 0, red = 0;
    for (let i0 = 0; i0 < n; i0 += cell) {
      const i1 = i0 + cell < n ? i0 + cell : n;
      const len = i1 - i0;
      let envSum = 0;
      for (let j = 0; j < len; j++) {
        const x = wav[i0 + j];
        const lp = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = x; y2 = y1; y1 = lp;
        const hf = x - lp;
        hfBuf[j] = hf;
        const p = hf * hf;
        env += (p > env ? atk : rel) * (p - env);
        envSum += env;
      }
      const envDb = 10 * Math.log10(envSum / len + 1e-12);
      const target = MAXRED / (1 + Math.exp(-(envDb - THRESH_DB) / 4.0));
      const sm = len === cell ? smoothCell : 1 - Math.exp(smoothK * len);
      const redPrev = red;
      red += sm * (target - red);
      const redStep = (red - redPrev) / len;
      let r = redPrev;
      for (let j = 0; j < len; j++) {
        r += redStep;
        let y = wav[i0 + j] - hfBuf[j] * r;
        const v1 = y;
        y = s1b0 * v1 + s1z1;
        s1z1 = s1b1 * v1 - s1a1 * y + s1z2;
        s1z2 = s1b2 * v1 - s1a2 * y;
        const v2 = y;
        y = s2b0 * v2 + s2z1;
        s2z1 = s2b1 * v2 - s2a1 * y + s2z2;
        s2z2 = s2b2 * v2 - s2a2 * y;
        wav[i0 + j] = y;
      }
    }
    return wav;
  }
  _splitToPlan(norm, evalClean = false) {
    if (window.SK && typeof window.SK.splitText === "function") {
      const paras = window.SK.splitText(norm);
      const items = [];
      let k = 0;
      for (let pi = 0; pi < paras.length; pi++) {
        const para = paras[pi];
        for (let si = 0; si < para.length; si++) {
          const [s, kind] = para[si];
          const isLast = (pi === paras.length - 1) && (si === para.length - 1);
          const isParaEnd = si === para.length - 1;
          const gapKind = isLast ? null : (isParaEnd ? "para" : kind);
          const [, rateMult] = (!evalClean && paras.length > 1 && para.length > 1 && window.SK.sentenceShift)
            ? window.SK.sentenceShift(si, para.length, si === 0, isParaEnd)
            : [0, 1];
          const wordCount = s.trim().split(/\s+/).filter(Boolean).length;
          const gapMs = gapKind
            ? (window.SK.pauseMs ? window.SK.pauseMs(gapKind, wordCount, k) : (gapKind === "para" ? 880 : gapKind === "line" ? 540 : gapKind === "q" ? 380 : gapKind === "excl" ? 320 : 340))
            : 0;
          items.push({ text: s, gapMs, rateMult, index: k });
          k++;
        }
      }
      if (items.length) return items;
    }
    const t = String(norm || "").trim();
    return t ? [{ text: t, gapMs: 0, rateMult: 1, index: 0 }] : [];
  }
  async _sayStudio(text, opt = {}) {
    const t0 = performance.now(), sr = Number(this.cfg.sample_rate || 24000);
    const evalClean = !!opt.eval_clean;
    const lang = opt.lang || "ne";
    const steps = Number(opt.steps || this.cfg.default_steps || 4);
    const temp = Number(opt.temp ?? this.cfg.default_temp ?? 0.5);
    const baseSpeed = Number(opt.rate || this.cfg.default_speed || 1.04);
    const rawPause = opt.pause_scale == null ? 1.0 : Number(opt.pause_scale);
    const pauseScale = Math.max(0.3, Math.min(2.5, Number.isFinite(rawPause) ? rawPause : 1.0));
    const sway = Number(this.cfg.sway ?? -0.3);
    const melMean = this.cfg.mel_mean, melStd = this.cfg.mel_std;
    const norm = await SK.normalizeAsync(String(text || ""), lang);
    const chunks = this._splitToPlan(norm, evalClean);
    const isLong = chunks.length > 1;
    const scope = isLong ? "long_form" : "chunk";
    if (!chunks.length) {
      const ms = performance.now() - t0;
      return { wav: new Float32Array(0), sr, ms, rtf: 0, norm, phones: "", mel: [], audio_contract: this.audioContract(sr, evalClean, scope) };
    }
    const symMap = new Map(this.cfg.symbols.map((s, i) => [s, i]));
    const ts = new Float32Array(steps + 1);
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      ts[i] = u + sway * (Math.cos(Math.PI * 0.5 * u) - 1 + u);
    }
    const pieces = [], phs = [];
    let seed = 42, gPrev = null;
    const randn = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const u1 = Math.max(1e-7, seed / 4294967296);
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const u2 = seed / 4294967296;
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };
    for (let ci = 0; ci < chunks.length; ci++) {
      const { text: chunk, gapMs, rateMult } = chunks[ci];
      const speed = Math.max(0.25, Math.min(4.0, baseSpeed * rateMult));
      seed = 42 + ci * 7919;
      const vo = SK.vocaSymbols(chunk, lang);
      const ids = vo.sym.map(s => symMap.has(s) ? symMap.get(s) : 0);
      const st = vo.stress || new Array(ids.length).fill(0);
      phs.push(vo.sym.join(" "));
      const bbOut = await this.sess.s_bb.run({
        tokens: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),
        stress: new ort.Tensor("int64", BigInt64Array.from(st.map(BigInt)), [1, st.length]),
        speaker: new ort.Tensor("int64", BigInt64Array.from([BigInt(this.cfg.speaker_id ?? 2)]), [1]),
        speed: new ort.Tensor("float32", Float32Array.of(speed), [1]),
      });
      const aco = bbOut.aco;
      const T = aco.dims[1], nMels = 100;
      const x = new Float32Array(nMels * T);
      for (let i = 0; i < x.length; i++) x[i] = randn() * temp;
      for (let s = 0; s < steps; s++) {
        const vOut = await this.sess.s_cfm.run({
          x_t: new ort.Tensor("float32", x, [1, nMels, T]),
          t: new ort.Tensor("float32", Float32Array.of(ts[s]), [1]),
          cond: aco,
        });
        const v = vOut.velocity.data, dt = ts[s + 1] - ts[s];
        for (let i = 0; i < x.length; i++) x[i] += dt * v[i];
      }
      for (let m = 0; m < nMels; m++) {
        const mu = melMean[m], sd = melStd[m], off = m * T;
        for (let t = 0; t < T; t++) x[off + t] = x[off + t] * sd + mu;
      }
      const vocOut = await this.sess.s_voc.run({ mel: new ort.Tensor("float32", x, [1, nMels, T]) });
      let w = this._istftCenter(vocOut.real.data, vocOut.imag.data, T);
      if (!evalClean) {
        w = this._trimEdges(w, sr);
        if (isLong && w.length > 0) {
          let e = 0; for (let i = 0; i < w.length; i++) e += w[i] * w[i];
          const rms = Math.sqrt(e / Math.max(1, w.length)) + 1e-9;
          const g = Math.min(1.6, Math.max(0.6, 0.085 / rms));
          gPrev = gPrev === null ? g : 0.45 * gPrev + 0.55 * g;
          for (let i = 0; i < w.length; i++) w[i] *= gPrev;
        }
        const fn = Math.min(Math.floor(0.01 * sr), Math.floor(w.length / 4));
        for (let i = 0; i < fn; i++) { const g = i / fn; w[i] *= g; w[w.length - 1 - i] *= g; }
      }
      pieces.push(w);
      const effGap = Math.round(gapMs * pauseScale * sr / 1000);
      if (effGap > 0) pieces.push(new Float32Array(effGap));
    }
    let total = 0; for (const p of pieces) total += p.length;
    const wav = new Float32Array(total);
    let pos = 0;
    for (const p of pieces) { wav.set(p, pos); pos += p.length; }
    const hsDb = Number(this.cfg.high_shelf_db ?? 0);
    const hsHz = Number(this.cfg.high_shelf_hz ?? 7500);
    if (hsDb !== 0 && wav.length > 0) {
      const A = Math.pow(10, hsDb / 40), w0 = 2 * Math.PI * hsHz / sr;
      const cw = Math.cos(w0), sw = Math.sin(w0), alpha = sw / (2 * Math.SQRT1_2);
      const sa = 2 * Math.sqrt(A) * alpha;
      const b0 = A * ((A + 1) + (A - 1) * cw + sa), b1 = -2 * A * ((A - 1) + (A + 1) * cw), b2 = A * ((A + 1) + (A - 1) * cw - sa);
      const a0 = (A + 1) - (A - 1) * cw + sa, a1 = 2 * ((A - 1) - (A + 1) * cw), a2 = (A + 1) - (A - 1) * cw - sa;
      const B0 = b0 / a0, B1 = b1 / a0, B2 = b2 / a0, A1 = a1 / a0, A2 = a2 / a0;
      let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
      for (let i = 0; i < wav.length; i++) {
        const x0 = wav[i], y0 = B0 * x0 + B1 * x1 + B2 * x2 - A1 * y1 - A2 * y2;
        x2 = x1; x1 = x0; y2 = y1; y1 = y0; wav[i] = y0;
      }
    }
    if (!evalClean) {
      if (isLong && wav.length > 0) {
        const rt = this._roomNoise(wav.length, 11, 0.06), ra = Math.pow(10, -62 / 20);
        for (let i = 0; i < wav.length; i++) wav[i] += rt[i] * ra;
      }
      let peak = 1e-6;
      for (let i = 0; i < wav.length; i++) { const a = Math.abs(wav[i]); if (a > peak) peak = a; }
      const targetPk = isLong ? 0.89 : 0.90;
      const sc = targetPk / peak;
      for (let i = 0; i < wav.length; i++) wav[i] = Math.max(-1, Math.min(1, wav[i] * sc));
    } else {
      for (let i = 0; i < wav.length; i++) wav[i] = Math.max(-1, Math.min(1, wav[i]));
    }
    const ms = performance.now() - t0;
    return { wav, sr, ms, rtf: ms / 1000 / Math.max(wav.length / sr, 1e-3), norm, phones: phs.join(" | "), mel: [], audio_contract: this.audioContract(sr, evalClean, scope) };
  }
  async _sayLaya(text, opt = {}) {
    if (!opt._pronApplied && Array.isArray(opt.pronunciations) && opt.pronunciations.length) {
      const scopeLang = resolvePronunciationScope(this.cfg, opt);
      text = applyPronunciations(text, opt.pronunciations, scopeLang);
      opt = Object.assign({}, opt, { _pronApplied: true });
    }
    // English words need the dictionary: without it "reads" is guessed from its letters
    if (this.bi && this._biLexUrl && /[A-Za-z]{2}/.test(String(text)) && !SK.hasBiEnLexicon() && !(performance.now() < this._biLexRetry)) {
      if (!await SK.loadEnLexicon(this._biLexUrl)) this._biLexRetry = performance.now() + 60000;
    }
    const t0 = performance.now(), c = this.cfg, sr = Number(c.sample_rate || 24000);
    const evalClean = !!opt.eval_clean;
    const isBi = isBilingualConfig(c);
    const isEn = !isBi && (c.lang === "en" || (Array.isArray(c.symbols) && c.symbols[1] === "<bos>"));
    const biLang = (opt.lang === "en" || opt.lang === "ne") ? opt.lang : "auto";
    const lang = isEn ? "en" : (isBi ? biLang : (opt.lang || "ne"));
    const baseSpeed = Math.max(0.25, Math.min(4.0, Number(opt.rate || c.default_speed || 1.0)));
    const rawPause = opt.pause_scale == null ? 1.0 : Number(opt.pause_scale);
    const pauseScale = Math.max(0.3, Math.min(2.5, Number.isFinite(rawPause) ? rawPause : 1.0));
    const pitchRange = Math.max(0.0, Math.min(3.0, Number(opt.expression ?? opt.pitch_scale ?? c.default_pitch_range ?? 1.0)));
    const stylePreset = (opt.style && STYLES[opt.style]) ? STYLES[opt.style] : STYLES.neutral;
    const stylePitch = Number.isFinite(stylePreset?.pitch_shift) ? stylePreset.pitch_shift : 0.0;
    const rawOptPitch = opt.pitch_shift == null ? 0.0 : Number(opt.pitch_shift);
    const optPitch = Number.isFinite(rawOptPitch) ? rawOptPitch : 0.0;
    const pitchShift = Math.max(-2.0, Math.min(2.0, stylePitch + optPitch));
    const norm = isEn
      ? (SK.normalizeEn ? SK.normalizeEn(String(text || "")) : String(text || "").trim())
      : isBi
        ? String(text || "").normalize("NFC").trim()
        : await SK.normalizeAsync(String(text || ""), lang);
    const sentChunks = this._splitToPlan(norm, evalClean);
    const isLong = sentChunks.length > 1;
    const scope = isLong ? "long_form" : "chunk";
    if (!sentChunks.length) {
      if (isEn) {
        const err = new Error("Sakhiya Laya EN speaks English text. Switch to a Nepali voice or enter English text.");
        err.code = "NO_SPEAKABLE_ENGLISH";
        throw err;
      }
      const ms = performance.now() - t0;
      return { wav: new Float32Array(0), sr, ms, rtf: 0, norm, phones: "", mel: [], audio_contract: this.audioContract(sr, evalClean, scope) };
    }
    const disableChunkCap = !!opt.disable_chunk_cap;
    const chunks = [];
    if (isEn) {
      for (const sc of sentChunks) {
        const ws = sc.text.trim().split(/\s+/).filter(Boolean);
        if (ws.length <= 28) {
          chunks.push(sc);
        } else {
          let cur = [];
          const sub = [];
          for (let wi = 0; wi < ws.length; wi++) {
            cur.push(ws[wi]);
            if (cur.length >= 14 && /[,;—:]$/.test(ws[wi]) && ws.length - wi - 1 >= 6) {
              sub.push(cur.join(" "));
              cur = [];
            }
          }
          if (cur.length) sub.push(cur.join(" "));
          for (let pi = 0; pi < sub.length; pi++) {
            chunks.push({
              text: sub[pi],
              gapMs: pi < sub.length - 1 ? 120 : sc.gapMs,
              rateMult: sc.rateMult,
            });
          }
        }
      }
    } else {
      const neChunks = planNepaliLayaChunks(sentChunks, { isBi, evalClean, disableCap: disableChunkCap });
      for (const nc of neChunks) chunks.push(nc);
    }
    const symMap = new Map(c.symbols.map((s, i) => [s, i]));
    const phoneSet = new Set(c.phone_ids || []);
    const edgeSet = new Set(c.edge_ids || [2, 3]);
    const vowelSet = new Set(c.vowel_ids || []);
    const commaId = Number.isInteger(c.comma_id) ? c.comma_id : -1;
    const wordSepId = symMap.has("|") ? symMap.get("|") : -1;
    const commaMin = Math.max(1, Math.round(Math.max(14, Number(c.comma_min_frames || 12)) * pauseScale));
    const encHasStress = !!(this.sess.c_enc && this.sess.c_enc.inputNames && this.sess.c_enc.inputNames.includes("stress"));
    const useLayaGGUF = !!(this.sess.laya_gguf && typeof this.sess.laya_gguf.synthesizeChunk === "function");
    const doClear = !evalClean && !!(c.clear_speech === true && opt.clear_speech !== false && !(window.SK && window.SK.isLetter && window.SK.isLetter(text)));
    const onPcm16Slice = typeof opt.onPcm16Slice === "function" ? opt.onPcm16Slice : null;
    const shouldCancel = typeof opt.shouldCancel === "function" ? opt.shouldCancel : null;
    const streamLaya = opt.streamLaya !== undefined ? !!opt.streamLaya : this.streamLaya !== false;
    const canStreamLaya = !!(
      useLayaGGUF && !evalClean && streamLaya && onPcm16Slice &&
      typeof this.sess.laya_gguf.startStream === "function" &&
      typeof this.sess.laya_gguf.readPcm16 === "function"
    );
    const maxLog = Math.log1p(400);
    const hissSet = new Set(["s", "ʃ", "ts", "tsʰ", "tʃ"].map(s => symMap.get(s)).filter(i => i !== undefined));
    const hisses = [];
    let madeSamples = 0;
    const segments = [], phs = [];
    let gPrev = null, enWordCount = 0, anyStreamed = false, cancelled = false;
    let hasForcedSplit = chunks.some(ch => !!ch.forcedSplit);
    const xfLen = Math.round((LAYA_CROSSFADE_MS * sr) / 1000);
    const pushSegment = async (segWav, segHiss, segT, segGapMs, segForcedSplit, chunkStreamed = false, chunkIdx = 0) => {
      const prevSeg = segments.length ? segments[segments.length - 1] : null;
      let overlap = 0;
      if (prevSeg && prevSeg.crossfadeAfter && prevSeg.gap === 0) {
        const m = Math.min(xfLen, prevSeg.wav.length, segWav.length);
        if (m >= 8) overlap = m;
      }
      const baseSample = Math.max(0, madeSamples - overlap);
      if (segT > 0 && segHiss && segWav.length > 0) {
        const hopLen = segWav.length / segT;
        for (let t = 0; t < segT; t++) {
          if (segHiss[t]) hisses.push([baseSample + Math.round(t * hopLen), baseSample + Math.round((t + 1) * hopLen)]);
        }
      }
      if (!chunkStreamed && !evalClean && (isLong || hasForcedSplit) && segWav.length > 0) {
        let e = 0; for (let i = 0; i < segWav.length; i++) e += segWav[i] * segWav[i];
        const rms = Math.sqrt(e / Math.max(1, segWav.length)) + 1e-9;
        const g = Math.min(1.6, Math.max(0.6, 0.085 / rms));
        gPrev = gPrev === null ? g : 0.45 * gPrev + 0.55 * g;
        for (let i = 0; i < segWav.length; i++) segWav[i] *= gPrev;
      }
      if (!chunkStreamed && anyStreamed && onPcm16Slice && segWav.length > 0) {
        if (useLayaGGUF && typeof this.sess.laya_gguf.masterAudio === "function") {
          this.sess.laya_gguf.masterAudio(segWav, {
            sampleRate: sr,
            hisses: [],
            level: !isEn,
            cleanFloor: !isEn,
            deess: true,
            roomTone: false,
            isLong: false,
            clearSpeech: doClear,
          });
        }
        const pcm = new Int16Array(segWav.length);
        for (let j = 0; j < segWav.length; j++) {
          const sv = segWav[j];
          pcm[j] = (sv < -1 ? -1 : sv > 1 ? 1 : sv) * 32767;
        }
        await onPcm16Slice(pcm, { sr, chunkIndex: chunkIdx, totalChunks: chunks.length });
      }
      const effGap = Math.max(0, Math.round(segGapMs * pauseScale * sr / 1000));
      segments.push({ wav: segWav, gap: effGap, crossfadeAfter: !!segForcedSplit && effGap === 0 });
      if (effGap > 0 && anyStreamed && onPcm16Slice && !(shouldCancel && shouldCancel())) {
        await onPcm16Slice(new Int16Array(effGap), { sr, chunkIndex: chunkIdx, totalChunks: chunks.length, isGap: true });
      }
      madeSamples = baseSample + segWav.length + effGap;
    };
    const buildSubTokenSlice = (ids, st, tokStart, tokEnd) => {
      let a = tokStart, b = tokEnd;
      while (a < b && wordSepId >= 0 && ids[a] === wordSepId) a++;
      while (b > a && wordSepId >= 0 && ids[b - 1] === wordSepId) b--;
      if (a >= b) { a = tokStart; b = tokEnd; }
      const subIds = ids.slice(a, b);
      const subSt = st.slice(a, b);
      if (ids.length > 0 && edgeSet.has(ids[0]) && subIds[0] !== ids[0]) {
        subIds.unshift(ids[0]);
        subSt.unshift(0);
      }
      const lastTok = ids[ids.length - 1];
      if (ids.length > 1 && edgeSet.has(lastTok) && subIds[subIds.length - 1] !== lastTok) {
        subIds.push(lastTok);
        subSt.push(0);
      }
      return { subIds, subSt };
    };
    for (let ci = 0; ci < chunks.length; ci++) {
      if (shouldCancel && shouldCancel()) {
        if (useLayaGGUF && typeof this.sess.laya_gguf.cancel === "function") this.sess.laya_gguf.cancel();
        cancelled = true;
        break;
      }
      const { text: chunk, gapMs, rateMult, forcedSplit } = chunks[ci];
      const chunkSpeed = Math.max(0.25, Math.min(4.0, baseSpeed * rateMult));
      const vo = isEn
        ? SK.vocaSymbolsEn(chunk, c.symbols)
        : (isBi ? SK.vocaSymbolsBi(chunk, biLang, c.symbols) : SK.vocaSymbols(chunk, lang));
      if (isEn) {
        if (!vo.words || vo.words.length === 0) continue;
        enWordCount += vo.words.length;
      }
      let sym = vo.sym, stress = vo.stress, from = 0, to = 0, speed = chunkSpeed;
      // Shared bilingual post-processing (bypassed in evalClean; two-part vowel rewrite gated behind legacy_two_part_vowels)
      if (isBi && !evalClean && SK.postprocessBilingualSymbols) {
        const legacyTwoPartVowels = opt.legacy_two_part_vowels !== undefined
          ? !!opt.legacy_two_part_vowels
          : !!c.legacy_two_part_vowels;
        const pp = SK.postprocessBilingualSymbols(sym, stress, {
          text: chunk,
          sourceLang: biLang === "auto" ? null : biLang,
          evalClean,
          legacyTwoPartVowels,
          knownSymbols: symMap,
        });
        sym = pp.sym;
        if (pp.stress) stress = pp.stress;
      }
      const baseSym = sym, baseStress = stress;
      // words said along with this chunk but not heard, so that a letter or a word on its own is not swallowed
      let hid = !evalClean && SK.hiddenFor && (isEn || chunks.length === 1)
        ? SK.hiddenFor(isEn ? chunk : text, { ...vo, sym, stress }, isEn)
        : null;
      if (hid) {
        const seq = hid.said || sym.slice(1, -1).map((p, i) => [p, stress[i + 1]]), all = [...hid.before, ...seq, ...hid.after];
        sym = [sym[0], ...all.map(x => x[0]), sym[sym.length - 1]];
        stress = [0, ...all.map(x => x[1]), 0];
        from = 1 + hid.before.length; to = from + seq.length;
        speed *= hid.slower;
      }
      let outSym = sym;
      const ids = sym.map(s => symMap.has(s) ? symMap.get(s) : 0);
      const st = stress || new Array(ids.length).fill(0);
      if (useLayaGGUF) {
        // Post-encoder frame-budget guard for GGUF: when a chunk may exceed LAYA_MAX_FRAMES
        // (e.g. slow speaking rate or long compound words), predict durations via encode()
        // and split at word-boundary tokens before calling synthesizeChunk().
        if (!disableChunkCap && !hid) {
          let guardRanges = null;
          if (typeof this.sess.laya_gguf.encode === "function" && (ids.length / speed > 50)) {
            const encG = this.sess.laya_gguf.encode({ tokens: ids, stress: st });
            const predG = predictLayaDurs(ids, encG.dur_log, encG.pause_logit, speed, {
              phoneSet, edgeSet, commaId, commaMin, maxLog, symMap, c, hid: null, from: 0, to: 0, chunkSpeed, vowelSet,
            });
            if (predG.T > LAYA_MAX_FRAMES) {
              guardRanges = partitionTokenRangesByFrames(ids, predG.durs, LAYA_MAX_FRAMES - 20, wordSepId, phoneSet, edgeSet);
            }
          } else if (typeof this.sess.laya_gguf.encode !== "function" && (ids.length / speed > 90)) {
            const estDurs = ids.map(id => (phoneSet.has(id) ? Math.max(1, Math.round(8 / speed)) : 2));
            const estT = estDurs.reduce((a, b) => a + b, 0);
            if (estT > LAYA_MAX_FRAMES) {
              guardRanges = partitionTokenRangesByFrames(ids, estDurs, LAYA_MAX_FRAMES - 20, wordSepId, phoneSet, edgeSet);
            }
          }
          if (guardRanges && guardRanges.length > 1) {
            hasForcedSplit = true;
            phs.push(outSym.join(" "));
            for (let ri = 0; ri < guardRanges.length; ri++) {
              if (shouldCancel && shouldCancel()) {
                if (typeof this.sess.laya_gguf.cancel === "function") this.sess.laya_gguf.cancel();
                cancelled = true;
                break;
              }
              const [tokStart, tokEnd] = guardRanges[ri];
              const { subIds, subSt } = buildSubTokenSlice(ids, st, tokStart, tokEnd);
              const isLastSub = ri === guardRanges.length - 1;
              if (canStreamLaya) {
                const outSub = this.sess.laya_gguf.startStream({
                  tokens: subIds,
                  stress: subSt,
                  speed,
                  pauseScale,
                  pitchRange,
                  pitchShift,
                  seed: 42 + ci * 7919 + ri * 131,
                  hidFrom: -1,
                  hidTo: -1,
                  hidLeast: 0,
                  raw: false,
                  clearSpeech: doClear,
                });
                const subHiss = outSub.hiss;
                const subT = subHiss ? subHiss.length : 0;
                const totalStreamSamples = outSub.totalSamples | 0;
                const outF32 = new Float32Array(Math.max(0, totalStreamSamples));
                let written = 0;
                const SLICE_SAMPLES = 2400;
                let subStreamed = false;
                while (totalStreamSamples > 0) {
                  if (shouldCancel && shouldCancel()) {
                    if (typeof this.sess.laya_gguf.cancel === "function") this.sess.laya_gguf.cancel();
                    cancelled = true;
                    break;
                  }
                  const slice = this.sess.laya_gguf.readPcm16(SLICE_SAMPLES);
                  if (!slice || slice.length === 0) break;
                  if (shouldCancel && shouldCancel()) {
                    if (typeof this.sess.laya_gguf.cancel === "function") this.sess.laya_gguf.cancel();
                    cancelled = true;
                    break;
                  }
                  const copyN = Math.min(slice.length, outF32.length - written);
                  for (let j = 0; j < copyN; j++) outF32[written + j] = slice[j] / 32767;
                  written += copyN;
                  anyStreamed = true;
                  subStreamed = true;
                  await onPcm16Slice(slice, { sr, chunkIndex: ci, totalChunks: chunks.length });
                }
                if (cancelled) break;
                const subWav = written === outF32.length ? outF32 : outF32.subarray(0, written);
                if (subT < 1 || !subWav || subWav.length === 0) continue;
                await pushSegment(subWav, subHiss, subT, isLastSub ? gapMs : 0, isLastSub ? forcedSplit : true, subStreamed, ci);
              } else {
                const outSub = this.sess.laya_gguf.synthesizeChunk({
                  tokens: subIds,
                  stress: subSt,
                  speed,
                  pauseScale,
                  pitchRange,
                  pitchShift,
                  seed: 42 + ci * 7919 + ri * 131,
                  hidFrom: -1,
                  hidTo: -1,
                  hidLeast: 0,
                });
                const subT = outSub.hiss ? outSub.hiss.length : 0;
                if (subT < 1 || !outSub.wav || outSub.wav.length === 0) continue;
                await pushSegment(outSub.wav, outSub.hiss, subT, isLastSub ? gapMs : 0, isLastSub ? forcedSplit : true, false, ci);
              }
            }
            if (cancelled) break;
            continue;
          }
        }
        let durs, T, hiss, w, chunkStreamed = false;
        if (canStreamLaya && !hid) {
          if (shouldCancel && shouldCancel()) {
            if (typeof this.sess.laya_gguf.cancel === "function") this.sess.laya_gguf.cancel();
            cancelled = true;
            break;
          }
          const outG = this.sess.laya_gguf.startStream({
            tokens: ids,
            stress: st,
            speed,
            pauseScale,
            pitchRange,
            pitchShift,
            seed: 42 + ci * 7919,
            hidFrom: -1,
            hidTo: -1,
            hidLeast: 0,
            raw: false,
            clearSpeech: doClear,
          });
          durs = Array.from(outG.durations);
          hiss = outG.hiss;
          T = hiss.length;
          const totalStreamSamples = outG.totalSamples | 0;
          const outF32 = new Float32Array(Math.max(0, totalStreamSamples));
          let written = 0;
          const SLICE_SAMPLES = 2400;
          while (totalStreamSamples > 0) {
            if (shouldCancel && shouldCancel()) {
              if (typeof this.sess.laya_gguf.cancel === "function") this.sess.laya_gguf.cancel();
              cancelled = true;
              break;
            }
            const slice = this.sess.laya_gguf.readPcm16(SLICE_SAMPLES);
            if (!slice || slice.length === 0) break;
            if (shouldCancel && shouldCancel()) {
              if (typeof this.sess.laya_gguf.cancel === "function") this.sess.laya_gguf.cancel();
              cancelled = true;
              break;
            }
            const copyN = Math.min(slice.length, outF32.length - written);
            for (let j = 0; j < copyN; j++) outF32[written + j] = slice[j] / 32767;
            written += copyN;
            anyStreamed = true;
            chunkStreamed = true;
            await onPcm16Slice(slice, { sr, chunkIndex: ci, totalChunks: chunks.length });
          }
          if (cancelled) break;
          w = written === outF32.length ? outF32 : outF32.subarray(0, written);
          phs.push(outSym.join(" "));
          if (T < 1 || !w || w.length === 0) continue;
        } else {
          const hidLeast = (hid && hid.least) ? Math.max(14, Math.round(hid.least / Math.max(0.7, chunkSpeed))) : 0;
          let outG = this.sess.laya_gguf.synthesizeChunk({
            tokens: ids,
            stress: st,
            speed,
            pauseScale,
            pitchRange,
            pitchShift,
            seed: 42 + ci * 7919,
            hidFrom: hid ? from : -1,
            hidTo: hid ? to : -1,
            hidLeast,
          });
          durs = Array.from(outG.durations);
          hiss = outG.hiss;
          T = hiss.length;
          w = outG.wav;
          if (hid && (T < 1 || !w || w.length === 0)) {
            const baseIds = baseSym.map(s => symMap.has(s) ? symMap.get(s) : 0);
            const baseSt = baseStress || new Array(baseIds.length).fill(0);
            outG = this.sess.laya_gguf.synthesizeChunk({
              tokens: baseIds,
              stress: baseSt,
              speed: chunkSpeed,
              pauseScale,
              pitchRange,
              pitchShift,
              seed: 42 + ci * 7919,
              hidFrom: -1,
              hidTo: -1,
              hidLeast: 0,
            });
            durs = Array.from(outG.durations);
            hiss = outG.hiss;
            T = hiss.length;
            w = outG.wav;
            outSym = baseSym;
            hid = null;
          }
          phs.push(outSym.join(" "));
          if (T < 1 || !w || w.length === 0) continue;
          if (hid) {
            const hopLen = w.length / T;
            let a = 0, b = 0;
            for (let i = 0; i < to; i++) { if (i < from) a += durs[i]; b += durs[i]; }
            a -= from > 1 ? Math.min(1, durs[from - 1]) : durs[0];
            b += hid.after.length ? Math.min(3, durs[to]) : durs[to];
            w = w.slice(Math.round(a * hopLen), Math.round(b * hopLen));
            const fadeIn = from > 1 ? Math.min(120, w.length >> 1) : 0, fadeOut = Math.min(480, w.length >> 1);
            for (let i = 0; i < fadeIn; i++) w[i] *= i / fadeIn;
            for (let i = 0; i < fadeOut; i++) w[w.length - 1 - i] *= i / fadeOut;
            hiss.copyWithin(0, a, b);
            T = b - a;
          }
        }
        await pushSegment(w, hiss, T, gapMs, forcedSplit, chunkStreamed, ci);
      } else {
        phs.push(outSym.join(" "));
        const encFeeds = {
          tokens: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),
        };
        if (encHasStress) {
          encFeeds.stress = new ort.Tensor("int64", BigInt64Array.from(st.map(BigInt)), [1, st.length]);
        }
        const encOut = await this.sess.c_enc.run(encFeeds);
        const hidden = encOut.hidden.data, C = encOut.hidden.dims[2];
        const durLog = encOut.dur_log.data, pauseLogit = encOut.pause_logit.data;
        const { durs, T } = predictLayaDurs(ids, durLog, pauseLogit, speed, {
          phoneSet, edgeSet, commaId, commaMin, maxLog, symMap, c, hid, from, to, chunkSpeed, vowelSet,
        });
        if (T < 1) continue;
        const soundKinds = Array.isArray(c.sound_kind) ? c.sound_kind
          : (Array.isArray(c.sound_kinds) ? c.sound_kinds : null);
        const useSplit = !!(soundKinds && soundKinds.length > 0 && c.split_band !== false);
        const openLim = Number(typeof c.open_limit === "number" ? c.open_limit : 7800.0);
        const consLim = Number(typeof c.consonant_limit === "number" ? c.consonant_limit : 2600.0);
        const ranges = (!disableChunkCap && !hid && T > LAYA_MAX_FRAMES)
          ? partitionTokenRangesByFrames(ids, durs, LAYA_MAX_FRAMES, wordSepId, phoneSet, edgeSet)
          : [[0, ids.length]];
        if (ranges.length > 1) hasForcedSplit = true;
        for (let ri = 0; ri < ranges.length; ri++) {
          const [tokStart, tokEnd] = ranges[ri];
          let subT = 0;
          for (let i = tokStart; i < tokEnd; i++) subT += durs[i];
          if (subT < 1) continue;
          const expH = new Float32Array(subT * C);
          const ff = new Float32Array(subT * 3);
          const vm = new Float32Array(subT);
          const hiss = new Uint8Array(subT);
          const frameKind = useSplit ? new Uint8Array(subT) : null;
          let pos = 0;
          for (let i = tokStart; i < tokEnd; i++) {
            const d = durs[i]; if (d <= 0) continue;
            const logd = Math.log1p(d) / 4.0;
            const isV = vowelSet.has(ids[i]) ? 1.0 : 0.0;
            const kind = useSplit ? (soundKinds[ids[i]] || 0) : 0;
            const hOff = i * C;
            for (let o = 0; o < d; o++) {
              const rel = (o + 0.5) / d;
              const dOff = pos * C;
              for (let k = 0; k < C; k++) expH[dOff + k] = hidden[hOff + k];
              ff[pos * 3] = rel; ff[pos * 3 + 1] = 1.0 - rel; ff[pos * 3 + 2] = logd;
              vm[pos] = isV;
              hiss[pos] = hissSet.has(ids[i]) ? 1 : 0;
              if (frameKind) frameKind[pos] = kind;
              pos++;
            }
          }
          const decOut = await this.sess.c_dec.run({
            expanded_hidden: new ort.Tensor("float32", expH, [1, subT, C]),
            frame_feat: new ort.Tensor("float32", ff, [1, subT, 3]),
            vowel_mask: new ort.Tensor("float32", vm, [1, subT]),
            pitch_range: new ort.Tensor("float32", Float32Array.of(pitchRange), []),
          });
          let mvf = null;
          if (useSplit) {
            const voicedF = decOut.voiced_f ? decOut.voiced_f.data : null;
            mvf = new Float32Array(subT);
            for (let t = 0; t < subT; t++) {
              const kind = frameKind[t];
              if (kind === 0 || kind === 3) {
                mvf[t] = 0.0;
              } else if (kind === 1) {
                const isVoiced = voicedF ? (voicedF[t] > 0.5) : true;
                mvf[t] = isVoiced ? openLim : 0.0;
              } else if (kind === 2 || kind === 4) {
                const isVoiced = voicedF ? (voicedF[t] > 0.5) : true;
                mvf[t] = isVoiced ? consLim : 0.0;
              } else {
                mvf[t] = 12000.0;
              }
            }
            // A vowel that ends a word turns breathy in real speech, so its buzz closes over the last frames.
            const endN = Number(typeof c.word_end_frames === "number" ? c.word_end_frames : 8);
            const endLim = Number(typeof c.word_end_limit === "number" ? c.word_end_limit : 2000.0), top = Math.min(openLim, 7800.0);
            for (let i = tokStart, end = 0; i < tokEnd; i++) {
              end += durs[i];
              if (!vowelSet.has(ids[i]) || phoneSet.has(ids[i + 1])) continue;
              for (let left = Math.min(endN, durs[i]); left >= 1; left--) {
                mvf[end - left] = Math.min(mvf[end - left], top + (endLim - top) * (1.0 - (left - 1) / endN));
              }
            }
          }
          const lead = (ri === 0 && edgeSet.has(ids[tokStart])) ? durs[tokStart] : 0;
          const trail = (ri === ranges.length - 1 && edgeSet.has(ids[tokEnd - 1])) ? durs[tokEnd - 1] : 0;
          let f0ForVoc = decOut.f0_hz.data;
          if (pitchShift !== 0.0 && subT > 0 && f0ForVoc.length >= subT) {
            f0ForVoc = new Float32Array(f0ForVoc);
            const f0Lo = Math.max(1.0, Number(typeof c.f0_min === "number" ? c.f0_min : 50.0));
            const f0Hi = Number(typeof c.f0_max === "number" ? c.f0_max : 1100.0);
            const mul = Math.exp(pitchShift);
            for (let t = 0; t < subT; t++) {
              if (f0ForVoc[t] > 0.0) {
                let f = f0ForVoc[t] * mul;
                if (f < f0Lo) f = f0Lo;
                if (f0Hi > 0.0 && f > f0Hi) f = f0Hi;
                f0ForVoc[t] = f;
              }
            }
          }
          if (commaId >= 0 && subT > 0 && f0ForVoc.length >= subT) {
            let hasComma = false;
            const cLo = Math.max(1, tokStart), cHi = Math.min(ids.length - 1, tokEnd);
            for (let ci2 = cLo; ci2 < cHi; ci2++) { if (ids[ci2] === commaId) { hasComma = true; break; } }
            if (hasComma) {
              if (f0ForVoc === decOut.f0_hz.data) f0ForVoc = new Float32Array(f0ForVoc);
              const subLen = tokEnd - tokStart;
              const tokFrameStart = new Int32Array(subLen + 1);
              for (let i = 0; i < subLen; i++) tokFrameStart[i + 1] = tokFrameStart[i] + durs[tokStart + i];
              const f0Lo = Math.max(1.0, Number(typeof c.f0_min === "number" ? c.f0_min : 50.0));
              const f0Hi = Number(typeof c.f0_max === "number" ? c.f0_max : 0.0);
              const maxUp = 0.085, maxDn = 0.12;
              for (let ci2 = cLo; ci2 < cHi; ci2++) {
                if (ids[ci2] !== commaId) continue;
                let vi = ci2 - 1, steps = 0;
                while (vi >= tokStart && steps < 5 && !vowelSet.has(ids[vi])) {
                  if (!phoneSet.has(ids[vi])) { vi = -1; break; }
                  vi--;
                  steps++;
                }
                if (vi < tokStart || !vowelSet.has(ids[vi])) continue;
                const sylStart = tokFrameStart[vi - tokStart], sylEnd = tokFrameStart[ci2 - tokStart], commaEnd = Math.min(subT, tokFrameStart[ci2 - tokStart + 1]);
                if (sylStart >= sylEnd || sylStart >= subT) continue;
                const ref = Math.log(Math.max(f0Lo, f0ForVoc[sylStart]));
                for (let t = sylStart; t < commaEnd; t++) {
                  const wt = (t >= sylEnd && commaEnd > sylEnd) ? 1.0 - (t - sylEnd) / (commaEnd - sylEnd) : 1.0;
                  const dLf = Math.log(Math.max(f0Lo, f0ForVoc[t])) - ref;
                  let dNew = 0.0;
                  if (dLf > 0.0) dNew = maxUp * Math.tanh(dLf / (maxUp * 2.2));
                  else if (dLf < 0.0) dNew = -maxDn * Math.tanh((-dLf) / (maxDn * 2.0));
                  let val = Math.exp(ref + (1.0 - wt) * dLf + wt * dNew);
                  if (val < f0Lo) val = f0Lo;
                  if (f0Hi > 0.0 && val > f0Hi) val = f0Hi;
                  f0ForVoc[t] = val;
                }
              }
            }
          }
          let w = self.LayaSF.synthesize(
            decOut.h_coeffs.data, decOut.n_coeffs.data, f0ForVoc,
            subT, lead, trail, c, 42 + ci * 7919 + ri * 131, vm, mvf, hiss
          );
          let effT = subT;
          if (hid) {
            const hopLen = w.length / effT;
            let a = 0, b = 0;
            for (let i = 0; i < to; i++) { if (i < from) a += durs[i]; b += durs[i]; }
            a -= from > 1 ? Math.min(1, durs[from - 1]) : durs[0];
            b += hid.after.length ? Math.min(3, durs[to]) : durs[to];
            w = w.slice(Math.round(a * hopLen), Math.round(b * hopLen));
            const fadeIn = from > 1 ? Math.min(120, w.length >> 1) : 0, fadeOut = Math.min(480, w.length >> 1);
            for (let i = 0; i < fadeIn; i++) w[i] *= i / fadeIn;
            for (let i = 0; i < fadeOut; i++) w[w.length - 1 - i] *= i / fadeOut;
            hiss.copyWithin(0, a, b);
            effT = b - a;
          }
          const isLastSub = ri === ranges.length - 1;
          await pushSegment(w, hiss, effT, isLastSub ? gapMs : 0, isLastSub ? forcedSplit : true, false, ci);
        }
      }
    }
    if (cancelled) {
      const ms = performance.now() - t0;
      return { wav: new Float32Array(0), sr, ms, rtf: 0, norm, phones: phs.join(" | "), mel: [], clear_speech_applied: false, streamed: anyStreamed, cancelled: true, audio_contract: this.audioContract(sr, evalClean, scope) };
    }
    if (isEn && enWordCount === 0) {
      const err = new Error("Sakhiya Laya EN speaks English text. Switch to a Nepali voice or enter English text.");
      err.code = "NO_SPEAKABLE_ENGLISH";
      throw err;
    }
    const wav = concatLayaSegments(segments, sr, LAYA_CROSSFADE_MS);
    let clearSpeechApplied = false;
    if (anyStreamed) {
      clearSpeechApplied = doClear;
    } else if (!evalClean) {
      if (useLayaGGUF && typeof this.sess.laya_gguf.masterAudio === "function") {
        this.sess.laya_gguf.masterAudio(wav, {
          sampleRate: sr,
          hisses,
          level: !isEn,
          cleanFloor: !isEn,
          deess: true,
          roomTone: isLong && wav.length > 0,
          isLong,
          clearSpeech: doClear,
        });
        clearSpeechApplied = doClear;
      } else {
        if (!isEn) {
          this._levelSpeech(wav, sr, hisses);
          this._cleanFloor(wav, sr, -52, 2.0);
        }
        this._deess(wav, sr);
        if (isLong && wav.length > 0) {
          const rt = this._roomNoise(wav.length, 11, 0.06), ra = Math.pow(10, -62 / 20);
          for (let i = 0; i < wav.length; i++) wav[i] += rt[i] * ra;
        }
        let peak = 1e-6;
        for (let i = 0; i < wav.length; i++) { const a = Math.abs(wav[i]); if (a > peak) peak = a; }
        const targetPk = isLong ? 0.89 : 0.90;
        const sc = targetPk / peak;
        for (let i = 0; i < wav.length; i++) wav[i] = Math.max(-1, Math.min(1, wav[i] * sc));
        if (doClear) {
          this.clearSpeech(wav, sr);
          clearSpeechApplied = true;
        }
      }
    } else {
      for (let i = 0; i < wav.length; i++) wav[i] = Math.max(-1, Math.min(1, wav[i]));
    }
    const ms = performance.now() - t0;
    return { wav, sr, ms, rtf: ms / 1000 / Math.max(wav.length / sr, 1e-3), norm, phones: phs.join(" | "), mel: [], clear_speech_applied: clearSpeechApplied, streamed: anyStreamed, audio_contract: this.audioContract(sr, evalClean, scope) };
  }
  async say(text, opt = {}) {
    if (!opt._pronApplied && Array.isArray(opt.pronunciations) && opt.pronunciations.length) {
      const scopeLang = resolvePronunciationScope(this.cfg, opt);
      text = applyPronunciations(text, opt.pronunciations, scopeLang);
      opt = Object.assign({}, opt, { _pronApplied: true });
    }
    if (this.laya) return this._sayLaya(text, opt);
    // these voices hurry over a letter that stands alone
    if (!opt.eval_clean && (opt.lang || "ne") === "ne" && SK.isLetter && SK.isLetter(text)) opt = Object.assign({}, opt, { rate: 0.8 * Number(opt.rate || this.cfg.default_speed || 1) });
    if (this.studio) return this._sayStudio(text, opt);
    if (this.tag && !opt._notags && TAG_RE.test(String(text))) return this.sayTags(text, opt);
    if (this.bi && opt.lang !== "sa") return this.sayBi(text, opt);
    if (opt.lang === "auto") return this.sayMixed(text, opt);
    if (opt._long !== false && SK.sayLong && (!opt.lang || opt.lang === "ne") && this.sess.single && this.sess.single.inputNames && this.sess.single.inputNames.includes("dur_mult") && /(?:[।॥?!\n]|\.(?=\s))/.test(String(text).trim().replace(/[।॥.?!]+$/, ""))) return SK.sayLong(this, text, Object.assign({}, opt, { lang: "ne" }));   // v2b long-form: pause hierarchy + continuity
    const o = Object.assign({ lang: "ne", spk: Number((this.cfg && this.cfg.default_spk) || 0) }, STYLES[opt.style || "neutral"], opt), useSa = o.lang === "sa" && this.sess.sanskrit && window.SA && window.SA.phonemizeSlp1, sr = useSa ? 24000 : this.cfg.sample_rate, t0 = performance.now();
    if (o.lang === "sa" && !["chant", "vedic_chant", "storytelling"].includes(opt.style) && !opt.rate) { o.rate = useSa ? ([1, 6, 20, 21].includes(Number(o.spk)) ? 1.00 : 0.98) : o.rate * 0.96; o.pause_scale *= 1.05; if (!opt.pitch_scale) o.pitch_scale = 1.00; }
    if (String(o.lang).startsWith("thr")) {
      if (o.lang === "thr_rana" || o.lang === "thr_chitwania") { o.rate *= 0.90; o.pitch_scale = 1.00; o.pause_scale *= 1.05; }
      else { o.rate *= 0.90; o.pitch_scale = 1.00; o.pause_scale *= 1.00; }
    }
    const FIN = new Set(["छ","छन्","छु","छौ","छैन","छैनन्","हो","हुन्","थियो","थिए","थिएन","भयो","भए","गर्यो","गरे","गर्छ","गर्छन्","हुन्छ","पर्छ","सक्छ","गयो","आयो","दियो","भन्यो","पाइन्छ","मानिन्छ","गरियो","बा","बाटै","बाटु","रहे","है","नाहै","बडयी","बडिय","हलयी"]);
    const norm = await SK.normalizeAsync(text, o.lang), saSegs = norm.split(/(?<=[।॥])\s*|(?<=[.?!])\s+/).filter(s => /[\u0900-\u097F]/.test(s)), raw = (o.lang === "sa" && norm.trim().split(/\s+/).length <= 45 && saSegs.length <= 2) ? [norm.trim()] : saSegs, parts = [], outs = [], phs = [];
    for (const s of raw.length ? raw : [norm]) {
      const ws = s.trim().split(/\s+/); if (ws.length <= 36) { parts.push(s); continue; }
      let cur = []; for (let i = 0; i < ws.length; i++) { cur.push(ws[i]); if (((ws[i].endsWith(",") || ws[i].endsWith(";")) && cur.length >= 14 && ws.length - i - 1 >= 6) || (FIN.has(ws[i]) && cur.length >= 18 && ws.length - i - 1 >= 8)) { parts.push(cur.join(" ")); cur = []; } }
      if (cur.length) { if (parts.length && cur.length < 5) parts[parts.length - 1] += " " + cur.join(" "); else parts.push(cur.join(" ")); }
    }
    const isV2 = /^sakhiya-(v2|v3|v4|v6|v15|nano|atom|pico)/.test(String((this.cfg && this.cfg.arch) || ""));
    let lastChandas = null;
    for (let i = 0; i < parts.length; i++) {
      if (useSa) { const c = await this.chunkSanskrit(parts[i], o); phs.push(c.phs); outs.push(c); continue; }
      const isVoca = o.lang !== "sa" && SK.vocaSymbols && this.sess.single && this.sess.single.inputNames && this.sess.single.inputNames.includes("stress");
      let acc = null;
      if (o.lang === "sa" && window.CHANDAS && window.CHANDAS.compileChandas) {
        acc = window.CHANDAS.compileChandas(parts[i], o.bpm || 75.0, o.tonic_hz || 215.0, true);
        lastChandas = acc;
      } else if (o.lang === "sa" && window.SA) {
        acc = window.SA.layaScales ? window.SA.layaScales(parts[i], true, isV2) : window.SA.textToPhonesAcc(parts[i], true, isV2);
      } else if (!isVoca && SK.textToPhonesAcc) {
        acc = SK.textToPhonesAcc(parts[i], o.lang);
      }
      const vo = isVoca ? SK.vocaSymbols(parts[i], o.lang) : null;
      const vplan = (vo && vo.words && SK.planTokens && this.sess.single.inputNames.includes("dur_mult") && o.plan !== false) ? SK.planTokens(vo.sym, vo.words, o.plan_index || 0) : null;   // S6: byte-identical to sakhiya.voca.frontend (training distribution)
      const ph = vo ? vo.sym : (acc ? acc.ph : SK.textToPhones(parts[i], o.lang)), dm = acc ? acc.dm : (SK.phoneDm ? SK.phoneDm(ph) : null); phs.push(ph.join(" ")); outs.push(await this.chunk(ph, Object.assign({}, o, { vstress: vo ? vo.stress : null, vplan: vplan ? { dm: vplan.dm, pa: vplan.pa, ea: vplan.ea } : null, is_last: i === parts.length - 1, off: acc ? acc.off : null, dm, has_vedic_marks: acc ? !!acc.has_vedic_marks : false })));
    }
    const wav = outs.length > 1 ? this.stitch(outs.map(c => c.wav), sr) : (outs[0] ? outs[0].wav : new Float32Array(0));
    const total = wav.length;
    const ms = performance.now() - t0; return { wav, sr, ms, rtf: ms / 1000 / (total / sr), norm, phones: phs.join(" | "), mel: outs.filter(c => c.mel).map(c => ({ d: c.mel, F: c.F })), audio_contract: this.audioContract(sr, !!o.eval_clean, "chunk") };
  }
}
function wavBlob(f32, sr) {
  const n = f32.length, buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf), w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, f32[i])) * 32767, true); return new Blob([buf], { type: "audio/wav" });
}
const PRON_WORD_CHAR_RE = /[\p{L}\p{M}\p{N}_]/u;
const PRON_VALID_LANGS = new Set(["all", "ne", "en", "ne-en"]);

function normalizePronunciationLang(lang) {
  const s = typeof lang === "string" ? lang.trim().toLowerCase() : "";
  return PRON_VALID_LANGS.has(s) ? s : "all";
}

function sanitizePronunciationRule(raw) {
  if (!raw || typeof raw !== "object") return null;
  if (typeof raw.from !== "string" || typeof raw.to !== "string") return null;
  const from = raw.from.normalize("NFC");
  const to = raw.to.normalize("NFC");
  if (!from.trim() || !to.trim()) return null;
  return {
    from,
    to,
    caseSensitive: !!raw.caseSensitive,
    wholeWord: raw.wholeWord !== false,
    lang: normalizePronunciationLang(raw.lang),
    enabled: raw.enabled !== false,
  };
}

function sanitizePronunciations(rules) {
  if (!Array.isArray(rules)) return [];
  const out = [];
  for (let i = 0; i < rules.length; i++) {
    const clean = sanitizePronunciationRule(rules[i]);
    if (clean) out.push(clean);
  }
  return out;
}

function pronunciationRuleKey(rule) {
  const f = rule.caseSensitive ? rule.from : rule.from.toLowerCase();
  return `${f}\u0000${rule.lang}`;
}

function mergePronunciations(baseRules, overrideRules) {
  const base = sanitizePronunciations(baseRules);
  const overrides = sanitizePronunciations(overrideRules);
  if (!overrides.length) return base;
  if (!base.length) return overrides;
  const overrideKeys = new Set(overrides.map(pronunciationRuleKey));
  const merged = [];
  for (let i = 0; i < base.length; i++) {
    if (!overrideKeys.has(pronunciationRuleKey(base[i]))) merged.push(base[i]);
  }
  for (let i = 0; i < overrides.length; i++) {
    merged.push(overrides[i]);
  }
  return merged;
}

function resolvePronunciationScope(cfg, opt) {
  const o = opt || {};
  if (cfg && isBilingualConfig(cfg)) {
    if (o.lang === "en" || o.lang === "ne") return o.lang;
    return "ne-en";
  }
  if (cfg && (cfg.lang === "en" || (Array.isArray(cfg.symbols) && cfg.symbols[1] === "<bos>"))) {
    return "en";
  }
  if (o.lang === "en" || o.lang === "ne-en") return o.lang;
  return "ne";
}

function charAtBoundary(str, idx, backward) {
  if (idx < 0 || idx >= str.length) return "";
  const code = str.charCodeAt(idx);
  if (backward && code >= 0xDC00 && code <= 0xDFFF && idx > 0) {
    const hi = str.charCodeAt(idx - 1);
    if (hi >= 0xD800 && hi <= 0xDBFF) return str.slice(idx - 1, idx + 1);
  } else if (!backward && code >= 0xD800 && code <= 0xDBFF && idx + 1 < str.length) {
    const lo = str.charCodeAt(idx + 1);
    if (lo >= 0xDC00 && lo <= 0xDFFF) return str.slice(idx, idx + 2);
  }
  return str[idx];
}

function isPronWordChar(str, idx, backward) {
  const ch = charAtBoundary(str, idx, backward);
  return ch ? PRON_WORD_CHAR_RE.test(ch) : false;
}

function applyPronunciations(text, rules, scopeLang = "all") {
  const input = String(text ?? "").normalize("NFC");
  if (!input || !Array.isArray(rules) || !rules.length) return input;
  const scope = normalizePronunciationLang(scopeLang);
  const active = [];
  for (let i = 0; i < rules.length; i++) {
    const r = sanitizePronunciationRule(rules[i]);
    if (!r || !r.enabled) continue;
    if (r.lang !== "all" && scope !== "all" && r.lang !== scope) continue;
    const matchFrom = r.caseSensitive ? r.from : r.from.toLowerCase();
    const firstKey = r.from[0].toLowerCase();
    active.push({
      from: r.from,
      to: r.to,
      matchFrom,
      len: r.from.length,
      caseSensitive: r.caseSensitive,
      wholeWord: r.wholeWord,
      startsWord: isPronWordChar(r.from, 0, false),
      endsWord: isPronWordChar(r.from, r.from.length - 1, true),
      firstKey,
      order: i,
    });
  }
  if (!active.length) return input;
  // Deterministic longest-match-first ordering; later rules break exact ties so per-call overrides win.
  active.sort((a, b) => {
    if (b.len !== a.len) return b.len - a.len;
    if (a.caseSensitive !== b.caseSensitive) return a.caseSensitive ? -1 : 1;
    if (a.wholeWord !== b.wholeWord) return a.wholeWord ? -1 : 1;
    return b.order - a.order;
  });
  const buckets = new Map();
  for (let i = 0; i < active.length; i++) {
    const rule = active[i];
    let list = buckets.get(rule.firstKey);
    if (!list) { list = []; buckets.set(rule.firstKey, list); }
    list.push(rule);
  }
  let out = "";
  let pos = 0;
  const n = input.length;
  while (pos < n) {
    const key = input[pos].toLowerCase();
    const candidates = buckets.get(key);
    let matched = null;
    if (candidates) {
      for (let c = 0; c < candidates.length; c++) {
        const rule = candidates[c];
        const end = pos + rule.len;
        if (end > n) continue;
        const slice = input.slice(pos, end);
        if ((rule.caseSensitive ? slice : slice.toLowerCase()) !== rule.matchFrom) continue;
        if (rule.wholeWord) {
          if (rule.startsWord && pos > 0 && isPronWordChar(input, pos - 1, true)) continue;
          if (rule.endsWord && end < n && isPronWordChar(input, end, false)) continue;
        }
        matched = rule;
        break;
      }
    }
    if (matched) {
      out += matched.to;
      pos += matched.len;
    } else {
      out += input[pos];
      pos += 1;
    }
  }
  return out;
}

SakhiyaWeb._layaChunkHelpers = {
  LAYA_NE_MAX_WORDS,
  LAYA_MAX_FRAMES,
  LAYA_CROSSFADE_MS,
  NEPALI_CLAUSE_MARKERS,
  splitNepaliClause,
  planNepaliLayaChunks,
  partitionTokenRangesByFrames,
  concatLayaSegments,
};
window.SakhiyaWeb = SakhiyaWeb; window.wavBlob = wavBlob; window.STYLES = STYLES;
window.SakhiyaPronunciations = {
  sanitizeRule: sanitizePronunciationRule,
  sanitize: sanitizePronunciations,
  merge: mergePronunciations,
  apply: applyPronunciations,
  resolveScope: resolvePronunciationScope,
};

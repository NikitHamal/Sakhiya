/*! Sakhiya Web SDK — Nepali text-to-speech that runs in the browser.
 *  Research preview. Code: MIT. Model weights: Sakhiya Preview Model License (see LICENSE-MODELS.md).
 *
 *    <script src="https://nikithamal.github.io/Sakhiya/sakhiya.js"></script>
 *    const voice = await Sakhiya.load({ model: "sakhiya-laya" });
 *    voice.play("नमस्ते, म सखिया हुँ।");
 *
 *  Synthesis runs in a Web Worker, so the page never blocks. Nothing is uploaded.
 */
(function () {
  "use strict";
  var HOSTED_BASE = "https://nikithamal.github.io/Sakhiya/";
  var SELF = (typeof document !== "undefined" && document.currentScript && document.currentScript.src)
    || (typeof location !== "undefined" && location.origin && location.origin !== "null" ? location.origin + "/sakhiya.js" : HOSTED_BASE + "sakhiya.js");
  var HOME = SELF.replace(/[^/]*$/, "");
  var ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  var DEFAULT_V = "141";
  var DEFAULT_LOOKAHEAD = 64;
  var AUDIO_BUFFER_WINDOW = 2;
  var WORKER_SCRIPTS = ["gguf_session.js", "laya_sf.js", "g2p.js", "voca_frontend.js", "prosody.js", "mixed.js", "roman.js", "modelcache.js", "tts.js"];
  // The smaller Sakhiya 2 voices keep their original asset directories.
  var HF_MODEL_URLS = {
    "sakhiya-laya": "https://huggingface.co/NikitHamal/sakhiya-laya/resolve/main/",
    "sakhiya-laya-v2": "https://huggingface.co/NikitHamal/sakhiya-laya-v2/resolve/main/",
    "sakhiya-laya-en": "https://huggingface.co/NikitHamal/sakhiya-laya-en/resolve/main/",
    "sakhiya-laya-bi": "https://huggingface.co/NikitHamal/sakhiya-laya-bi/resolve/main/",
    "sakhiya-2": "https://huggingface.co/NikitHamal/sakhiya-2/resolve/main/",
    v2b: "https://huggingface.co/NikitHamal/sakhiya-2/resolve/main/",
    "sakhiya-2-lite": "https://huggingface.co/NikitHamal/sakhiya-2-lite/resolve/main/",
    "sakhiya-2-lite-bi": "https://huggingface.co/NikitHamal/sakhiya-2-lite-bi/resolve/main/",
    "micro-am2": "https://huggingface.co/NikitHamal/sakhiya-2-lite/resolve/main/",
    "sakhiya-2-nano": "https://huggingface.co/NikitHamal/sakhiya-2-nano/resolve/main/",
    nano: "https://huggingface.co/NikitHamal/sakhiya-2-nano/resolve/main/",
    "sakhiya-2-femto": "https://huggingface.co/NikitHamal/sakhiya-2-femto/resolve/main/",
    femto: "https://huggingface.co/NikitHamal/sakhiya-2-femto/resolve/main/"
  };
  function modelFolder(id) {
    switch (id) {
      case "sakhiya-2-lite": return "micro-am2";
      case "sakhiya-2-nano": return "nano";
      case "sakhiya-2-femto": return "femto";
      default: return id;
    }
  }
  // Same probe as gguf_session.js: picks which build of the GGUF engine to fetch ahead of time.
  function hasRelaxedSimd() {
    try {
      return WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 15,
        1, 13, 0, 65, 1, 253, 15, 65, 2, 253, 15, 253, 128, 2, 11]));
    } catch (e) { return false; }
  }
  // Same thread probe as gguf_session.js, minus the worker-only document check since warm() runs on the main thread.
  function hasWasmThreads() {
    try {
      return Boolean(
        typeof crossOriginIsolated !== "undefined" &&
        crossOriginIsolated &&
        typeof SharedArrayBuffer !== "undefined" &&
        typeof Atomics !== "undefined"
      );
    } catch (e) { return false; }
  }
  function normalizeBase(base) {
    var b = base || HOME;
    if (!/\/$/.test(b)) b += "/";
    if (typeof location !== "undefined" && location.href) {
      try { return new URL(b, location.href).href; } catch (_) {}
    }
    return b;
  }
  function localModelUrl(base, id) {
    return normalizeBase(base) + "models/" + modelFolder(id) + "/";
  }
  function resolveModelUrls(base, id) {
    var local = localModelUrl(base, id);
    var remote = HF_MODEL_URLS[id];
    if (remote && remote !== local) return [remote, local];
    return [local];
  }
  function defaultModelUrl(base, id) {
    return resolveModelUrls(base, id)[0];
  }

  // What a voice follows. Anything else it is given has no effect; docs/tiers.json keeps the same lists as supported_controls.
  var CONTROLS = ["speed", "pause", "expression", "energy"], WITH_PITCH = ["speed", "pause", "expression", "pitch", "energy"];
  var MODELS = {
    "sakhiya-laya": { label: "Sakhiya Laya", bytes: 4715712, note: "Default. Clean, natural and expressive 4.5M source-filter voice." },
    "sakhiya-laya-v2": { label: "Sakhiya Laya v2", bytes: 4840416, note: "Updated 4.5M Nepali source-filter voice (4.8 MB)." },
    "sakhiya-laya-en": { label: "Sakhiya Laya EN", bytes: 4843520, lang: "en", note: "Compact English 4.54M source-filter voice (4.8 MB)." },
    "sakhiya-laya-bi": { label: "Sakhiya Laya Bilingual", bytes: 4847552, lang: "ne-en", note: "One voice for Nepali and English, with code switching inside a sentence (4.8 MB)." },
    "sakhiya-2-lite": { label: "Sakhiya 2 Lite", bytes: 1063360, note: "1M parameters. Clean Laya source-filter voice, small download." },
    "sakhiya-2-lite-bi": { label: "Sakhiya 2 Lite Bilingual", bytes: 1138112, lang: "ne-en", note: "Compact 1M bilingual Nepali and English voice with code switching (1.1 MB)." },
    "sakhiya-2": { label: "Sakhiya 2", bytes: 10517568, note: "Larger voice from the earlier generation." },
    "sakhiya-2-nano": { label: "Sakhiya 2 Nano", bytes: 210624, note: "Compact source-filter model for slow connections." },
    "sakhiya-2-femto": { label: "Sakhiya 2 Femto", bytes: 55200, note: "Smallest download (55 KB)." },
    v2b: { label: "Sakhiya 2", bytes: 10517568, note: "Alias for sakhiya-2." },
    "micro-am2": { label: "Sakhiya 2 Lite", bytes: 1063360, note: "Alias for sakhiya-2-lite." },
    nano: { label: "Sakhiya Nano", bytes: 210624, note: "211 KB." },
    femto: { label: "Sakhiya Femto", bytes: 55200, note: "55 KB." }
  };
  Object.keys(MODELS).forEach(function (id) { MODELS[id].controls = WITH_PITCH.slice(); });
  // Studio Mini was withdrawn; pages that still ask for it get the default voice.
  function currentModel(id) { return id === "sakhiya-studio-mini" ? "sakhiya-laya" : id; }
  var MODEL_ALIASES = {
    v2b: "sakhiya-2",
    "micro-am2": "sakhiya-2-lite",
    nano: "sakhiya-2-nano",
    femto: "sakhiya-2-femto",
    "sakhiya-studio-mini": "sakhiya-laya"
  };
  var CANONICAL_MODEL_IDS = Object.keys(MODELS).filter(function (id) { return !MODEL_ALIASES[id]; });
  function canonicalModelId(rawId) {
    if (typeof rawId !== "string") return null;
    var key = rawId.trim().toLowerCase();
    if (!key) return null;
    if (MODEL_ALIASES[key]) return MODEL_ALIASES[key];
    return MODELS[key] ? key : null;
  }
  function speakerLabelFor(modelId) {
    var canonical = canonicalModelId(modelId);
    if (canonical && MODELS[canonical] && MODELS[canonical].label) return MODELS[canonical].label;
    return String(modelId || "");
  }
  var SR_DEFAULT = 24000;

  // a "." that ends an abbreviation (डा. प्र.म. नं. बि. सं. p.m. Dec. ...) is not a sentence end
  var ABBR_RE = new RegExp("(?:^|[\\s(\\[\"'“‘])" + "(?:जि\\.\\s*प्र\\.\\s*का|प्रा\\.\\s*डा|प्र\\.\\s*म|[वब]ि\\.\\s*सं|[ईइ]\\.\\s*सं|ने\\.\\s*रु|कि\\.\\s*ग्रा|कि\\.\\s*मि|से\\.\\s*म[िी]|मि\\.\\s*म[िी]|मि\\.\\s*लि|नं|रु|रू|डा|प्रो|स्व|पं|rs|npr|dr|mr|mrs|ms|prof|sr|jr|st|mt|no|vs|etc|e\\.g|i\\.e|a\\.i|a\\.m|p\\.m|u\\.s|u\\.s\\.a|u\\.k|jan|feb|mar|apr|aug|sep|sept|oct|nov|dec|inc|ltd|corp|dept|approx|avg)\\." + "$", "i"), ABBR_IN = /(?:^|[\s(\["'“‘])(?:जि|जि\.\s*प्र|प्रा|प्र|[वब]ि|[ईइ]|ने|कि|से|मि)\.$/, ABBR_NEXT = /^\s*(?:प्र|का|डा|म|सं|रु|ग्रा|मि|मी|लि)\./;
  function isAbbr(head, rest) { return ABBR_RE.test(head) || (ABBR_IN.test(head) && ABBR_NEXT.test(rest)); }
  function splitSentences(para) {
    var sents = [], start = 0, i = 0, n = para.length;
    while (i < n) {
      var ch = para[i];
      if (ch === "।" || ch === "॥" || ch === "?" || ch === "!") {
        while (i + 1 < n && "।॥?!.".indexOf(para[i + 1]) >= 0) i++;
        var s = para.slice(start, i + 1).trim();
        if (s) sents.push(s);
        while (i + 1 < n && /\s/.test(para[i + 1])) i++;
        start = i + 1;
      } else if (ch === ".") {
        var j = i;
        while (j + 1 < n && para[j + 1] === ".") j++;
        var isEllipsis = j > i;
        var nextCh = j + 1 < n ? para[j + 1] : "";
        var atBoundary = nextCh === "" || /\s/.test(nextCh);
        if (atBoundary && !isEllipsis && !isAbbr(para.slice(start, j + 1), para.slice(j + 1))) {
          var s2 = para.slice(start, j + 1).trim();
          if (s2) sents.push(s2);
          while (j + 1 < n && /\s/.test(para[j + 1])) j++;
          start = j + 1;
        }
        i = j;
      }
      i++;
    }
    var tail = para.slice(start).trim();
    if (tail) sents.push(tail);
    return sents.length ? sents : [para];
  }

  // ---------- SSML <break time="..." /> and [voice:<model_id>] parsing ----------
  var BREAK_MIN_SEC = 0.05;
  var BREAK_MAX_SEC = 3.0;
  var BREAK_TAG_RE = /<break\b[^>]*\/>/gi;
  var BREAK_TIME_ATTR_RE = /\btime\s*=\s*(?:"([^"]*)"|'([^']*)')/i;
  var BREAK_TIME_VAL_RE = /^\s*(\d+(?:\.\d+)?|\.\d+)\s*(ms|s)\s*$/i;
  var VOICE_TAG_RE = /\[voice\s*:\s*([^\]]+)\]/gi;
  var INLINE_TAG_RE = /<break\b[^>]*\/>|\[voice\s*:\s*([^\]]+)\]/gi;

  function parseBreakTag(tag) {
    var attr = BREAK_TIME_ATTR_RE.exec(tag);
    if (!attr) return null;
    var rawVal = attr[1] !== undefined ? attr[1] : attr[2];
    var m = BREAK_TIME_VAL_RE.exec(rawVal);
    if (!m) return null;
    var num = parseFloat(m[1]);
    if (!Number.isFinite(num) || num <= 0) return null;
    var sec = m[2].toLowerCase() === "ms" ? num / 1000 : num;
    return Math.min(BREAK_MAX_SEC, Math.max(BREAK_MIN_SEC, sec));
  }

  function hasBreakTag(text) {
    BREAK_TAG_RE.lastIndex = 0;
    return BREAK_TAG_RE.test(text);
  }

  function hasVoiceTag(text) {
    VOICE_TAG_RE.lastIndex = 0;
    return VOICE_TAG_RE.test(text);
  }

  function findUnknownVoiceTags(text) {
    var src = String(text || "");
    if (!hasVoiceTag(src)) return [];
    var unknown = [], seen = {};
    VOICE_TAG_RE.lastIndex = 0;
    var m;
    while ((m = VOICE_TAG_RE.exec(src)) !== null) {
      var raw = String(m[1] || "").trim();
      if (!canonicalModelId(raw)) {
        var key = raw.toLowerCase();
        if (!seen[key]) {
          seen[key] = true;
          unknown.push(raw);
        }
      }
    }
    return unknown;
  }

  function formatUnknownVoiceError(unknownIds) {
    var tags = unknownIds.map(function (id) { return "[voice:" + id + "]"; }).join(", ");
    return "Unknown voice tag" + (unknownIds.length > 1 ? "s" : "") + ": " + tags + ". Valid voices: " + CANONICAL_MODEL_IDS.join(", ") + ".";
  }

  function endsWithSentencePunct(text) {
    var s = String(text || "").trim().replace(/["'”’)\]]+$/, "");
    if (!s) return false;
    var last = s[s.length - 1];
    if (last === "।" || last === "॥" || last === "?" || last === "!") return true;
    if (last === ".") {
      if (s.length >= 2 && s[s.length - 2] === ".") return false;
      return !isAbbr(s, "");
    }
    return false;
  }

  function chunkPlainText(text, isStart) {
    var out = [], paras = String(text).replace(/\r/g, "").split(/\n+/);
    for (var p = 0; p < paras.length; p++) {
      var para = paras[p].trim(); if (!para) continue;
      var sents = splitSentences(para), cur = "";
      sents = sents.map(function (s) { return s.trim(); }).filter(Boolean);
      for (var i = 0; i < sents.length; i++) {
        var first = isStart && out.length === 0 && !cur;
        if (cur && (cur.length + sents[i].length > 200)) { out.push({ text: cur, para: false }); cur = ""; }
        cur = cur ? cur + " " + sents[i] : sents[i];
        if (first || cur.length >= 120) { out.push({ text: cur, para: false }); cur = ""; }
      }
      if (cur) out.push({ text: cur, para: false });
      if (out.length && p < paras.length - 1) out[out.length - 1].para = true;
    }
    // Bound unpunctuated passages too. Prefer whitespace, then a grapheme
    // boundary for a single oversized token. Unpunctuated Devanagari is capped
    // at 100 characters so downstream acoustic decoders stay in their linear regime.
    return out.flatMap(chunk => {
      const maxLen = /[\u0900-\u097F]/.test(chunk.text) && !/[।॥?!]/.test(chunk.text.slice(0, -1)) ? 100 : 240;
      const parts = [];
      let rest = chunk.text;
      while (rest.length > maxLen) {
        let end = rest.slice(0, maxLen + 1).search(/\s+\S*$/);
        if (end < 1) {
          end = maxLen;
          if (typeof Intl.Segmenter === 'function') {
            const segment = new Intl.Segmenter('ne').segment(rest).containing(end);
            end = segment.index || segment.segment.length;
          } else if (/[\uD800-\uDBFF]/.test(rest[end - 1])) end--;
        }
        parts.push({ text: rest.slice(0, end), para: false });
        rest = rest.slice(end).trimStart();
      }
      if (rest) parts.push({ text: rest, para: chunk.para });
      return parts;
    });
  }

  // ---------- text chunking (first chunk is one sentence so speech starts quickly) ----------
  function chunkText(text) {
    var src = String(text).replace(/\r/g, "");
    if (!hasBreakTag(src) && !hasVoiceTag(src)) return chunkPlainText(src, true);

    var tokens = [], lastIdx = 0, match;
    INLINE_TAG_RE.lastIndex = 0;
    while ((match = INLINE_TAG_RE.exec(src)) !== null) {
      if (match.index > lastIdx) {
        var seg = src.slice(lastIdx, match.index);
        if (tokens.length && tokens[tokens.length - 1].type === "text") tokens[tokens.length - 1].value += seg;
        else tokens.push({ type: "text", value: seg });
      }
      if (match[1] !== undefined) {
        var resolvedModel = canonicalModelId(match[1]);
        if (resolvedModel) {
          tokens.push({ type: "voice", model: resolvedModel });
        }
      } else {
        var sec = parseBreakTag(match[0]);
        if (sec !== null) {
          tokens.push({ type: "break", sec: sec });
        }
      }
      lastIdx = match.index + match[0].length;
    }
    if (lastIdx < src.length) {
      var tailSeg = src.slice(lastIdx);
      if (tokens.length && tokens[tokens.length - 1].type === "text") tokens[tokens.length - 1].value += tailSeg;
      else tokens.push({ type: "text", value: tailSeg });
    }

    var out = [], activeModel, sawVoiceSwitch = false, pendingParaBreak = false;
    for (var t = 0; t < tokens.length; t++) {
      var tok = tokens[t];
      if (tok.type === "voice") {
        activeModel = tok.model;
        if (out.length > 0) sawVoiceSwitch = true;
      } else if (tok.type === "text") {
        var startsWithNewline = /^\s*\n/.test(tok.value);
        var pieces = chunkPlainText(tok.value, out.length === 0);
        if (!pieces.length) {
          if (/\n/.test(tok.value) && out.length > 0) pendingParaBreak = true;
          continue;
        }
        if (out.length > 0) {
          var prev = out[out.length - 1];
          if (startsWithNewline || pendingParaBreak) {
            prev.para = true;
            if (prev.inline) delete prev.inline;
          } else if (sawVoiceSwitch && !prev.para && prev.breakAfter === undefined && !endsWithSentencePunct(prev.text)) {
            prev.inline = true;
          }
        }
        sawVoiceSwitch = false;
        pendingParaBreak = false;
        for (var k = 0; k < pieces.length; k++) {
          if (activeModel !== undefined) pieces[k].model = activeModel;
          out.push(pieces[k]);
        }
      } else {
        sawVoiceSwitch = false;
        pendingParaBreak = false;
        if (out.length > 0 && out[out.length - 1].breakAfter === undefined) {
          out[out.length - 1].breakAfter = tok.sec;
        } else {
          var brkChunk = { text: "", para: false, breakAfter: tok.sec };
          if (activeModel !== undefined) brkChunk.model = activeModel;
          out.push(brkChunk);
        }
      }
    }
    return out;
  }

  var TRIM_FADE_SEC = 0.008;
  var INLINE_SWITCH_GAP_SEC = 0.02;
  var RMS_ACTIVE_FLOOR = 1e-3;
  var RMS_MIN_GAIN = Math.pow(10, -6 / 20);
  var RMS_MAX_GAIN = Math.pow(10, 6 / 20);
  var RMS_PEAK_LIMIT = 0.95;

  function trimSilence(w, sr) {   // drop the engine's lead/tail padding; gaps are re-inserted when playing
    var pk = 1e-6, i, n = w.length; for (i = 0; i < n; i++) { var a = Math.abs(w[i]); if (a > pk) pk = a; }
    var th = pk * 0.03, s = 0, e = n; while (s < e && Math.abs(w[s]) < th) s++; while (e > s && Math.abs(w[e - 1]) < th) e--;
    s = Math.max(0, s - Math.round(0.02 * sr)); e = Math.min(n, e + Math.round(0.05 * sr));
    var len = e > s ? e - s : 0;
    if (!len) return new Float32Array(0);
    var out = new Float32Array(len);
    out.set(w.subarray(s, e));
    var fadeSamples = Math.min(Math.round(TRIM_FADE_SEC * (sr || SR_DEFAULT)), Math.floor(len / 2));
    for (i = 0; i < fadeSamples; i++) {
      var gain = 0.5 * (1 - Math.cos(Math.PI * i / fadeSamples));
      out[i] *= gain;
      out[len - 1 - i] *= gain;
    }
    return out;
  }

  function measureActiveRms(samples) {
    var n = samples.length, peak = 0, i;
    for (i = 0; i < n; i++) {
      var a = Math.abs(samples[i]);
      if (a > peak) peak = a;
    }
    if (peak < RMS_ACTIVE_FLOOR) return { rms: 0, peak: peak };
    var th = peak * 0.05, sumSq = 0, count = 0;
    for (i = 0; i < n; i++) {
      var v = samples[i];
      if (Math.abs(v) >= th) {
        sumSq += v * v;
        count++;
      }
    }
    return { rms: count ? Math.sqrt(sumSq / count) : 0, peak: peak };
  }

  function normalizeChunkLoudness(samples, state) {
    if (!samples || !samples.length || !state) return samples;
    var stats = measureActiveRms(samples);
    if (stats.rms < RMS_ACTIVE_FLOOR || stats.peak < RMS_ACTIVE_FLOOR) return samples;
    var gain = 1;
    if (state.targetRms === null) {
      if (stats.peak > RMS_PEAK_LIMIT) gain = RMS_PEAK_LIMIT / stats.peak;
      state.targetRms = stats.rms * gain;
    } else {
      gain = state.targetRms / stats.rms;
      if (gain < RMS_MIN_GAIN) gain = RMS_MIN_GAIN;
      else if (gain > RMS_MAX_GAIN) gain = RMS_MAX_GAIN;
      if (stats.peak * gain > RMS_PEAK_LIMIT) gain = RMS_PEAK_LIMIT / stats.peak;
    }
    if (Math.abs(gain - 1) < 1e-4) return samples;
    for (var i = 0; i < samples.length; i++) {
      samples[i] *= gain;
    }
    return samples;
  }

  var CAPTION_FORMATS = {
    srt: { format: "srt", ext: "srt", mimeType: "application/x-subrip;charset=utf-8" },
    vtt: { format: "vtt", ext: "vtt", mimeType: "text/vtt;charset=utf-8" },
    json: { format: "json", ext: "json", mimeType: "application/json;charset=utf-8" }
  };

  function formatCaptionTimestamp(seconds, sep) {
    var totalMs = Math.max(0, Math.round((Number.isFinite(seconds) ? seconds : 0) * 1000));
    var ms = totalMs % 1000;
    var totalSec = Math.floor(totalMs / 1000);
    var s = totalSec % 60;
    var totalMin = Math.floor(totalSec / 60);
    var m = totalMin % 60;
    var h = Math.floor(totalMin / 60);
    return (
      String(h).padStart(2, "0") + ":" +
      String(m).padStart(2, "0") + ":" +
      String(s).padStart(2, "0") + sep +
      String(ms).padStart(3, "0")
    );
  }

  function normalizeCaptionSegments(segments) {
    if (!Array.isArray(segments)) return [];
    var out = [];
    for (var i = 0; i < segments.length; i++) {
      var seg = segments[i];
      if (!seg || typeof seg !== "object") continue;
      var startTime = Number.isFinite(seg.startTime) ? Math.max(0, seg.startTime) : 0;
      var speechDuration = Number.isFinite(seg.speechDuration)
        ? Math.max(0, seg.speechDuration)
        : (Number.isFinite(seg.endTime)
          ? Math.max(0, seg.endTime - startTime)
          : (Number.isFinite(seg.duration) ? Math.max(0, seg.duration) : 0));
      var pause = Number.isFinite(seg.pause)
        ? Math.max(0, seg.pause)
        : (Number.isFinite(seg.duration) ? Math.max(0, seg.duration - speechDuration) : 0);
      var duration = Number.isFinite(seg.duration) ? Math.max(0, seg.duration) : (speechDuration + pause);
      var endTime = Number.isFinite(seg.endTime) ? Math.max(startTime, seg.endTime) : (startTime + speechDuration);
      var normalized = {
        index: Number.isFinite(seg.index) ? seg.index : i,
        text: typeof seg.text === "string" ? seg.text : "",
        norm: typeof seg.norm === "string" ? seg.norm : undefined,
        startTime: startTime,
        endTime: endTime,
        duration: duration,
        speechDuration: speechDuration,
        pause: pause
      };
      if (typeof seg.model === "string" && seg.model.trim()) normalized.model = seg.model.trim();
      if (typeof seg.speaker === "string" && seg.speaker.trim()) normalized.speaker = seg.speaker.trim();
      out.push(normalized);
    }
    return out;
  }

  function formatCaptions(segments, format) {
    var fmt = String(format || "vtt").toLowerCase();
    if (!CAPTION_FORMATS[fmt]) {
      throw new Error("Unsupported caption format: " + format);
    }
    var list = normalizeCaptionSegments(segments);
    if (fmt === "json") {
      var totalDuration = 0;
      for (var j = 0; j < list.length; j++) {
        var segEnd = Math.max(list[j].endTime, list[j].startTime + list[j].duration);
        if (segEnd > totalDuration) totalDuration = segEnd;
      }
      return JSON.stringify({
        version: 1,
        duration: totalDuration,
        segments: list
      }, null, 2);
    }
    var speakerKeys = {};
    var distinctSpeakers = 0;
    for (var s = 0; s < list.length; s++) {
      if (!list[s].text.trim()) continue;
      var sk = list[s].model || list[s].speaker;
      if (sk && !speakerKeys[sk]) {
        speakerKeys[sk] = true;
        distinctSpeakers++;
      }
    }
    var showSpeakerPrefix = distinctSpeakers >= 2;
    var sep = fmt === "srt" ? "," : ".";
    var cues = [];
    for (var i = 0; i < list.length; i++) {
      var cueText = list[i].text.replace(/\r\n?/g, "\n").replace(/\n{2,}/g, "\n").trim();
      if (!cueText) continue;
      if (showSpeakerPrefix) {
        var prefix = list[i].speaker || (list[i].model ? speakerLabelFor(list[i].model) : "");
        if (prefix) cueText = prefix + ": " + cueText;
      }
      var ts = formatCaptionTimestamp(list[i].startTime, sep) + " --> " + formatCaptionTimestamp(list[i].endTime, sep);
      if (fmt === "srt") {
        cues.push((cues.length + 1) + "\n" + ts + "\n" + cueText);
      } else {
        cues.push(ts + "\n" + cueText);
      }
    }
    if (fmt === "vtt") {
      return cues.length ? "WEBVTT\n\n" + cues.join("\n\n") + "\n" : "WEBVTT\n";
    }
    return cues.length ? cues.join("\n\n") + "\n" : "";
  }

  function resampleFloat32(samples, fromRate, toRate) {
    if (!samples || !samples.length || fromRate === toRate || !fromRate || !toRate) return samples;
    var ratio = fromRate / toRate;
    var outLen = Math.max(1, Math.round(samples.length / ratio));
    var out = new Float32Array(outLen);
    var last = samples.length - 1;
    for (var i = 0; i < outLen; i++) {
      var pos = i * ratio;
      var idx = Math.floor(pos);
      var frac = pos - idx;
      var s0 = samples[idx <= last ? idx : last];
      var s1 = samples[idx + 1 <= last ? idx + 1 : last];
      out[i] = s0 + (s1 - s0) * frac;
    }
    return out;
  }

  function floatToPcm16(samples, gap) {
    var n = samples.length, g = gap > 0 ? gap : 0, out = new Int16Array(n + g);
    for (var i = 0; i < n; i++) {
      var s = samples[i];
      out[i] = (s < -1 ? -1 : s > 1 ? 1 : s) * 32767;
    }
    return out;
  }
  function pcm16ToFloat(pcm16) {
    var n = pcm16.length, out = new Float32Array(n);
    for (var i = 0; i < n; i++) out[i] = pcm16[i] / 32768;
    return out;
  }
  function normalizePcm16(pcm16, targetDb) {
    if (!pcm16 || !pcm16.length) return new Int16Array(0);
    var peak = 0;
    for (var i = 0; i < pcm16.length; i++) {
      var a = pcm16[i] < 0 ? -pcm16[i] : pcm16[i];
      if (a > peak) peak = a;
    }
    if (peak < 32) return new Int16Array(pcm16);
    var db = (typeof targetDb === "number" && isFinite(targetDb)) ? targetDb : -1;
    var targetPeak = 32767 * Math.pow(10, db / 20);
    var gain = targetPeak / peak;
    var out = new Int16Array(pcm16.length);
    for (var j = 0; j < pcm16.length; j++) {
      var scaled = Math.round(pcm16[j] * gain);
      out[j] = scaled < -32768 ? -32768 : scaled > 32767 ? 32767 : scaled;
    }
    return out;
  }
  function concatPcm16(parts, totalSamples) {
    var total = totalSamples;
    if (!Number.isFinite(total)) {
      total = 0;
      for (var i = 0; i < parts.length; i++) total += parts[i].length;
    }
    var out = new Int16Array(total), off = 0;
    for (var j = 0; j < parts.length; j++) {
      out.set(parts[j], off);
      off += parts[j].length;
    }
    return out;
  }
  function wavFromParts(parts, n, sr) {
    var buf = new ArrayBuffer(44), v = new DataView(buf);
    function w(o, s) { for (var i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); }
    w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
    v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    w(36, "data"); v.setUint32(40, n * 2, true);
    return new Blob([buf, ...parts], { type: 'audio/wav' });
  }
  function wavBlob(f32, sr) {
    var pcm16 = f32 instanceof Int16Array ? f32 : floatToPcm16(f32, 0);
    return wavFromParts([pcm16], pcm16.length, sr);
  }

  // ---------- worker plumbing ----------
  var seq = 0;
  function makeWorker(base, version) {
    var src = "self.SAKHIYA_WORKER_BASE=" + JSON.stringify(base) + ";importScripts(" + JSON.stringify(base + "sakhiya-worker.js?v=" + encodeURIComponent(version)) + ");";
    var url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
    var w = new Worker(url); setTimeout(function () { URL.revokeObjectURL(url); }, 10000); return w;
  }
  var encWorker = null, encWorkerBase = null, encPending = {}, encSeq = 0;
  function getEncoderWorker(base, version) {
    var b = normalizeBase(base || HOME);
    if (encWorker && encWorkerBase === b) return encWorker;
    if (encWorker) { try { encWorker.terminate(); } catch (_) {} encWorker = null; }
    var src = "importScripts(" + JSON.stringify(b + "audio-encoder-worker.js?v=" + encodeURIComponent(version || DEFAULT_V)) + ");";
    var url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
    var w = new Worker(url);
    setTimeout(function () { URL.revokeObjectURL(url); }, 10000);
    w.onmessage = function (e) {
      var m = e.data, p = m && encPending[m.id];
      if (!p) return;
      if (m.type === "zip-progress") {
        if (p.onProgress) {
          try { p.onProgress(m); } catch (_) {}
        }
        return;
      }
      delete encPending[m.id];
      if (m.type === "error") p.reject(new Error(m.message || "Audio encoding failed"));
      else p.resolve(m);
    };
    w.onerror = function (e) {
      var err = new Error((e && e.message) || "Audio encoder worker failed");
      for (var k in encPending) encPending[k].reject(err);
      encPending = {};
      if (encWorker === w) encWorker = null;
    };
    encWorker = w;
    encWorkerBase = b;
    return w;
  }
  function supportedExportFormats() {
    var hasWorker = typeof Worker !== "undefined";
    return {
      wav: true,
      mp3: hasWorker,
      opus: hasWorker && typeof AudioEncoder === "function" && typeof AudioData === "function"
    };
  }
  function encodeAudio(pcm, sampleRate, format, opts) {
    opts = opts || {};
    var fmt = String(format || "wav").toLowerCase();
    var sr = Number(sampleRate) || SR_DEFAULT;
    var normalize = Boolean(opts.normalize);
    var pcm16 = pcm instanceof Int16Array ? pcm : floatToPcm16(pcm, 0);
    var wavResult = function (fallback, reason) {
      var outPcm = normalize ? normalizePcm16(pcm16) : pcm16;
      return {
        blob: wavFromParts([outPcm], outPcm.length, sr),
        format: "wav",
        mimeType: "audio/wav",
        ext: "wav",
        fallback: !!fallback,
        fallbackReason: reason || null
      };
    };
    if (fmt === "wav") return Promise.resolve(wavResult(false));
    if (fmt !== "opus" && fmt !== "mp3") return Promise.resolve(wavResult(true, "Unsupported format: " + fmt));
    if (typeof Worker === "undefined") return Promise.resolve(wavResult(true, "Web Workers are not supported"));
    if (fmt === "opus" && (typeof AudioEncoder !== "function" || typeof AudioData !== "function")) {
      return Promise.resolve(wavResult(true, "WebCodecs AudioEncoder is not supported in this browser"));
    }
    var copy = new Int16Array(pcm16);
    return new Promise(function (resolve, reject) {
      var w;
      try { w = getEncoderWorker(opts.base || HOME, opts.v || DEFAULT_V); }
      catch (err) { reject(err); return; }
      var id = ++encSeq;
      encPending[id] = { resolve: resolve, reject: reject };
      try {
        w.postMessage({
          id: id,
          type: "encode",
          format: fmt,
          pcm16: copy,
          sampleRate: sr,
          bitrate: opts.bitrate,
          normalize: normalize,
          mp3EncoderUrl: opts.mp3EncoderUrl
        }, [copy.buffer]);
      } catch (err) {
        delete encPending[id];
        reject(err);
      }
    }).then(function (m) {
      return {
        blob: new Blob([m.buffer], { type: m.mimeType }),
        format: fmt,
        mimeType: m.mimeType,
        ext: m.ext || fmt,
        fallback: false,
        fallbackReason: null
      };
    }, function (err) {
      return wavResult(true, String((err && err.message) || err));
    });
  }
  function buildZipBlobInWorker(entries, opts) {
    opts = opts || {};
    if (typeof Worker === "undefined") {
      return Promise.reject(new Error("Web Workers are not supported"));
    }
    var list = Array.isArray(entries) ? entries : [];
    var payload = [];
    for (var i = 0; i < list.length; i++) {
      var entry = list[i];
      if (!entry || !entry.name) continue;
      payload.push({
        name: entry.name,
        data: entry.data !== undefined ? entry.data : entry.blob,
        lastModified: entry.lastModified
      });
    }
    return new Promise(function (resolve, reject) {
      var w;
      try { w = getEncoderWorker(opts.base || HOME, opts.v || DEFAULT_V); }
      catch (err) { reject(err); return; }
      var id = ++encSeq;
      encPending[id] = {
        resolve: resolve,
        reject: reject,
        onProgress: typeof opts.onProgress === "function" ? opts.onProgress : null
      };
      try {
        w.postMessage({
          id: id,
          type: "zip",
          entries: payload
        });
      } catch (err) {
        delete encPending[id];
        reject(err);
      }
    }).then(function (m) {
      if (!m || !m.blob) throw new Error("ZIP packaging worker returned no archive");
      return m.blob;
    });
  }

  function Voice(opts) {
    this.model = opts.model; this.base = opts.base; this.sampleRate = SR_DEFAULT;
    this._modelUrl = opts.modelUrl || null;
    this._expectedBytes = (typeof opts.expectedBytes === "number" && opts.expectedBytes > 0) ? opts.expectedBytes : 0;
    this.controls = controlsOf(opts.model, opts.modelUrl);
    this._pronunciations = sanitizePronunciations(opts.pronunciations);
    this._told = {}; this._pending = {}; this._group = 0; this._ctx = null; this._current = null; this._activeSynth = null;
    this.streamLaya = opts.streamLaya !== false;
    this._cancelSab = null;
    this._cancelView = null;
    if (typeof crossOriginIsolated !== "undefined" && crossOriginIsolated &&
        typeof SharedArrayBuffer === "function" && typeof Atomics === "object") {
      try {
        this._cancelSab = new SharedArrayBuffer(4);
        this._cancelView = new Int32Array(this._cancelSab);
      } catch (_) {
        this._cancelSab = null;
        this._cancelView = null;
      }
    }
    this._onStatus = typeof opts.onStatus === "function" ? opts.onStatus : null;
    this._onRoman = typeof opts.onRoman === "function" ? opts.onRoman : null;
    this._worker = makeWorker(opts.base, opts.v);
    var self = this;
    this._worker.onmessage = function (e) {
      var m = e.data;
      if (m.type === "roman") {
        if (self._onRoman) { try { self._onRoman(m); } catch (_) {} }
        if (self._onStatus) { try { self._onStatus("roman", m); } catch (_) {} }
        return;
      }
      var p = self._pending[m.id]; if (!p) return;
      if (m.type === "status") { if (p.onStatus) p.onStatus(m.stage, m); return; }
      if (m.type === "slice") { if (p.onSlice) p.onSlice(m); return; }
      delete self._pending[m.id];
      if (m.type === "error") p.reject(new Error(m.message));
      else if (m.type === "cancelled") p.reject(Object.assign(new Error("cancelled"), { cancelled: true }));
      else p.resolve(m);
    };
    this._worker.onerror = function (e) {
      var err = new Error(e.message || "Sakhiya worker failed");
      for (var k in self._pending) { self._pending[k].reject(err); } self._pending = {};
    };
  }
  Voice.prototype._postCancel = function (group) {
    if (this._cancelView && typeof group === "number" && group > 0) {
      var cur = Atomics.load(this._cancelView, 0);
      if (group > cur) Atomics.store(this._cancelView, 0, group);
    }
    if (!this._disposed) this._worker.postMessage({ type: "cancel", group: group });
  };
  Voice.prototype._call = function (msg, transfer, onStatus, onSlice) {
    if (this._disposed) return Promise.reject(new Error('Voice disposed'));
    var self = this, id = ++seq; msg.id = id;
    return new Promise(function (resolve, reject) {
      self._pending[id] = { resolve, reject, onStatus, onSlice };
      try { self._worker.postMessage(msg, transfer || []); }
      catch (err) { delete self._pending[id]; reject(err); }
    });
  };
  Voice.prototype._init = function (opts) {
    var self = this;
    var urls = opts.modelUrl ? [opts.modelUrl] : resolveModelUrls(opts.base, opts.model);
    var expectedBytes = (typeof opts.expectedBytes === "number" && opts.expectedBytes > 0)
      ? opts.expectedBytes
      : (!opts.modelUrl && MODELS[opts.model] ? MODELS[opts.model].bytes : 0);
    var initMsg = {
      type: "init", base: opts.base, ort: opts.ort, v: opts.v,
      modelUrl: urls[0],
      fallbackModelUrl: urls[1] || null,
      expectedBytes: expectedBytes
    };
    if (this._cancelSab) initMsg.cancelSab = this._cancelSab;
    if (this._pronunciations.length) initMsg.pronunciations = this._pronunciations;
    return this._call(initMsg, [], opts.onStatus).then(function (m) {
      self.info = m.info; self.sampleRate = m.info.sampleRate || SR_DEFAULT;
      self.controls = controlsOf(opts.model, opts.modelUrl, m.info);
      return self;
    });
  };

  async function speakWithBreaks(voice, raw, o, given) {
    if (voice._disposed) throw new Error('Voice disposed');
    const isTagged = hasVoiceTag(raw);
    const chunks = chunkText(raw);
    let sampleRate = voice.sampleRate || SR_DEFAULT;
    let rateLocked = false;
    if (!chunks.length) {
      const empty = new Float32Array(0);
      let emptyUrl = null;
      return {
        samples: empty, sampleRate, duration: 0, ms: 0, rtf: 0, normalized: "", phones: "", ignored: given.ignored,
        blob: function () { return wavBlob(empty, sampleRate); },
        url: function () { return emptyUrl || (emptyUrl = URL.createObjectURL(wavBlob(empty, sampleRate))); }
      };
    }
    const parts = [], norms = [], phoneParts = [];
    const loudnessState = isTagged ? { targetRms: null } : null;
    let totalSamples = 0, totalMs = 0;
    for (let i = 0; i < chunks.length; i++) {
      const renderedChunk = await renderChunk(voice, chunks, i, o, given.speech, -1, isTagged, loudnessState);
      let { samples, sr, gap } = renderedChunk;
      const { norm, ms, phones } = renderedChunk;
      if (!rateLocked) {
        sampleRate = sr || sampleRate;
        rateLocked = true;
      } else if (sr && sr !== sampleRate) {
        samples = resampleFloat32(samples, sr, sampleRate);
        gap = Math.round(gap * (sampleRate / sr));
      }
      if (samples.length || gap > 0) {
        parts.push({ samples, gap });
        totalSamples += samples.length + gap;
      }
      totalMs += ms || 0;
      if (norm) norms.push(norm);
      if (phones) phoneParts.push(phones);
    }
    const wav = new Float32Array(totalSamples);
    let off = 0;
    for (let k = 0; k < parts.length; k++) {
      const p = parts[k];
      if (p.samples.length) {
        wav.set(p.samples, off);
        off += p.samples.length;
      }
      off += p.gap;
    }
    let url = null;
    return {
      samples: wav, sampleRate, duration: wav.length / sampleRate, ms: totalMs,
      rtf: wav.length ? totalMs * sampleRate / (1000 * wav.length) : 0,
      normalized: norms.join(" "), phones: phoneParts.join(" "), ignored: given.ignored,
      blob: function () { return wavBlob(wav, sampleRate); },
      url: function () { return url || (url = URL.createObjectURL(wavBlob(wav, sampleRate))); }
    };
  }

  /** Synthesise the whole text. Resolves { samples: Float32Array, sampleRate, duration, ms, blob(), url() }. */
  Voice.prototype.speak = function (text, o) {
    var opts = o || {};
    var given = speechOptions(this, opts);
    var raw = String(text);
    var unknown = findUnknownVoiceTags(raw);
    if (unknown.length) {
      return Promise.reject(new Error(formatUnknownVoiceError(unknown)));
    }
    if (hasBreakTag(raw) || hasVoiceTag(raw)) {
      return speakWithBreaks(this, raw, opts, given);
    }
    return this._call({ type: "speak", text: raw, opts: given.speech, group: -1 }).then(function (m) {
      var wav = m.wav, sr = m.sr, url = null;
      return {
        samples: wav, sampleRate: sr, duration: wav.length / sr, ms: m.ms, rtf: wav.length ? m.ms * sr / (1000 * wav.length) : 0, normalized: m.norm, phones: m.phones, ignored: given.ignored,
        blob: function () { return wavBlob(wav, sr); },
        url: function () { return url || (url = URL.createObjectURL(wavBlob(wav, sr))); }
      };
    });
  };

  // ---------- speech options & pronunciation rules ----------
  var PRON_LANGS = { all: true, ne: true, en: true, "ne-en": true };
  function sanitizePronunciationRule(raw) {
    if (!raw || typeof raw !== "object") return null;
    if (typeof raw.from !== "string" || typeof raw.to !== "string") return null;
    var from = raw.from.normalize("NFC");
    var to = raw.to.normalize("NFC");
    if (!from.trim() || !to.trim()) return null;
    var rawLang = typeof raw.lang === "string" ? raw.lang.trim().toLowerCase() : "all";
    return {
      from: from,
      to: to,
      caseSensitive: !!raw.caseSensitive,
      wholeWord: raw.wholeWord !== false,
      lang: PRON_LANGS[rawLang] ? rawLang : "all",
      enabled: raw.enabled !== false
    };
  }
  function sanitizePronunciations(rules) {
    if (!Array.isArray(rules)) return [];
    var out = [];
    for (var i = 0; i < rules.length; i++) {
      var clean = sanitizePronunciationRule(rules[i]);
      if (clean) out.push(clean);
    }
    return out;
  }
  var NEUTRAL = { speed: 1, pause: 1, expression: 1, energy: 1, pitch: 0 };
  var OTHER_OPTIONS = ["lang", "lookahead", "context", "destination", "eval_clean", "pronunciations", "streamLaya"];
  function controlsOf(model, modelUrl, info) {
    // A folder of your own may hold any voice, so there the engine says whether it takes a pitch.
    if (modelUrl || !MODELS[model]) return (info && info.controls ? WITH_PITCH : CONTROLS).slice();
    return MODELS[model].controls.slice();
  }
  /** The part of the options that goes to the worker, and the names of those this voice does nothing with. */
  function speechOptions(voice, o) {
    var speech = {}, ignored = [];
    Object.keys(o).forEach(function (name) {
      if (o[name] === undefined) return;
      if (name in NEUTRAL) {
        if (voice.controls.indexOf(name) >= 0) speech[name] = o[name];
        else if (o[name] !== NEUTRAL[name]) ignored.push(name);
      } else if (name === "lang" || name === "eval_clean") speech[name] = o[name];
      else if (name === "pronunciations") {
        var cleanRules = sanitizePronunciations(o[name]);
        if (cleanRules.length) speech.pronunciations = cleanRules;
      }
      else if (OTHER_OPTIONS.indexOf(name) < 0) ignored.push(name);
    });
    ignored.forEach(function (name) {
      var key = voice.model + " " + name;
      if (voice._told[key]) return;
      voice._told[key] = true;
      var able = Object.keys(MODELS).filter(function (id) { return MODELS[id].controls.indexOf(name) >= 0 && !/^Alias/.test(MODELS[id].note); });
      console.warn("Sakhiya: \"" + name + "\" has no effect on " + voice.model + (name in NEUTRAL
        ? ". Voices that use it: " + able.join(", ") + "."
        : ". It is not a speech option; this voice takes " + voice.controls.join(", ") + " and lang."));
    });
    return { speech: speech, ignored: ignored };
  }

  function speechOptionsForModel(voice, modelId, o) {
    var isActive = modelId === voice.model || canonicalModelId(modelId) === canonicalModelId(voice.model);
    var ctls = controlsOf(modelId, isActive ? voice._modelUrl : null, isActive ? voice.info : null);
    var speech = {};
    Object.keys(o).forEach(function (name) {
      if (o[name] === undefined) return;
      if (name in NEUTRAL) {
        if (ctls.indexOf(name) >= 0) speech[name] = o[name];
      } else if (name === "eval_clean") {
        speech[name] = o[name];
      } else if (name === "pronunciations") {
        var cleanRules = sanitizePronunciations(o[name]);
        if (cleanRules.length) speech.pronunciations = cleanRules;
      }
    });
    var canonical = canonicalModelId(modelId);
    if (canonical && MODELS[canonical]) {
      speech.lang = MODELS[canonical].lang || "ne";
    } else if (o.lang !== undefined) {
      speech.lang = o.lang;
    }
    return speech;
  }

  /** One piece of the text as sound without the engine's padding, and the length in samples of the pause that follows it. */
  async function renderChunk(voice, chunks, i, o, speech, group, isTagged, loudnessState, onSlice, streamSlices) {
    const chunk = chunks[i];
    const hasBreak = typeof chunk.breakAfter === 'number' && Number.isFinite(chunk.breakAfter) && chunk.breakAfter > 0;
    const effModel = isTagged ? (chunk.model || canonicalModelId(voice.model) || voice.model) : undefined;
    if (!chunk.text) {
      const sr = voice.sampleRate || SR_DEFAULT;
      const gap = hasBreak ? Math.round(sr * chunk.breakAfter) : 0;
      return { streamed: false, samples: new Float32Array(0), sr, gap, norm: '', ms: 0, phones: '', model: effModel };
    }
    let msg;
    if (isTagged && effModel) {
      const isActive = effModel === voice.model || effModel === canonicalModelId(voice.model);
      const urls = (isActive && voice._modelUrl) ? [voice._modelUrl] : resolveModelUrls(voice.base, effModel);
      const expectedBytes = (isActive && voice._expectedBytes)
        ? voice._expectedBytes
        : (MODELS[effModel] ? MODELS[effModel].bytes : 0);
      msg = {
        type: 'speak',
        text: chunk.text,
        opts: speechOptionsForModel(voice, effModel, o),
        group,
        model: effModel,
        modelUrl: urls[0],
        fallbackModelUrl: urls[1] || null,
        expectedBytes
      };
    } else {
      msg = { type: 'speak', text: chunk.text, opts: speech, group };
    }
    if (streamSlices) msg.streamSlices = true;
    const m = await voice._call(msg, [], null, onSlice);
    const pause = Number.isFinite(o.pause) ? Math.max(0, o.pause) : 1;
    const gapSec = chunk.para ? 0.42 : (chunk.inline ? INLINE_SWITCH_GAP_SEC : 0.2);
    const gap = hasBreak
      ? Math.round(m.sr * chunk.breakAfter)
      : (i + 1 === chunks.length ? 0 : Math.round(m.sr * gapSec * pause));
    if (m.streamed) {
      return { streamed: true, samples: null, sr: m.sr, gap, norm: m.norm, ms: m.ms || 0, phones: m.phones, model: effModel };
    }
    let samples = trimSilence(m.wav, m.sr);
    if (isTagged && loudnessState) {
      samples = normalizeChunkLoudness(samples, loudnessState);
    }
    return { streamed: false, samples, sr: m.sr, gap, norm: m.norm, ms: m.ms || 0, phones: m.phones, model: effModel };
  }

  function audioContext(self) {
    var AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) throw new Error("Web Audio is not supported in this browser");
    if (!self._ctx) self._ctx = new AC();
    return self._ctx;
  }

  /** Synthesise piece by piece without playing, for your own audio graph or for sending elsewhere:
   *    for await (const { samples, sampleRate } of voice.stream(text)) ...
   *  The first piece is one sentence, so it is ready early. Pieces are gapless when played back to back.
   *  A voice says one thing at a time: a new stream() or play() ends this one, and so does cancel(). */
  Voice.prototype.stream = function (text, options) {
    if (this._disposed) throw new Error('Voice disposed');
    const raw = String(text);
    const unknown = findUnknownVoiceTags(raw);
    if (unknown.length) throw new Error(formatUnknownVoiceError(unknown));
    const isTagged = hasVoiceTag(raw);
    const o = Object.assign({}, options), voice = this, { speech, ignored } = speechOptions(this, o);
    this.cancel();
    const group = ++this._group, chunks = chunkText(raw), total = chunks.length;
    const ahead = o.lookahead === Infinity ? Infinity : Number.isFinite(o.lookahead) ? Math.max(1, Math.floor(o.lookahead)) : 2;
    const ready = [];
    const loudnessState = isTagged ? { targetRms: null } : null;
    let asked = 0, working = false, over = total === 0, failure = null, waiting = [];
    const wake = () => { const all = waiting; waiting = []; for (const go of all) go(); };
    const end = () => {
      over = true;
      if (voice._activeSynth === pieces) voice._activeSynth = null;
      wake();
    };
    const pump = async () => {
      if (working || over) return;
      working = true;
      try {
        while (!over && asked < total && ready.length < ahead) {
          const i = asked++, { samples, sr, gap, norm, model } = await renderChunk(voice, chunks, i, o, speech, group, isTagged, loudnessState);
          if (over) return;
          if (samples.length || gap > 0) {
            const whole = new Float32Array(samples.length + gap);
            if (samples.length) whole.set(samples);
            const piece = { index: i, total, text: chunks[i].text, norm, samples: whole, sampleRate: sr, duration: whole.length / sr, pause: gap / sr };
            if (isTagged && model) piece.model = model;
            ready.push(piece);
            wake();
          }
        }
        if (asked >= total) end();
      } catch (err) {
        if (!over && !(err && err.cancelled)) failure = err;
        end();
      } finally { working = false; }
    };
    const pieces = {
      total, ignored,
      async next() {
        for (;;) {
          if (ready.length) {
            const value = ready.shift();
            pump();
            return { value, done: false };
          }
          if (failure) { const err = failure; failure = null; throw err; }
          if (over) return { value: undefined, done: true };
          await new Promise(go => waiting.push(go));
        }
      },
      async return(value) { pieces.cancel(); return { value, done: true }; },
      cancel() {
        ready.length = 0;
        if (over) return;
        voice._postCancel(group);
        end();
      },
      [Symbol.asyncIterator]() { return pieces; }
    };
    if (!over) this._activeSynth = pieces;
    pump();
    return pieces;
  };

  /** Speak chunk by chunk with gapless playback. Call from a click/tap handler (browsers require it).
   *  `destination` (an AudioNode of yours) sends the sound through your own equalizer or analyser; `context` only picks the AudioContext.
   *  Returns a Playback: { stop(), cancel(), pause(), resume(), seek(seconds), replay(), wavBlob(), exportAudio(format), done: Promise, on("start"|"chunk"|"state"|"end"|"error", fn) }.  */
  Voice.prototype.play = function (text, options) {
    if (this._disposed) throw new Error('Voice disposed');
    const raw = String(text);
    const unknown = findUnknownVoiceTags(raw);
    const isTagged = !unknown.length && hasVoiceTag(raw);
    const o = Object.assign({}, options), output = o.destination || null;
    const ctx = (output && output.context) || o.context || audioContext(this);
    const voice = this, { speech, ignored } = speechOptions(this, o);
    this.cancel();
    const group = ++this._group, chunks = unknown.length ? [] : chunkText(raw), total = chunks.length;
    const lookahead = o.lookahead === Infinity ? Infinity
      : (Number.isFinite(o.lookahead) ? Math.max(2, Math.floor(o.lookahead)) : DEFAULT_LOOKAHEAD);
    const streamSlices = !isTagged && (o.streamLaya !== undefined ? !!o.streamLaya : voice.streamLaya !== false);
    let totalChars = chunks.reduce((sum, c) => sum + c.text.length, 0);
    const nodes = new Set(), listeners = new Map(), rendered = [], t0 = performance.now();
    const loudnessState = isTagged ? { targetRms: null } : null;
    const regeneratingIndices = new Set();
    let regenQueue = Promise.resolve();
    let synthIndex = 0, playIndex = 0, next = 0, bufferedDuration = 0, bufferedChars = 0;
    let totalSamples = 0, sampleRate = this.sampleRate || SR_DEFAULT, rateLocked = false;
    let rendering = false, settled = false, started = false, cancelled = false, synthDone = total === 0 && !unknown.length;
    let state = 'playing', playOffset = 0, playStartCtxTime = null;
    let liveSliceParts = null, liveSliceSamples = 0, liveScheduledDuration = 0, liveDetached = false, livePlayed = false;
    let resolve, reject;
    const done = new Promise((res, rej) => { resolve = res; reject = rej; });
    done.catch(() => {}); // Event-only callers may not await done.
    const emit = (name, value) => {
      for (const fn of listeners.get(name) || []) {
        try { fn(value); } catch (err) { console.error(err); }
      }
    };
    const getEstimatedDuration = () => {
      if (synthDone || synthIndex >= total) return bufferedDuration;
      if (bufferedDuration <= 0) return 0;
      if (bufferedChars > 0 && totalChars > bufferedChars) {
        return Math.max(bufferedDuration, bufferedDuration * (totalChars / bufferedChars));
      }
      if (rendered.length > 0 && total > rendered.length) {
        return Math.max(bufferedDuration, bufferedDuration * (total / rendered.length));
      }
      return bufferedDuration;
    };
    const getCurrentTime = () => {
      const playable = bufferedDuration + (livePlayed && !liveDetached ? liveScheduledDuration : 0);
      if (state === 'playing' && playStartCtxTime !== null) {
        return Math.max(0, Math.min(playable, ctx.currentTime - playStartCtxTime));
      }
      return Math.max(0, Math.min(playable, playOffset));
    };
    const getCurrentChunkIndex = () => {
      if (!rendered.length) return 0;
      const t = getCurrentTime();
      let lo = 0, hi = rendered.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (t < rendered[mid].startTime + rendered[mid].duration) hi = mid;
        else lo = mid + 1;
      }
      return rendered[lo].index;
    };
    const emitState = () => emit('state', {
      state,
      currentTime: getCurrentTime(),
      duration: bufferedDuration,
      bufferedDuration,
      estimatedDuration: getEstimatedDuration(),
      bufferedChunks: rendered.length,
      totalChunks: total,
      bufferingComplete: synthDone,
      synthesizing: !cancelled && !synthDone,
      currentChunkIndex: getCurrentChunkIndex()
    });
    const ensureBuffer = entry => {
      if (entry.buffer) return entry.buffer;
      const buf = ctx.createBuffer(1, entry.pcm16.length, entry.sampleRate);
      buf.copyToChannel(pcm16ToFloat(entry.pcm16), 0);
      entry.buffer = buf;
      return buf;
    };
    const pruneAudioBuffers = centerIdx => {
      for (let k = 0; k < rendered.length; k++) {
        if (Math.abs(k - centerIdx) > AUDIO_BUFFER_WINDOW && rendered[k].buffer) {
          rendered[k].buffer = null;
        }
      }
    };
    const stopNodes = () => {
      for (const node of nodes) {
        node.onended = null;
        try { node.stop(); } catch (_) {}
        node.disconnect();
      }
      nodes.clear();
    };
    const endPlayback = () => {
      state = 'ended';
      playOffset = bufferedDuration;
      playStartCtxTime = null;
      if (voice._current === pb) voice._current = null;
      emitState();
      if (!settled) {
        settled = true;
        resolve();
        emit('end', { stopped: false });
      }
    };
    const finish = (stopped, error, cancelSynth) => {
      if (error) {
        state = 'error';
        cancelled = true;
        if ((rendering || synthIndex < total) && !voice._disposed) voice._postCancel(group);
        if (voice._activeSynth === pb) voice._activeSynth = null;
        stopNodes();
        if (voice._current === pb) voice._current = null;
        if (!settled) {
          settled = true;
          reject(error);
          emit('error', error);
        }
        listeners.clear();
        return;
      }
      if (cancelSynth) {
        const wasCancelled = cancelled;
        cancelled = true;
        if (!wasCancelled && (rendering || synthIndex < total) && !voice._disposed) {
          voice._postCancel(group);
        }
        if (voice._activeSynth === pb) voice._activeSynth = null;
      }
      if (stopped) {
        if (state === 'stopped' && settled) {
          if (cancelSynth) emitState();
          return;
        }
        playOffset = getCurrentTime();
        playStartCtxTime = null;
        state = 'stopped';
        stopNodes();
        if (voice._current === pb) voice._current = null;
        emitState();
        if (!settled) {
          settled = true;
          resolve();
          emit('end', { stopped: true, cancelled: !!cancelSynth });
        }
        return;
      }
      endPlayback();
    };
    const scheduleLiveSlice = (pcm16, sr) => {
      const buf = ctx.createBuffer(1, pcm16.length, sr);
      buf.copyToChannel(pcm16ToFloat(pcm16), 0);
      const node = ctx.createBufferSource();
      node.buffer = buf;
      node.connect(output || ctx.destination);
      const at = nodes.size === 0 ? Math.max(next, ctx.currentTime + 0.02) : next;
      if (nodes.size === 0) playStartCtxTime = at - (bufferedDuration + liveScheduledDuration);
      const dur = pcm16.length / sr;
      node.onended = () => {
        nodes.delete(node);
        node.disconnect();
        if (state !== 'playing') return;
        schedule();
      };
      node.start(at);
      nodes.add(node);
      next = at + dur;
      liveScheduledDuration += dur;
      livePlayed = true;
      if (!started) { started = true; emit('start', { latencyMs: performance.now() - t0 }); }
    };
    const scheduleChunk = (entry, offsetInChunk) => {
      const node = ctx.createBufferSource();
      node.buffer = ensureBuffer(entry);
      node.connect(output || ctx.destination);
      const at = nodes.size === 0 ? Math.max(next, ctx.currentTime + 0.02) : next;
      if (nodes.size === 0) playStartCtxTime = at - (entry.startTime + offsetInChunk);
      node.onended = () => {
        nodes.delete(node);
        node.disconnect();
        if (state !== 'playing') return;
        schedule();
      };
      if (offsetInChunk > 0) node.start(at, offsetInChunk);
      else node.start(at);
      nodes.add(node);
      next = at + Math.max(0, entry.duration - offsetInChunk);
      pruneAudioBuffers(playIndex);
      if (!started) { started = true; emit('start', { latencyMs: performance.now() - t0 }); }
    };
    const scheduleFrom = fromSec => {
      liveDetached = true;
      stopNodes();
      next = 0;
      playOffset = Math.max(0, Math.min(bufferedDuration, fromSec));
      let k = -1;
      for (let i = 0; i < rendered.length; i++) {
        if (rendered[i].startTime + rendered[i].duration > playOffset + 1e-4) { k = i; break; }
      }
      if (k >= 0) {
        playIndex = k;
        const first = rendered[playIndex++];
        scheduleChunk(first, Math.max(0, playOffset - first.startTime));
        while (nodes.size < 2 && playIndex < rendered.length) {
          scheduleChunk(rendered[playIndex++], 0);
        }
        if (!cancelled && synthIndex < total && (rendered.length - playIndex < lookahead)) pump();
      } else {
        playIndex = rendered.length;
        if (!cancelled && synthIndex < total) pump();
        else endPlayback();
      }
    };
    const schedule = () => {
      while (state === 'playing' && nodes.size < 2 && playIndex < rendered.length) {
        scheduleChunk(rendered[playIndex++], 0);
      }
      if (!cancelled && synthIndex < total && (rendered.length - playIndex < lookahead)) {
        pump();
      }
      if (state === 'playing' && !nodes.size && playIndex >= rendered.length && (cancelled || synthDone)) {
        endPlayback();
      }
    };
    const getPcm16 = () => ({
      pcm16: concatPcm16(rendered.map(e => e.pcm16), totalSamples),
      parts: rendered.map(e => e.pcm16),
      totalSamples,
      sampleRate
    });
    const getWavBlob = () => wavFromParts(rendered.map(e => e.pcm16), totalSamples, sampleRate);
    const makeSegmentCopy = e => {
      const seg = {
        index: e.index,
        text: e.text,
        norm: e.norm,
        startTime: e.startTime,
        endTime: e.endTime,
        duration: e.duration,
        speechDuration: e.speechDuration,
        pause: e.pause
      };
      if (e.model) seg.model = e.model;
      if (e.speaker) seg.speaker = e.speaker;
      return seg;
    };
    const getSegments = () => rendered.map(makeSegmentCopy);
    const regenerateChunk = (index, overrides) => {
      if (voice._disposed) return Promise.reject(new Error('Voice disposed'));
      if (typeof index !== 'number' || !Number.isInteger(index) || index < 0 || index >= total) {
        return Promise.reject(new RangeError('Chunk index out of range: ' + index));
      }
      const initialPos = rendered.findIndex(e => e.index === index);
      if (initialPos < 0) {
        return Promise.reject(new Error('Chunk ' + index + ' is not buffered yet'));
      }
      if (regeneratingIndices.has(index)) {
        return Promise.reject(new Error('Chunk ' + index + ' is already regenerating'));
      }
      const ov = overrides && typeof overrides === 'object' ? Object.assign({}, overrides) : {};
      const origChunk = chunks[index];
      const nextText = ov.text !== undefined ? String(ov.text) : origChunk.text;
      const hasBreak = typeof origChunk.breakAfter === 'number' && Number.isFinite(origChunk.breakAfter) && origChunk.breakAfter > 0;
      if (ov.text !== undefined && !nextText.trim() && !hasBreak) {
        return Promise.reject(new Error('Replacement text cannot be empty'));
      }
      let nextModel = origChunk.model;
      if (ov.model !== undefined && ov.model !== null && ov.model !== '') {
        const canon = canonicalModelId(String(ov.model));
        if (!MODELS[canon] && String(ov.model) !== voice.model) {
          return Promise.reject(new Error('Unknown model: ' + ov.model));
        }
        nextModel = canon || String(ov.model);
      }
      regeneratingIndices.add(index);
      const run = async () => {
        try {
          if (voice._disposed) throw new Error('Voice disposed');
          const curPos = rendered.findIndex(e => e.index === index);
          if (curPos < 0) throw new Error('Chunk ' + index + ' is not buffered yet');
          const mergedO = Object.assign({}, o);
          for (const key of Object.keys(ov)) {
            if (key === 'text' || key === 'model') continue;
            mergedO[key] = ov[key];
          }
          const regenSpeech = speechOptions(voice, mergedO).speech;
          const tempChunk = Object.assign({}, chunks[index], { text: nextText });
          if (nextModel) tempChunk.model = nextModel;
          const tempChunks = chunks.slice();
          tempChunks[index] = tempChunk;
          const chunkIsTagged = isTagged || !!nextModel;
          const renderedChunk = await renderChunk(voice, tempChunks, index, mergedO, regenSpeech, -1, chunkIsTagged);
          if (voice._disposed) throw new Error('Voice disposed');
          let { samples, sr, gap } = renderedChunk;
          const { norm, model } = renderedChunk;
          if (!rateLocked) {
            sampleRate = sr || sampleRate;
            rateLocked = true;
          } else if (sr && sr !== sampleRate) {
            samples = resampleFloat32(samples, sr, sampleRate);
            gap = Math.round(gap * (sampleRate / sr));
            sr = sampleRate;
          } else {
            sr = sampleRate;
          }
          const pos = rendered.findIndex(e => e.index === index);
          if (pos < 0) throw new Error('Chunk ' + index + ' is no longer buffered');
          const oldEntry = rendered[pos];
          const oldStartTime = oldEntry.startTime;
          const oldDuration = oldEntry.duration;
          const oldEndTime = oldStartTime + oldDuration;
          const curTimeBefore = getCurrentTime();
          const pcm16 = floatToPcm16(samples, gap);
          const speechDuration = samples.length / sr;
          const pause = (gap > 0 ? gap : 0) / sr;
          const chunkDuration = pcm16.length / sr;
          const speaker = (chunkIsTagged && model) ? speakerLabelFor(model) : undefined;
          const newEntry = {
            index,
            pcm16,
            sampleRate: sr,
            buffer: null,
            startTime: oldStartTime,
            endTime: oldStartTime + speechDuration,
            duration: chunkDuration,
            speechDuration,
            pause,
            text: nextText,
            norm
          };
          if (chunkIsTagged && model) {
            newEntry.model = model;
            newEntry.speaker = speaker;
          }
          const charDelta = nextText.length - (chunks[index].text ? chunks[index].text.length : 0);
          chunks[index] = tempChunk;
          bufferedChars = Math.max(0, bufferedChars + charDelta);
          totalChars = Math.max(0, totalChars + charDelta);
          rendered[pos] = newEntry;
          let t = pos > 0 ? rendered[pos - 1].startTime + rendered[pos - 1].duration : 0;
          for (let k = pos; k < rendered.length; k++) {
            const e = rendered[k];
            e.startTime = t;
            e.endTime = t + e.speechDuration;
            t += e.duration;
          }
          bufferedDuration = t;
          totalSamples = rendered.reduce((sum, e) => sum + e.pcm16.length, 0);
          const delta = chunkDuration - oldDuration;
          if (state === 'playing') {
            if (curTimeBefore >= oldStartTime || playIndex > pos) {
              let targetSec;
              if (curTimeBefore < oldStartTime) {
                targetSec = curTimeBefore;
              } else if (curTimeBefore < oldEndTime) {
                targetSec = newEntry.startTime;
              } else {
                targetSec = Math.max(0, Math.min(bufferedDuration, curTimeBefore + delta));
              }
              scheduleFrom(targetSec);
            }
          } else {
            if (playOffset >= oldEndTime) playOffset += delta;
            playOffset = Math.max(0, Math.min(bufferedDuration, playOffset));
          }
          const updatedEvt = {
            index,
            total,
            text: newEntry.text,
            norm: newEntry.norm,
            pcm16: newEntry.pcm16,
            sampleRate: newEntry.sampleRate,
            startTime: newEntry.startTime,
            endTime: newEntry.endTime,
            chunkDuration: newEntry.duration,
            speechDuration: newEntry.speechDuration,
            pause: newEntry.pause,
            duration: bufferedDuration,
            bufferedDuration,
            estimatedDuration: getEstimatedDuration(),
            bufferingComplete: synthDone,
            segment: makeSegmentCopy(newEntry)
          };
          if (newEntry.model) {
            updatedEvt.model = newEntry.model;
            updatedEvt.speaker = newEntry.speaker;
          }
          Object.defineProperty(updatedEvt, 'buffer', {
            enumerable: true,
            get() { return ensureBuffer(newEntry); }
          });
          emit('chunkUpdated', updatedEvt);
          emitState();
          return makeSegmentCopy(newEntry);
        } finally {
          regeneratingIndices.delete(index);
        }
      };
      const p = regenQueue.then(run, run);
      regenQueue = p.catch(() => {});
      return p;
    };
    const exportCaptions = format => {
      const fmt = String(format || 'vtt').toLowerCase();
      const meta = CAPTION_FORMATS[fmt];
      if (!meta) throw new Error('Unsupported caption format: ' + format);
      const captionText = formatCaptions(getSegments(), fmt);
      return {
        blob: new Blob([captionText], { type: meta.mimeType }),
        text: captionText,
        format: meta.format,
        mimeType: meta.mimeType,
        ext: meta.ext
      };
    };
    const pb = {
      done,
      ignored,
      on(name, fn) {
        if (!listeners.has(name)) listeners.set(name, []);
        listeners.get(name).push(fn);
        return pb;
      },
      stop: () => finish(true, null, false),
      cancel: () => finish(true, null, true),
      pause() {
        if (state !== 'playing') return;
        liveDetached = true;
        playOffset = getCurrentTime();
        playStartCtxTime = null;
        state = 'paused';
        stopNodes();
        emitState();
      },
      resume: () => {
        if (state === 'ended' || state === 'stopped') { pb.replay(); return; }
        if (state !== 'paused') return;
        if (voice._current && voice._current !== pb) voice._current.stop();
        voice._current = pb;
        state = 'playing';
        Promise.resolve(ctx.state === 'suspended' ? ctx.resume() : undefined).then(() => {
          if (state !== 'playing') return;
          scheduleFrom(playOffset);
          emitState();
        }, err => finish(false, err));
      },
      seek(seconds) {
        const target = Math.max(0, Math.min(bufferedDuration, Number(seconds) || 0));
        playOffset = target;
        if (state === 'playing') {
          scheduleFrom(target);
          emitState();
        } else {
          if ((state === 'ended' || state === 'stopped') && target < bufferedDuration) state = 'paused';
          emitState();
        }
      },
      replay: () => {
        if (!rendered.length) return;
        if (voice._current && voice._current !== pb) voice._current.stop();
        voice._current = pb;
        playOffset = 0;
        state = 'playing';
        Promise.resolve(ctx.state === 'suspended' ? ctx.resume() : undefined).then(() => {
          if (state !== 'playing') return;
          scheduleFrom(0);
          emitState();
        }, err => finish(false, err));
      },
      getPcm16,
      wavBlob: getWavBlob,
      exportAudio(format, exportOpts) {
        const fmt = String(format || 'wav').toLowerCase();
        const opts = exportOpts || {};
        if (fmt === 'wav' && !opts.normalize) {
          return Promise.resolve({
            blob: getWavBlob(),
            format: 'wav',
            mimeType: 'audio/wav',
            ext: 'wav',
            fallback: false,
            fallbackReason: null
          });
        }
        const data = getPcm16();
        return encodeAudio(data.pcm16, data.sampleRate, fmt, Object.assign({ base: voice.base }, opts));
      },
      exportCaptions,
      regenerateChunk,
      get segments() { return getSegments(); },
      get playing() { return started && state === 'playing'; },
      get paused() { return state === 'paused'; },
      get currentTime() { return getCurrentTime(); },
      get duration() { return bufferedDuration; },
      get bufferedDuration() { return bufferedDuration; },
      get estimatedDuration() { return getEstimatedDuration(); },
      get bufferedChunks() { return rendered.length; },
      get totalChunks() { return total; },
      get bufferingComplete() { return synthDone; },
      get synthesizing() { return !cancelled && !synthDone; },
      get currentChunkIndex() { return getCurrentChunkIndex(); }
    };
    this._current = pb;
    this._activeSynth = total > 0 ? pb : null;
    // Synthesize chunks in the background up to `lookahead` ahead of playback,
    // while keeping at most two active Web Audio nodes scheduled (`nodes.size < 2`).
    const pump = async () => {
      if (rendering || cancelled) return;
      if (synthDone) {
        if (state === 'playing' && !nodes.size && playIndex >= rendered.length) endPlayback();
        return;
      }
      rendering = true;
      try {
        while (!cancelled && synthIndex < total && (rendered.length - playIndex < lookahead)) {
          const i = synthIndex++, chunk = chunks[i];
          liveSliceParts = [];
          liveSliceSamples = 0;
          liveScheduledDuration = 0;
          liveDetached = false;
          livePlayed = false;
          const onSlice = streamSlices ? (m => {
            if (cancelled || !m || !m.pcm16 || !m.pcm16.length) return;
            let slicePcm = m.pcm16;
            let sr = m.sr || sampleRate;
            if (!rateLocked) {
              sampleRate = sr;
              rateLocked = true;
            } else if (sr !== sampleRate) {
              const resampled = resampleFloat32(pcm16ToFloat(slicePcm), sr, sampleRate);
              slicePcm = floatToPcm16(resampled, 0);
              sr = sampleRate;
            }
            liveSliceParts.push(slicePcm);
            liveSliceSamples += slicePcm.length;
            if (state === 'playing' && !liveDetached && playIndex === rendered.length) {
              scheduleLiveSlice(slicePcm, sr);
            }
          }) : null;
          const renderedChunk = await renderChunk(voice, chunks, i, o, speech, group, isTagged, loudnessState, onSlice, streamSlices);
          const chunkLiveParts = liveSliceParts;
          const chunkLiveSamples = liveSliceSamples;
          const chunkLivePlayed = livePlayed;
          const chunkLiveDetached = liveDetached;
          liveSliceParts = null;
          liveSliceSamples = 0;
          liveScheduledDuration = 0;
          livePlayed = false;
          liveDetached = false;
          if (cancelled) return;
          let { samples, sr, gap } = renderedChunk;
          const { norm, model, streamed } = renderedChunk;
          let pcm16, speechDuration, pause, chunkDuration;
          if (streamed && chunkLiveParts && chunkLiveParts.length > 0) {
            if (!rateLocked) {
              sampleRate = sr || sampleRate;
              rateLocked = true;
            } else if (sr && sr !== sampleRate) {
              gap = Math.round(gap * (sampleRate / sr));
              sr = sampleRate;
            } else {
              sr = sampleRate;
            }
            bufferedChars += chunk.text.length;
            const g = gap > 0 ? gap : 0;
            const partsForConcat = g > 0 ? chunkLiveParts.concat([new Int16Array(g)]) : chunkLiveParts;
            pcm16 = concatPcm16(partsForConcat, chunkLiveSamples + g);
            speechDuration = chunkLiveSamples / sr;
            pause = g / sr;
            chunkDuration = pcm16.length / sr;
          } else {
            if (!samples) samples = new Float32Array(0);
            if (!rateLocked) {
              sampleRate = sr || sampleRate;
              rateLocked = true;
            } else if (sr && sr !== sampleRate) {
              samples = resampleFloat32(samples, sr, sampleRate);
              gap = Math.round(gap * (sampleRate / sr));
              sr = sampleRate;
            } else {
              sr = sampleRate;
            }
            bufferedChars += chunk.text.length;
            if (!samples.length && gap <= 0) continue;
            pcm16 = floatToPcm16(samples, gap);
            speechDuration = samples.length / sr;
            pause = (gap > 0 ? gap : 0) / sr;
            chunkDuration = pcm16.length / sr;
          }
          const startTime = bufferedDuration;
          const endTime = startTime + speechDuration;
          const speaker = (isTagged && model) ? speakerLabelFor(model) : undefined;
          const entry = {
            index: i,
            pcm16,
            sampleRate: sr,
            buffer: null,
            startTime,
            endTime,
            duration: chunkDuration,
            speechDuration,
            pause,
            text: chunk.text,
            norm
          };
          if (isTagged && model) {
            entry.model = model;
            entry.speaker = speaker;
          }
          rendered.push(entry);
          totalSamples += pcm16.length;
          bufferedDuration += chunkDuration;
          if (chunkLivePlayed && !chunkLiveDetached && state === 'playing') {
            if (pause > 0) next += pause;
            playIndex = rendered.length;
          } else if (state === 'playing' && nodes.size < 2 && playIndex === rendered.length - 1) {
            scheduleChunk(rendered[playIndex++], 0);
          }
          if (i + 1 === total) {
            synthDone = true;
            if (voice._activeSynth === pb) voice._activeSynth = null;
          }
          if (!cancelled) {
            const chunkEvt = {
              index: i,
              total,
              text: chunk.text,
              norm,
              pcm16,
              sampleRate: sr,
              startTime,
              endTime,
              chunkDuration,
              speechDuration,
              pause,
              duration: bufferedDuration,
              bufferedDuration,
              estimatedDuration: getEstimatedDuration(),
              bufferingComplete: synthDone
            };
            if (isTagged && model) {
              chunkEvt.model = model;
              chunkEvt.speaker = speaker;
            }
            Object.defineProperty(chunkEvt, 'buffer', {
              enumerable: true,
              get() { return ensureBuffer(entry); }
            });
            emit('chunk', chunkEvt);
          }
          emitState();
        }
        if (!cancelled && synthIndex >= total && !synthDone) {
          synthDone = true;
          if (voice._activeSynth === pb) voice._activeSynth = null;
          emitState();
        }
      } catch (err) {
        if (!cancelled && !(err && err.cancelled)) finish(false, err);
      }
      finally { rendering = false; }
      if (state === 'playing' && !nodes.size && playIndex >= rendered.length && (cancelled || synthDone)) endPlayback();
    };
    if (unknown.length) {
      Promise.resolve().then(() => finish(false, new Error(formatUnknownVoiceError(unknown))));
    } else {
      Promise.resolve(ctx.state === 'suspended' && total ? ctx.resume() : undefined)
        .then(pump, err => finish(false, err));
    }
    return pb;
  };
  Voice.prototype.getPronunciations = function () {
    return this._pronunciations.map(function (r) { return Object.assign({}, r); });
  };
  Voice.prototype.setPronunciations = function (rules) {
    this._pronunciations = sanitizePronunciations(rules);
    if (!this._disposed) {
      this._worker.postMessage({ type: "setPronunciations", pronunciations: this._pronunciations });
    }
    return this;
  };
  Voice.prototype.addPronunciation = function (rule) {
    var clean = sanitizePronunciationRule(rule);
    if (!clean) return this;
    var key = (clean.caseSensitive ? clean.from : clean.from.toLowerCase()) + "\u0000" + clean.lang;
    var next = this._pronunciations.filter(function (r) {
      var rk = (r.caseSensitive ? r.from : r.from.toLowerCase()) + "\u0000" + r.lang;
      return rk !== key;
    });
    next.push(clean);
    return this.setPronunciations(next);
  };
  Voice.prototype.clearPronunciations = function () {
    return this.setPronunciations([]);
  };
  Voice.prototype.stop = function () { if (this._current) this._current.stop(); };
  Voice.prototype.cancel = function () {
    if (this._activeSynth) this._activeSynth.cancel();
    if (this._current) this._current.cancel();
  };
  Voice.prototype.switchModel = function (opts) {
    if (this._disposed) return Promise.reject(new Error('Voice disposed'));
    opts = typeof opts === "string" ? { model: opts } : Object.assign({}, opts);
    var model = currentModel(opts.model || this.model);
    if (!opts.modelUrl && !MODELS[model]) return Promise.reject(new Error("Unknown model: " + model));
    var baseHref = (typeof location !== "undefined" && location.href) ? location.href : HOSTED_BASE;
    var urls = opts.modelUrl
      ? [new URL(opts.modelUrl.replace(/\/?$/, "/"), baseHref).href]
      : resolveModelUrls(this.base, model);
    var modelUrl = urls[0];
    var fallbackModelUrl = urls[1] || null;
    var expectedBytes = (typeof opts.expectedBytes === "number" && opts.expectedBytes > 0)
      ? opts.expectedBytes
      : (!opts.modelUrl && MODELS[model] ? MODELS[model].bytes : 0);
    this.cancel();
    if (this._group > 0) this._postCancel(this._group);
    var self = this;
    if (typeof opts.onStatus === "function") this._onStatus = opts.onStatus;
    return this._call({ type: "switchModel", modelUrl: modelUrl, fallbackModelUrl: fallbackModelUrl, expectedBytes: expectedBytes }, [], opts.onStatus).then(
      function (m) {
        self.model = model;
        self._modelUrl = opts.modelUrl ? modelUrl : null;
        self._expectedBytes = (typeof opts.expectedBytes === "number" && opts.expectedBytes > 0) ? opts.expectedBytes : 0;
        self.controls = controlsOf(model, opts.modelUrl, m.info);
        self.info = m.info;
        self.sampleRate = (m.info && m.info.sampleRate) || SR_DEFAULT;
        return self;
      },
      function (err) {
        self.model = null;
        self.info = null;
        throw err;
      }
    );
  };
  Voice.prototype.dispose = function () {
    if (this._disposed) return;
    this._disposed = true;
    this.cancel();
    for (const pending of Object.values(this._pending)) pending.reject(new Error('Voice disposed'));
    this._pending = {};
    this._worker.terminate();
    if (this._ctx) { this._ctx.close().catch(() => {}); this._ctx = null; }
  };
  var Sakhiya = {
    version: "0.1.0-preview",
    models: MODELS,
    base: HOME,
    DEFAULT_LOOKAHEAD: DEFAULT_LOOKAHEAD,
    resolveModelUrls: resolveModelUrls,
    chunkText: chunkText,
    floatToPcm16: floatToPcm16,
    wavBlob: wavBlob,
    wavFromParts: wavFromParts,
    encodeAudio: encodeAudio,
    _buildZipBlob: buildZipBlobInWorker,
    supportedExportFormats: supportedExportFormats,
    formatCaptions: formatCaptions,
    /** Load a model. Options: model (an id from Sakhiya.models, default "sakhiya-laya"), base (folder that holds the runtime and models/),
     *  modelUrl (override), onStatus(stage: "runtime" | "model"). Resolves a Voice. */
    load: function (opts) {
      opts = Object.assign({ model: "sakhiya-laya", base: HOME, ort: ORT, v: DEFAULT_V }, opts || {});
      opts.model = currentModel(opts.model);
      if (!opts.modelUrl && !MODELS[opts.model]) return Promise.reject(new Error("Unknown model: " + opts.model));
      var baseHref = (typeof location !== "undefined" && location.href) ? location.href : HOSTED_BASE;
      if (!/\/$/.test(opts.base)) opts.base += "/";
      opts.base = new URL(opts.base, baseHref).href;
      opts.ort = new URL(opts.ort.replace(/\/?$/, "/"), baseHref).href;
      if (opts.modelUrl) opts.modelUrl = new URL(opts.modelUrl.replace(/\/?$/, "/"), baseHref).href;
      if (typeof Worker === "undefined") return Promise.reject(new Error("Web Workers are not supported in this browser"));
      const voice = new Voice(opts);
      return voice._init(opts).catch(err => { voice.dispose(); throw err; });
    },
    /** Fetch the runtime and a model into the HTTP / Cache Storage caches while the page is idle. */
    warm: function (model, base) {
      base = base || HOME; model = model || "sakhiya-laya";
      model = currentModel(model);
      if (!/\/$/.test(base)) base += "/";
      var CACHE_NAME = "sakhiya-models-v2";
      var lowFetch = function (u) {
        try { var p = fetch(u, { mode: "cors", priority: "low" }); if (p && p.catch) p.catch(function () {}); } catch (e) {}
      };
      var warmWeight = function (u) {
        try {
          if (window.MC && typeof window.MC.warm === "function") {
            var p = window.MC.warm(u);
            if (p && p.catch) p.catch(function () {});
            return;
          }
          if (typeof caches !== "undefined") {
            const key = new URL(u, location.href);
            const warm = async () => {
              const cache = await caches.open(CACHE_NAME);
              if (await cache.match(key.href)) return;
              const response = await fetch(key.href, { mode: 'cors', priority: 'low' });
              if (!response.ok) return;
              const bytes = await response.arrayBuffer();
              await cache.put(key.href, new Response(bytes, { headers: {
                'content-length': String(bytes.byteLength),
                'content-type': response.headers.get('content-type') || 'application/octet-stream'
              } }));
              for (const req of await cache.keys()) {
                const old = new URL(req.url);
                if (old.origin === key.origin && old.pathname === key.pathname && old.search !== key.search) {
                  await cache.delete(req);
                }
              }
            };
            const pending = navigator.locks ? navigator.locks.request('sakhiya:' + key.origin + key.pathname, warm) : warm();
            pending.catch(() => {});
            return;
          }
          lowFetch(u);
        } catch (e) {}
      };
      var go = function () {
        var q = "?v=" + encodeURIComponent(DEFAULT_V);
        var staticUrls = [
          base + "sakhiya-worker.js" + q,
          base + "data/frontend.json"
        ].concat(WORKER_SCRIPTS.map(function (f) { return base + f + q; }));
        staticUrls.forEach(lowFetch);
        var modelBase = defaultModelUrl(base, model);
        try {
          fetch(modelBase + "config.json", { cache: "no-cache" }).then(function (r) {
            if (!r || !r.ok) return null;
            return r.json();
          }).then(function (cfg) {
            if (!cfg) return;
            var weights;
            if (cfg.laya_sf) {
              var crev = cfg.model_rev ? ("?rev=" + encodeURIComponent(cfg.model_rev)) : "";
              if (cfg.gguf_file) {
                var relaxed = hasRelaxedSimd();
                var layaWasm = hasWasmThreads()
                  ? (relaxed ? "sakhiya_laya_wasm_mt_relaxed" : "sakhiya_laya_wasm_mt")
                  : (relaxed ? "sakhiya_laya_wasm_relaxed" : "sakhiya_laya_wasm");
                lowFetch(base + "wasm/" + layaWasm + ".js" + q);
                lowFetch(base + "wasm/" + layaWasm + ".wasm" + q);
                weights = [modelBase + cfg.gguf_file + crev];
              } else {
                weights = [
                  modelBase + (cfg.enc_file || "laya_enc.int8.onnx") + crev,
                  modelBase + (cfg.dec_file || "laya_dec.int8.onnx") + crev
                ];
              }
            } else if (cfg.studio_flow) {
              var srev = cfg.model_rev ? ("?rev=" + encodeURIComponent(cfg.model_rev)) : "";
              weights = [
                modelBase + (cfg.backbone_file || "mini_backbone.int8.onnx") + srev,
                modelBase + (cfg.cfm_file || "mini_cfm_4step.fp16.onnx") + srev,
                modelBase + (cfg.vocos_file || "mini_vocos.fp16.onnx") + srev
              ];
            } else if (cfg.single_graph) {
              lowFetch(base + "wasm/sakhiya_voca_wasm.js" + q);
              lowFetch(base + "wasm/sakhiya_voca_wasm.wasm" + q);
              weights = [modelBase + "model.q8_0.gguf" + (cfg.model_rev ? "?r=" + encodeURIComponent(cfg.model_rev) : "")];
            } else if (/^apex-/.test(model)) {
              weights = [modelBase + "encoder.int8.onnx", modelBase + "step.int8.onnx", base + "models/shared/vocoder.int8.onnx"];
            } else {
              var vocUrl = modelBase + "vocoder.int8.onnx";
              if (cfg.vocoder_url) {
                try {
                  var href = (typeof location !== "undefined" && location.href) ? location.href : "http://local/";
                  vocUrl = new URL(cfg.vocoder_url, new URL(modelBase, href)).href;
                } catch (e) { vocUrl = modelBase + cfg.vocoder_url; }
              }
              weights = [modelBase + "encoder.int8.onnx", modelBase + "decoder.int8.onnx", vocUrl];
            }
            weights.forEach(warmWeight);
          }).catch(function () {});
        } catch (e) {}
      };
      if (window.requestIdleCallback) requestIdleCallback(go, { timeout: 4000 }); else setTimeout(go, 1500);
    }
  };
  if (typeof window !== "undefined") window.Sakhiya = Sakhiya;
  else if (typeof globalThis !== "undefined") globalThis.Sakhiya = Sakhiya;
})();

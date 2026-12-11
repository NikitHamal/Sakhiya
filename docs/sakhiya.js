/*! Sakhiya Web SDK — Nepali text-to-speech that runs in the browser.
 *  Research preview. Code: MIT. Model weights: Sakhiya Preview Model License (see LICENSE-MODELS.md).
 *
 *    <script src="https://nikithamal.github.io/Sakhiya/sakhiya.js"></script>
 *    const voice = await Sakhiya.load({ model: "v2b" });
 *    voice.play("नमस्ते, म सखिया हुँ।");
 *
 *  Synthesis runs in a Web Worker, so the page never blocks. Nothing is uploaded.
 */
(function () {
  "use strict";
  var SELF = (document.currentScript && document.currentScript.src) || (location.origin + "/sakhiya.js");
  var HOME = SELF.replace(/[^/]*$/, "");
  var ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  var MODELS = {
    v3: { label: "Sakhiya v3", bytes: 14791895, note: "Newest voice: clean sound without room echo, natural pauses, fixed pronunciation." },
    v2b: { label: "Sakhiya v2b", bytes: 10503489, note: "Previous flagship. Recommended for news and long text." },
    "micro-am2": { label: "Sakhiya Micro AM2", bytes: 1579322, note: "1M parameters. Good quality, small download." },
    nano: { label: "Sakhiya Nano", bytes: 242441, note: "250 KB." },
    femto: { label: "Sakhiya Femto", bytes: 93494, note: "100 KB." }
  };
  var SR_DEFAULT = 24000;

  var ABBR_RE = /(?:^|[\s(\["'“‘])(?:रु|रू|ने\.रु|कि\.मि|वि\.सं|ई\.सं|डा|प्रो|स्व|पं|rs|npr|dr|mr|mrs|ms|prof|sr|jr|st|mt|no|vs)\.$/i;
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
        if (atBoundary && !isEllipsis && !ABBR_RE.test(para.slice(start, j + 1))) {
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

  // ---------- text chunking (first chunk is one sentence so speech starts quickly) ----------
  function chunkText(text) {
    var out = [], paras = String(text).replace(/\r/g, "").split(/\n+/);
    for (var p = 0; p < paras.length; p++) {
      var para = paras[p].trim(); if (!para) continue;
      var sents = splitSentences(para), cur = "";
      sents = sents.map(function (s) { return s.trim(); }).filter(Boolean);
      for (var i = 0; i < sents.length; i++) {
        var first = out.length === 0 && !cur;
        if (cur && (cur.length + sents[i].length > 200)) { out.push({ text: cur, para: false }); cur = ""; }
        cur = cur ? cur + " " + sents[i] : sents[i];
        if (first || cur.length >= 120) { out.push({ text: cur, para: false }); cur = ""; }
      }
      if (cur) out.push({ text: cur, para: false });
      if (out.length) out[out.length - 1].para = true;
    }
    return out;
  }

  function trimSilence(w, sr) {   // drop the engine's lead/tail padding; gaps are re-inserted when playing
    var pk = 1e-6, i, n = w.length; for (i = 0; i < n; i++) { var a = Math.abs(w[i]); if (a > pk) pk = a; }
    var th = pk * 0.03, s = 0, e = n; while (s < e && Math.abs(w[s]) < th) s++; while (e > s && Math.abs(w[e - 1]) < th) e--;
    s = Math.max(0, s - Math.round(0.02 * sr)); e = Math.min(n, e + Math.round(0.05 * sr));
    return w.subarray(s, e);
  }

  function wavBlob(f32, sr) {
    var n = f32.length, buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
    function w(o, s) { for (var i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); }
    w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
    v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    w(36, "data"); v.setUint32(40, n * 2, true);
    for (var i = 0; i < n; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, f32[i])) * 32767, true);
    return new Blob([buf], { type: "audio/wav" });
  }

  // ---------- worker plumbing ----------
  var seq = 0;
  function makeWorker(base) {
    var src = "self.SAKHIYA_WORKER_BASE=" + JSON.stringify(base) + ";importScripts(" + JSON.stringify(base + "sakhiya-worker.js") + ");";
    var url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
    var w = new Worker(url); setTimeout(function () { URL.revokeObjectURL(url); }, 10000); return w;
  }

  function Voice(opts) {
    this.model = opts.model; this.base = opts.base; this.sampleRate = SR_DEFAULT;
    this._pending = {}; this._group = 0; this._ctx = null; this._current = null; this._lastPlayback = null;
    this._worker = makeWorker(opts.base);
    var self = this;
    this._worker.onmessage = function (e) {
      var m = e.data, p = self._pending[m.id]; if (!p) return;
      if (m.type === "status") { if (p.onStatus) p.onStatus(m.stage); return; }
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
  Voice.prototype._call = function (msg, transfer, onStatus) {
    var self = this, id = ++seq; msg.id = id;
    return new Promise(function (resolve, reject) { self._pending[id] = { resolve: resolve, reject: reject, onStatus: onStatus }; self._worker.postMessage(msg, transfer || []); });
  };
  Voice.prototype._init = function (opts) {
    var self = this;
    return this._call({
      type: "init", base: opts.base, ort: opts.ort, v: opts.v,
      modelUrl: opts.modelUrl || (opts.base + "models/" + opts.model + "/")
    }, [], opts.onStatus).then(function (m) { self.info = m.info; self.sampleRate = m.info.sampleRate || SR_DEFAULT; return self; });
  };

  /** Synthesise the whole text. Resolves { samples: Float32Array, sampleRate, duration, ms, blob(), url() }. */
  Voice.prototype.speak = function (text, o) {
    o = o || {};
    return this._call({ type: "speak", text: String(text), opts: o, group: -1 }).then(function (m) {
      var wav = m.wav, sr = m.sr, url = null;
      return {
        samples: wav, sampleRate: sr, duration: wav.length / sr, ms: m.ms, normalized: m.norm,
        blob: function () { return wavBlob(wav, sr); },
        url: function () { return url || (url = URL.createObjectURL(wavBlob(wav, sr))); }
      };
    });
  };

  function audioContext(self) {
    var AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) throw new Error("Web Audio is not supported in this browser");
    if (!self._ctx) self._ctx = new AC();
    return self._ctx;
  }

  /** Speak chunk by chunk with gapless playback. Call from a click/tap handler (browsers require it).
   *  Returns a Playback: { stop(), done: Promise, on("start"|"chunk"|"end"|"error", fn), toAudio(): Promise }.  */
  Voice.prototype.play = function (text, o) {
    o = o || {};
    var self = this, ctx = audioContext(this), group = ++this._group, listeners = {}, stopped = false, nodes = [];
    if (this._current) this._current.stop();
    if (this._lastPlayback && typeof this._lastPlayback._release === "function") this._lastPlayback._release();
    this._lastPlayback = null;
    if (ctx.state === "suspended") ctx.resume();
    var chunks = chunkText(text), next = ctx.currentTime + 0.05, started = false, finished = 0, total = chunks.length, t0 = performance.now();
    var pcm = new Array(total), synthCount = 0, synthSettled = false, released = false;
    var emit = function (n, a) { (listeners[n] || []).forEach(function (f) { try { f(a); } catch (e) {} }); };
    var res, rej, done = new Promise(function (a, b) { res = a; rej = b; });
    var synthRes, synthRej, synthDone = new Promise(function (a, b) { synthRes = a; synthRej = b; });
    synthDone.catch(function () {});
    var rejectSynth = function (err) {
      if (synthSettled) return;
      synthSettled = true;
      synthRej(err);
    };
    var pb = {
      done: done,
      _chunks: pcm,
      on: function (n, f) { (listeners[n] = listeners[n] || []).push(f); return pb; },
      _release: function () {
        if (released) return;
        released = true;
        pcm = null;
        pb._chunks = null;
        rejectSynth(new Error("Playback audio was released"));
      },
      toAudio: function () {
        if (released) return Promise.reject(new Error("Playback audio was released"));
        return synthDone.then(function () {
          if (released || !pcm) throw new Error("Playback audio was released");
          var sr = (pcm.length && pcm[0] && pcm[0].sampleRate) || self.sampleRate || SR_DEFAULT;
          var totalLen = 0, k;
          for (k = 0; k < pcm.length; k++) {
            totalLen += pcm[k].samples.length;
            if (k < pcm.length - 1) totalLen += Math.max(0, Math.round(pcm[k].gap * sr));
          }
          var out = new Float32Array(totalLen), off = 0;
          for (k = 0; k < pcm.length; k++) {
            out.set(pcm[k].samples, off);
            off += pcm[k].samples.length;
            if (k < pcm.length - 1) off += Math.max(0, Math.round(pcm[k].gap * sr));
          }
          var url = null;
          return {
            samples: out,
            sampleRate: sr,
            duration: out.length / sr,
            blob: function () { return wavBlob(out, sr); },
            url: function () { return url || (url = URL.createObjectURL(wavBlob(out, sr))); }
          };
        });
      },
      stop: function () {
        if (stopped) return; stopped = true; self._worker.postMessage({ type: "cancel", group: group });
        nodes.forEach(function (s) { try { s.onended = null; s.stop(); } catch (e) {} });
        if (synthCount < total) {
          pcm = null;
          pb._chunks = null;
          rejectSynth(Object.assign(new Error("Incomplete playback: stopped before all audio chunks were synthesized"), { incomplete: true }));
        }
        if (self._current === pb) self._current = null; emit("end", { stopped: true }); res();
      },
      get playing() { return !stopped && started; }
    };
    this._current = pb; this._lastPlayback = pb; done.catch(function () {});
    if (!total) {
      synthSettled = true; synthRes();
      setTimeout(function () { emit("end", {}); res(); });
      return pb;
    }
    chunks.forEach(function (c, i) {
      self._call({ type: "speak", text: c.text, opts: o, group: group }).then(function (m) {
        if (stopped) return;
        var sr = m.sr, w = trimSilence(m.wav, sr), buf = ctx.createBuffer(1, w.length, sr);
        buf.copyToChannel(w, 0);
        var src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination);
        var at = Math.max(next, ctx.currentTime + 0.02); src.start(at); nodes.push(src);
        var gap = (c.para ? 0.42 : 0.2) * (typeof o.pause === "number" ? o.pause : 1);
        next = at + buf.duration + gap;
        if (!released && pcm) {
          pcm[i] = { samples: w, sampleRate: sr, gap: i < total - 1 ? gap : 0 };
          synthCount++;
          if (synthCount === total && !synthSettled) { synthSettled = true; synthRes(); }
        }
        if (!started) { started = true; emit("start", { latencyMs: performance.now() - t0 }); }
        emit("chunk", { index: i, total: total, text: c.text });
        src.onended = function () {
          if (stopped) return; finished++;
          if (finished === total) { if (self._current === pb) self._current = null; emit("end", {}); res(); }
        };
      }, function (err) {
        if (stopped || err.cancelled) return;
        rejectSynth(err);
        pb.stop(); emit("error", err); rej(err);
      });
    });
    return pb;
  };

  Voice.prototype.stop = function () { if (this._current) this._current.stop(); };
  Voice.prototype.dispose = function () {
    this.stop();
    if (this._lastPlayback && typeof this._lastPlayback._release === "function") this._lastPlayback._release();
    this._lastPlayback = null;
    try { this._worker.terminate(); } catch (e) {}
    if (this._ctx) { try { this._ctx.close(); } catch (e) {} this._ctx = null; }
  };

  var Sakhiya = {
    version: "0.1.0-preview",
    models: MODELS,
    base: HOME,
    chunkText: chunkText,
    wavBlob: wavBlob,
    /** Load a model. Options: model ("v3" | "v2b" | "micro-am2" | "nano" | "femto"), base (folder that holds the runtime and models/),
     *  modelUrl (override), onStatus(stage: "runtime" | "model"). Resolves a Voice. */
    load: function (opts) {
      opts = Object.assign({ model: "v2b", base: HOME, ort: ORT, v: "93" }, opts || {});
      if (!opts.modelUrl && !MODELS[opts.model]) return Promise.reject(new Error("Unknown model: " + opts.model));
      if (!/\/$/.test(opts.base)) opts.base += "/";
      if (typeof Worker === "undefined") return Promise.reject(new Error("Web Workers are not supported in this browser"));
      return new Voice(opts)._init(opts);
    },
    /** Fetch the runtime and a model into the HTTP / Cache Storage caches while the page is idle. */
    warm: function (model, base) {
      base = base || HOME; model = model || "v2b";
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
            caches.open(CACHE_NAME).then(function (c) {
              return c.match(u).then(function (hit) {
                if (hit) return;
                return fetch(u, { mode: "cors", priority: "low" }).then(function (r) {
                  if (!r || !r.ok) return;
                  return r.arrayBuffer().then(function (buf) {
                    var href = (typeof location !== "undefined" && location.href) ? location.href : "http://local/";
                    var parsed = new URL(u, href);
                    return c.keys().then(function (reqs) {
                      var dels = [];
                      for (var i = 0; i < reqs.length; i++) {
                        try {
                          var k = new URL(reqs[i].url, href);
                          if (k.pathname === parsed.pathname && k.search !== parsed.search) dels.push(c.delete(reqs[i]));
                        } catch (e) {}
                      }
                      return Promise.all(dels);
                    }).catch(function () {}).then(function () {
                      var ct = (r.headers && r.headers.get && r.headers.get("content-type")) || "application/octet-stream";
                      return c.put(u, new Response(buf, { headers: { "content-length": String(buf.byteLength), "content-type": ct } }));
                    }).catch(function () {});
                  });
                });
              });
            }).catch(function () {});
            return;
          }
          lowFetch(u);
        } catch (e) {}
      };
      var go = function () {
        var staticUrls = [ORT + "ort.wasm.min.js", ORT + "ort-wasm-simd-threaded.wasm", base + "data/frontend.json"];
        staticUrls.forEach(lowFetch);
        var modelBase = base + "models/" + model + "/";
        try {
          fetch(modelBase + "config.json", { cache: "no-cache" }).then(function (r) {
            if (!r || !r.ok) return null;
            return r.json();
          }).then(function (cfg) {
            if (!cfg) return;
            var weights;
            if (cfg.single_graph) {
              weights = [modelBase + "model.int8.onnx" + (cfg.model_rev ? "?r=" + cfg.model_rev : "")];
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
  window.Sakhiya = Sakhiya;
})();

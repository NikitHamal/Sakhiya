// Sakhiya GGUF v1 WebAssembly session adapter.
// Exposes the same run(feeds) interface as onnxruntime-web for SakhiyaVoca models.
"use strict";
(function (root) {
  let wasmPromise = null;
  let wasmCacheKey = null;

  function loadScript(url) {
    if (typeof importScripts === "function") {
      importScripts(url);
      return Promise.resolve();
    }
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = url;
      s.onload = resolve;
      s.onerror = () => reject(new Error("Failed to load " + url));
      document.head.appendChild(s);
    });
  }

  function appendVersion(url, version) {
    if (version === undefined || version === null || version === "") return url;
    const sep = url.includes("?") ? "&" : "?";
    return url + sep + "v=" + encodeURIComponent(String(version));
  }

  function resolveConfig(wasmBaseOrOpts, versionArg) {
    let wasmBase = null;
    let version = versionArg;
    if (wasmBaseOrOpts && typeof wasmBaseOrOpts === "object") {
      wasmBase = wasmBaseOrOpts.wasmBase || null;
      if (wasmBaseOrOpts.version !== undefined) version = wasmBaseOrOpts.version;
    } else if (typeof wasmBaseOrOpts === "string") {
      wasmBase = wasmBaseOrOpts;
    }
    if (version === undefined || version === null || version === "") {
      if (root.SAKHIYA_WASM_VERSION !== undefined && root.SAKHIYA_WASM_VERSION !== null && root.SAKHIYA_WASM_VERSION !== "") {
        version = root.SAKHIYA_WASM_VERSION;
      } else if (root.SAKHIYA_VERSION !== undefined && root.SAKHIYA_VERSION !== null && root.SAKHIYA_VERSION !== "") {
        version = root.SAKHIYA_VERSION;
      } else {
        version = "";
      }
    }
    const base = wasmBase || (root.SAKHIYA_BASE ? root.SAKHIYA_BASE + "wasm/" : "wasm/");
    return { base, version: String(version) };
  }

  async function getModule(wasmBaseOrOpts, versionArg) {
    const { base, version } = resolveConfig(wasmBaseOrOpts, versionArg);
    const key = base + "|" + version;
    if (!wasmPromise || wasmCacheKey !== key) {
      wasmCacheKey = key;
      wasmPromise = (async () => {
        if (typeof root.SakhiyaVocaWasm !== "function") {
          await loadScript(appendVersion(base + "sakhiya_voca_wasm.js", version));
        }
        return await root.SakhiyaVocaWasm({
          locateFile: (p) => appendVersion(base + p, version),
        });
      })().catch((err) => {
        wasmPromise = null;
        wasmCacheKey = null;
        throw err;
      });
    }
    return wasmPromise;
  }

  function toInt32(v) {
    const d = v && v.data ? v.data : v;
    if (d instanceof Int32Array) return d;
    const out = new Int32Array(d.length);
    for (let i = 0; i < d.length; i++) out[i] = Number(d[i]);
    return out;
  }

  function toFloat32(v, len, fill) {
    if (!v) return new Float32Array(len).fill(fill);
    const d = v.data ? v.data : v;
    return d instanceof Float32Array ? d : Float32Array.from(d);
  }

  function toScalar(v, def) {
    if (v === undefined || v === null) return def;
    const d = v.data ? v.data : v;
    return d && d.length !== undefined ? Number(d[0]) : Number(d);
  }

  function assertLengthMatch(name, arr, expected) {
    if (arr.length !== expected) {
      throw new RangeError(
        `GGUF feed "${name}" length (${arr.length}) must match tokens.length (${expected})`
      );
    }
  }

  function allocChecked(mod, byteLength, label) {
    const ptr = mod._malloc(byteLength);
    if (!ptr) {
      throw new Error(`WASM out of memory allocating ${byteLength} bytes for ${label}`);
    }
    return ptr;
  }

  async function createSession(bytes, wasmBaseOrOpts, versionArg) {
    const mod = await getModule(wasmBaseOrOpts, versionArg);
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    if (u8.length === 0) throw new RangeError("GGUF model buffer is empty");

    const ptr = allocChecked(mod, u8.length, "model buffer");
    let handle = 0;
    try {
      mod.HEAPU8.set(u8, ptr);
      handle = mod._sv_create_from_buffer(ptr, u8.length);
    } finally {
      mod._free(ptr);
    }
    if (!handle) throw new Error("Failed to parse GGUF model");

    return {
      _isGGUF: true,
      _handle: handle,
      inputNames: ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range", "dur_mult", "pitch_add", "energy_add"],
      get disposed() {
        return handle === 0;
      },
      dispose() {
        if (handle) {
          mod._sv_destroy(handle);
          handle = 0;
          this._handle = 0;
        }
      },
      async run(feeds) {
        if (!handle) throw new Error("GGUF session has been disposed");
        if (!feeds || !feeds.tokens) throw new RangeError('GGUF feed "tokens" is required');
        const tok = toInt32(feeds.tokens);
        const n = tok.length;
        if (n <= 0) throw new RangeError('GGUF feed "tokens" must be non-empty');

        const str = feeds.stress ? toInt32(feeds.stress) : new Int32Array(n);
        const dm = toFloat32(feeds.dur_mult, n, 1.0);
        const pa = toFloat32(feeds.pitch_add, n, 0.0);
        const ea = toFloat32(feeds.energy_add, n, 0.0);
        assertLengthMatch("stress", str, n);
        assertLengthMatch("dur_mult", dm, n);
        assertLengthMatch("pitch_add", pa, n);
        assertLengthMatch("energy_add", ea, n);

        const voice = toScalar(feeds.voice, mod._sv_get_default_voice(handle));
        const speed = toScalar(feeds.speed, 1.0);
        const pShift = toScalar(feeds.pitch_shift, 0.0);
        const pRange = toScalar(feeds.pitch_range, 1.0);

        const byteLen = n * 4;
        let pTok = 0, pStr = 0, pDm = 0, pPa = 0, pEa = 0;
        try {
          pTok = allocChecked(mod, byteLen, "tokens");
          pStr = allocChecked(mod, byteLen, "stress");
          pDm = allocChecked(mod, byteLen, "dur_mult");
          pPa = allocChecked(mod, byteLen, "pitch_add");
          pEa = allocChecked(mod, byteLen, "energy_add");

          mod.HEAP32.set(tok, pTok >> 2);
          mod.HEAP32.set(str, pStr >> 2);
          mod.HEAPF32.set(dm, pDm >> 2);
          mod.HEAPF32.set(pa, pPa >> 2);
          mod.HEAPF32.set(ea, pEa >> 2);

          const nSamp = mod._sv_synthesize(handle, pTok, pStr, n, voice, speed, pShift, pRange, pDm, pPa, pEa);
          if (nSamp < 0) throw new Error("GGUF synthesis failed");

          const aPtr = mod._sv_get_audio_ptr(handle);
          const audio = new Float32Array(nSamp);
          if (nSamp > 0 && aPtr) audio.set(mod.HEAPF32.subarray(aPtr >> 2, (aPtr >> 2) + nSamp));

          const dLen = mod._sv_get_durations_len(handle);
          const dPtr = mod._sv_get_durations_ptr(handle);
          const durations = new Int32Array(dLen);
          if (dLen > 0 && dPtr) durations.set(mod.HEAP32.subarray(dPtr >> 2, (dPtr >> 2) + dLen));

          return { audio: { data: audio }, durations: { data: durations } };
        } finally {
          if (pTok) mod._free(pTok);
          if (pStr) mod._free(pStr);
          if (pDm) mod._free(pDm);
          if (pPa) mod._free(pPa);
          if (pEa) mod._free(pEa);
        }
      },
    };
  }

  let layaWasmPromise = null;
  let layaWasmCacheKey = null;
  let layaGlueLoaded = false;

  // Smallest module that uses a relaxed-SIMD instruction: valid only where the browser supports them.
  const RELAXED_SIMD_PROBE = [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 15, 1, 13, 0,
    65, 1, 253, 15, 65, 2, 253, 15, 253, 128, 2, 11];

  function hasRelaxedSimd() {
    try {
      return typeof WebAssembly === "object" && WebAssembly.validate(new Uint8Array(RELAXED_SIMD_PROBE));
    } catch (_) {
      return false;
    }
  }

  function hasWasmThreads() {
    try {
      return Boolean(
        typeof root.document === "undefined" &&
        root.crossOriginIsolated &&
        typeof SharedArrayBuffer !== "undefined" &&
        typeof Atomics !== "undefined"
      );
    } catch (_) {
      return false;
    }
  }

  function resolveLayaThreads(wasmBaseOrOpts) {
    if (wasmBaseOrOpts && typeof wasmBaseOrOpts === "object" && Number.isInteger(wasmBaseOrOpts.threads) && wasmBaseOrOpts.threads >= 1) {
      return Math.min(4, wasmBaseOrOpts.threads);
    }
    const hc = (root.navigator && root.navigator.hardwareConcurrency) || 2;
    return Math.min(4, Math.max(1, hc));
  }

  async function startLayaModule(base, version, name) {
    const scriptUrl = appendVersion(base + name + ".js", version);
    await loadScript(scriptUrl);
    layaGlueLoaded = true;
    const opts = { locateFile: (p) => appendVersion(base + p, version) };
    if ((name.endsWith("_mt") || name.endsWith("_mt_relaxed")) && typeof importScripts === "function") {
      try {
        opts.mainScriptUrlOrBlob = root.location && root.location.href
          ? new URL(scriptUrl, root.location.href).href
          : scriptUrl;
      } catch (_) {
        opts.mainScriptUrlOrBlob = scriptUrl;
      }
    }
    return root.SakhiyaLayaWasm(opts);
  }

  async function getLayaModule(wasmBaseOrOpts, versionArg) {
    const { base, version } = resolveConfig(wasmBaseOrOpts, versionArg);
    const mtAllowed = !(wasmBaseOrOpts && typeof wasmBaseOrOpts === "object" && wasmBaseOrOpts.mt === false);
    const wantMt = mtAllowed && hasWasmThreads();
    const key = base + "|laya|" + (wantMt ? "mt|" : "st|") + version;
    if (!layaWasmPromise || layaWasmCacheKey !== key) {
      layaWasmCacheKey = key;
      layaWasmPromise = (async () => {
        if (typeof root.SakhiyaLayaWasm === "function" && !layaGlueLoaded) {
          // The page brought its own copy of the engine.
          return await root.SakhiyaLayaWasm({ locateFile: (p) => appendVersion(base + p, version) });
        }
        const relaxed = hasRelaxedSimd();
        if (wantMt) {
          if (relaxed) {
            try {
              const mtMod = await startLayaModule(base, version, "sakhiya_laya_wasm_mt_relaxed");
              mtMod._isMt = true;
              return mtMod;
            } catch (err) {
              console.warn("Multi-threaded relaxed-SIMD Laya engine unavailable, falling back to standard MT:", err && err.message ? err.message : err);
            }
          }
          try {
            const mtMod = await startLayaModule(base, version, "sakhiya_laya_wasm_mt");
            mtMod._isMt = true;
            return mtMod;
          } catch (err) {
            console.warn("Multi-threaded Laya engine unavailable, falling back to single-threaded:", err && err.message ? err.message : err);
          }
        }
        if (relaxed) {
          // Same engine built with fused multiply-add: about a third faster on the large voices.
          try {
            return await startLayaModule(base, version, "sakhiya_laya_wasm_relaxed");
          } catch (err) {
            console.warn("Relaxed-SIMD engine unavailable, using the standard one:", err && err.message ? err.message : err);
          }
        }
        return await startLayaModule(base, version, "sakhiya_laya_wasm");
      })().catch((err) => {
        layaWasmPromise = null;
        layaWasmCacheKey = null;
        throw err;
      });
    }
    return layaWasmPromise;
  }

  function preloadLaya(wasmBaseOrOpts, versionArg) {
    return getLayaModule(wasmBaseOrOpts, versionArg);
  }

  async function createLayaSession(bytes, wasmBaseOrOpts, versionArg) {
    const mod = await getLayaModule(wasmBaseOrOpts, versionArg);
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    if (u8.length === 0) throw new RangeError("Laya GGUF model buffer is empty");

    const ptr = allocChecked(mod, u8.length, "laya model buffer");
    let handle = 0;
    try {
      mod.HEAPU8.set(u8, ptr);
      handle = mod._sl_create_from_buffer(ptr, u8.length);
    } finally {
      mod._free(ptr);
    }
    if (!handle) throw new Error("Failed to parse Sakhiya Laya GGUF model");

    try {
      if (typeof mod._sl_set_threads === "function") {
        const threads = (mod._isMt || (wasmBaseOrOpts && typeof wasmBaseOrOpts === "object" && Number.isInteger(wasmBaseOrOpts.threads)))
          ? resolveLayaThreads(wasmBaseOrOpts)
          : 1;
        mod._sl_set_threads(handle, threads);
      }
    } catch (err) {
      try { mod._sl_destroy(handle); } catch (_) {}
      throw err;
    }

    return {
      _isGGUF: true,
      _isLayaGGUF: true,
      _handle: handle,
      getThreads() {
        return handle && typeof mod._sl_get_threads === "function" ? mod._sl_get_threads(handle) : 1;
      },
      get disposed() {
        return handle === 0;
      },
      dispose() {
        if (handle) {
          mod._sl_destroy(handle);
          handle = 0;
          this._handle = 0;
        }
      },
      getSampleRate() {
        return handle ? mod._sl_get_sample_rate(handle) : 24000;
      },
      getChannels() {
        return handle ? mod._sl_get_channels(handle) : 0;
      },
      synthesizeChunk(opts) {
        if (!handle) throw new Error("Laya GGUF session has been disposed");
        if (!opts || !opts.tokens) throw new RangeError('Laya GGUF "tokens" is required');
        const tok = toInt32(opts.tokens);
        const n = tok.length;
        if (n <= 0) throw new RangeError('Laya GGUF "tokens" must be non-empty');
        const str = opts.stress ? toInt32(opts.stress) : new Int32Array(n);
        assertLengthMatch("stress", str, n);

        const speed = Number.isFinite(opts.speed) ? opts.speed : 1.0;
        const pauseScale = Number.isFinite(opts.pauseScale) ? opts.pauseScale : 1.0;
        const pitchRange = Number.isFinite(opts.pitchRange) ? opts.pitchRange : 1.0;
        const pitchShift = Number.isFinite(opts.pitchShift) ? opts.pitchShift : 0.0;
        const seed = (opts.seed >>> 0) || 42;
        const hidFrom = Number.isInteger(opts.hidFrom) ? opts.hidFrom : -1;
        const hidTo = Number.isInteger(opts.hidTo) ? opts.hidTo : -1;
        const hidLeast = Number.isInteger(opts.hidLeast) ? opts.hidLeast : 0;

        const byteLen = n * 4;
        let pTok = 0, pStr = 0;
        try {
          pTok = allocChecked(mod, byteLen, "tokens");
          pStr = allocChecked(mod, byteLen, "stress");
          mod.HEAP32.set(tok, pTok >> 2);
          mod.HEAP32.set(str, pStr >> 2);

          const nSamp = mod._sl_synthesize_chunk(
            handle, pTok, pStr, n, speed, pauseScale, pitchRange, seed, hidFrom, hidTo, hidLeast, pitchShift
          );
          if (nSamp < 0) throw new Error("Laya GGUF synthesis failed");

          const aPtr = mod._sl_get_audio_ptr(handle);
          const wav = new Float32Array(nSamp);
          if (nSamp > 0 && aPtr) wav.set(mod.HEAPF32.subarray(aPtr >> 2, (aPtr >> 2) + nSamp));

          const dLen = mod._sl_get_durations_len(handle);
          const dPtr = mod._sl_get_durations_ptr(handle);
          const durations = new Int32Array(dLen);
          if (dLen > 0 && dPtr) durations.set(mod.HEAP32.subarray(dPtr >> 2, (dPtr >> 2) + dLen));

          const hLen = mod._sl_get_hiss_len(handle);
          const hPtr = mod._sl_get_hiss_ptr(handle);
          const hiss = new Uint8Array(hLen);
          if (hLen > 0 && hPtr) hiss.set(mod.HEAPU8.subarray(hPtr, hPtr + hLen));

          return { wav, durations, hiss };
        } finally {
          if (pTok) mod._free(pTok);
          if (pStr) mod._free(pStr);
        }
      },
      cancel() {
        if (handle && typeof mod._sl_cancel === "function") {
          mod._sl_cancel(handle);
        }
      },
      startStream(opts) {
        if (!handle) throw new Error("Laya GGUF session has been disposed");
        if (typeof mod._sl_stream_start !== "function") {
          throw new Error("Laya WASM module does not export _sl_stream_start");
        }
        if (!opts || !opts.tokens) throw new RangeError('Laya GGUF "tokens" is required');
        const tok = toInt32(opts.tokens);
        const n = tok.length;
        if (n <= 0) throw new RangeError('Laya GGUF "tokens" must be non-empty');
        const str = opts.stress ? toInt32(opts.stress) : new Int32Array(n);
        assertLengthMatch("stress", str, n);

        const speed = Number.isFinite(opts.speed) ? opts.speed : 1.0;
        const pauseScale = Number.isFinite(opts.pauseScale) ? opts.pauseScale : 1.0;
        const pitchRange = Number.isFinite(opts.pitchRange) ? opts.pitchRange : 1.0;
        const seed = (opts.seed >>> 0) || 42;
        const hidFrom = Number.isInteger(opts.hidFrom) ? opts.hidFrom : -1;
        const hidTo = Number.isInteger(opts.hidTo) ? opts.hidTo : -1;
        const hidLeast = Number.isInteger(opts.hidLeast) ? opts.hidLeast : 0;
        const raw = opts.raw ? 1 : 0;
        const clearSpeech = opts.clearSpeech ? 1 : 0;
        const pitchShift = Number.isFinite(opts.pitchShift) ? opts.pitchShift : 0.0;

        const byteLen = n * 4;
        let pTok = 0, pStr = 0;
        try {
          pTok = allocChecked(mod, byteLen, "tokens");
          pStr = allocChecked(mod, byteLen, "stress");
          mod.HEAP32.set(tok, pTok >> 2);
          mod.HEAP32.set(str, pStr >> 2);

          const totalSamples = mod._sl_stream_start(
            handle, pTok, pStr, n, speed, pauseScale, pitchRange, seed,
            hidFrom, hidTo, hidLeast, raw, clearSpeech, pitchShift
          );
          if (totalSamples < 0) throw new Error("Laya GGUF stream start failed");

          const dLen = mod._sl_get_durations_len(handle);
          const dPtr = mod._sl_get_durations_ptr(handle);
          const durations = new Int32Array(dLen);
          if (dLen > 0 && dPtr) durations.set(mod.HEAP32.subarray(dPtr >> 2, (dPtr >> 2) + dLen));

          const hLen = mod._sl_get_hiss_len(handle);
          const hPtr = mod._sl_get_hiss_ptr(handle);
          const hiss = new Uint8Array(hLen);
          if (hLen > 0 && hPtr) hiss.set(mod.HEAPU8.subarray(hPtr, hPtr + hLen));

          return { totalSamples, durations, hiss };
        } finally {
          if (pTok) mod._free(pTok);
          if (pStr) mod._free(pStr);
        }
      },
      readPcm16(maxSamples) {
        if (!handle) throw new Error("Laya GGUF session has been disposed");
        if (typeof mod._sl_stream_read_pcm16 !== "function") {
          throw new Error("Laya WASM module does not export _sl_stream_read_pcm16");
        }
        if (!mod.HEAP16) {
          throw new Error("Laya WASM module does not export HEAP16");
        }
        if (!Number.isInteger(maxSamples) || maxSamples <= 0) {
          throw new RangeError('Laya GGUF readPcm16 "maxSamples" must be a positive integer');
        }
        let pOut = 0;
        try {
          pOut = allocChecked(mod, maxSamples * 2, "readPcm16 output");
          const n = mod._sl_stream_read_pcm16(handle, pOut, maxSamples);
          if (n <= 0) return new Int16Array(0);
          const out = new Int16Array(n);
          out.set(mod.HEAP16.subarray(pOut >> 1, (pOut >> 1) + n));
          return out;
        } finally {
          if (pOut) mod._free(pOut);
        }
      },
      encode(opts) {
        if (!handle) throw new Error("Laya GGUF session has been disposed");
        if (!opts || !opts.tokens) throw new RangeError('Laya GGUF "tokens" is required');
        const tok = toInt32(opts.tokens);
        const n = tok.length;
        if (n <= 0) throw new RangeError('Laya GGUF "tokens" must be non-empty');
        const str = opts.stress ? toInt32(opts.stress) : new Int32Array(n);
        assertLengthMatch("stress", str, n);
        const byteLen = n * 4;
        let pTok = 0, pStr = 0;
        try {
          pTok = allocChecked(mod, byteLen, "tokens");
          pStr = allocChecked(mod, byteLen, "stress");
          mod.HEAP32.set(tok, pTok >> 2);
          mod.HEAP32.set(str, pStr >> 2);
          const ret = mod._sl_encode(handle, pTok, pStr, n);
          if (ret < 0) throw new Error("Laya GGUF encode failed");
          const C = mod._sl_get_channels(handle);
          const hPtr = mod._sl_get_hidden_ptr(handle);
          const dPtr = mod._sl_get_dur_log_ptr(handle);
          const pPtr = mod._sl_get_pause_logit_ptr(handle);
          const hidden = new Float32Array(n * C);
          hidden.set(mod.HEAPF32.subarray(hPtr >> 2, (hPtr >> 2) + n * C));
          const dur_log = new Float32Array(n);
          dur_log.set(mod.HEAPF32.subarray(dPtr >> 2, (dPtr >> 2) + n));
          const pause_logit = new Float32Array(n);
          pause_logit.set(mod.HEAPF32.subarray(pPtr >> 2, (pPtr >> 2) + n));
          return { hidden, dur_log, pause_logit, channels: C };
        } finally {
          if (pTok) mod._free(pTok);
          if (pStr) mod._free(pStr);
        }
      },
      decode(opts) {
        if (!handle) throw new Error("Laya GGUF session has been disposed");
        if (!opts || !opts.expandedHidden || !opts.frameFeat || !opts.vowelMask) {
          throw new RangeError('Laya GGUF decode requires expandedHidden, frameFeat, and vowelMask');
        }
        const C = mod._sl_get_channels(handle);
        const vm = toFloat32(opts.vowelMask, 0, 0);
        const T = vm.length;
        if (T <= 0) throw new RangeError('Laya GGUF decode "vowelMask" must be non-empty');
        const eh = toFloat32(opts.expandedHidden, T * C, 0);
        const ff = toFloat32(opts.frameFeat, T * 3, 0);
        assertLengthMatch("expandedHidden", eh, T * C);
        assertLengthMatch("frameFeat", ff, T * 3);
        const pr = Number.isFinite(opts.pitchRange) ? opts.pitchRange : 1.0;
        const ps = Number.isFinite(opts.pitchShift) ? opts.pitchShift : 0.0;
        let pEh = 0, pFf = 0, pVm = 0;
        try {
          pEh = allocChecked(mod, eh.length * 4, "expandedHidden");
          pFf = allocChecked(mod, ff.length * 4, "frameFeat");
          pVm = allocChecked(mod, vm.length * 4, "vowelMask");
          mod.HEAPF32.set(eh, pEh >> 2);
          mod.HEAPF32.set(ff, pFf >> 2);
          mod.HEAPF32.set(vm, pVm >> 2);
          const ret = mod._sl_decode(handle, pEh, pFf, pVm, T, pr, ps);
          if (ret < 0) throw new Error("Laya GGUF decode failed");
          const hw = mod._sl_get_hw(handle), nw = mod._sl_get_nw(handle);
          const hOut = new Float32Array(T * hw);
          hOut.set(mod.HEAPF32.subarray(mod._sl_get_h_ptr(handle) >> 2, (mod._sl_get_h_ptr(handle) >> 2) + T * hw));
          const nOut = new Float32Array(T * nw);
          nOut.set(mod.HEAPF32.subarray(mod._sl_get_n_ptr(handle) >> 2, (mod._sl_get_n_ptr(handle) >> 2) + T * nw));
          const f0Out = new Float32Array(T);
          f0Out.set(mod.HEAPF32.subarray(mod._sl_get_f0_ptr(handle) >> 2, (mod._sl_get_f0_ptr(handle) >> 2) + T));
          const vOut = new Float32Array(T);
          vOut.set(mod.HEAPF32.subarray(mod._sl_get_voiced_ptr(handle) >> 2, (mod._sl_get_voiced_ptr(handle) >> 2) + T));
          return { h_coeffs: hOut, n_coeffs: nOut, f0_hz: f0Out, voiced_f: vOut, hw, nw };
        } finally {
          if (pEh) mod._free(pEh);
          if (pFf) mod._free(pFf);
          if (pVm) mod._free(pVm);
        }
      },
      masterAudio(wav, opts = {}) {
        if (!handle) throw new Error("Laya GGUF session has been disposed");
        if (!(wav instanceof Float32Array)) {
          throw new RangeError('Laya GGUF masterAudio "wav" must be a Float32Array');
        }
        if (typeof mod._sl_master_audio !== "function") {
          throw new Error("Laya WASM module does not export _sl_master_audio");
        }
        const sr = opts && opts.sampleRate !== undefined ? opts.sampleRate : mod._sl_get_sample_rate(handle);
        if (!Number.isInteger(sr) || sr <= 0) {
          throw new RangeError('Laya GGUF masterAudio "sampleRate" must be a positive integer');
        }
        let flatHiss = null;
        let nHissRanges = 0;
        if (opts && opts.hisses !== undefined && opts.hisses !== null) {
          const h = opts.hisses;
          if (h instanceof Int32Array) {
            if ((h.length & 1) !== 0) {
              throw new RangeError('Laya GGUF masterAudio "hisses" Int32Array must have even length');
            }
            flatHiss = h;
            nHissRanges = h.length >> 1;
          } else if (Array.isArray(h)) {
            nHissRanges = h.length;
            if (nHissRanges > 0) {
              flatHiss = new Int32Array(nHissRanges * 2);
              for (let i = 0; i < nHissRanges; i++) {
                const pair = h[i];
                if (!pair || pair.length !== 2 || !Number.isFinite(pair[0]) || !Number.isFinite(pair[1])) {
                  throw new RangeError('Laya GGUF masterAudio "hisses" entries must be [start, end] finite numbers');
                }
                flatHiss[i * 2] = Math.trunc(pair[0]);
                flatHiss[i * 2 + 1] = Math.trunc(pair[1]);
              }
            }
          } else {
            throw new RangeError('Laya GGUF masterAudio "hisses" must be an array of [start, end] pairs or Int32Array');
          }
        }
        const n = wav.length;
        if (n === 0) return wav;

        const doLevel = opts && opts.level ? 1 : 0;
        const doCleanFloor = opts && opts.cleanFloor ? 1 : 0;
        const doRoomTone = opts && opts.roomTone ? 1 : 0;
        const isLong = opts && opts.isLong ? 1 : 0;
        const doClearSpeech = opts && opts.clearSpeech ? 1 : 0;
        const doDeess = opts && opts.deess ? 1 : 0;

        let pWav = 0, pHiss = 0;
        try {
          pWav = allocChecked(mod, n * 4, "masterAudio wav");
          if (nHissRanges > 0) {
            pHiss = allocChecked(mod, flatHiss.length * 4, "masterAudio hisses");
          }
          mod.HEAPF32.set(wav, pWav >> 2);
          if (pHiss) {
            mod.HEAP32.set(flatHiss, pHiss >> 2);
          }
          const rc = mod._sl_master_audio.length >= 11
            ? mod._sl_master_audio(
                pWav, n, sr, pHiss, nHissRanges,
                doLevel, doCleanFloor, doRoomTone, isLong, doClearSpeech, doDeess
              )
            : mod._sl_master_audio(
                pWav, n, sr, pHiss, nHissRanges,
                doLevel, doCleanFloor, doRoomTone, isLong, doClearSpeech
              );
          if (rc !== 0) throw new Error("Laya GGUF masterAudio failed");
          wav.set(mod.HEAPF32.subarray(pWav >> 2, (pWav >> 2) + n));
          return wav;
        } finally {
          if (pWav) mod._free(pWav);
          if (pHiss) mod._free(pHiss);
        }
      },
    };
  }

  function preload(wasmBaseOrOpts, versionArg) {
    return getModule(wasmBaseOrOpts, versionArg);
  }

  root.SakhiyaGGUF = { createSession, getModule, preload, createLayaSession, getLayaModule, preloadLaya, hasRelaxedSimd, hasWasmThreads };
})(typeof self !== "undefined" ? self : globalThis);

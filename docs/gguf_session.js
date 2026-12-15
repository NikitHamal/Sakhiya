// Sakhiya GGUF v1 WebAssembly session adapter.
// Exposes the same run(feeds) interface as onnxruntime-web for SakhiyaVoca models.
"use strict";
(function (root) {
  let wasmPromise = null;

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

  async function getModule(wasmBase) {
    if (!wasmPromise) {
      wasmPromise = (async () => {
        const base = wasmBase || (root.SAKHIYA_BASE ? root.SAKHIYA_BASE + "wasm/" : "wasm/");
        if (typeof root.SakhiyaVocaWasm !== "function") {
          await loadScript(base + "sakhiya_voca_wasm.js");
        }
        return await root.SakhiyaVocaWasm({
          locateFile: (p) => base + p,
        });
      })().catch((err) => {
        wasmPromise = null;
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

  async function createSession(bytes, wasmBase) {
    const mod = await getModule(wasmBase);
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const ptr = mod._malloc(u8.length);
    mod.HEAPU8.set(u8, ptr);
    const ok = mod._sv_init_from_buffer(ptr, u8.length);
    mod._free(ptr);
    if (!ok) throw new Error("Failed to parse GGUF model");

    return {
      _isGGUF: true,
      inputNames: ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range", "dur_mult", "pitch_add", "energy_add"],
      async run(feeds) {
        const tok = toInt32(feeds.tokens);
        const n = tok.length;
        const str = feeds.stress ? toInt32(feeds.stress) : new Int32Array(n);
        const dm = toFloat32(feeds.dur_mult, n, 1.0);
        const pa = toFloat32(feeds.pitch_add, n, 0.0);
        const ea = toFloat32(feeds.energy_add, n, 0.0);
        const voice = toScalar(feeds.voice, mod._sv_get_default_voice());
        const speed = toScalar(feeds.speed, 1.0);
        const pShift = toScalar(feeds.pitch_shift, 0.0);
        const pRange = toScalar(feeds.pitch_range, 1.0);

        const pTok = mod._malloc(n * 4);
        const pStr = mod._malloc(n * 4);
        const pDm = mod._malloc(n * 4);
        const pPa = mod._malloc(n * 4);
        const pEa = mod._malloc(n * 4);
        try {
          mod.HEAP32.set(tok, pTok >> 2);
          mod.HEAP32.set(str, pStr >> 2);
          mod.HEAPF32.set(dm, pDm >> 2);
          mod.HEAPF32.set(pa, pPa >> 2);
          mod.HEAPF32.set(ea, pEa >> 2);

          const nSamp = mod._sv_synthesize(pTok, pStr, n, voice, speed, pShift, pRange, pDm, pPa, pEa);
          if (nSamp < 0) throw new Error("GGUF synthesis failed");

          const aPtr = mod._sv_get_audio_ptr();
          const audio = new Float32Array(nSamp);
          audio.set(mod.HEAPF32.subarray(aPtr >> 2, (aPtr >> 2) + nSamp));

          const dLen = mod._sv_get_durations_len();
          const dPtr = mod._sv_get_durations_ptr();
          const durations = new Int32Array(dLen);
          if (dLen > 0 && dPtr) durations.set(mod.HEAP32.subarray(dPtr >> 2, (dPtr >> 2) + dLen));

          return { audio: { data: audio }, durations: { data: durations } };
        } finally {
          mod._free(pTok);
          mod._free(pStr);
          mod._free(pDm);
          mod._free(pPa);
          mod._free(pEa);
        }
      },
    };
  }

  function preload(wasmBase) {
    return getModule(wasmBase);
  }

  root.SakhiyaGGUF = { createSession, preload };
})(typeof self !== "undefined" ? self : globalThis);

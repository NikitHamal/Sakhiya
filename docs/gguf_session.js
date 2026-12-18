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

  function preload(wasmBaseOrOpts, versionArg) {
    return getModule(wasmBaseOrOpts, versionArg);
  }

  root.SakhiyaGGUF = { createSession, getModule, preload };
})(typeof self !== "undefined" ? self : globalThis);

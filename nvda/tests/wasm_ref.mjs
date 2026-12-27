#!/usr/bin/env node
/**
 * Golden reference harness for nvda/tests/test_engine.py.
 * Runs docs/wasm/sakhiya_laya_wasm.wasm against a GGUF v3 model and writes:
 *   - out_dir/meta.json  ({ dur, hw, nw, T, samples })
 *   - out_dir/h.f32      (Float32Array, T * hw)
 *   - out_dir/n.f32      (Float32Array, T * nw)
 *   - out_dir/f0.f32     (Float32Array, T)
 *   - out_dir/wav.f32    (Float32Array, raw vocoder waveform from sl_synthesize_chunk)
 *
 * Usage: node wasm_ref.mjs <model.q8_0.gguf> <config.json> <in.json> <out_dir>
 */
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "..", "docs");

const [ggufPath, configPath, inPath, outDir] = process.argv.slice(2);
if (!ggufPath || !configPath || !inPath || !outDir) {
  console.error("Usage: node wasm_ref.mjs <model.q8_0.gguf> <config.json> <in.json> <out_dir>");
  process.exit(2);
}

const GGUF_SESSION_SRC = fs.readFileSync(path.join(DOCS, "gguf_session.js"), "utf-8");
const WASM_JS_SRC = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm.js"), "utf-8");
const WASM_BIN = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm.wasm"));

const factory = new Function("require", "__dirname", "__filename", WASM_JS_SRC + "\nreturn SakhiyaLayaWasm;")(
  require,
  path.join(DOCS, "wasm"),
  path.join(DOCS, "wasm", "sakhiya_laya_wasm.js")
);

const sb = {
  window: null,
  self: null,
  globalThis: null,
  console,
  Uint8Array,
  Int32Array,
  Float32Array,
  BigInt,
  BigInt64Array,
  RangeError,
  Error,
  Math,
  JSON,
  Map,
  Set,
  Array,
  Object,
  Number,
  String,
  Boolean,
  Promise,
  Date,
  performance: { now: () => Date.now() },
  encodeURIComponent,
  setTimeout,
  clearTimeout,
  SakhiyaLayaWasm: () => factory({ wasmBinary: WASM_BIN }),
};
sb.window = sb;
sb.self = sb;
sb.globalThis = sb;
vm.createContext(sb);
vm.runInContext(GGUF_SESSION_SRC, sb, { filename: "gguf_session.js" });

const cfg = JSON.parse(fs.readFileSync(configPath, "utf-8"));
const req = JSON.parse(fs.readFileSync(inPath, "utf-8"));
const ggufBytes = fs.readFileSync(ggufPath);

const sess = await sb.SakhiyaGGUF.createLayaSession(ggufBytes);
try {
  const tokens = Int32Array.from(req.ids);
  const stress = Int32Array.from(req.stress);
  const seed = req.seed ?? 42;
  const speed = req.speed ?? 1.0;
  const pitchRange = req.pitchRange ?? 1.0;
  const pauseScale = req.pauseScale ?? 1.0;

  const chunk = sess.synthesizeChunk({ tokens, stress, speed, pitchRange, pauseScale, seed });
  const dur = Array.from(chunk.durations);
  const T = dur.reduce((a, b) => a + b, 0);

  const enc = sess.encode({ tokens, stress });
  const C = sess.getChannels();
  const vowelSet = new Set(cfg.vowel_ids || []);
  const expandedHidden = new Float32Array(T * C);
  const frameFeat = new Float32Array(T * 3);
  const vowelMask = new Float32Array(T);

  let pos = 0;
  for (let i = 0; i < tokens.length; i++) {
    const d = dur[i];
    if (d <= 0) continue;
    const logd = Math.log1p(d) / 4.0;
    const isV = vowelSet.has(tokens[i]) ? 1.0 : 0.0;
    const srcOff = i * C;
    for (let o = 0; o < d; o++, pos++) {
      const rel = (o + 0.5) / d;
      expandedHidden.set(enc.hidden.subarray(srcOff, srcOff + C), pos * C);
      frameFeat[pos * 3] = rel;
      frameFeat[pos * 3 + 1] = 1.0 - rel;
      frameFeat[pos * 3 + 2] = logd;
      vowelMask[pos] = isV;
    }
  }

  const dec = sess.decode({ expandedHidden, frameFeat, vowelMask, pitchRange });
  const hw = dec.hw;
  const nw = dec.nw;

  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, "meta.json"), JSON.stringify({ dur, hw, nw, T, samples: chunk.wav.length }));
  fs.writeFileSync(path.join(outDir, "h.f32"), Buffer.from(dec.h_coeffs.buffer, dec.h_coeffs.byteOffset, dec.h_coeffs.byteLength));
  fs.writeFileSync(path.join(outDir, "n.f32"), Buffer.from(dec.n_coeffs.buffer, dec.n_coeffs.byteOffset, dec.n_coeffs.byteLength));
  fs.writeFileSync(path.join(outDir, "f0.f32"), Buffer.from(dec.f0_hz.buffer, dec.f0_hz.byteOffset, dec.f0_hz.byteLength));
  fs.writeFileSync(path.join(outDir, "wav.f32"), Buffer.from(chunk.wav.buffer, chunk.wav.byteOffset, chunk.wav.byteLength));
} finally {
  sess.dispose();
}

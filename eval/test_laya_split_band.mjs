#!/usr/bin/env node
/**
 * Regression tests for Sakhiya LayaSF split-band runtime parity & legacy fallback.
 *
 * Verifies:
 *   1. Voiceless & pause frames (mvf_hz <= 10) have ZERO harmonic pulse leakage
 *      (varying F0 produces bit-identical output on voiceless/pause frames).
 *   2. Split-band mode mixes broadband noise above mvf_hz and preserves harmonics below mvf_hz.
 *   3. Legacy fallback mode (no mvfHz) works cleanly with dual-limit synthesis.
 *   4. Split-band synthesis stays well within real-time CPU bounds (RTF < 0.25).
 *   5. frame_mvf_and_vowel logic matches Python for sound_kind / sound_kinds + voiced_f.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

function loadLayaSF() {
  const code = fs.readFileSync(path.join(repoRoot, "docs", "laya_sf.js"), "utf8");
  const sandbox = { Math, Float32Array, Float64Array, Uint16Array, Uint8Array, Int32Array };
  sandbox.self = sandbox;
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  vm.runInNewContext(code, sandbox, { filename: "laya_sf.js" });
  return sandbox.LayaSF;
}

const LayaSF = loadLayaSF();

function makeBaseCfg(overrides = {}) {
  return {
    sample_rate: 24000,
    hop: 256,
    synth_fft: 512,
    synth_hop: 128,
    noise_fft: 256,
    noise_hop: 64,
    cep_causal: 80,
    cep_anti: 16,
    noise_cep: 32,
    harmonic_limit: 0.47,
    phase_noise: 0.0,
    f0_min: 50.0,
    f0_max: 600.0,
    adaptive_lifter: 0.65,
    noise_sib_taper: true,
    gain_smooth: true,
    noise_cap_db: -28.0,
    sharpen: 1.0,
    sharpen_from: 8,
    sharpen_to: 44,
    noise_scale: 1.0,
    open_limit: 10500.0,
    consonant_limit: 5500.0,
    jitter: 0.0,
    shimmer: 0.0,
    breath_depth: 0.0,
    breath_kappa: 1.8,
    ...overrides,
  };
}

function makeCoeffs(frames, hGain = -2.0, nGain = -10.0) {
  const hStride = 80 + 16 + 2; // 98
  const nStride = 32 + 4;      // 36
  const h = new Float32Array(frames * hStride);
  const n = new Float32Array(frames * nStride);
  for (let f = 0; f < frames; f++) {
    h[f * hStride + 96] = hGain;
    h[f * hStride + 97] = hGain;
    for (let s = 0; s < 4; s++) n[f * nStride + 32 + s] = nGain;
  }
  return { h, n };
}

function rms(arr, start, end) {
  let sum = 0;
  for (let i = start; i < end; i++) sum += arr[i] * arr[i];
  return Math.sqrt(sum / Math.max(1, end - start));
}

// 1. Zero harmonic pulse leakage on voiceless & pause frames (mvf <= 10 Hz)
{
  const frames = 60;
  const { h, n } = makeCoeffs(frames, -2.5, -14.0);
  const f0A = new Float32Array(frames).fill(180.0);
  const f0B = new Float32Array(frames).fill(310.0);
  const vmMask = new Float32Array(frames);
  const mvf = new Float32Array(frames); // all 0.0 -> voiceless/pause

  const cfg = makeBaseCfg({ split_band: true });
  const wavA = LayaSF.synthesize(h, n, f0A, frames, 0, 0, cfg, 123, vmMask, mvf);
  const wavB = LayaSF.synthesize(h, n, f0B, frames, 0, 0, cfg, 123, vmMask, mvf);

  // Interior samples (away from any edge) must be completely independent of F0
  // because pulses are zeroed (keep=0) when mvf <= 10.0.
  let maxDiff = 0;
  for (let i = 1024; i < wavA.length - 1024; i++) {
    const d = Math.abs(wavA[i] - wavB[i]);
    if (d > maxDiff) maxDiff = d;
  }
  assert.equal(maxDiff, 0, `Expected zero harmonic pulse leakage on voiceless frames, got maxDiff=${maxDiff}`);
  assert.ok(rms(wavA, 1024, wavA.length - 1024) > 1e-4, "Voiceless frames should still produce filtered broadband noise");
  console.log("PASS [1/6]: Zero harmonic pulse leakage on voiceless & pause frames (maxDiff=0)");
}

// 2. Mixed utterance: pause -> vowel -> voiceless fricative -> voiced stop -> pause
{
  const frames = 100;
  const { h, n } = makeCoeffs(frames, -2.5, -14.0);
  const f0A = new Float32Array(frames).fill(190.0);
  const f0B = new Float32Array(frames).fill(320.0);
  const vmMask = new Float32Array(frames);
  const mvf = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    if (f < 15 || f >= 85) {
      mvf[f] = 0.0; // pause
    } else if (f < 40) {
      mvf[f] = 10500.0; // vowel
      vmMask[f] = 1.0;
    } else if (f < 65) {
      mvf[f] = 0.0; // voiceless fricative
    } else {
      mvf[f] = 5500.0; // voiced consonant
    }
  }
  // Works even when cfg.split_band is omitted (auto-enabled by mvfHz)
  const cfg = makeBaseCfg();
  const wavA = LayaSF.synthesize(h, n, f0A, frames, 0, 0, cfg, 42, vmMask, mvf);
  const wavB = LayaSF.synthesize(h, n, f0B, frames, 0, 0, cfg, 42, vmMask, mvf);

  // Voiced vowel interior [20..35] MUST depend strongly on F0
  let vowelDiff = 0;
  for (let i = 20 * 256; i < 35 * 256; i++) vowelDiff += Math.abs(wavA[i] - wavB[i]);
  assert.ok(vowelDiff / (15 * 256) > 1e-2, "Voiced vowel frames must contain harmonic pulses");

  // Voiceless fricative interior [45..60] MUST have zero F0 dependence
  let fricMaxDiff = 0;
  for (let i = 45 * 256; i < 60 * 256; i++) {
    const d = Math.abs(wavA[i] - wavB[i]);
    if (d > fricMaxDiff) fricMaxDiff = d;
  }
  assert.equal(fricMaxDiff, 0, `Expected zero harmonic leakage in voiceless interior, got ${fricMaxDiff}`);
  console.log("PASS [2/6]: Mixed pause/vowel/voiceless/voiced-consonant split-band gating");
}

// 3. Legacy fallback mode (no mvfHz, no split_band, dual-limit path)
{
  const frames = 40;
  const { h, n } = makeCoeffs(frames, -2.5, -10.0);
  const f0 = new Float32Array(frames).fill(200.0);
  const vmMask = new Float32Array(frames);
  for (let f = 10; f < 30; f++) vmMask[f] = 1.0;
  const legacyCfg = makeBaseCfg({ open_limit: 5500.0, consonant_limit: 2600.0 });
  const wav = LayaSF.synthesize(h, n, f0, frames, 4, 4, legacyCfg, 42, vmMask);
  assert.equal(wav.length, frames * 256);
  for (let i = 0; i < wav.length; i++) assert.ok(Number.isFinite(wav[i]), "Non-finite sample in legacy mode");
  assert.ok(rms(wav, 10 * 256, 30 * 256) > 1e-3, "Legacy mode should produce audible output");
  console.log("PASS [3/6]: Legacy fallback without mvfHz / sound_kind");
}

// 4. Real-time CPU latency check for 2 seconds of audio (188 frames @ 24 kHz)
{
  const frames = 188; // ~2.005 s
  const { h, n } = makeCoeffs(frames, -2.5, -10.0);
  const f0 = new Float32Array(frames).fill(210.0);
  const vmMask = new Float32Array(frames);
  const mvf = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    if (f % 3 === 0) { mvf[f] = 0.0; }
    else if (f % 3 === 1) { mvf[f] = 10500.0; vmMask[f] = 1.0; }
    else { mvf[f] = 5500.0; }
  }
  const cfg = makeBaseCfg({ split_band: true });
  // Warm up JIT
  LayaSF.synthesize(h, n, f0, frames, 4, 4, cfg, 42, vmMask, mvf);
  const t0 = performance.now();
  const wav = LayaSF.synthesize(h, n, f0, frames, 4, 4, cfg, 42, vmMask, mvf);
  const ms = performance.now() - t0;
  const durSec = wav.length / 24000;
  const rtf = (ms / 1000) / durSec;
  assert.ok(rtf < 0.25, `Split-band synthesis RTF too slow: ${rtf.toFixed(4)} (${ms.toFixed(1)} ms for ${durSec.toFixed(2)}s)`);
  console.log(`PASS [4/6]: Split-band CPU latency RTF=${rtf.toFixed(4)} (${ms.toFixed(1)} ms for ${durSec.toFixed(2)}s audio)`);
}

// 5. Verify docs/tts.js supports sound_kind, sound_kinds, and voiced_f gating
{
  const ttsSrc = fs.readFileSync(path.join(repoRoot, "docs", "tts.js"), "utf8");
  assert.ok(ttsSrc.includes("Array.isArray(c.sound_kind)"), "docs/tts.js must read c.sound_kind");
  assert.ok(ttsSrc.includes("Array.isArray(c.sound_kinds)"), "docs/tts.js must keep backward compat with c.sound_kinds");
  assert.ok(ttsSrc.includes("decOut.voiced_f"), "docs/tts.js must read optional decOut.voiced_f");
  console.log("PASS [5/6]: docs/tts.js wires sound_kind, sound_kinds, and optional decOut.voiced_f");
}

// 6. Hisses (s, sh, ch) carry no voice and are not turned up against the vowel beside them (छ, छु)
{
  const frames = 40, { h, n } = makeCoeffs(frames, -2.5, -10.0), hiss = new Uint8Array(frames).fill(1, 5, 20);
  const say = (hz, mask) => LayaSF.synthesize(h, n, new Float32Array(frames).fill(hz), frames, 0, 0, makeBaseCfg({ f0_max: 1100 }), 42, new Float32Array(frames), null, mask);
  const same = (a, b) => { for (let i = 9 * 256; i < 16 * 256; i++) if (Math.abs(a[i] - b[i]) > 1e-6) return false; return true; };
  assert.ok(same(say(150, hiss), say(260, hiss)), "The pitch must not be heard inside a hiss");
  assert.ok(!same(say(150), say(260)), "Without the mask the pitch is there");

  const src = fs.readFileSync(path.join(repoRoot, "docs", "tts.js"), "utf8");
  const from = src.indexOf("  _levelSpeech("), body = src.slice(from, src.indexOf("\n  }\n", from) + 4);
  const level = vm.runInNewContext(`({${body}})`, { Math, Float32Array, Float64Array, Uint8Array, Uint32Array, Infinity });
  const make = () => Float32Array.from({ length: 14400 }, (_, i) => (i < 3600 ? 0.05 : 0.6) * Math.sin(i * (i < 3600 ? 1.9 : 0.06)));
  const up = hisses => { const x = make(); level._levelSpeech(x, 24000, hisses); return 20 * Math.log10((rms(x, 600, 3000) / rms(x, 6000, 12000)) / (rms(make(), 600, 3000) / rms(make(), 6000, 12000))); };
  assert.ok(up([]) > 3, "A quiet hiss is turned up when it is not marked");
  assert.ok(Math.abs(up([[0, 3600]])) < 1, "A marked hiss keeps its balance with the vowel");
  assert.ok(src.includes("this._levelSpeech(wav, sr, hisses)") && src.includes("vm, mvf, hiss"), "docs/tts.js must mark the hisses");
  console.log("PASS [6/6]: hisses have no pitch and keep their level");
}

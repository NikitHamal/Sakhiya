#!/usr/bin/env node
/**
 * Unit tests for Sakhiya audio_contract, opt-in eval_clean mode, and 24 kHz -> 16 kHz audio bridge.
 * Verifies:
 *   1. Deterministic 24 kHz -> 16 kHz resampling preserves duration and fundamental frequency.
 *   2. Production mastering (eval_clean=false) applies 0.89 peak norm, 0.085 RMS leveling, and -62 dB room tone.
 *   3. Opt-in eval_clean=true bypasses room tone, RMS leveling, and peak norm, leaving silent regions clean zero.
 *   4. Amplitude contracts for both conformer-ctc and w2v-ctc stay within [-1, 1].
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import { resample24kTo16k, prepareForAsr } from "./audio_bridge.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");

// 1. Test deterministic resampling on a 1 kHz sine wave at 24 kHz
const sr24 = 24000;
const n24 = 24000; // 1.0 s
const sine24 = new Float32Array(n24);
for (let i = 0; i < n24; i++) sine24[i] = 0.5 * Math.sin((2 * Math.PI * 1000 * i) / sr24);

const resA = resample24kTo16k(sine24);
const resB = resample24kTo16k(sine24);
assert.equal(resA.length, 16000, "24k -> 16k should produce 16000 samples for 1s");
assert.deepEqual(resA, resB, "Resampler must be 100% deterministic");

// Check amplitude and zero-crossing frequency (~1000 Hz => ~2000 zero crossings/sec)
let zc = 0;
let maxAbs = 0;
for (let i = 1; i < resA.length; i++) {
  if ((resA[i - 1] <= 0 && resA[i] > 0) || (resA[i - 1] >= 0 && resA[i] < 0)) zc++;
  maxAbs = Math.max(maxAbs, Math.abs(resA[i]));
}
assert.ok(Math.abs(zc - 2000) <= 4, `Expected ~2000 zero crossings for 1 kHz tone, got ${zc}`);
assert.ok(Math.abs(maxAbs - 0.5) < 0.02, `Expected peak ~0.5, got ${maxAbs}`);

// 2. Test prepareForAsr for both ASR frontends
for (const fe of ["conformer-ctc", "w2v-ctc"]) {
  const prep = prepareForAsr(sine24, { srcRate: 24000, targetFrontend: fe });
  assert.equal(prep.sr, 16000);
  assert.equal(prep.wav.length, 16000);
  assert.ok(prep.stats.peak <= 1.0 && prep.stats.peak > 0.45);
}

// 3. Test Sakhiya/docs/prosody.js sayLong in production vs eval_clean mode
const sandbox = { window: { SK: {} }, console, Float32Array, Math, BigInt };
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(DOCS, "prosody.js"), "utf-8"), sandbox);
const SK = sandbox.window.SK;

// Mock TTS producing a deterministic 0.25-amplitude burst at 24 kHz
const mockTts = {
  cfg: { sample_rate: 24000 },
  async say(_s, _opt) {
    const w = new Float32Array(12000);
    for (let i = 1000; i < 11000; i++) w[i] = 0.25 * Math.sin((2 * Math.PI * 440 * i) / 24000);
    return { wav: w, sr: 24000 };
  },
};

const prod1 = await SK.sayLong(mockTts, "नमस्ते। म सखिया हुँ।", {});
const prod2 = await SK.sayLong(mockTts, "नमस्ते। म सखिया हुँ।", { eval_clean: false });
const clean = await SK.sayLong(mockTts, "नमस्ते। म सखिया हुँ।", { eval_clean: true });

// Production mode deterministic & exact peak 0.89 + non-zero room tone in leading silence
assert.deepEqual(prod1.wav, prod2.wav, "eval_clean=false must match omitted eval_clean bit-for-bit");
let prodPeak = 0;
for (let i = 0; i < prod1.wav.length; i++) prodPeak = Math.max(prodPeak, Math.abs(prod1.wav[i]));
assert.ok(Math.abs(prodPeak - 0.89) < 1e-4, `Production peak should be 0.89, got ${prodPeak}`);
assert.equal(prod1.audio_contract.eval_clean, false);
assert.equal(prod1.audio_contract.room_tone_db, -62);

// Leading 1000 samples in production have room tone > 0; in eval_clean they are exact 0
let prodLeadEnergy = 0, cleanLeadEnergy = 0;
for (let i = 0; i < 1000; i++) {
  prodLeadEnergy += Math.abs(prod1.wav[i]);
  cleanLeadEnergy += Math.abs(clean.wav[i]);
}
assert.ok(prodLeadEnergy > 0, "Production mode must preserve -62 dB room tone");
assert.equal(cleanLeadEnergy, 0, "eval_clean mode must bypass room tone injection");

let cleanPeak = 0;
for (let i = 0; i < clean.wav.length; i++) cleanPeak = Math.max(cleanPeak, Math.abs(clean.wav[i]));
assert.ok(Math.abs(cleanPeak - 0.25) < 1e-4, `eval_clean should bypass 0.89 peak norm & RMS leveling (got peak ${cleanPeak})`);
assert.equal(clean.audio_contract.eval_clean, true);
assert.equal(clean.audio_contract.room_tone_db, null);

// 4. Test champ (v3) sayLong in production vs eval_clean mode
const mockChampTts = {
  cfg: { sample_rate: 24000, frontend: "champ" },
  async say(_s, _opt) {
    const w = new Float32Array(12000);
    for (let i = 1000; i < 11000; i++) w[i] = 0.25 * Math.sin((2 * Math.PI * 440 * i) / 24000);
    return { wav: w, sr: 24000 };
  },
};

const champProd1 = await SK.sayLong(mockChampTts, "नमस्ते। म सखिया हुँ।", {});
const champProd2 = await SK.sayLong(mockChampTts, "नमस्ते। म सखिया हुँ।", { eval_clean: false });
const champClean = await SK.sayLong(mockChampTts, "नमस्ते। म सखिया हुँ।", { eval_clean: true });

assert.deepEqual(champProd1.wav, champProd2.wav, "champ eval_clean=false must match omitted eval_clean bit-for-bit");

let champProdPeak = 0;
for (let i = 0; i < champProd1.wav.length; i++) champProdPeak = Math.max(champProdPeak, Math.abs(champProd1.wav[i]));
assert.ok(Math.abs(champProdPeak - 0.89) < 1e-4, `champ production peak should be 0.89, got ${champProdPeak}`);
assert.equal(champProd1.audio_contract.eval_clean, false);

let champProdLeadEnergy = 0, champCleanLeadEnergy = 0;
for (let i = 0; i < 1000; i++) {
  champProdLeadEnergy += Math.abs(champProd1.wav[i]);
  champCleanLeadEnergy += Math.abs(champClean.wav[i]);
}
assert.equal(champProdLeadEnergy, 0, "champ production mode must keep leading silence at exact zero (ra = 0)");
assert.equal(champCleanLeadEnergy, 0, "champ eval_clean mode must keep leading silence at exact zero");

let champCleanPeak = 0;
for (let i = 0; i < champClean.wav.length; i++) champCleanPeak = Math.max(champCleanPeak, Math.abs(champClean.wav[i]));
assert.ok(Math.abs(champCleanPeak - 0.25) < 1e-4, `champ eval_clean should bypass 0.89 peak norm & RMS leveling (got peak ${champCleanPeak})`);
assert.equal(champClean.audio_contract.eval_clean, true);
assert.equal(champClean.audio_contract.room_tone_db, null);

console.log("PASS: audio_bridge.mjs and prosody.js eval_clean/production contract tests (standard + champ) succeeded.");

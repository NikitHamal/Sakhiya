#!/usr/bin/env node
/**
 * Regression & benchmark tests for 1 ms cell Laya post-processing
 * (_levelSpeech and _cleanFloor in docs/tts.js).
 *
 * Verifies:
 *   1. Numerical parity against the original per-sample reference (RMS diff < 1e-3)
 *      for _levelSpeech, _cleanFloor, and the combined _sayLaya pipeline.
 *   2. Edge cases: empty buffer, single-cell / very short buffers, partial trailing
 *      cells (n % cell !== 0), non-24 kHz sample rates, and all-hiss utterances.
 *   3. 10-second 24 kHz benchmark speedup over per-sample reference.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

function loadPostProc(isolated = false) {
  const src = fs.readFileSync(path.join(repoRoot, "docs", "tts.js"), "utf8");
  const extract = (name) => {
    const marker = `  ${name}(`;
    const from = src.indexOf(marker);
    assert.ok(from !== -1, `Could not find ${name} in docs/tts.js`);
    const end = src.indexOf("\n  }\n", from);
    assert.ok(end !== -1, `Could not find end of ${name} in docs/tts.js`);
    return src.slice(from, end + 4);
  };
  const body = `${extract("_cleanFloor")},\n${extract("_levelSpeech")}`;
  if (isolated) {
    return vm.runInNewContext(`({${body}})`, {
      Math,
      Float32Array,
      Float64Array,
      Uint8Array,
      Uint32Array,
      Infinity,
    });
  }
  return vm.runInThisContext(`({${body}})`);
}

// Per-sample reference implementations matching pre-optimization docs/tts.js
function cleanFloorRef(wav, sr, threshDb = -36, ratio = 3.0) {
  const n = wav.length;
  if (!n) return;
  const win = Math.max(1, Math.round(sr * 0.020)), half = win >> 1;
  const pref = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + wav[i] * wav[i];
  const gArr = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = i > half ? i - half : 0, b = i + half < n ? i + half : n;
    const rms = Math.sqrt((pref[b] - pref[a]) / Math.max(1, b - a));
    const db = 20 * Math.log10(rms + 1e-7);
    if (db < threshDb) {
      const attenDb = Math.min(36, (threshDb - db) * (ratio - 1));
      gArr[i] = Math.pow(10, -attenDb / 20);
    } else {
      gArr[i] = 1.0;
    }
  }
  const sWin = Math.max(1, Math.round(sr * 0.008)), sHalf = sWin >> 1;
  const gPref = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) gPref[i + 1] = gPref[i] + gArr[i];
  for (let i = 0; i < n; i++) {
    const a = i > sHalf ? i - sHalf : 0, b = i + sHalf < n ? i + sHalf : n;
    wav[i] *= (gPref[b] - gPref[a]) / Math.max(1, b - a);
  }
}

function levelSpeechRef(wav, sr, hisses = []) {
  const n = wav.length;
  if (!n) return;
  let pk = 1e-6;
  for (let i = 0; i < n; i++) { const a = Math.abs(wav[i]); if (a > pk) pk = a; }
  const pre = 0.90 / pk;
  for (let i = 0; i < n; i++) wav[i] *= pre;
  const win = Math.max(1, Math.round(sr * 0.140)), half = win >> 1;
  const pref = new Float64Array(n + 1);
  const isHiss = new Uint8Array(n), count = new Uint32Array(n + 1);
  for (const [a, b] of hisses) isHiss.fill(1, a, Math.min(b, n));
  for (let i = 0; i < n; i++) {
    pref[i + 1] = pref[i] + (isHiss[i] ? 0 : wav[i] * wav[i]);
    count[i + 1] = count[i] + (isHiss[i] ? 0 : 1);
  }
  const gArr = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = i > half ? i - half : 0, b = i + half < n ? i + half : n;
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
    gArr[i] = Math.pow(10, gainDb / 20);
  }
  for (let a = 0; a < n; a++) {
    if (!isHiss[a]) continue;
    let b = a;
    while (b < n && isHiss[b]) b++;
    const before = a > 0 ? gArr[a - 1] : Infinity, after = b < n ? gArr[b] : Infinity, g = Math.min(before, after);
    gArr.fill(g === Infinity ? 1 : g, a, b);
    a = b;
  }
  const sWin = Math.max(1, Math.round(sr * 0.060)), sHalf = sWin >> 1;
  const gPref = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) gPref[i + 1] = gPref[i] + gArr[i];
  for (let i = 0; i < n; i++) {
    const a = i > sHalf ? i - sHalf : 0, b = i + sHalf < n ? i + sHalf : n;
    wav[i] *= (gPref[b] - gPref[a]) / Math.max(1, b - a);
  }
}

function rmsDiff(a, b) {
  assert.equal(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return Math.sqrt(sum / Math.max(1, a.length));
}

function makeSyntheticSpeech(n, sr) {
  const wav = new Float32Array(n);
  let seed = 1337;
  const rand = () => {
    seed ^= seed << 13; seed >>>= 0;
    seed ^= seed >>> 17;
    seed ^= seed << 5; seed >>>= 0;
    return (seed / 2147483648) - 1;
  };
  const hisses = [];
  const segLen = Math.floor(sr * 0.25);
  for (let i = 0; i < n; i++) {
    const seg = Math.floor(i / segLen) % 6;
    const t = i / sr;
    if (seg === 0) {
      // Quiet floor noise (~ -58 dB)
      wav[i] = 0.0012 * rand();
    } else if (seg === 1) {
      // Loud vowel
      wav[i] = 0.55 * Math.sin(2 * Math.PI * 180 * t) + 0.18 * Math.sin(2 * Math.PI * 540 * t);
    } else if (seg === 2) {
      // Soft speech
      wav[i] = 0.06 * Math.sin(2 * Math.PI * 220 * t) + 0.02 * Math.sin(2 * Math.PI * 660 * t);
    } else if (seg === 3) {
      // Hiss / sibilant
      wav[i] = 0.045 * rand();
    } else if (seg === 4) {
      // Medium speech with amplitude modulation
      const env = 0.15 + 0.15 * Math.sin(2 * Math.PI * 4 * t);
      wav[i] = env * Math.sin(2 * Math.PI * 160 * t);
    } else {
      // Near silence
      wav[i] = 0.0005 * rand();
    }
  }
  for (let s = 3 * segLen; s < n; s += 6 * segLen) {
    hisses.push([s, Math.min(n, s + segLen)]);
  }
  return { wav, hisses };
}

const post = loadPostProc();

// 1. Parity on 24 kHz speech + silence + hisses (including non-multiple of cell)
{
  const sr = 24000;
  const n = 24000 * 3 + 13; // 3 s + 13 trailing samples (partial last cell)
  const { wav: base, hisses } = makeSyntheticSpeech(n, sr);

  // _levelSpeech alone
  const refL = base.slice(), optL = base.slice();
  levelSpeechRef(refL, sr, hisses);
  post._levelSpeech(optL, sr, hisses);
  const diffL = rmsDiff(refL, optL);
  assert.ok(diffL < 1e-3, `_levelSpeech RMS diff too large: ${diffL}`);

  // _cleanFloor alone (using _sayLaya parameters -52, 2.0 and default -36, 3.0)
  for (const [th, ratio] of [[-52, 2.0], [-36, 3.0]]) {
    const refC = base.slice(), optC = base.slice();
    cleanFloorRef(refC, sr, th, ratio);
    post._cleanFloor(optC, sr, th, ratio);
    const diffC = rmsDiff(refC, optC);
    assert.ok(diffC < 1e-3, `_cleanFloor(${th}, ${ratio}) RMS diff too large: ${diffC}`);
  }

  // Combined _sayLaya pipeline
  const refAll = base.slice(), optAll = base.slice();
  levelSpeechRef(refAll, sr, hisses);
  cleanFloorRef(refAll, sr, -52, 2.0);
  post._levelSpeech(optAll, sr, hisses);
  post._cleanFloor(optAll, sr, -52, 2.0);
  const diffAll = rmsDiff(refAll, optAll);
  assert.ok(diffAll < 1e-3, `Combined pipeline RMS diff too large: ${diffAll}`);
  console.log(`PASS [1/4]: 24 kHz parity (level=${diffL.toExponential(2)}, combined=${diffAll.toExponential(2)} < 1e-3)`);
}

// 2. Non-24 kHz sample rates
{
  for (const sr of [16000, 22050, 48000]) {
    const n = Math.floor(sr * 1.5) + 7;
    const { wav: base, hisses } = makeSyntheticSpeech(n, sr);
    const ref = base.slice(), opt = base.slice();
    levelSpeechRef(ref, sr, hisses);
    cleanFloorRef(ref, sr, -52, 2.0);
    post._levelSpeech(opt, sr, hisses);
    post._cleanFloor(opt, sr, -52, 2.0);
    const diff = rmsDiff(ref, opt);
    assert.ok(diff < 1e-3, `sr=${sr} combined RMS diff too large: ${diff}`);
  }
  console.log("PASS [2/4]: Non-24 kHz sample rates (16 kHz, 22.05 kHz, 48 kHz) all < 1e-3 RMS diff");
}

// 3. Edge cases: empty, single-cell / very short, all-hiss
{
  // Empty buffer
  const empty = new Float32Array(0);
  post._levelSpeech(empty, 24000, []);
  post._cleanFloor(empty, 24000, -52, 2.0);
  assert.equal(empty.length, 0);

  // Single-cell / very short buffers (n = 1, 10, 24)
  for (const n of [1, 10, 24]) {
    const buf = Float32Array.from({ length: n }, (_, i) => 0.1 * Math.sin(i + 1));
    post._levelSpeech(buf, 24000, []);
    post._cleanFloor(buf, 24000, -52, 2.0);
    for (let i = 0; i < n; i++) assert.ok(Number.isFinite(buf[i]), `Non-finite output for n=${n}`);
  }

  // All-hiss utterance: fallback gain must be 1.0 (only 0.90 / pk normalization applied)
  const allHiss = Float32Array.from({ length: 4800 }, (_, i) => 0.2 * Math.sin(i * 0.3));
  let pk = 0;
  for (let i = 0; i < allHiss.length; i++) pk = Math.max(pk, Math.abs(allHiss[i]));
  const expected = Float32Array.from(allHiss, (v) => v * (0.90 / pk));
  post._levelSpeech(allHiss, 24000, [[0, allHiss.length]]);
  const diffHiss = rmsDiff(allHiss, expected);
  assert.ok(diffHiss < 1e-6, `All-hiss fallback gain should be 1.0, got diff=${diffHiss}`);
  // Verify isolated vm.runInNewContext extraction (matching eval/test_laya_split_band.mjs)
  const isolated = loadPostProc(true);
  const isoBuf = Float32Array.from({ length: 4800 }, (_, i) => 0.3 * Math.sin(i * 0.1));
  isolated._levelSpeech(isoBuf, 24000, [[0, 1200]]);
  isolated._cleanFloor(isoBuf, 24000, -52, 2.0);
  assert.ok(Number.isFinite(isoBuf[0]) && Number.isFinite(isoBuf[isoBuf.length - 1]));
  console.log("PASS [3/4]: Edge cases (empty, n=1/10/24 single-cell, all-hiss fallback=1.0, isolated VM sandbox)");
}

// 4. 10-second 24 kHz benchmark: per-sample reference vs 1 ms cells
{
  const sr = 24000;
  const n = sr * 10; // 240,000 samples (10 s)
  const { wav: base, hisses } = makeSyntheticSpeech(n, sr);
  const work = new Float32Array(n);

  // Warmup
  for (let k = 0; k < 2; k++) {
    work.set(base);
    levelSpeechRef(work, sr, hisses);
    cleanFloorRef(work, sr, -52, 2.0);
    work.set(base);
    post._levelSpeech(work, sr, hisses);
    post._cleanFloor(work, sr, -52, 2.0);
  }

  const iters = 5;
  let refMs = 0;
  for (let k = 0; k < iters; k++) {
    work.set(base);
    const t0 = performance.now();
    levelSpeechRef(work, sr, hisses);
    cleanFloorRef(work, sr, -52, 2.0);
    refMs += performance.now() - t0;
  }
  refMs /= iters;

  let optMs = 0;
  for (let k = 0; k < iters; k++) {
    work.set(base);
    const t0 = performance.now();
    post._levelSpeech(work, sr, hisses);
    post._cleanFloor(work, sr, -52, 2.0);
    optMs += performance.now() - t0;
  }
  optMs /= iters;

  const speedup = refMs / optMs;
  assert.ok(speedup >= 4.0, `Expected >= 4x speedup on 10 s audio, got ${speedup.toFixed(2)}x (ref=${refMs.toFixed(2)} ms, opt=${optMs.toFixed(2)} ms)`);
  console.log(`PASS [4/4]: 10 s @ 24 kHz benchmark: ref=${refMs.toFixed(2)} ms -> opt=${optMs.toFixed(2)} ms (${speedup.toFixed(2)}x faster)`);
}

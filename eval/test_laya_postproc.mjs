#!/usr/bin/env node
/**
 * Regression & benchmark tests for 1 ms cell Laya post-processing
 * (_levelSpeech, _cleanFloor, and _deess in docs/tts.js).
 *
 * Verifies:
 *   1. Numerical parity against the original per-sample reference (RMS diff < 1e-3)
 *      for _levelSpeech, _cleanFloor, _deess, and the combined _sayLaya pipeline.
 *   2. Edge cases: empty buffer, single-cell / very short buffers, partial trailing
 *      cells (n % cell !== 0), non-24 kHz sample rates, all-hiss utterances, silence,
 *      loud sibilants, return value identity, and isolated VM sandbox.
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
  const body = `${extract("_cleanFloor")},\n${extract("_levelSpeech")},\n${extract("_deess")}`;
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

function deessRef(wav, sr) {
  if (!wav.length || sr <= 0) return wav;
  const F1 = 5500, F2 = Math.min(9000, sr * 0.48);
  if (F1 >= F2) return wav;
  const MAXRED = 0.40, THRESH_DB = -24;
  const k1 = Math.tan(Math.PI * F1 / sr), k2 = Math.tan(Math.PI * F2 / sr);
  const bw = k2 - k1, p = k1 * k2, a0 = 1 + bw + p;
  const b0 = bw / a0, b2 = -b0;
  const a1 = 2 * (p - 1) / a0, a2 = (1 - bw + p) / a0;
  const atk = 1 - Math.exp(-1 / (0.002 * sr)), rel = 1 - Math.exp(-1 / (0.025 * sr));
  const smooth = 1 - Math.exp(-2 * Math.PI * 120 / sr);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0, env = 0, red = 0;
  for (let i = 0; i < wav.length; i++) {
    const x = wav[i];
    const sib = b0 * x + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x; y2 = y1; y1 = sib;
    const pwr = sib * sib;
    env += (pwr > env ? atk : rel) * (pwr - env);
    const envDb = 10 * Math.log10(env + 1e-12);
    const target = MAXRED / (1 + Math.exp(-(envDb - THRESH_DB) / 4.0));
    red += smooth * (target - red);
    wav[i] = x - sib * red;
  }
  return wav;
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

  // _deess alone
  const refD = base.slice(), optD = base.slice();
  deessRef(refD, sr);
  const retD = post._deess(optD, sr);
  assert.strictEqual(retD, optD, "_deess must return the input Float32Array in place");
  const diffD = rmsDiff(refD, optD);
  assert.ok(diffD < 1e-3, `_deess RMS diff too large: ${diffD}`);

  // Combined _sayLaya pipeline
  const refAll = base.slice(), optAll = base.slice();
  levelSpeechRef(refAll, sr, hisses);
  cleanFloorRef(refAll, sr, -52, 2.0);
  deessRef(refAll, sr);
  post._levelSpeech(optAll, sr, hisses);
  post._cleanFloor(optAll, sr, -52, 2.0);
  post._deess(optAll, sr);
  const diffAll = rmsDiff(refAll, optAll);
  assert.ok(diffAll < 1e-3, `Combined pipeline RMS diff too large: ${diffAll}`);
  console.log(`PASS [1/4]: 24 kHz parity (level=${diffL.toExponential(2)}, deess=${diffD.toExponential(2)}, combined=${diffAll.toExponential(2)} < 1e-3)`);
}

// 2. Non-24 kHz sample rates
{
  for (const sr of [16000, 22050, 48000]) {
    const n = Math.floor(sr * 1.5) + 7;
    const { wav: base, hisses } = makeSyntheticSpeech(n, sr);
    const refD = base.slice(), optD = base.slice();
    deessRef(refD, sr);
    post._deess(optD, sr);
    const diffD = rmsDiff(refD, optD);
    assert.ok(diffD < 1e-3, `sr=${sr} _deess RMS diff too large: ${diffD}`);

    const ref = base.slice(), opt = base.slice();
    levelSpeechRef(ref, sr, hisses);
    cleanFloorRef(ref, sr, -52, 2.0);
    deessRef(ref, sr);
    post._levelSpeech(opt, sr, hisses);
    post._cleanFloor(opt, sr, -52, 2.0);
    post._deess(opt, sr);
    const diff = rmsDiff(ref, opt);
    assert.ok(diff < 1e-3, `sr=${sr} combined RMS diff too large: ${diff}`);
  }
  console.log("PASS [2/4]: Non-24 kHz sample rates (16 kHz, 22.05 kHz, 48 kHz) all < 1e-3 RMS diff");
}

// 3. Edge cases: empty, single-cell / very short, partial-cell, silence, sibilant, all-hiss, isolated VM
{
  // Empty buffer
  const empty = new Float32Array(0);
  post._levelSpeech(empty, 24000, []);
  post._cleanFloor(empty, 24000, -52, 2.0);
  const emptyRet = post._deess(empty, 24000);
  assert.strictEqual(emptyRet, empty, "_deess must return input buffer on empty input");
  assert.equal(empty.length, 0);

  // Single-cell / very short buffers (n = 1, 10, 24) and partial trailing cell (n = 25, 37)
  for (const n of [1, 10, 24, 25, 37]) {
    const buf = Float32Array.from({ length: n }, (_, i) => 0.1 * Math.sin(i + 1));
    const refD = buf.slice(), optD = buf.slice();
    deessRef(refD, 24000);
    const ret = post._deess(optD, 24000);
    assert.strictEqual(ret, optD);
    for (let i = 0; i < n; i++) assert.ok(Number.isFinite(optD[i]), `Non-finite _deess output for n=${n}`);
    const diffShort = rmsDiff(refD, optD);
    assert.ok(diffShort < 1e-3, `_deess n=${n} RMS diff too large: ${diffShort}`);

    post._levelSpeech(buf, 24000, []);
    post._cleanFloor(buf, 24000, -52, 2.0);
    post._deess(buf, 24000);
    for (let i = 0; i < n; i++) assert.ok(Number.isFinite(buf[i]), `Non-finite output for n=${n}`);
  }

  // Silence (all zeros)
  const silence = new Float32Array(2400 + 5);
  post._deess(silence, 24000);
  for (let i = 0; i < silence.length; i++) {
    assert.equal(silence[i], 0, `Expected exact zero for silence at sample ${i}`);
  }

  // Loud sibilant burst (8 kHz + 10 kHz tone + HF noise) driving strong gain reduction
  {
    const sr = 24000;
    const n = sr + 11;
    const sib = new Float32Array(n);
    let s = 4242;
    for (let i = 0; i < n; i++) {
      s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
      const noise = (s / 2147483648) - 1;
      const t = i / sr;
      // Burst from 0.2 s to 0.7 s with sharp onset/offset
      const gate = (i >= sr * 0.2 && i < sr * 0.7) ? 1 : 0.02;
      sib[i] = gate * (0.35 * Math.sin(2 * Math.PI * 8000 * t) + 0.25 * noise);
    }
    const refS = sib.slice(), optS = sib.slice();
    deessRef(refS, sr);
    post._deess(optS, sr);
    const diffSib = rmsDiff(refS, optS);
    assert.ok(diffSib < 1e-3, `Loud sibilant _deess RMS diff too large: ${diffSib}`);
    // Verify attenuation actually occurred during sibilant burst (5.5-9 kHz band attenuated, outside-band noise preserved)
    let inE = 0, outE = 0;
    for (let i = Math.floor(sr * 0.3); i < Math.floor(sr * 0.6); i++) {
      inE += sib[i] * sib[i];
      outE += optS[i] * optS[i];
    }
    assert.ok(outE < inE * 0.65, `Expected significant 5.5-9 kHz attenuation on loud sibilant, got ratio=${(outE / inE).toFixed(4)}`);

    // Verify 10.5 kHz air tone is preserved (no static high-frequency shelves)
    const airTone = new Float32Array(sr);
    for (let i = 0; i < sr; i++) airTone[i] = 0.05 * Math.sin(2 * Math.PI * 10500 * i / sr);
    const airOut = airTone.slice();
    post._deess(airOut, sr);
    let airInE = 0, airOutE = 0;
    for (let i = Math.floor(sr * 0.1); i < Math.floor(sr * 0.9); i++) {
      airInE += airTone[i] * airTone[i];
      airOutE += airOut[i] * airOut[i];
    }
    const airDeltaDb = 10 * Math.log10((airOutE + 1e-20) / (airInE + 1e-20));
    assert.ok(Math.abs(airDeltaDb) < 0.25, `Expected 10.5 kHz air tone preserved within 0.25 dB, got ${airDeltaDb.toFixed(3)} dB`);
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
  const isoBuf = Float32Array.from({ length: 4800 + 7 }, (_, i) => 0.3 * Math.sin(i * 0.1));
  isolated._levelSpeech(isoBuf, 24000, [[0, 1200]]);
  isolated._cleanFloor(isoBuf, 24000, -52, 2.0);
  const isoRet = isolated._deess(isoBuf, 24000);
  assert.strictEqual(isoRet, isoBuf);
  assert.ok(Number.isFinite(isoBuf[0]) && Number.isFinite(isoBuf[isoBuf.length - 1]));
  console.log("PASS [3/4]: Edge cases (empty, n=1/10/24/25/37, silence, sibilant, all-hiss fallback=1.0, isolated VM sandbox)");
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
    deessRef(work, sr);
    work.set(base);
    post._levelSpeech(work, sr, hisses);
    post._cleanFloor(work, sr, -52, 2.0);
    post._deess(work, sr);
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

  let deessRefMs = 0;
  for (let k = 0; k < iters; k++) {
    work.set(base);
    const t0 = performance.now();
    deessRef(work, sr);
    deessRefMs += performance.now() - t0;
  }
  deessRefMs /= iters;

  let deessOptMs = 0;
  for (let k = 0; k < iters; k++) {
    work.set(base);
    const t0 = performance.now();
    post._deess(work, sr);
    deessOptMs += performance.now() - t0;
  }
  deessOptMs /= iters;

  const deessSpeedup = deessRefMs / deessOptMs;
  assert.ok(deessSpeedup >= 3.0, `Expected >= 3x _deess speedup on 10 s audio, got ${deessSpeedup.toFixed(2)}x (ref=${deessRefMs.toFixed(2)} ms, opt=${deessOptMs.toFixed(2)} ms)`);
  console.log(`PASS [4/4]: 10 s @ 24 kHz benchmark: level+floor ref=${refMs.toFixed(2)} ms -> opt=${optMs.toFixed(2)} ms (${speedup.toFixed(2)}x faster); _deess ref=${deessRefMs.toFixed(2)} ms -> opt=${deessOptMs.toFixed(2)} ms (${deessSpeedup.toFixed(2)}x faster)`);
}

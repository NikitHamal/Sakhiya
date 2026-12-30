#!/usr/bin/env node
/**
 * Regression tests and real-model GGUF WASM length-scaling benchmark for bounded
 * Nepali chunking, prosody-aware splitting, equal-power crossfades, and the
 * post-encoder 750-frame budget guard.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { performance as nodePerf } from "node:perf_hooks";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const DOCS = path.join(ROOT, "docs");

const FRONTEND_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "data", "frontend.json"), "utf8"));
const LAYA_CFG = JSON.parse(fs.readFileSync(path.join(DOCS, "models", "sakhiya-laya", "config.json"), "utf8"));
const LAYA_GGUF_BYTES = fs.readFileSync(path.join(DOCS, "models", "sakhiya-laya", LAYA_CFG.gguf_file));
const WASM_JS_SRC = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm.js"), "utf8");
const WASM_BIN = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm.wasm"));

function makeSdkEnv() {
  const env = vm.createContext({
    console, URL, Blob, Intl, performance: nodePerf, document: {},
    location: new URL("https://example.org/"),
    Worker: class {}, AudioContext: class {}, setTimeout, clearTimeout,
  });
  env.window = env;
  env.self = env;
  vm.runInContext(fs.readFileSync(path.join(DOCS, "sakhiya.js"), "utf8"), env, { filename: "sakhiya.js" });
  return env;
}

function makeTtsEnv(extra = {}) {
  class Tensor {
    constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
  }
  const env = vm.createContext({
    console, URL, Response, TextDecoder, TextEncoder, Intl,
    performance: nodePerf, setTimeout, clearTimeout,
    BigInt, BigInt64Array, Float32Array, Float64Array,
    Uint8Array, Uint32Array, Int16Array, Int32Array, DataView, ArrayBuffer, Blob,
    RangeError, Error, Math, JSON, Map, Set, Array, Object, Number, String, Boolean, Promise, Date,
    encodeURIComponent,
    document: {},
    location: new URL("https://example.org/docs/"),
    ort: { Tensor, env: { wasm: {} } },
    LayaSF: {
      synthesize(_h, _n, _f0, T) {
        const out = new Float32Array(T * 256);
        for (let i = 0; i < out.length; i++) out[i] = 0.08 * Math.sin((2 * Math.PI * 220 * i) / 24000);
        return out;
      },
    },
    fetch: async () => ({ ok: true, json: async () => FRONTEND_JSON }),
    ...extra,
  });
  env.window = env;
  env.self = env;
  env.globalThis = env;
  for (const f of ["g2p.js", "voca_frontend.js", "prosody.js", "roman.js", "gguf_session.js", "tts.js"]) {
    vm.runInContext(fs.readFileSync(path.join(DOCS, f), "utf8"), env, { filename: f });
  }
  return env;
}

function createWasmFactory() {
  return new Function("require", "__dirname", "__filename", WASM_JS_SRC + "\nreturn SakhiyaLayaWasm;")(
    require,
    path.join(DOCS, "wasm"),
    path.join(DOCS, "wasm", "sakhiya_laya_wasm.js")
  );
}

// 90-word realistic unpunctuated Nepali passage (no commas or purna virams)
const NEPALI_WORDS_90 = [
  "नेपाल", "हिमाली", "र", "पहाडी", "भूभागले", "भरिएको", "सुन्दर", "देश", "हो", "जहाँ",
  "विभिन्न", "भाषा", "संस्कृति", "र", "परम्पराका", "मानिसहरू", "मिलेर", "बसोबास", "गर्दछन्", "त्यसैले",
  "यहाँको", "सामाजिक", "एकता", "सधैँ", "बलियो", "रहेको", "छ", "आजको", "आधुनिक", "युगमा",
  "प्रविधिको", "विकासले", "हाम्रो", "दैनिक", "जीवनलाई", "धेरै", "सहज", "बनाएको", "छ", "तर",
  "यसको", "सही", "सदुपयोग", "गर्न", "हामी", "सबैले", "सचेत", "रहनुपर्छ", "किनभने", "अत्यधिक",
  "निर्भरताले", "नयाँ", "चुनौतीहरू", "पनि", "ल्याउन", "सक्छ", "शिक्षा", "स्वास्थ्य", "कृषि", "र",
  "पर्यटन", "क्षेत्रमा", "डिजिटल", "प्रविधि", "प्रयोग", "गर्दा", "उत्पादन", "र", "सेवाको", "गुणस्तर",
  "बढ्दै", "गएको", "देखिन्छ", "गाउँदेखि", "सहरसम्म", "नेपाली", "भाषामा", "आवाज", "प्रविधि", "विकास",
  "हुँदा", "दृष्टिविहीन", "तथा", "सबै", "पाठकहरूलाई", "पढ्न", "र", "सिक्न", "सजिलो", "हुन्छ",
];
assert.equal(NEPALI_WORDS_90.length, 90);
const W28_NO_COMMA = NEPALI_WORDS_90.slice(0, 28).join(" ");
const W56_NO_COMMA = NEPALI_WORDS_90.slice(0, 56).join(" ");
const W90_NO_COMMA = NEPALI_WORDS_90.join(" ");

// =========================================================================
// 1. chunkPlainText (Sakhiya.chunkText) tests
// =========================================================================
{
  const { Sakhiya } = makeSdkEnv();

  // 1a. Unpunctuated Devanagari capped at <= 100 chars
  const chunks90 = Sakhiya.chunkText(W90_NO_COMMA);
  assert.ok(chunks90.length >= 5, `Expected >= 5 chunks for 90-word Nepali, got ${chunks90.length}`);
  assert.ok(chunks90.every(c => c.text.length <= 100), `All unpunctuated Devanagari chunks must be <= 100 chars, got max ${Math.max(...chunks90.map(c => c.text.length))}`);
  assert.equal(chunks90.map(c => c.text).join(" "), W90_NO_COMMA, "Word content must be preserved losslessly");

  // 1b. Unpunctuated English keeps 240-char cap (unchanged)
  const en180 = "hello world ".repeat(15).trim(); // 179 chars
  const enChunks = Sakhiya.chunkText(en180);
  assert.equal(enChunks.length, 1, "179-char unpunctuated English must stay in 1 chunk (<= 240 cap)");

  // 1c. Combined short punctuated Nepali sentences are NOT split mid-sentence
  const twoSents = "नेपालको हिमाली क्षेत्र अत्यन्त सुन्दर र शान्त मानिन्छ। यहाँ हरेक वर्ष धेरै पर्यटक घुम्न र रमाउन आउने गर्दछन्।";
  const twoChunks = Sakhiya.chunkText(twoSents);
  assert.ok(twoChunks.every(c => c.text.endsWith("।")), "Punctuated Nepali sentences must not be split mid-sentence");

  // 1d. Single oversized Devanagari token without spaces splits only on grapheme boundaries
  const noSpaceDevanagari = "क्ष्त्रीकाठमाडौँ".repeat(15); // 225 code units, complex conjuncts + matras
  const graphemeChunks = Sakhiya.chunkText(noSpaceDevanagari);
  assert.ok(graphemeChunks.length >= 3, "Oversized Devanagari token must split into <= 100-char chunks");
  assert.ok(graphemeChunks.every(c => c.text.length <= 100), "Grapheme-split chunks must be <= 100 code units");
  assert.equal(graphemeChunks.map(c => c.text).join(""), noSpaceDevanagari, "Grapheme split must be lossless");
  const seg = new Intl.Segmenter("ne");
  const expectedGraphemes = Array.from(seg.segment(noSpaceDevanagari), s => s.segment);
  const rejoinedGraphemes = Array.from(graphemeChunks).flatMap(c => Array.from(seg.segment(c.text), s => s.segment));
  assert.deepEqual(rejoinedGraphemes, expectedGraphemes, "Must never split inside a Devanagari grapheme cluster");

  // 1e. Numeric tokens with commas are never split inside the number
  const numText = "नेपालको जनसङ्ख्या करिब ४५,००० र बजेट १,२३,४५६ रुपैयाँ तोकिएको छ अनि अर्को वर्ष २,५०,००० पुग्ने अनुमान गरिएको छ";
  const numChunks = Sakhiya.chunkText(numText);
  const joinedNum = numChunks.map(c => c.text).join(" ");
  assert.equal(joinedNum, numText);
  assert.ok(numChunks.some(c => c.text.includes("४५,०००")), "४५,००० must stay intact");
  assert.ok(numChunks.some(c => c.text.includes("१,२३,४५६")), "१,२३,४५६ must stay intact");
  assert.ok(numChunks.some(c => c.text.includes("२,५०,०००")), "२,५०,००० must stay intact");

  console.log("PASS: chunkPlainText 100-char Devanagari cap, grapheme boundary, and numeric preservation");
}

// =========================================================================
// 2. Prosody-aware Nepali clause/word splitter & crossfade helpers
// =========================================================================
const env = makeTtsEnv();
await env.SK.load("data/frontend.json", FRONTEND_JSON);
const H = env.SakhiyaWeb._layaChunkHelpers;

{
  // 2a. 28-word unpunctuated Nepali -> balanced chunks <= 14 words, gapMs === 0 on forced split
  const plan28 = H.planNepaliLayaChunks([{ text: W28_NO_COMMA, gapMs: 0, rateMult: 1.0 }]);
  assert.ok(plan28.length >= 2, `Expected >= 2 chunks for 28 words, got ${plan28.length}`);
  const counts28 = plan28.map(c => c.text.split(/\s+/).length);
  assert.ok(counts28.every(n => n <= 14), `Every chunk must have <= 14 words, got ${counts28}`);
  assert.equal(counts28.reduce((a, b) => a + b, 0), 28, "All 28 words preserved");
  assert.equal(plan28[0].gapMs, 0, "Forced mid-clause split must have gapMs === 0");
  assert.equal(plan28[0].forcedSplit, true, "Forced mid-clause split must be tagged forcedSplit === true");
  assert.equal(plan28[plan28.length - 1].forcedSplit, false, "Final chunk must not have forcedSplit after it");

  // 2b. 90-word unpunctuated Nepali -> balanced chunks <= 14 words, gapMs === 0 on all forced splits
  const plan90 = H.planNepaliLayaChunks([{ text: W90_NO_COMMA, gapMs: 260, rateMult: 1.0 }]);
  assert.ok(plan90.length >= 7, `Expected >= 7 chunks for 90 words, got ${plan90.length}`);
  const counts90 = plan90.map(c => c.text.split(/\s+/).length);
  assert.ok(counts90.every(n => n <= 14), `Every chunk must have <= 14 words, got ${counts90}`);
  assert.equal(counts90.reduce((a, b) => a + b, 0), 90, "All 90 words preserved");
  for (let i = 0; i < plan90.length - 1; i++) {
    assert.equal(plan90[i].gapMs, 0, `Forced split ${i} must have gapMs === 0`);
    assert.equal(plan90[i].forcedSplit, true, `Forced split ${i} must have forcedSplit === true`);
  }
  assert.equal(plan90[plan90.length - 1].gapMs, 260, "Final chunk must preserve sentence gapMs");
  assert.equal(plan90[plan90.length - 1].forcedSplit, false);

  // 2c. Short comma sentences (<= 14 words) keep commas inline (PR #133); oversized (> 14 words) split at comma with gapMs === 75
  const planCommaShort = H.planNepaliLayaChunks([{ text: "पहिलो भाग, दोस्रो भाग, तेस्रो भाग।", gapMs: 260, rateMult: 1.0 }]);
  assert.equal(planCommaShort.length, 1, "Short comma sentence (<= 14 words) must keep commas inline");
  assert.equal(planCommaShort[0].gapMs, 260);
  assert.equal(planCommaShort[0].forcedSplit, false);

  const longCommaSent = "आज बिहान हामी सबैजना मिलेर विद्यालय गयौँ, अनि साँझ घर फर्केर सबैले सँगै किताब पढ्यौँ।";
  // 15 words, comma after word 7
  const planCommaLong = H.planNepaliLayaChunks([{ text: longCommaSent, gapMs: 260, rateMult: 1.0 }]);
  assert.equal(planCommaLong.length, 2, "Oversized (> 14 words) sentence with comma must split at comma");
  assert.equal(planCommaLong[0].gapMs, 75, "Comma split on oversized sentence must keep gapMs === 75");
  assert.equal(planCommaLong[0].forcedSplit, false, "Comma split must not be marked forcedSplit");
  assert.equal(planCommaLong[1].gapMs, 260);
  assert.equal(planCommaLong[1].forcedSplit, false);

  // 2d. Prosodic split preference: Nepali conjunction preferred over plain midpoint
  const conjSentence = "आज बिहान हामी सबैजना मिलेर विद्यालय गयौँ तर बाटोमा धेरै पानी परेकोले अलिकति ढिलो पुग्यौँ";
  // 15 words; "तर" is at index 7 (right near midpoint 8)
  const conjParts = H.splitNepaliClause(conjSentence, 14);
  assert.equal(conjParts.length, 2);
  assert.ok(conjParts[1].startsWith("तर "), `Expected split before conjunction 'तर', got: ${JSON.stringify(conjParts)}`);

  // 2e. Numeric token with comma is NOT split
  const numPlan = H.planNepaliLayaChunks([{ text: "यसको मूल्य ४५,००० रुपैयाँ हो।", gapMs: 0, rateMult: 1.0 }]);
  assert.equal(numPlan.length, 1, "Numeric comma in ४५,००० must not split Nepali clause");

  // 2f. eval_clean preserves short sentences and still caps oversized inputs unless disableCap is set
  const evalShortBi = H.planNepaliLayaChunks([{ text: "एक, दुई, तीन।", gapMs: 0, rateMult: 1.0 }], { isBi: true, evalClean: true });
  assert.equal(evalShortBi.length, 1, "eval_clean on short bilingual sentence must skip comma split as before");
  const evalLong = H.planNepaliLayaChunks([{ text: W28_NO_COMMA, gapMs: 0, rateMult: 1.0 }], { isBi: false, evalClean: true });
  assert.ok(evalLong.length >= 2, "eval_clean must still cap oversized 28-word unpunctuated input");
  const evalDisabled = H.planNepaliLayaChunks([{ text: W28_NO_COMMA, gapMs: 0, rateMult: 1.0 }], { isBi: false, evalClean: true, disableCap: true });
  assert.equal(evalDisabled.length, 1, "disableCap must explicitly bypass the safety cap");

  // 2g. Equal-power crossfade continuity (15 ms = 360 samples at 24 kHz)
  const sr = 24000;
  const w1 = new Float32Array(2400).fill(0.5);
  const w2 = new Float32Array(2400).fill(0.5);
  const joinedXf = H.concatLayaSegments([
    { wav: w1, gap: 0, crossfadeAfter: true },
    { wav: w2, gap: 0, crossfadeAfter: false },
  ], sr, 15);
  assert.equal(joinedXf.length, 2400 + 2400 - 360, "15 ms crossfade at 24 kHz must overlap 360 samples");
  let maxJump = 0;
  for (let i = 1; i < joinedXf.length; i++) {
    maxJump = Math.max(maxJump, Math.abs(joinedXf[i] - joinedXf[i - 1]));
  }
  assert.ok(maxJump < 0.01, `Crossfaded join must be click-free (maxJump=${maxJump})`);

  // Opposite-polarity step test: without crossfade jump = 1.0; with 15 ms equal-power crossfade max jump << 0.02
  const wPos = new Float32Array(2400).fill(0.5);
  const wNeg = new Float32Array(2400).fill(-0.5);
  const joinedStep = H.concatLayaSegments([
    { wav: wPos, gap: 0, crossfadeAfter: true },
    { wav: wNeg, gap: 0, crossfadeAfter: false },
  ], sr, 15);
  let maxStepJump = 0;
  for (let i = 1; i < joinedStep.length; i++) {
    maxStepJump = Math.max(maxStepJump, Math.abs(joinedStep[i] - joinedStep[i - 1]));
  }
  assert.ok(maxStepJump < 0.01, `Step polarity reversal crossfade must stay smooth (maxStepJump=${maxStepJump})`);

  console.log("PASS: prosody-aware Nepali splitter, eval_clean contract, and 15 ms equal-power crossfades");
}

// =========================================================================
// 3. Post-encoder frame-budget guard (T > 750) on ONNX & GGUF at rate: 0.5
// =========================================================================
{
  // 3a. ONNX path: slow rate (0.5x) expands a 12-word Nepali sentence past 750 frames -> guard splits at word boundaries
  const decFrameCounts = [];
  const swOnnx = new env.SakhiyaWeb();
  swOnnx.cfg = Object.assign({}, LAYA_CFG);
  swOnnx.laya = true;
  swOnnx.sess.c_enc = {
    inputNames: ["tokens"],
    async run(feeds) {
      const n = feeds.tokens.dims[1];
      const C = 4;
      // ~8 frames per token at 1.0x -> ~16 frames per token at 0.5x -> 12 words (~70 tokens) => ~1120 frames > 750
      return {
        hidden: { data: new Float32Array(n * C), dims: [1, n, C] },
        dur_log: { data: new Float32Array(n).fill(Math.log1p(8)), dims: [1, n] },
        pause_logit: { data: new Float32Array(n).fill(1.0), dims: [1, n] },
      };
    },
  };
  swOnnx.sess.c_dec = {
    async run(feeds) {
      const T = feeds.vowel_mask.dims[1];
      decFrameCounts.push(T);
      return {
        h_coeffs: { data: new Float32Array(T * 98), dims: [1, T, 98] },
        n_coeffs: { data: new Float32Array(T * 36), dims: [1, T, 36] },
        f0_hz: { data: new Float32Array(T).fill(180), dims: [1, T] },
      };
    },
  };

  const w12 = NEPALI_WORDS_90.slice(0, 12).join(" ");
  const slowOnnx = await swOnnx._sayLaya(w12, { rate: 0.5 });
  assert.ok(slowOnnx.wav.length > 0, "Slow-rate ONNX synthesis must return audio");
  assert.ok(decFrameCounts.length >= 2, `Expected frame-budget guard to split slow-rate ONNX chunk, got ${decFrameCounts.length} dec call(s)`);
  assert.ok(decFrameCounts.every(t => t <= 750), `Every ONNX c_dec call must have T <= 750, got ${JSON.stringify(decFrameCounts)}`);

  // Verify gPrev RMS level smoothing stays active across forced splits on single unpunctuated sentence
  let callIdx = 0;
  const origSynth = env.LayaSF.synthesize;
  env.LayaSF.synthesize = (_h, _n, _f0, T) => {
    callIdx++;
    const amp = callIdx % 2 === 1 ? 0.04 : 0.20; // alternating quiet/loud chunks
    const out = new Float32Array(T * 256);
    for (let i = 0; i < out.length; i++) out[i] = amp * Math.sin((2 * Math.PI * 200 * i) / 24000);
    return out;
  };
  try {
    const resLoud = await swOnnx._sayLaya(W28_NO_COMMA, { rate: 1.0 });
    assert.ok(resLoud.wav.length > 0);
    // Measure RMS of first half vs second half: gPrev smoothing + leveling should keep them close
    const mid = resLoud.wav.length >> 1;
    const rmsOf = (a, b) => {
      let s = 0;
      for (let i = a; i < b; i++) s += resLoud.wav[i] * resLoud.wav[i];
      return Math.sqrt(s / Math.max(1, b - a));
    };
    const r1 = rmsOf(0, mid), r2 = rmsOf(mid, resLoud.wav.length);
    const ratio = Math.max(r1, r2) / Math.max(1e-6, Math.min(r1, r2));
    assert.ok(ratio < 1.8, `gPrev RMS smoothing must keep forced-split halves balanced (ratio=${ratio.toFixed(2)})`);
  } finally {
    env.LayaSF.synthesize = origSynth;
  }

  // 3b. GGUF path: slow rate (0.5x) triggers encode() frame-budget guard and splits before synthesizeChunk()
  const ggufCallFrames = [];
  const swGgufMock = new env.SakhiyaWeb();
  swGgufMock.cfg = Object.assign({}, LAYA_CFG);
  swGgufMock.laya = true;
  swGgufMock.sess.laya_gguf = {
    encode({ tokens }) {
      const n = tokens.length;
      return {
        hidden: new Float32Array(n * 4),
        dur_log: new Float32Array(n).fill(Math.log1p(8)),
        pause_logit: new Float32Array(n).fill(1.0),
        channels: 4,
      };
    },
    synthesizeChunk({ tokens, speed }) {
      const fr = Math.max(1, Math.round(8 / speed));
      const T = tokens.length * fr;
      ggufCallFrames.push(T);
      return {
        durations: new Int32Array(tokens.length).fill(fr),
        hiss: new Uint8Array(T),
        wav: new Float32Array(T * 256).fill(0.05),
      };
    },
  };
  const slowGguf = await swGgufMock._sayLaya(w12, { rate: 0.5 });
  assert.ok(slowGguf.wav.length > 0, "Slow-rate GGUF synthesis must return audio");
  assert.ok(ggufCallFrames.length >= 2, `Expected frame-budget guard to split slow-rate GGUF chunk, got ${ggufCallFrames.length} call(s)`);
  assert.ok(ggufCallFrames.every(t => t <= 750), `Every GGUF synthesizeChunk call must have T <= 750, got ${JSON.stringify(ggufCallFrames)}`);

  console.log(`PASS: post-encoder 750-frame budget guard at rate=0.5 (ONNX frames=${JSON.stringify(decFrameCounts)}, GGUF frames=${JSON.stringify(ggufCallFrames)})`);
}

// =========================================================================
// 4. Real sakhiya-laya GGUF WASM benchmark (w28_no_comma .. w90_no_comma)
// =========================================================================
{
  const factory = createWasmFactory();
  const realEnv = makeTtsEnv({
    SakhiyaLayaWasm: () => factory({ wasmBinary: WASM_BIN }),
  });
  await realEnv.SK.load("data/frontend.json", FRONTEND_JSON);
  const realSession = await realEnv.SakhiyaGGUF.createLayaSession(LAYA_GGUF_BYTES);

  const swReal = new realEnv.SakhiyaWeb();
  swReal.cfg = Object.assign({}, LAYA_CFG);
  swReal.laya = true;

  const frameLog = [];
  swReal.sess.laya_gguf = {
    encode: (opts) => realSession.encode(opts),
    masterAudio: (wav, opts) => realSession.masterAudio(wav, opts),
    synthesizeChunk(opts) {
      const out = realSession.synthesizeChunk(opts);
      frameLog.push(out.hiss.length);
      return out;
    },
  };

  // Warmup
  await swReal._sayLaya("नमस्ते।", { rate: 1.0 });

  for (const [label, prompt, opts] of [
    ["w28_no_comma", W28_NO_COMMA, { rate: 1.0 }],
    ["w56_no_comma", W56_NO_COMMA, { rate: 1.0 }],
    ["w90_no_comma", W90_NO_COMMA, { rate: 1.0 }],
    ["w28_slow_0.5x", W28_NO_COMMA, { rate: 0.5 }],
  ]) {
    frameLog.length = 0;
    const res = await swReal._sayLaya(prompt, opts);
    const maxFrames = Math.max(...frameLog);
    const audioSec = res.wav.length / res.sr;
    console.log(`BENCH ${label}: chunks=${frameLog.length} max_dec_frames=${maxFrames} audio=${audioSec.toFixed(2)}s ms=${res.ms.toFixed(1)} rtf=${res.rtf.toFixed(4)}x`);
    assert.ok(res.wav.length > 0, `${label}: expected non-empty audio`);
    assert.ok(maxFrames <= 750, `${label}: max_dec_frames=${maxFrames} exceeded 750`);
    for (let i = 0; i < res.wav.length; i++) {
      assert.ok(Number.isFinite(res.wav[i]), `${label}: non-finite sample at ${i}`);
    }
  }

  // Compare bounded vs unchunked baseline on w90_no_comma
  frameLog.length = 0;
  const bounded90 = await swReal._sayLaya(W90_NO_COMMA, { rate: 1.0 });
  const boundedMaxFrames = Math.max(...frameLog);
  frameLog.length = 0;
  const unchunked90 = await swReal._sayLaya(W90_NO_COMMA, { rate: 1.0, disable_chunk_cap: true });
  const unchunkedMaxFrames = Math.max(...frameLog);
  const speedup = unchunked90.rtf / Math.max(1e-6, bounded90.rtf);
  console.log(
    `BENCH w90_no_comma comparison: bounded(rtf=${bounded90.rtf.toFixed(4)}x, max_frames=${boundedMaxFrames}) vs unchunked(rtf=${unchunked90.rtf.toFixed(4)}x, max_frames=${unchunkedMaxFrames}) -> ${speedup.toFixed(2)}x faster`
  );
  assert.ok(boundedMaxFrames <= 750, `Bounded w90_no_comma max_dec_frames must be <= 750, got ${boundedMaxFrames}`);
  assert.ok(unchunkedMaxFrames > 2000, `Unchunked w90_no_comma baseline should exceed 2000 frames, got ${unchunkedMaxFrames}`);
  assert.ok(bounded90.rtf < unchunked90.rtf, `Bounded w90_no_comma must be faster than unchunked (${bounded90.rtf.toFixed(4)}x vs ${unchunked90.rtf.toFixed(4)}x)`);

  realSession.dispose();
  console.log("PASS: real sakhiya-laya GGUF WASM length-scaling benchmark succeeded");
}

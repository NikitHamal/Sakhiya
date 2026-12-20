#!/usr/bin/env node
/**
 * Closed-loop TTS-to-ASR evaluation harness (Sakhiya 24 kHz -> 16 kHz bridge -> Shrota ASR).
 *
 * Runs a fixed Nepali benchmark sentence set through:
 *   1. Sakhiya TTS ONNX (default: docs/models/v2b/model.int8.onnx) in BOTH:
 *        - `eval_clean: true` (clean audio, bypassing -62 dB room tone, 0.085 RMS leveling, 0.89/0.90 peak norm)
 *        - `eval_clean: false` (production mastering)
 *   2. Deterministic 24 kHz -> 16 kHz audio bridge (`eval/audio_bridge.mjs`)
 *   3. Shrota ASR ONNX (default: asr/model_tiny_v8/model.int8.onnx via asr/vendor/ort.wasm.min.mjs + asr/js/features.js + asr/js/ctc.js)
 *
 * Reports WER, CER, lenient WER, and latency/RTF in both modes alongside baseline ASR/TTS manifest metrics.
 *
 * Usage:
 *   node eval/closed_loop_eval.mjs --asr-dir ../asr [--tts-tier v2b] [--out /tmp/closed_loop_report.json]
 */
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { performance } from "node:perf_hooks";

import { prepareForAsr } from "./audio_bridge.mjs";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SAKHIYA_ROOT = path.resolve(__dirname, "..");

const FIXED_PROMPTS = [
  { id: "p01", text: "नेपालको राजधानी काठमाडौँ हिमालको काखमा रहेको एउटा ऐतिहासिक सहर हो।" },
  { id: "p02", text: "आज मौसम निकै रमाइलो र शान्त छ।" },
  { id: "p03", text: "नमस्ते, म सखिया हुँ। आज हामी नेपाली भाषामा कुरा गरौँ।" },
  { id: "p04", text: "स्वस्थ जीवनका लागि सफा पानी र ताजा हावा आवश्यक छ।" },
  { id: "p05", text: "आज तापक्रम -५°C छ।", ref: "आज तापक्रम माइनस पाँच डिग्री सेल्सियस छ।" },
  { id: "p06", text: "आज तापक्रम ५°C छ।", ref: "आज तापक्रम पाँच डिग्री सेल्सियस छ।" },
  { id: "p07", text: "डाक्टरले ५ mg औषधि दिए।", ref: "डाक्टरले पाँच मिलिग्राम औषधि दिए।" },
  { id: "p08", text: "बैठक १०:३० बजे।", ref: "बैठक दश बजेर तिस मिनेट।" },
  { id: "p09", text: "घरदेखि बजार २ km टाढा छ।", ref: "घरदेखि बजार दुई किलोमिटर टाढा छ।" },
  { id: "p10", text: "ब्याजदर ३.५% छ।", ref: "ब्याजदर तीन दशमलव पाँच प्रतिशत छ।" },
  { id: "p11", text: "गाडी ८ बजे छुट्छ।", ref: "गाडी आठ बजे छुट्छ।" },
  { id: "p12", text: "यो झोलामा २kg चामल छ।", ref: "यो झोलामा दुई किलोग्राम चामल छ।" },
  { id: "p13", text: "तपाईंलाई चिया मन पर्छ कि कफी?" },
  { id: "p14", text: "वाह! हिउँले डाँडाकाँडा सेताम्मे भएछन्।" },
  { id: "p15", text: "म भोलि आउँछु। तपाईं पनि आउनुहुन्छ?" },
  { id: "p16", text: "ढोका बिस्तारै बन्द गरिदिनुहोस्।" },
  { id: "p17", text: "कृष्णप्रसाद र श्रद्धा भक्तपुरबाट फर्किए।" },
  { id: "p18", text: "लुम्बिनीमा विभिन्न देशका तीर्थयात्री भेला भए।" },
  { id: "p19", text: "पोखराको फेवातालमा माछापुच्छ्रेको छाया देखिन्छ।" },
  { id: "p20", text: "सुर्खेतबाट जुम्ला जाने बाटो खुलेको छ।" },
  { id: "p21", text: "कागले कान लग्यो भन्दैमा कागको पछि नदौड।" },
  { id: "p22", text: "भान्सामा आमा गुन्द्रुक र भटमास पकाउँदै हुनुहुन्छ।" },
  { id: "p23", text: "कक्षामा विद्यार्थीहरूले पृथ्वीको चित्र बनाए।" },
  { id: "p24", text: "प्रत्येक व्यक्तिलाई आफ्नो भाषा बोल्ने अधिकार छ।" },
  { id: "p25", text: "नेपाल राष्ट्र बैंकले नयाँ मौद्रिक नीति सार्वजनिक गरेको छ।" },
  { id: "p26", text: "हावाहुरीका कारण विद्युत् आपूर्ति केही समय अवरुद्ध भयो।" },
  { id: "p27", text: "दोस्रो हाफमा घरेलु टोलीले बराबरी गोल फर्कायो।" },
  { id: "p28", text: "कृत्रिम बुद्धिमत्ताले नेपाली भाषाको विकासमा कसरी सघाउन सक्छ?" },
  { id: "p29", text: "चिसो बढेपछि गाउँका मानिसहरू आगो ताप्न आँगनमा भेला भए।" },
  { id: "p30", text: "आकाशमा बादल लाग्यो, तर पानी परेन। खेतमा माटो अझै सुक्खा छ।" },
  { id: "p31", text: "एकादेशमा एउटा सानो गाउँ थियो। गाउँको छेउमा ठूलो खोला बग्थ्यो।" },
  { id: "p32", text: "पहिले दायाँ हेर्नुहोस्। त्यसपछि बायाँ हेर्नुहोस्। बाटो खाली भएपछि मात्र पार गर्नुहोस्।" },
];

function parseArgs(argv) {
  const args = {
    asrDir: path.resolve(SAKHIYA_ROOT, "..", "asr"),
    ttsTier: "sakhiya-2",
    asrTier: "model_tiny_v8",
    out: null,
    compareOnly: false,
    checkGates: false,
    maxCompareCer: 2.0,
    minAirDb: -26.0,
    maxClosedLoopCer: 12.0,
  };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--asr-dir" && argv[i + 1]) args.asrDir = path.resolve(argv[++i]);
    else if (argv[i] === "--tts-tier" && argv[i + 1]) args.ttsTier = argv[++i];
    else if (argv[i] === "--asr-tier" && argv[i + 1]) args.asrTier = argv[++i];
    else if (argv[i] === "--out" && argv[i + 1]) args.out = path.resolve(argv[++i]);
    else if (argv[i] === "--compare-only") args.compareOnly = true;
    else if (argv[i] === "--check-gates") args.checkGates = true;
    else if (argv[i] === "--max-compare-cer" && argv[i + 1]) args.maxCompareCer = Number(argv[++i]);
    else if (argv[i] === "--min-air-db" && argv[i + 1]) args.minAirDb = Number(argv[++i]);
    else if (argv[i] === "--max-closed-loop-cer" && argv[i + 1]) args.maxClosedLoopCer = Number(argv[++i]);
  }
  return args;
}

function computeAirDb(wav, sr = 24000) {
  const N = 1024, H = 256, n = wav.length;
  if (n < N) return -30;
  let sumSq = 0;
  for (let i = 0; i < n; i++) sumSq += wav[i] * wav[i];
  const rms = Math.sqrt(sumSq / n) + 1e-9, scale = 0.125 / rms, nf = Math.max(1, Math.floor((n - N) / H));
  const win = new Float32Array(N);
  for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1));
  const cos = new Float32Array(N / 2), sin = new Float32Array(N / 2), rev = new Uint32Array(N);
  for (let i = 0; i < N / 2; i++) { cos[i] = Math.cos((-2 * Math.PI * i) / N); sin[i] = Math.sin((-2 * Math.PI * i) / N); }
  for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < 10; b++) r |= ((i >> b) & 1) << (9 - b); rev[i] = r; }
  function fft(re, im) {
    for (let i = 0; i < N; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let size = 2; size <= N; size <<= 1) {
      const half = size >> 1, step = N / size;
      for (let i = 0; i < N; i += size) for (let j = 0, k = 0; j < half; j++, k += step) {
        const a = i + j, b = a + half, wr = cos[k], wi = sin[k];
        const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
  const midBins = [], airBins = [];
  for (let k = 0; k <= 512; k++) { const f = (k * sr) / N; if (f >= 600 && f <= 4000) midBins.push(k); if (f >= 8500 && f <= 11500) airBins.push(k); }
  const frameE = new Float32Array(nf), midPow = new Float32Array(nf), airPow = new Float32Array(nf);
  let maxE = 0;
  const re = new Float32Array(N), im = new Float32Array(N);
  for (let f = 0; f < nf; f++) {
    let e = 0;
    for (let i = 0; i < N; i++) { const v = wav[f * H + i] * scale * win[i]; re[i] = v; im[i] = 0; e += v * v; }
    frameE[f] = e / N; if (frameE[f] > maxE) maxE = frameE[f];
    fft(re, im);
    let mp = 0, ap = 0;
    for (const k of midBins) { const m = Math.hypot(re[k], im[k]) + 1e-7; mp += m * m; }
    for (const k of airBins) { const m = Math.hypot(re[k], im[k]) + 1e-7; ap += m * m; }
    midPow[f] = mp / midBins.length + 1e-12; airPow[f] = ap / airBins.length;
  }
  let sumAir = 0, sumMid = 0, cnt = 0;
  for (let f = 0; f < nf; f++) if (frameE[f] > 0.02 * maxE) { sumAir += airPow[f]; sumMid += midPow[f]; cnt++; }
  return cnt ? Number((10 * Math.log10((sumAir / cnt + 1e-12) / (sumMid / cnt + 1e-12))).toFixed(2)) : -30;
}

// Pure JS port of shrota3/text.py normalize_asr & lenient_key + shrota3/metrics.py WER/CER
function normalizeAsr(text) {
  const digits = { "0": "०", "1": "१", "2": "२", "3": "३", "4": "४", "5": "५", "6": "६", "7": "७", "8": "८", "9": "९" };
  return String(text || "")
    .normalize("NFC")
    .replace(/[\u200b\u200c\u200d\u2060\ufeff]/g, "")
    .toLowerCase()
    .replace(/[0-9]/g, (c) => digits[c])
    .replace(/[\u0964\u0965\u0970]/g, " ")
    .replace(/[^\u0900-\u097f a-z]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function lenientKey(text) {
  return normalizeAsr(text)
    .replaceAll("\u0940", "\u093f")
    .replaceAll("\u0942", "\u0941")
    .replaceAll("\u0901", "\u0902")
    .replaceAll("\u0908", "\u0907")
    .replaceAll("\u090a", "\u0909")
    .replaceAll("\u093c", "")
    .replaceAll("\u0919", "\u0928")
    .replaceAll("\u091e", "\u0928")
    .replaceAll("\u0937", "\u0936");
}

function editDistance(a, b) {
  if (a.length < b.length) [a, b] = [b, a];
  let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] !== b[j - 1] ? 1 : 0));
    }
    prev = cur;
  }
  return prev[b.length];
}

function scoreSet(refs, hyps) {
  const R = refs.map(normalizeAsr);
  const H = hyps.map(normalizeAsr);
  let wErr = 0, wTot = 0, cErr = 0, cTot = 0, lwErr = 0, lwTot = 0;
  for (let i = 0; i < R.length; i++) {
    const rw = R[i].split(" ").filter(Boolean), hw = H[i].split(" ").filter(Boolean);
    wErr += editDistance(rw, hw); wTot += rw.length;
    const rc = Array.from(R[i]), hc = Array.from(H[i]);
    cErr += editDistance(rc, hc); cTot += rc.length;
    const lrw = lenientKey(R[i]).split(" ").filter(Boolean), lhw = lenientKey(H[i]).split(" ").filter(Boolean);
    lwErr += editDistance(lrw, lhw); lwTot += lrw.length;
  }
  return {
    wer: Number(((100 * wErr) / Math.max(1, wTot)).toFixed(2)),
    cer: Number(((100 * cErr) / Math.max(1, cTot)).toFixed(2)),
    wer_lenient: Number(((100 * lwErr) / Math.max(1, lwTot)).toFixed(2)),
    n_utts: R.length,
    n_words: wTot,
    word_errors: wErr,
  };
}

async function loadOrt(asrDir) {
  const vendorDir = path.join(asrDir, "vendor");
  const ort = await import(pathToFileURL(path.join(vendorDir, "ort.wasm.min.mjs")).href);
  ort.env.wasm.wasmPaths = pathToFileURL(vendorDir + path.sep).href;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  return ort;
}

function makeLocalFetch(baseDir) {
  return async (url) => {
    const clean = String(url).replace(/\?.*$/, "");
    const fp = path.isAbsolute(clean) ? clean : path.resolve(baseDir, clean);
    const buf = fs.readFileSync(fp);
    return {
      ok: true,
      status: 200,
      async json() { return JSON.parse(buf.toString("utf-8")); },
      async arrayBuffer() { return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength); },
      async text() { return buf.toString("utf-8"); },
    };
  };
}

async function createSakhiyaEngine(ort, docsDir, tierDir, useGguf = false) {
  const localFetch = makeLocalFetch(docsDir);
  const ortShim = {
    env: ort.env,
    Tensor: function Tensor(type, data, dims) {
      let hostData = data;
      if (type === "float32" && !(data instanceof Float32Array)) hostData = Float32Array.from(data);
      else if (type === "int64" && !(data instanceof BigInt64Array)) hostData = BigInt64Array.from(data);
      return new ort.Tensor(type, hostData, dims);
    },
    InferenceSession: {
      create(buf, opts) {
        const hostBuf = buf instanceof ArrayBuffer
          ? new Uint8Array(buf)
          : new Uint8Array(buf.buffer, buf.byteOffset || 0, buf.byteLength || buf.length);
        return ort.InferenceSession.create(hostBuf, opts);
      },
    },
  };
  const sandbox = {
    window: null,
    self: null,
    SAKHIYA_ORT: ort.env.wasm.wasmPaths,
    ort: ortShim,
    fetch: localFetch,
    performance,
    console,
    setTimeout, clearTimeout,
    Uint8Array, Int32Array, Float32Array, BigInt64Array, RangeError, Error, encodeURIComponent,
  };
  if (useGguf) {
    const wasmDir = path.join(docsDir, "wasm");
    const wasmJsPath = path.join(wasmDir, "sakhiya_voca_wasm.js");
    const wasmBin = fs.readFileSync(path.join(wasmDir, "sakhiya_voca_wasm.wasm"));
    const factory = new Function(
      "require", "__dirname", "__filename",
      fs.readFileSync(wasmJsPath, "utf-8") + "\nreturn SakhiyaVocaWasm;"
    )(require, wasmDir, wasmJsPath);
    sandbox.SakhiyaVocaWasm = () => factory({ wasmBinary: wasmBin });
  }
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  const scripts = useGguf
    ? ["gguf_session.js", "chibi_sf.js", "g2p.js", "voca_frontend.js", "prosody.js", "tts.js"]
    : ["chibi_sf.js", "g2p.js", "voca_frontend.js", "prosody.js", "tts.js"];
  for (const jsFile of scripts) {
    vm.runInContext(fs.readFileSync(path.join(docsDir, jsFile), "utf-8"), sandbox, { filename: jsFile });
  }
  await sandbox.SK.load("data/frontend.json");
  await sandbox.SK.loadLinguisticRules?.("data/linguistic-rules.v1.json");
  if (!sandbox.SK.normalizeAsync) sandbox.SK.normalizeAsync = async (t, l) => sandbox.SK.normalize(t, l);
  const tts = new sandbox.SakhiyaWeb();
  await tts.init("tiny", tierDir);
  return tts;
}

async function createShrotaAsr(ort, asrDir, tierName) {
  const tierDir = path.join(asrDir, tierName);
  const meta = JSON.parse(fs.readFileSync(path.join(tierDir, "meta.json"), "utf-8"));
  const pieces = JSON.parse(fs.readFileSync(path.join(tierDir, "tokenizer.json"), "utf-8")).pieces;
  const cmvn = JSON.parse(fs.readFileSync(path.join(tierDir, "cmvn.json"), "utf-8"));
  const modelBytes = new Uint8Array(fs.readFileSync(path.join(tierDir, "model.int8.onnx")));
  const session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  const { logMel } = await import(pathToFileURL(path.join(asrDir, "js", "features.js")).href);
  const { greedy } = await import(pathToFileURL(path.join(asrDir, "js", "ctc.js")).href);

  return {
    meta,
    async transcribe(wav16k) {
      const t0 = performance.now();
      const { data, frames } = logMel(wav16k, cmvn);
      if (frames < 8) return { text: "", ms: performance.now() - t0 };
      const out = await session.run({ feats: new ort.Tensor("float32", data, [1, frames, 80]) });
      const lp = out.logp;
      const text = greedy(lp.data, lp.dims[1], pieces.length, pieces);
      return { text, ms: performance.now() - t0 };
    },
  };
}

async function main() {
  const args = parseArgs(process.argv);
  const docsDir = path.join(SAKHIYA_ROOT, "docs");
  const sakhiyaTiers = JSON.parse(fs.readFileSync(path.join(docsDir, "tiers.json"), "utf-8"));
  const asrTiers = JSON.parse(fs.readFileSync(path.join(args.asrDir, "tiers.json"), "utf-8"));
  const ttsEntry = sakhiyaTiers.tiers.find((t) => t.id === args.ttsTier) || sakhiyaTiers.tiers[0];

  const ort = await loadOrt(args.asrDir);
  const tts = await createSakhiyaEngine(ort, docsDir, ttsEntry.dir, false);
  const asr = await createShrotaAsr(ort, args.asrDir, args.asrTier);

  const modes = args.compareOnly
    ? []
    : [
        { name: "eval_clean", eval_clean: true },
        { name: "production_mastering", eval_clean: false },
      ];

  const results = {};
  for (const mode of modes) {
    const refs = [];
    const hyps = [];
    const airs = [];
    const items = [];
    let totalTtsMs = 0, totalBridgeMs = 0, totalAsrMs = 0, totalAudioSec = 0;

    for (const p of FIXED_PROMPTS) {
      const t0 = performance.now();
      const syn = await tts.say(p.text, { lang: "ne", eval_clean: mode.eval_clean });
      const ttsMs = performance.now() - t0;
      const airDb = computeAirDb(syn.wav, syn.sr);
      airs.push(airDb);

      const t1 = performance.now();
      const bridged = prepareForAsr(syn.wav, {
        srcRate: syn.sr,
        targetFrontend: "conformer-ctc",
        sourceContract: syn.audio_contract,
      });
      const bridgeMs = performance.now() - t1;

      const asrRes = await asr.transcribe(bridged.wav);
      refs.push(p.ref ?? p.text);
      hyps.push(asrRes.text);
      totalTtsMs += ttsMs;
      totalBridgeMs += bridgeMs;
      totalAsrMs += asrRes.ms;
      totalAudioSec += bridged.stats.duration_sec;

      items.push({
        id: p.id,
        input: p.text,
        ref: p.ref ?? p.text,
        hyp: asrRes.text,
        audio_sec: bridged.stats.duration_sec,
        air_db: airDb,
        peak_16k: bridged.stats.peak,
        rms_16k: bridged.stats.rms,
        tts_ms: Number(ttsMs.toFixed(1)),
        bridge_ms: Number(bridgeMs.toFixed(1)),
        asr_ms: Number(asrRes.ms.toFixed(1)),
      });
    }

    const metrics = scoreSet(refs, hyps);
    results[mode.name] = {
      eval_clean: mode.eval_clean,
      metrics,
      mean_air_db: Number((airs.reduce((a, b) => a + b, 0) / Math.max(1, airs.length)).toFixed(2)),
      latency: {
        total_audio_sec: Number(totalAudioSec.toFixed(3)),
        tts_ms: Number(totalTtsMs.toFixed(1)),
        bridge_ms: Number(totalBridgeMs.toFixed(1)),
        asr_ms: Number(totalAsrMs.toFixed(1)),
        tts_rtf: Number((totalTtsMs / 1000 / Math.max(totalAudioSec, 1e-3)).toFixed(4)),
        asr_rtf: Number((totalAsrMs / 1000 / Math.max(totalAudioSec, 1e-3)).toFixed(4)),
      },
      items,
    };
  }

  // Compare Room parity suite (worker defaults: ONNX single, ONNX sayLong, GGUF WASM)
  const compareManifestPath = path.join(docsDir, "compare", "manifest.json");
  const compareResults = {};
  if (fs.existsSync(compareManifestPath)) {
    const compareSents = JSON.parse(fs.readFileSync(compareManifestPath, "utf-8")).sentences.filter((s) => s.id !== "nums");
    const hasGgufWasm = fs.existsSync(path.join(docsDir, "wasm", "sakhiya_voca_wasm.wasm"));
    const ggufTts = hasGgufWasm ? await createSakhiyaEngine(ort, docsDir, ttsEntry.dir, true) : null;
    const paths = [
      { name: "onnx_default", engine: tts, opt: { lang: "ne", _long: false } },
      { name: "saylong_default", engine: tts, opt: { lang: "ne" } },
    ];
    if (ggufTts) paths.push({ name: "gguf_wasm_default", engine: ggufTts, opt: { lang: "ne", _long: false } });

    for (const pth of paths) {
      const refs = [], hyps = [], airs = [];
      let totalTtsMs = 0, totalAudioSec = 0;
      for (const s of compareSents) {
        const t0 = performance.now();
        const syn = await pth.engine.say(s.text, pth.opt);
        totalTtsMs += performance.now() - t0;
        totalAudioSec += syn.wav.length / syn.sr;
        airs.push(computeAirDb(syn.wav, syn.sr));
        const bridged = prepareForAsr(syn.wav, { srcRate: syn.sr, targetFrontend: "conformer-ctc", sourceContract: syn.audio_contract });
        const asrRes = await asr.transcribe(bridged.wav);
        refs.push(s.text);
        hyps.push(asrRes.text);
      }
      compareResults[pth.name] = {
        metrics: scoreSet(refs, hyps),
        mean_air_db: Number((airs.reduce((a, b) => a + b, 0) / Math.max(1, airs.length)).toFixed(2)),
        tts_rtf: Number((totalTtsMs / 1000 / Math.max(totalAudioSec, 1e-3)).toFixed(4)),
      };
    }
  }

  const gateErrors = [];
  if (args.checkGates) {
    for (const [k, res] of Object.entries(compareResults)) {
      if (res.metrics.cer > args.maxCompareCer) {
        gateErrors.push(`${k}: Compare Room CER ${res.metrics.cer}% > ${args.maxCompareCer}%`);
      }
      if (res.mean_air_db < args.minAirDb) {
        gateErrors.push(`${k}: mean spectral air ${res.mean_air_db} dB < ${args.minAirDb} dB`);
      }
    }
    if (results.production_mastering) {
      if (results.production_mastering.metrics.cer > args.maxClosedLoopCer) {
        gateErrors.push(`production_mastering: CER ${results.production_mastering.metrics.cer}% > ${args.maxClosedLoopCer}%`);
      }
      if (results.production_mastering.mean_air_db < args.minAirDb) {
        gateErrors.push(`production_mastering: mean spectral air ${results.production_mastering.mean_air_db} dB < ${args.minAirDb} dB`);
      }
    }
  }

  const report = {
    schema_version: "closed-loop-eval.v1",
    tts_model: { id: ttsEntry.id, label: ttsEntry.label, model_rev: ttsEntry.model_rev ?? null, mb: ttsEntry.mb, rtf_manifest: ttsEntry.rtf },
    asr_model: {
      id: args.asrTier,
      label: asr.meta.label,
      baseline_pro_mean_wer: asrTiers.pro_mean_wer,
      baseline_fast_mean_wer: asrTiers.fast_mean_wer,
    },
    modes: results,
    compare_room: compareResults,
    gates: args.checkGates ? { passed: gateErrors.length === 0, errors: gateErrors } : undefined,
  };

  const outJson = JSON.stringify(report, null, 2);
  if (args.out) {
    fs.mkdirSync(path.dirname(args.out), { recursive: true });
    fs.writeFileSync(args.out, outJson + "\n", "utf-8");
  }
  console.log(outJson);
  if (args.checkGates && gateErrors.length > 0) {
    for (const err of gateErrors) console.error(`GATE FAIL: ${err}`);
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

#!/usr/bin/env node
/**
 * Closed-loop TTS-to-ASR evaluation harness (Sakhiya 24 kHz -> 16 kHz bridge -> Shrota ASR).
 *
 * Runs a fixed Nepali benchmark sentence set through:
 *   1. Sakhiya TTS ONNX (default: docs/models/v3/model.int8.onnx, with clean fallback) in BOTH:
 *        - `eval_clean: true` (clean audio, bypassing room tone, 0.085 RMS leveling, 0.89/0.90 peak norm)
 *        - `eval_clean: false` (production mastering)
 *   2. Deterministic 24 kHz -> 16 kHz audio bridge (`eval/audio_bridge.mjs`)
 *   3. Shrota ASR ONNX (default: asr/model_tiny_v5/model.int8.onnx via asr/vendor/ort.wasm.min.mjs + asr/js/features.js + asr/js/ctc.js + asr/js/lm.js)
 *
 * Reports WER, CER, lenient WER, and latency/RTF in both modes alongside baseline ASR/TTS manifest metrics.
 *
 * Usage:
 *   node eval/closed_loop_eval.mjs --asr-dir ../asr [--tts-tier v3] [--asr-tier model_tiny_v5] [--decoder beam|greedy] [--max-prompts N] [--out /tmp/closed_loop_report.json]
 */
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { gunzipSync } from "node:zlib";
import { fileURLToPath, pathToFileURL } from "node:url";
import { performance } from "node:perf_hooks";

import { prepareForAsr } from "./audio_bridge.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SAKHIYA_ROOT = path.resolve(__dirname, "..");

const FIXED_PROMPTS = [
  { id: "p01", text: "नेपालको राजधानी काठमाडौँ हिमालको काखमा रहेको एउटा ऐतिहासिक सहर हो।" },
  { id: "p02", text: "आज मौसम निकै रमाइलो र शान्त छ।" },
  { id: "p03", text: "नमस्ते, म सखिया हुँ। आज हामी नेपाली भाषामा कुरा गरौँ।" },
  { id: "p04", text: "स्वस्थ जीवनका लागि सफा पानी र ताजा हावा आवश्यक छ।" },
];

function parseArgs(argv) {
  const args = {
    asrDir: path.resolve(SAKHIYA_ROOT, "..", "asr"),
    ttsTier: "v3",
    asrTier: "model_tiny_v5",
    decoder: "beam",
    maxPrompts: null,
    out: null,
  };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--asr-dir" && argv[i + 1]) args.asrDir = path.resolve(argv[++i]);
    else if (argv[i] === "--tts-tier" && argv[i + 1]) args.ttsTier = argv[++i];
    else if (argv[i] === "--asr-tier" && argv[i + 1]) args.asrTier = argv[++i];
    else if (argv[i] === "--decoder" && argv[i + 1]) args.decoder = argv[++i];
    else if (argv[i] === "--max-prompts" && argv[i + 1]) {
      const n = Number.parseInt(argv[++i], 10);
      if (!Number.isFinite(n) || n < 1) {
        throw new Error(`Invalid --max-prompts value: expected a positive integer, got "${argv[i]}"`);
      }
      args.maxPrompts = n;
    } else if (argv[i] === "--out" && argv[i + 1]) args.out = path.resolve(argv[++i]);
  }
  if (args.decoder !== "beam" && args.decoder !== "greedy") {
    throw new Error(`Invalid --decoder "${args.decoder}": expected "beam" or "greedy"`);
  }
  return args;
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

async function createSakhiyaEngine(ort, docsDir, tierDir) {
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
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  for (const jsFile of ["g2p.js", "voca_frontend.js", "prosody.js", "tts.js"]) {
    vm.runInContext(fs.readFileSync(path.join(docsDir, jsFile), "utf-8"), sandbox, { filename: jsFile });
  }
  await sandbox.SK.load("data/frontend.json");
  await sandbox.SK.loadLinguisticRules("data/linguistic-rules.v1.json");
  if (!sandbox.SK.normalizeAsync) sandbox.SK.normalizeAsync = async (t, l) => sandbox.SK.normalize(t, l);
  const tts = new sandbox.SakhiyaWeb();
  await tts.init("tiny", tierDir);
  return tts;
}

function resolveTtsTier(sakhiyaTiers, requestedId) {
  const tiers = Array.isArray(sakhiyaTiers.tiers) ? sakhiyaTiers.tiers : [];
  const readyTiers = tiers.filter((t) => t.ready !== false);
  const exact = tiers.find((t) => t.id === requestedId && t.ready !== false);
  if (exact) {
    return { entry: exact, fallbackUsed: false, fallbackReason: null };
  }
  const defaultId = sakhiyaTiers.manifest_v1 && sakhiyaTiers.manifest_v1.default_model;
  const fallback =
    readyTiers.find((t) => t.id === "v2b") ||
    readyTiers.find((t) => t.id === "sakhiya_new_v2b") ||
    (defaultId ? readyTiers.find((t) => t.id === defaultId) : null) ||
    readyTiers[0] ||
    tiers[0];
  if (!fallback) {
    throw new Error(`No TTS tiers available in docs/tiers.json (requested "${requestedId}")`);
  }
  const reason = `Requested TTS tier "${requestedId}" not found/ready; fell back to "${fallback.id}"`;
  console.error(`[closed_loop_eval] ${reason}`);
  return { entry: fallback, fallbackUsed: true, fallbackReason: reason };
}

function readJsonRequired(filePath, label) {
  if (!fs.existsSync(filePath)) {
    throw new Error(`Missing required ${label}: ${filePath}`);
  }
  return JSON.parse(fs.readFileSync(filePath, "utf-8"));
}

async function createShrotaAsr(ort, asrDir, tierName, decoderMode = "beam") {
  const tierDir = path.join(asrDir, tierName);
  const metaPath = path.join(tierDir, "meta.json");
  const tokPath = path.join(tierDir, "tokenizer.json");
  const cmvnPath = path.join(tierDir, "cmvn.json");
  const modelPath = path.join(tierDir, "model.int8.onnx");

  const meta = readJsonRequired(metaPath, "ASR model metadata (meta.json)");
  const pieces = readJsonRequired(tokPath, "ASR tokenizer (tokenizer.json)").pieces;
  const cmvn = readJsonRequired(cmvnPath, "ASR CMVN stats (cmvn.json)");
  if (!fs.existsSync(modelPath)) {
    throw new Error(`Missing required ASR ONNX model: ${modelPath}`);
  }
  const modelBytes = new Uint8Array(fs.readFileSync(modelPath));
  const session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  const { logMel } = await import(pathToFileURL(path.join(asrDir, "js", "features.js")).href);
  const { greedy, beamSearch } = await import(pathToFileURL(path.join(asrDir, "js", "ctc.js")).href);
  const { parseBinaryLM, NgramLM } = await import(pathToFileURL(path.join(asrDir, "js", "lm.js")).href);

  const alpha = meta.alpha ?? 0.25;
  const beta = meta.beta ?? 2.0;
  const lmRel = meta.lm_url || path.join(tierName, "lm.bin.gz");
  let lm = null;

  if (decoderMode === "beam") {
    const lmPath = path.resolve(asrDir, lmRel);
    if (!fs.existsSync(lmPath)) {
      throw new Error(`Missing required ASR language model for beam decoding: ${lmPath} (pass --decoder greedy to decode without LM)`);
    }
    const raw = gunzipSync(fs.readFileSync(lmPath));
    const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
    const isSlm1 = raw.byteLength >= 4 && raw[0] === 0x53 && raw[1] === 0x4c && raw[2] === 0x4d && raw[3] === 0x31;
    lm = isSlm1 ? new NgramLM(parseBinaryLM(ab)) : new NgramLM(JSON.parse(raw.toString("utf-8")));
  }

  const decoderLabel = decoderMode === "beam" ? "beam+LM" : "greedy";

  return {
    meta,
    decoder: decoderLabel,
    lmUrl: decoderMode === "beam" ? lmRel : null,
    alpha,
    beta,
    async transcribe(wav16k) {
      const t0 = performance.now();
      const { data, frames } = logMel(wav16k, cmvn);
      if (frames < 8) return { text: "", ms: performance.now() - t0 };
      const out = await session.run({ feats: new ort.Tensor("float32", data, [1, frames, 80]) });
      const lp = out.logp;
      const text = decoderMode === "beam"
        ? beamSearch(lp.data, lp.dims[1], pieces.length, pieces, lm, { alpha, beta })
        : greedy(lp.data, lp.dims[1], pieces.length, pieces, { postprocess: true });
      return { text, ms: performance.now() - t0 };
    },
  };
}

async function main() {
  const args = parseArgs(process.argv);
  const docsDir = path.join(SAKHIYA_ROOT, "docs");
  const sakhiyaTiers = readJsonRequired(path.join(docsDir, "tiers.json"), "TTS tiers manifest");
  const asrBenchmarks = readJsonRequired(path.join(args.asrDir, "benchmarks.json"), "ASR benchmarks manifest (benchmarks.json)");
  const { entry: ttsEntry, fallbackUsed, fallbackReason } = resolveTtsTier(sakhiyaTiers, args.ttsTier);

  const benchSystems = Array.isArray(asrBenchmarks.systems) ? asrBenchmarks.systems : [];
  const benchSystem =
    benchSystems.find((s) => typeof s.evidence === "string" && s.evidence.startsWith(`${args.asrTier}/`)) ||
    benchSystems.find((s) => s.id === "shrota_tiny_v5") ||
    benchSystems.find((s) => s.mine) ||
    null;

  const benchDetailsPath = path.join(args.asrDir, args.asrTier, "bench.json");
  const benchDetails = fs.existsSync(benchDetailsPath)
    ? JSON.parse(fs.readFileSync(benchDetailsPath, "utf-8"))
    : null;

  const ort = await loadOrt(args.asrDir);
  const tts = await createSakhiyaEngine(ort, docsDir, ttsEntry.dir);
  const asr = await createShrotaAsr(ort, args.asrDir, args.asrTier, args.decoder);

  const prompts = args.maxPrompts ? FIXED_PROMPTS.slice(0, args.maxPrompts) : FIXED_PROMPTS;
  const modes = [
    { name: "eval_clean", eval_clean: true },
    { name: "production_mastering", eval_clean: false },
  ];

  const results = {};
  for (const mode of modes) {
    const refs = [];
    const hyps = [];
    const items = [];
    let totalTtsMs = 0, totalBridgeMs = 0, totalAsrMs = 0, totalAudioSec = 0;

    for (const p of prompts) {
      const t0 = performance.now();
      const syn = await tts.say(p.text, { lang: "ne", rate: 1.0, eval_clean: mode.eval_clean });
      const ttsMs = performance.now() - t0;

      const t1 = performance.now();
      const bridged = prepareForAsr(syn.wav, {
        srcRate: syn.sr,
        targetFrontend: "conformer-ctc",
        sourceContract: syn.audio_contract,
      });
      const bridgeMs = performance.now() - t1;

      const asrRes = await asr.transcribe(bridged.wav);
      refs.push(p.text);
      hyps.push(asrRes.text);
      totalTtsMs += ttsMs;
      totalBridgeMs += bridgeMs;
      totalAsrMs += asrRes.ms;
      totalAudioSec += bridged.stats.duration_sec;

      items.push({
        id: p.id,
        ref: p.text,
        hyp: asrRes.text,
        audio_sec: bridged.stats.duration_sec,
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

  const baselineBenchmarks = {
    schema_version: asrBenchmarks.schema_version || null,
    system_id: benchSystem ? benchSystem.id : null,
    metrics: benchSystem ? benchSystem.metrics : null,
    ...(benchDetails && benchDetails.tests ? { detailed_tests: benchDetails.tests } : {}),
  };

  const report = {
    schema_version: "closed-loop-eval.v2",
    tts_model: {
      id: ttsEntry.id,
      label: ttsEntry.label,
      mb: ttsEntry.mb,
      rtf_manifest: ttsEntry.rtf,
      requested_id: args.ttsTier,
      fallback_used: fallbackUsed,
      ...(fallbackReason ? { fallback_reason: fallbackReason } : {}),
    },
    asr_model: {
      id: args.asrTier,
      label: asr.meta.label,
      decoder: asr.decoder,
      lm_url: asr.lmUrl,
      alpha: asr.alpha,
      beta: asr.beta,
      baseline_benchmarks: baselineBenchmarks,
    },
    modes: results,
  };

  const outJson = JSON.stringify(report, null, 2);
  if (args.out) {
    fs.mkdirSync(path.dirname(args.out), { recursive: true });
    fs.writeFileSync(args.out, outJson + "\n", "utf-8");
  }
  console.log(outJson);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

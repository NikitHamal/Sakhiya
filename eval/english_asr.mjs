/**
 * English ONNX CTC ASR loader, NeMo log-mel frontend, CTC greedy decoder, and WER scorer
 * for eval/shipped_voice_eval.mjs.
 *
 * Supports NeMo Conformer / Parakeet CTC ONNX model directories containing:
 *   - config.json (optional; reads features_size, defaulting to 80)
 *   - vocab.txt ("<token> <id>" per line, or one token per line; detects <blk>)
 *   - model.int8.onnx or model.onnx
 *   - optional nemo80.onnx / nemo128.onnx / preprocessor.onnx (falls back to pure-JS NeMo log-mel)
 */
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { performance } from "node:perf_hooks";

const nodeRequire = createRequire(import.meta.url);

export async function loadEnglishOrt(enAsrDir, asrDir = null) {
  const candidates = [];
  if (process.env.ORT_NODE_PATH) candidates.push(process.env.ORT_NODE_PATH);
  candidates.push("onnxruntime-node");
  for (const modName of candidates) {
    try {
      return nodeRequire(modName);
    } catch {
      // Try next runtime candidate.
    }
  }
  const vendorDirs = [
    enAsrDir && path.join(enAsrDir, "vendor"),
    asrDir && path.join(asrDir, "vendor"),
  ].filter(Boolean);
  for (const vendorDir of vendorDirs) {
    const mjs = path.join(vendorDir, "ort.wasm.min.mjs");
    if (fs.existsSync(mjs)) {
      const ort = await import(pathToFileURL(mjs).href);
      ort.env.wasm.wasmPaths = pathToFileURL(vendorDir + path.sep).href;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      return ort;
    }
  }
  throw new Error(
    "Could not load ONNX Runtime for English ASR. Install onnxruntime-node (or set ORT_NODE_PATH), " +
    "or provide vendor/ort.wasm.min.mjs in --en-asr-dir or --asr-dir."
  );
}

export function parseVocabTxt(text) {
  const lines = String(text || "").split(/\r?\n/).filter((l) => l.length > 0);
  const tokens = [];
  let blankId = -1;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const m = line.match(/^(.*)\s+(\d+)\s*$/);
    const tok = m ? m[1] : line;
    const idx = m ? Number(m[2]) : i;
    tokens[idx] = tok;
    if (tok === "<blk>" || tok === "<blank>" || tok === "<eps>") blankId = idx;
  }
  if (blankId < 0) blankId = tokens.length - 1;
  return { tokens, blankId };
}

export function ctcGreedyDecode(logProbs, timeSteps, vocabSize, tokens, blankId) {
  const out = [];
  let prev = -1;
  for (let t = 0; t < timeSteps; t++) {
    const base = t * vocabSize;
    let bestId = 0;
    let bestVal = logProbs[base];
    for (let v = 1; v < vocabSize; v++) {
      const val = logProbs[base + v];
      if (val > bestVal) {
        bestVal = val;
        bestId = v;
      }
    }
    if (bestId !== blankId && bestId !== prev) {
      const piece = tokens[bestId];
      if (piece && piece !== "<unk>" && piece !== "<blk>") out.push(piece);
    }
    prev = bestId;
  }
  return out.join("").replace(/\u2581/g, " ").replace(/\s+/g, " ").trim();
}

export function normalizeEnglishAsr(text) {
  return String(text || "")
    .normalize("NFKC")
    .toLowerCase()
    .replace(/[\u2018\u2019`]/g, "'")
    .replace(/[^a-z0-9'\s]/g, " ")
    .replace(/(^|\s)'+|'+(\s|$)/g, " ")
    .replace(/\s+/g, " ")
    .trim();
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

export function scoreEnglishSet(refs, hyps) {
  const R = refs.map(normalizeEnglishAsr);
  const H = hyps.map(normalizeEnglishAsr);
  let wErr = 0;
  let wTot = 0;
  let cErr = 0;
  let cTot = 0;
  for (let i = 0; i < R.length; i++) {
    const rw = R[i].split(" ").filter(Boolean);
    const hw = H[i].split(" ").filter(Boolean);
    wErr += editDistance(rw, hw);
    wTot += rw.length;
    const rc = Array.from(R[i]);
    const hc = Array.from(H[i]);
    cErr += editDistance(rc, hc);
    cTot += rc.length;
  }
  const frac = wErr / Math.max(1, wTot);
  return {
    english_wer: Number(frac.toFixed(4)),
    wer: Number((100 * frac).toFixed(2)),
    cer: Number(((100 * cErr) / Math.max(1, cTot)).toFixed(2)),
    n_utts: R.length,
    n_words: wTot,
    word_errors: wErr,
  };
}

// --- Pure-JS NeMo AudioToMelSpectrogramPreprocessor (Slaney mel, per-feature norm) ---

function hzToMelSlaney(hz) {
  const fMin = 0.0;
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = (minLogHz - fMin) / fSp;
  const logStep = Math.log(6.4) / 27.0;
  if (hz >= minLogHz) return minLogMel + Math.log(hz / minLogHz) / logStep;
  return (hz - fMin) / fSp;
}

function melToHzSlaney(mel) {
  const fMin = 0.0;
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = (minLogHz - fMin) / fSp;
  const logStep = Math.log(6.4) / 27.0;
  if (mel >= minLogMel) return minLogHz * Math.exp(logStep * (mel - minLogMel));
  return fMin + fSp * mel;
}

const melBankCache = new Map();

function getSlaneyMelBank(nMels, nFft, sampleRate) {
  const key = `${nMels}:${nFft}:${sampleRate}`;
  if (melBankCache.has(key)) return melBankCache.get(key);
  const nBins = (nFft >> 1) + 1;
  const melMin = hzToMelSlaney(0);
  const melMax = hzToMelSlaney(sampleRate / 2);
  const melPts = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    melPts[i] = melToHzSlaney(melMin + ((melMax - melMin) * i) / (nMels + 1));
  }
  const fftFreqs = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) fftFreqs[k] = (sampleRate * k) / nFft;

  const filters = Array.from({ length: nMels }, () => []);
  for (let m = 0; m < nMels; m++) {
    const fLeft = melPts[m];
    const fCenter = melPts[m + 1];
    const fRight = melPts[m + 2];
    const enorm = 2.0 / (fRight - fLeft);
    for (let k = 0; k < nBins; k++) {
      const f = fftFreqs[k];
      let w = 0;
      if (f > fLeft && f < fCenter) w = (f - fLeft) / (fCenter - fLeft);
      else if (f >= fCenter && f < fRight) w = (fRight - f) / (fRight - fCenter);
      if (w > 0) filters[m].push([k, w * enorm]);
    }
  }
  melBankCache.set(key, filters);
  return filters;
}

function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang);
    const wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1.0;
      let curIm = 0.0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * curRe - im[i + j + half] * curIm;
        const vIm = re[i + j + half] * curIm + im[i + j + half] * curRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = nextRe;
      }
    }
  }
}

export function computeNemoLogMel(wav16k, {
  nMels = 80,
  sampleRate = 16000,
  nFft = 512,
  winLength = 400,
  hopLength = 160,
  preemph = 0.97,
} = {}) {
  const nIn = wav16k.length;
  if (nIn === 0) return { data: new Float32Array(0), nMels, frames: 0 };

  // Pre-emphasis (matches NeMo: x[t] - preemph * x[t - 1], x[0] unchanged)
  const pre = new Float64Array(nIn);
  pre[0] = wav16k[0];
  for (let i = 1; i < nIn; i++) pre[i] = wav16k[i] - preemph * wav16k[i - 1];

  // Center-pad by nFft / 2 with zeros (torch.stft center=True, pad_mode="constant")
  const pad = nFft >> 1;
  const padded = new Float64Array(nIn + 2 * pad);
  padded.set(pre, pad);

  const frames = Math.floor((padded.length - nFft) / hopLength) + 1;
  if (frames <= 0) return { data: new Float32Array(0), nMels, frames: 0 };

  // Periodic Hann window centered inside nFft
  const win = new Float64Array(nFft);
  const winOffset = (nFft - winLength) >> 1;
  for (let i = 0; i < winLength; i++) {
    win[winOffset + i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / winLength);
  }

  const melBank = getSlaneyMelBank(nMels, nFft, sampleRate);
  const nBins = (nFft >> 1) + 1;
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const powSpec = new Float64Array(nBins);
  const logGuard = Math.pow(2, -24);

  // Layout [nMels, frames] matching NeMo audio_signal [1, nMels, T]
  const feats = new Float32Array(nMels * frames);
  for (let t = 0; t < frames; t++) {
    const start = t * hopLength;
    for (let i = 0; i < nFft; i++) {
      re[i] = padded[start + i] * win[i];
      im[i] = 0.0;
    }
    fftRadix2(re, im);
    for (let k = 0; k < nBins; k++) {
      powSpec[k] = re[k] * re[k] + im[k] * im[k];
    }
    for (let m = 0; m < nMels; m++) {
      let acc = 0.0;
      const weights = melBank[m];
      for (let j = 0; j < weights.length; j++) {
        acc += powSpec[weights[j][0]] * weights[j][1];
      }
      feats[m * frames + t] = Math.log(acc + logGuard);
    }
  }

  // Per-feature normalization (NeMo normalize="per_feature")
  const denomFrames = Math.max(1, frames - 1);
  for (let m = 0; m < nMels; m++) {
    const rowOff = m * frames;
    let sum = 0.0;
    for (let t = 0; t < frames; t++) sum += feats[rowOff + t];
    const mean = sum / frames;
    let varSum = 0.0;
    for (let t = 0; t < frames; t++) {
      const d = feats[rowOff + t] - mean;
      varSum += d * d;
    }
    const std = Math.sqrt(varSum / denomFrames) + 1e-5;
    for (let t = 0; t < frames; t++) {
      feats[rowOff + t] = (feats[rowOff + t] - mean) / std;
    }
  }

  return { data: feats, nMels, frames };
}

export async function createEnglishCtcAsr(ort, enAsrDir) {
  const dir = path.resolve(enAsrDir);
  if (!fs.existsSync(dir)) {
    throw new Error(`English ASR directory not found: ${dir}`);
  }
  const configPath = path.join(dir, "config.json");
  const config = fs.existsSync(configPath)
    ? JSON.parse(fs.readFileSync(configPath, "utf-8"))
    : { model_type: "nemo-conformer-ctc", features_size: 80 };

  const vocabPath = path.join(dir, "vocab.txt");
  if (!fs.existsSync(vocabPath)) {
    throw new Error(`English ASR vocab.txt not found in ${dir}`);
  }
  const { tokens, blankId } = parseVocabTxt(fs.readFileSync(vocabPath, "utf-8"));

  const modelFile = ["model.int8.onnx", "model.onnx"].find((f) => fs.existsSync(path.join(dir, f)));
  if (!modelFile) {
    throw new Error(`English ASR model.int8.onnx (or model.onnx) not found in ${dir}`);
  }
  const modelPath = path.join(dir, modelFile);
  const isNodeOrt = typeof ort.InferenceSession.create === "function" && !ort.env?.wasm?.wasmPaths;
  const sessionOpts = isNodeOrt
    ? { executionProviders: ["cpu"], graphOptimizationLevel: "all" }
    : { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  const session = await ort.InferenceSession.create(
    isNodeOrt ? modelPath : new Uint8Array(fs.readFileSync(modelPath)),
    sessionOpts
  );

  // Optional ONNX preprocessor if provided alongside the model
  const prepFile = ["nemo80.onnx", "nemo128.onnx", "preprocessor.onnx"].find((f) => fs.existsSync(path.join(dir, f)));
  const prepSession = prepFile
    ? await ort.InferenceSession.create(
        isNodeOrt ? path.join(dir, prepFile) : new Uint8Array(fs.readFileSync(path.join(dir, prepFile))),
        sessionOpts
      )
    : null;

  const nMels = Number(config.features_size || 80);
  const inputNames = session.inputNames || ["audio_signal", "length"];
  const outputName = (session.outputNames && session.outputNames[0]) || "logprobs";

  return {
    config,
    modelFile,
    async transcribe(wav16k) {
      const t0 = performance.now();
      // Pad 150ms silence at start/end so initial/final English consonants are cleanly decoded.
      const padSamples = 2400;
      const padded = new Float32Array(wav16k.length + 2 * padSamples);
      padded.set(wav16k, padSamples);

      let featsTensor;
      let lenTensor;
      if (prepSession) {
        const prepIn = prepSession.inputNames || ["waveforms", "waveforms_lens"];
        const prepOut = await prepSession.run({
          [prepIn[0]]: new ort.Tensor("float32", padded, [1, padded.length]),
          [prepIn[1]]: new ort.Tensor("int64", BigInt64Array.from([BigInt(padded.length)]), [1]),
        });
        const prepOutNames = prepSession.outputNames || Object.keys(prepOut);
        featsTensor = prepOut[prepOutNames[0]];
        lenTensor = prepOut[prepOutNames[1]];
      } else {
        const { data, frames } = computeNemoLogMel(padded, { nMels });
        if (frames < 8) return { text: "", ms: performance.now() - t0 };
        featsTensor = new ort.Tensor("float32", data, [1, nMels, frames]);
        lenTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(frames)]), [1]);
      }

      const feeds = { [inputNames[0]]: featsTensor };
      if (inputNames[1]) feeds[inputNames[1]] = lenTensor;
      const out = await session.run(feeds);
      const lp = out[outputName] || out[Object.keys(out)[0]];
      const timeSteps = lp.dims[1];
      const vocabSize = lp.dims[2];
      const text = ctcGreedyDecode(lp.data, timeSteps, vocabSize, tokens, blankId);
      return { text, ms: performance.now() - t0 };
    },
  };
}

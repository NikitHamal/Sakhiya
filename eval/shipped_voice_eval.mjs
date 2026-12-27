#!/usr/bin/env node
/**
 * How well a speech recognizer understands each voice, using the worker and GGUF files that websites run.
 *
 *   node eval/shipped_voice_eval.mjs --asr-dir ../asr [--set short|long|english] [--lang ne|en|all]
 *       [--voice sakhiya-laya] [--parakeet-dir /path/to/parakeet] [--en-asr-cmd "python3 en_asr.py"]
 *       [--en-asr-dir /path/to/en-asr] [--out report.json]
 *
 * `short` is the 32-prompt set of closed_loop_eval.mjs. `long` is eval/fixtures/long_mixed.json: paragraphs with names,
 * numbers and English words. Bilingual voices also read `mixed`, where the English words are in Latin letters.
 * `english` (or `--lang en` / `--lang all` with `--parakeet-dir`, `--en-asr-cmd`, or `--en-asr-dir`) scores English prompts
 * on `lang === "en"` and `lang === "ne-en"` voices and writes `english_wer` in the JSON report.
 * The recognizer makes mistakes of its own, so compare voices with each other, not with zero.
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { prepareForAsr } from "./audio_bridge.mjs";
import { FIXED_PROMPTS, createShrotaAsr, lenientKey, loadOrt, scoreSet } from "./closed_loop_eval.mjs";
import { createEnglishCtcAsr, loadEnglishOrt, scoreEnglishSet as scoreEnglishCtcSet } from "./english_asr.mjs";
import { hostWorker } from "./worker_host.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(HERE, "..", "docs");

export const ENGLISH_PROMPTS = [
  { id: "en01", text: "Hello, welcome to Sakhiya speech synthesis." },
  { id: "en02", text: "Please save the file before you exit the folder." },
  { id: "en03", text: "Open the tools menu and check the audio settings." },
  { id: "en04", text: "Click the home button to view your recent documents." },
  { id: "en05", text: "Use cut and paste to move the selected row." },
  { id: "en06", text: "The braille display and screen curtain are ready." },
  { id: "en07", text: "Create a new folder and check power options before shutdown." },
  { id: "en08", text: "Move the mouse cursor to the next cell in the table." },
  { id: "en09", text: "You can donate online to support open accessibility tools." },
  { id: "en10", text: "Clear weather is expected across the valley tomorrow morning." },
  { id: "en11", text: "Please read the notice carefully and confirm your selection." },
  { id: "en12", text: "The train arrives at platform four in fifteen minutes." },
];

export function normalizeEnglish(text) {
  return String(text || "")
    .normalize("NFC")
    .toLowerCase()
    .replace(/[^a-z0-9'\s]/g, " ")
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
  const R = refs.map(normalizeEnglish);
  const H = hyps.map(normalizeEnglish);
  let wErr = 0, wTot = 0, cErr = 0, cTot = 0;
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
  const werFrac = wErr / Math.max(1, wTot);
  return {
    english_wer: Number(werFrac.toFixed(4)),
    wer: Number((100 * werFrac).toFixed(2)),
    cer: Number(((100 * cErr) / Math.max(1, cTot)).toFixed(2)),
    n_utts: R.length,
    n_words: wTot,
    word_errors: wErr,
  };
}

export function selectVoicesForLang(tiers, evalLang, voiceId = null) {
  return tiers.filter((voice) => {
    if (voiceId && voice.id !== voiceId) return false;
    const lang = voice.lang || "ne";
    if (evalLang === "en") return lang === "en" || lang === "ne-en";
    if (evalLang === "ne") return lang !== "en";
    return true;
  });
}

function writeWav16k(filePath, floatSamples, sr = 16000) {
  const n = floatSamples.length;
  const buf = Buffer.alloc(44 + n * 2);
  buf.write("RIFF", 0);
  buf.writeUInt32LE(36 + n * 2, 4);
  buf.write("WAVEfmt ", 8);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36);
  buf.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, floatSamples[i]));
    buf.writeInt16LE(Math.round(s * 32767), 44 + i * 2);
  }
  fs.writeFileSync(filePath, buf);
}

export function createEnglishAsr({ parakeetDir = null, enAsrCmd = null } = {}) {
  if (enAsrCmd) {
    const parts = enAsrCmd.trim().split(/\s+/);
    const bin = parts[0];
    const baseArgs = parts.slice(1);
    return {
      async transcribe(wav16k, promptMeta = {}) {
        const tmp = path.join(os.tmpdir(), `sakhiya_en_eval_${process.pid}_${Date.now()}_${Math.random().toString(36).slice(2)}.wav`);
        try {
          writeWav16k(tmp, wav16k, 16000);
          const out = execFileSync(bin, [...baseArgs, tmp], {
            encoding: "utf-8",
            env: { ...process.env, SAKHIYA_PROMPT_ID: promptMeta.id || "" },
          });
          return { text: out.trim() };
        } finally {
          if (fs.existsSync(tmp)) fs.unlinkSync(tmp);
        }
      },
    };
  }
  if (parakeetDir) {
    const resolved = path.resolve(parakeetDir);
    if (!fs.existsSync(resolved)) {
      throw new Error(`Parakeet-CTC model dir does not exist: ${resolved}`);
    }
    const pyHelper = [
      "import json, sys, wave, numpy as np, onnx_asr, onnxruntime",
      "model_dir, wav_path = sys.argv[1], sys.argv[2]",
      "opts = onnxruntime.SessionOptions(); opts.intra_op_num_threads = 2",
      "asr = onnx_asr.load_model('nemo-conformer-ctc', model_dir, quantization='int8', sess_options=opts, providers=['CPUExecutionProvider'])",
      "with wave.open(wav_path, 'rb') as wf: raw = wf.readframes(wf.getnframes())",
      "x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0",
      "print(asr.recognize([x], sample_rate=16000)[0])",
    ].join("; ");
    return {
      async transcribe(wav16k) {
        const tmp = path.join(os.tmpdir(), `sakhiya_parakeet_${process.pid}_${Date.now()}_${Math.random().toString(36).slice(2)}.wav`);
        try {
          writeWav16k(tmp, wav16k, 16000);
          const out = execFileSync("python3", ["-c", pyHelper, resolved, tmp], { encoding: "utf-8" });
          return { text: out.trim() };
        } finally {
          if (fs.existsSync(tmp)) fs.unlinkSync(tmp);
        }
      },
    };
  }
  return null;
}

export async function evaluateEnglishVoice(voice, engine, enAsr, prompts = ENGLISH_PROMPTS) {
  const heard = [];
  let audio = 0;
  let ms = 0;
  for (const prompt of prompts) {
    const speech = await engine.speak(prompt.text);
    audio += speech.wav.length / speech.sr;
    ms += speech.ms;
    const { wav } = prepareForAsr(speech.wav, {
      srcRate: speech.sr,
      targetFrontend: "conformer-ctc",
      sourceContract: speech.audio_contract,
    });
    heard.push((await enAsr.transcribe(wav, prompt)).text);
  }
  const refs = prompts.map((p) => p.ref ?? p.text);
  const scores = scoreEnglishSet(refs, heard);
  return {
    voice: voice.id,
    lang: "en",
    set: "english",
    written: "english",
    ...scores,
    audio_sec: Number(audio.toFixed(1)),
    rtf: Number((ms / 1000 / Math.max(audio, 1e-6)).toFixed(4)),
    heard,
  };
}

// The recognizer writes some numbers as digits, joins a counting word to its number, and spells ten two ways. None of that is
// the voice's doing, so on the long set both sides are put into one form before they are compared.
const oneForm = (text, spell) => spell(text).replace(/श/g, "स").replace(/([\u0900-\u097f]) वटा(?= |$)/g, "$1वटा");

/** The share of these words that the recognizer wrote down, each heard word counted once. */
function found(paragraphs, heard, kind, form) {
  let hits = 0, total = 0;
  paragraphs.forEach((paragraph, i) => {
    const words = form(heard[i]).split(/ |वटा/);
    for (const word of paragraph[kind]) {
      const at = words.indexOf(form(word));
      total++;
      if (at >= 0) { hits++; words.splice(at, 1); }
    }
  });
  return { hits, total, percent: Number((100 * hits / total).toFixed(1)) };
}

export async function runEnglishEval({ docsDir = DOCS, voices, enAsr, sentences }) {
  const results = [];
  for (const voice of voices) {
    const engine = await hostWorker(docsDir, path.basename(voice.dir));
    const heard = [];
    let audio = 0, ms = 0;
    for (const prompt of sentences) {
      const speech = await engine.speak(prompt.text);
      audio += speech.wav.length / speech.sr;
      ms += speech.ms;
      const { wav } = prepareForAsr(speech.wav, {
        srcRate: speech.sr,
        targetFrontend: "conformer-ctc",
        sourceContract: speech.audio_contract,
      });
      heard.push((await enAsr.transcribe(wav)).text);
    }
    const refs = sentences.map((p) => p.ref ?? p.text);
    const scores = scoreEnglishCtcSet(refs, heard);
    const result = {
      voice: voice.id,
      lang: voice.lang || "en",
      set: "english",
      written: "text",
      ...scores,
      audio_sec: Number(audio.toFixed(1)),
      rtf: Number((ms / 1000 / Math.max(1e-6, audio)).toFixed(4)),
    };
    results.push({ ...result, heard });
    console.log(JSON.stringify(result));
  }
  return results;
}

async function runCli() {
  const option = (name, normal) => {
    const at = process.argv.indexOf(`--${name}`);
    return at > 0 ? process.argv[at + 1] : normal;
  };

  const set = option("set", "short");
  const langMode = option("lang", set === "english" ? "en" : "all");
  const voiceFilter = option("voice", null);
  const asrDir = path.resolve(option("asr-dir", path.resolve(HERE, "..", "..", "asr")));
  const parakeetDir = option("parakeet-dir", null);
  const enAsrCmd = option("en-asr-cmd", null);
  const enAsrDirOpt = option("en-asr-dir", null);
  const outPath = option("out", null);

  const allTiers = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8")).tiers;
  const paragraphs = JSON.parse(fs.readFileSync(path.join(HERE, "fixtures", "long_mixed.json"), "utf-8")).paragraphs;

  const runNepali = langMode === "ne" || (langMode === "all" && set !== "english");
  const enAsr = createEnglishAsr({ parakeetDir, enAsrCmd });
  const runEnglish = langMode === "en" || set === "english" || (langMode === "all" && (enAsr !== null || Boolean(enAsrDirOpt)));

  if (runEnglish && !enAsr && !enAsrDirOpt) {
    console.error("English evaluation requires --parakeet-dir <dir>, --en-asr-cmd <command>, or --en-asr-dir <dir>.");
    process.exit(1);
  }

  const neVoices = runNepali ? selectVoicesForLang(allTiers, "ne", voiceFilter) : [];
  const enVoices = runEnglish ? selectVoicesForLang(allTiers, "en", voiceFilter) : [];
  const uniqueVoices = Array.from(new Map([...neVoices, ...enVoices].map((v) => [v.id, v])).values());

  const asr = neVoices.length ? await createShrotaAsr(await loadOrt(asrDir), asrDir, "model_tiny_v8") : null;
  const report = [];

  for (const voice of uniqueVoices) {
    const engine = await hostWorker(DOCS, path.basename(voice.dir));
    if (neVoices.some((v) => v.id === voice.id)) {
      const spell = (text) => lenientKey(engine.normalize(text));
      const readings = set === "short"
        ? { text: FIXED_PROMPTS }
        : { text: paragraphs, ...(voice.lang === "ne-en" && { mixed: paragraphs }) };
      for (const [field, prompts] of Object.entries(readings)) {
        const heard = [];
        let audio = 0, ms = 0;
        for (const prompt of prompts) {
          const speech = await engine.speak(prompt[field]);
          audio += speech.wav.length / speech.sr;
          ms += speech.ms;
          const { wav } = prepareForAsr(speech.wav, { srcRate: speech.sr, targetFrontend: "conformer-ctc", sourceContract: speech.audio_contract });
          heard.push((await asr.transcribe(wav)).text);
        }
        const refs = prompts.map((p) => p.ref ?? p.text);
        const long = set === "long";
        const scores = scoreSet(refs, heard);
        if (long) Object.assign(scores, { wer_spelled: scores.wer, wer: scoreSet(refs.map((t) => oneForm(t, spell)), heard.map((t) => oneForm(t, spell))).wer });
        const result = { voice: voice.id, lang: voice.lang || "ne", set, written: field, ...scores, audio_sec: Number(audio.toFixed(1)), rtf: Number((ms / 1000 / audio).toFixed(4)) };
        if (long) for (const kind of ["names", "numbers", "english"]) result[kind] = found(prompts, heard, kind, (t) => oneForm(t, spell));
        report.push({ ...result, heard });
        console.log(JSON.stringify(result));
      }
    }
    if (enAsr && enVoices.some((v) => v.id === voice.id)) {
      const enFull = await evaluateEnglishVoice(voice, engine, enAsr);
      report.push(enFull);
      const { heard: _heard, ...summary } = enFull;
      console.log(JSON.stringify(summary));
    }
  }

  if (enAsrDirOpt && !enAsr && enVoices.length) {
    const enAsrDir = path.resolve(enAsrDirOpt);
    const fixturePath = path.resolve(option("en-fixture", path.join(HERE, "fixtures", "english_sentences.json")));
    const sentences = JSON.parse(fs.readFileSync(fixturePath, "utf-8")).sentences;
    const enOrt = await loadEnglishOrt(enAsrDir, fs.existsSync(asrDir) ? asrDir : null);
    const enCtcAsr = await createEnglishCtcAsr(enOrt, enAsrDir);
    const enResults = await runEnglishEval({ docsDir: DOCS, voices: enVoices, enAsr: enCtcAsr, sentences });
    report.push(...enResults);
  }

  if (outPath) fs.writeFileSync(outPath, JSON.stringify(report, null, 1) + "\n");
  process.exit(0);
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  await runCli();
}

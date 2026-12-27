#!/usr/bin/env node
/**
 * How well a speech recognizer understands each voice, using the worker and GGUF files that websites run.
 *
 *   node eval/shipped_voice_eval.mjs --asr-dir ../asr [--set short|long] [--voice sakhiya-laya] [--out report.json]
 *   node eval/shipped_voice_eval.mjs --en-asr-dir /path/to/en-asr [--set english] [--voice sakhiya-laya-bi] [--out report.json]
 *
 * `short` is the 32-prompt set of closed_loop_eval.mjs. `long` is eval/fixtures/long_mixed.json: paragraphs with names,
 * numbers and English words. Bilingual voices also read `mixed`, where the English words are in Latin letters.
 * `english` is eval/fixtures/english_sentences.json: fixed English sentences evaluated with an English ONNX CTC ASR model
 * for `lang: "en"` and `lang: "ne-en"` voices.
 * The recognizer makes mistakes of its own, so compare voices with each other, not with zero.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { prepareForAsr } from "./audio_bridge.mjs";
import { FIXED_PROMPTS, createShrotaAsr, lenientKey, loadOrt, scoreSet } from "./closed_loop_eval.mjs";
import { createEnglishCtcAsr, loadEnglishOrt, scoreEnglishSet } from "./english_asr.mjs";
import { hostWorker } from "./worker_host.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url)), DOCS = path.resolve(HERE, "..", "docs");
const option = (name, normal) => {
  const at = process.argv.indexOf(`--${name}`);
  return at > 0 ? process.argv[at + 1] : normal;
};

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
    const scores = scoreEnglishSet(refs, heard);
    const result = {
      voice: voice.id,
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

async function main() {
  const requestedSet = option("set", null);
  const enAsrDirOpt = option("en-asr-dir", null);
  const asrDirOpt = option("asr-dir", null);
  const asrDir = path.resolve(asrDirOpt || path.resolve(HERE, "..", "..", "asr"));
  const voiceFilter = option("voice", null);

  if (requestedSet === "english" && !enAsrDirOpt) {
    console.error("Error: --set english requires --en-asr-dir <path-to-english-onnx-ctc-asr>");
    process.exit(1);
  }

  const runNepali = requestedSet !== "english" && (!enAsrDirOpt || Boolean(asrDirOpt) || fs.existsSync(asrDir));
  const runEnglish = requestedSet === "english" || Boolean(enAsrDirOpt);
  const set = requestedSet || "short";

  const allTiers = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8")).tiers;
  const report = [];

  if (runNepali) {
    const paragraphs = JSON.parse(fs.readFileSync(path.join(HERE, "fixtures", "long_mixed.json"), "utf-8")).paragraphs;
    const voices = allTiers.filter((voice) => voice.lang !== "en" && (!voiceFilter || voice.id === voiceFilter));
    const asr = await createShrotaAsr(await loadOrt(asrDir), asrDir, "model_tiny_v8");

    for (const voice of voices) {
      const engine = await hostWorker(DOCS, path.basename(voice.dir));
      const spell = (text) => lenientKey(engine.normalize(text));
      const readings = set === "short" ? { text: FIXED_PROMPTS } : { text: paragraphs, ...(voice.lang === "ne-en" && { mixed: paragraphs }) };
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
        const refs = prompts.map((p) => p.ref ?? p.text), long = set === "long";
        const scores = scoreSet(refs, heard);
        if (long) Object.assign(scores, { wer_spelled: scores.wer, wer: scoreSet(refs.map((t) => oneForm(t, spell)), heard.map((t) => oneForm(t, spell))).wer });
        const result = { voice: voice.id, set, written: field, ...scores, audio_sec: Number(audio.toFixed(1)), rtf: Number((ms / 1000 / audio).toFixed(4)) };
        if (long) for (const kind of ["names", "numbers", "english"]) result[kind] = found(prompts, heard, kind, (t) => oneForm(t, spell));
        report.push({ ...result, heard });
        console.log(JSON.stringify(result));
      }
    }
  }

  if (runEnglish) {
    const enAsrDir = path.resolve(enAsrDirOpt);
    const fixturePath = path.resolve(option("en-fixture", path.join(HERE, "fixtures", "english_sentences.json")));
    const sentences = JSON.parse(fs.readFileSync(fixturePath, "utf-8")).sentences;
    const enVoices = allTiers.filter(
      (voice) => (voice.lang === "en" || voice.lang === "ne-en") && (!voiceFilter || voice.id === voiceFilter)
    );
    const enOrt = await loadEnglishOrt(enAsrDir, fs.existsSync(asrDir) ? asrDir : null);
    const enAsr = await createEnglishCtcAsr(enOrt, enAsrDir);
    const enResults = await runEnglishEval({ docsDir: DOCS, voices: enVoices, enAsr, sentences });
    report.push(...enResults);
  }

  if (option("out")) fs.writeFileSync(option("out"), JSON.stringify(report, null, 1) + "\n");
  process.exit(0);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main();
}

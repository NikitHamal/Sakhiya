#!/usr/bin/env node
/**
 * How well a speech recognizer understands each voice, using the worker and GGUF files that websites run.
 *
 *   node eval/shipped_voice_eval.mjs --asr-dir ../asr [--set short|long] [--voice sakhiya-laya] [--out report.json]
 *
 * `short` is the 32-prompt set of closed_loop_eval.mjs. `long` is eval/fixtures/long_mixed.json: paragraphs with names,
 * numbers and English words. Bilingual voices also read `mixed`, where the English words are in Latin letters.
 * The recognizer (Shrota Tiny v9) makes mistakes of its own, so compare voices with each other, not with zero.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { prepareForAsr } from "./audio_bridge.mjs";
import { FIXED_PROMPTS, createShrotaAsr, lenientKey, loadOrt, scoreSet } from "./closed_loop_eval.mjs";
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

const set = option("set", "short"), asrDir = path.resolve(option("asr-dir", path.resolve(HERE, "..", "..", "asr")));
const paragraphs = JSON.parse(fs.readFileSync(path.join(HERE, "fixtures", "long_mixed.json"), "utf-8")).paragraphs;
const voices = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8")).tiers
  .filter((voice) => voice.lang !== "en" && (!option("voice") || voice.id === option("voice")));
const asr = await createShrotaAsr(await loadOrt(asrDir), asrDir, "model_tiny_v8");
const report = [];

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
if (option("out")) fs.writeFileSync(option("out"), JSON.stringify(report, null, 1) + "\n");
process.exit(0);

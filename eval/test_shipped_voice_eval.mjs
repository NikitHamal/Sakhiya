#!/usr/bin/env node
/**
 * Unit & integration tests for English evaluation mode in eval/shipped_voice_eval.mjs.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  ENGLISH_PROMPTS,
  evaluateEnglishVoice,
  normalizeEnglish,
  scoreEnglishSet,
  selectVoicesForLang,
} from "./shipped_voice_eval.mjs";
import { hostWorker } from "./worker_host.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(HERE, "..", "docs");

// 1. Voice selection includes en and ne-en for English eval, and ne + ne-en for Nepali eval
const tiers = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8")).tiers;
const enIds = selectVoicesForLang(tiers, "en").map((v) => v.id);
assert.ok(enIds.includes("sakhiya-laya-en"), `Expected sakhiya-laya-en in English eval voices: ${enIds}`);
assert.ok(enIds.includes("sakhiya-laya-bi"), `Expected sakhiya-laya-bi in English eval voices: ${enIds}`);
assert.ok(enIds.includes("sakhiya-2-lite-bi"), `Expected sakhiya-2-lite-bi in English eval voices: ${enIds}`);
assert.ok(!enIds.includes("sakhiya-laya"), `Did not expect Nepali-only sakhiya-laya in English eval voices: ${enIds}`);

const neIds = selectVoicesForLang(tiers, "ne").map((v) => v.id);
assert.ok(neIds.includes("sakhiya-laya"), "Expected Nepali voice in Nepali eval");
assert.ok(neIds.includes("sakhiya-laya-bi"), "Expected bilingual voice in Nepali eval");
assert.ok(!neIds.includes("sakhiya-laya-en"), "Did not expect English-only voice in Nepali eval");

// 2. English normalization and WER scoring
assert.equal(normalizeEnglish("Hello, World!"), "hello world");
const perfect = scoreEnglishSet(["Save the file."], ["save the file"]);
assert.equal(perfect.english_wer, 0);
assert.equal(perfect.wer, 0);
assert.equal(perfect.word_errors, 0);

const oneErr = scoreEnglishSet(["Please save the file"], ["Please safe the file"]);
assert.equal(oneErr.word_errors, 1);
assert.equal(oneErr.n_words, 4);
assert.equal(oneErr.english_wer, 0.25);
assert.equal(oneErr.wer, 25);

// 3. End-to-end synthesis + audio bridge + english_wer JSON output on both en and ne-en tiers
const samplePrompts = ENGLISH_PROMPTS.slice(0, 2);
for (const voiceId of ["sakhiya-laya-en", "sakhiya-laya-bi"]) {
  const voice = tiers.find((t) => t.id === voiceId);
  assert.ok(voice, `Missing tier ${voiceId}`);
  const engine = await hostWorker(DOCS, path.basename(voice.dir));
  const mockAsr = {
    async transcribe(wav16k, prompt) {
      assert.ok(wav16k instanceof Float32Array && wav16k.length > 1600, `${voiceId}: expected non-empty 16kHz audio`);
      return { text: prompt.text };
    },
  };
  const res = await evaluateEnglishVoice(voice, engine, mockAsr, samplePrompts);
  assert.equal(res.voice, voiceId);
  assert.equal(res.lang, "en");
  assert.equal(res.written, "english");
  assert.equal(typeof res.english_wer, "number");
  assert.equal(res.english_wer, 0);
  assert.equal(res.n_utts, 2);
  assert.ok(res.audio_sec > 0, `${voiceId}: expected positive audio_sec`);
}

console.log("PASS: shipped_voice_eval.mjs English evaluation mode tests succeeded.");
process.exit(0);

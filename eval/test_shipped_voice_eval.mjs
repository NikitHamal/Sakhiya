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
  aggregateNaturalness,
  createNaturalnessScorer,
  evaluateEnglishVoice,
  normalizeEnglish,
  runEnglishEval,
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
  assert.equal(typeof res.wer, "number");
  assert.equal(typeof res.cer, "number");
  assert.equal(res.english_wer, 0);
  assert.equal(res.cer, 0);
  assert.equal(res.n_utts, 2);
  assert.ok(res.audio_sec > 0, `${voiceId}: expected positive audio_sec`);

  // 4. Unified runEnglishEval emits identical schema (written: "english", wer, cer) and reuses existing hostWorker
  let spawnCount = 0;
  const engines = new Map([[voice.id, engine]]);
  const natScorer = {
    async score(wav16k) {
      assert.ok(wav16k instanceof Float32Array && wav16k.length > 0);
      return { utmos: 3.9, dnsmos: 3.7 };
    },
  };
  const unified = await runEnglishEval({
    docsDir: DOCS,
    voices: [voice],
    enAsr: mockAsr,
    sentences: samplePrompts,
    engines,
    naturalnessScorer: natScorer,
    hostWorkerFn: async () => {
      spawnCount++;
      return engine;
    },
  });
  assert.equal(spawnCount, 0, `${voiceId}: runEnglishEval should reuse existing hostWorker without double-spawning`);
  assert.equal(unified.length, 1);
  assert.equal(unified[0].written, "english");
  assert.equal(unified[0].lang, "en");
  assert.equal(typeof unified[0].wer, "number");
  assert.equal(typeof unified[0].cer, "number");
  assert.equal(unified[0].utmos, 3.9);
  assert.equal(unified[0].dnsmos, 3.7);
  assert.deepEqual(unified[0].naturalness, { n_scored: 2, utmos: 3.9, dnsmos: 3.7 });
}

// 5. Naturalness scorer advisory fail-open vs fail-closed behavior
assert.equal(createNaturalnessScorer({ utmosModel: "/nonexistent/utmos.onnx", requireNaturalness: false }), null);
assert.throws(
  () => createNaturalnessScorer({ utmosModel: "/nonexistent/utmos.onnx", requireNaturalness: true }),
  /UTMOS model path does not exist/
);
assert.deepEqual(
  aggregateNaturalness([{ utmos: 3.8, dnsmos: 3.4 }, { utmos: 4.0, dnsmos: 3.6 }]),
  { n_scored: 2, utmos: 3.9, dnsmos: 3.5 }
);

console.log("PASS: shipped_voice_eval.mjs English evaluation mode tests succeeded.");
process.exit(0);

#!/usr/bin/env node
/**
 * Fast, zero-weight contract tests for eval/english_asr.mjs and eval/fixtures/english_sentences.json.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  computeNemoLogMel,
  ctcGreedyDecode,
  normalizeEnglishAsr,
  parseVocabTxt,
  scoreEnglishSet,
} from "./english_asr.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));

// 1. Validate fixed English sentence fixture
const fixturePath = path.join(HERE, "fixtures", "english_sentences.json");
const fixture = JSON.parse(fs.readFileSync(fixturePath, "utf-8"));
assert.ok(Array.isArray(fixture.sentences) && fixture.sentences.length >= 25, "Expected >= 25 English benchmark sentences");
const seenIds = new Set();
let totalWords = 0;
for (const row of fixture.sentences) {
  assert.equal(typeof row.id, "string");
  assert.ok(!seenIds.has(row.id), `Duplicate sentence id: ${row.id}`);
  seenIds.add(row.id);
  assert.equal(typeof row.text, "string");
  const words = normalizeEnglishAsr(row.ref ?? row.text).split(" ").filter(Boolean);
  assert.ok(words.length >= 5, `Sentence ${row.id} should have at least 5 words`);
  totalWords += words.length;
}
assert.ok(totalWords >= 250, `Expected >= 250 total words in English fixture, got ${totalWords}`);

// 2. Validate English normalization and WER scoring
assert.equal(normalizeEnglishAsr("Hello, World! It\u2019s 9:30."), "hello world it's 9 30");
const exact = scoreEnglishSet(["The quick brown fox."], ["the quick brown fox"]);
assert.equal(exact.english_wer, 0);
assert.equal(exact.wer, 0);
assert.equal(exact.cer, 0);
assert.equal(exact.word_errors, 0);
assert.equal(exact.n_words, 4);

const oneErr = scoreEnglishSet(["The quick brown fox."], ["the quick red fox"]);
assert.equal(oneErr.english_wer, 0.25);
assert.equal(oneErr.wer, 25);
assert.ok(typeof oneErr.cer === "number" && oneErr.cer > 0, `Expected positive CER, got ${oneErr.cer}`);
assert.equal(oneErr.word_errors, 1);

// 3. Validate NeMo vocab.txt parsing and CTC greedy decoding
const { tokens, blankId } = parseVocabTxt("<unk> 0\n\u2581hello 1\n\u2581world 2\n<blk> 3\n");
assert.equal(blankId, 3);
assert.equal(tokens[1], "\u2581hello");
// Sequence of argmax frames: [1, 1, 3, 2, 3, 2] -> "hello world world"
const T = 6, V = 4;
const logProbs = new Float32Array(T * V).fill(-10);
const seq = [1, 1, 3, 2, 3, 2];
for (let t = 0; t < T; t++) logProbs[t * V + seq[t]] = 0;
assert.equal(ctcGreedyDecode(logProbs, T, V, tokens, blankId), "hello world world");

// 4. Validate deterministic NeMo log-mel feature extraction
const wav = new Float32Array(16000);
for (let i = 0; i < wav.length; i++) wav[i] = 0.25 * Math.sin((2 * Math.PI * 440 * i) / 16000);
const mel1 = computeNemoLogMel(wav, { nMels: 80 });
const mel2 = computeNemoLogMel(wav, { nMels: 80 });
assert.equal(mel1.nMels, 80);
assert.ok(mel1.frames >= 95 && mel1.frames <= 105, `Unexpected frame count: ${mel1.frames}`);
assert.equal(mel1.data.length, mel1.nMels * mel1.frames);
assert.deepEqual(mel1.data, mel2.data, "computeNemoLogMel must be deterministic");
for (let i = 0; i < mel1.data.length; i++) {
  assert.ok(Number.isFinite(mel1.data[i]), `Non-finite log-mel feature at index ${i}`);
}

console.log(`PASS: english_asr.mjs and english_sentences.json contract tests succeeded (${fixture.sentences.length} sentences, ${totalWords} words).`);

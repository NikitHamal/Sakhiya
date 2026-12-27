#!/usr/bin/env node
/**
 * Unit and CPU integration tests for eval/neptts_minimal_pairs_gate.mjs:
 *   1. Validates 77 NepTTS-Bench minimal pairs (149 sentences, all 5 phonological domains).
 *   2. Validates 20 Nepali-vs-Hindi Devanagari cognates (including सुलोचना, अन्त, सम्बन्ध, रामले).
 *   3. Reproduces +8.00 pp lite and +3.56 pp flagship bilingual WER regressions from docs/tiers.json.
 *   4. Verifies automated schwa mis-deletion detection via both Nepali ASR phoneme comparison and forced alignment.
 *   5. Verifies fail-closed thresholds (> 1.5 pp WER regression, > 10% schwa mis-deletion, native review FAIL/missing).
 *   6. Verifies SCOREQ and UTMOS are strictly rejected as pass signals.
 *   7. Verifies real CPU WASM/GGUF synthesis & blind A/B audio bundle export with zero identity leakage.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  MAX_SCHWA_MIS_DELETION_PCT,
  MAX_WER_REGRESSION_PP,
  MINIMAL_PAIR_DOMAINS,
  NEPALI_BASELINE_TIERS,
  assertNoProhibitedMetrics,
  computeWerDeltaPp,
  detectCognateSchwaError,
  devanagariWordToNepaliPhones,
  evaluateGate,
  exportBlindAbBundle,
  loadCognatesFixture,
  loadMinimalPairsFixture,
  loadTiersManifest,
  reproduceManifestBaselines,
  resolveBaselineTier,
  scoreCognates,
  scoreMinimalPairs,
} from "./neptts_minimal_pairs_gate.mjs";
import { hostWorker } from "./worker_host.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(HERE, "..", "docs");

// 1. Validate 77 NepTTS-Bench minimal pairs fixture
const pairsFixture = loadMinimalPairsFixture();
assert.equal(pairsFixture.pair_count, 77, `Expected 77 minimal pairs, got ${pairsFixture.pair_count}`);
assert.equal(pairsFixture.pairs.length, 77, `Expected 77 pair entries, got ${pairsFixture.pairs.length}`);
assert.equal(pairsFixture.sentence_count, 149, `Expected 149 sentences, got ${pairsFixture.sentence_count}`);
const totalSents = pairsFixture.pairs.reduce((acc, p) => acc + p.items.length, 0);
assert.equal(totalSents, 149, `Sentence count mismatch: ${totalSents}`);
for (const domain of MINIMAL_PAIR_DOMAINS) {
  const count = pairsFixture.pairs.filter((p) => p.domain === domain).length;
  assert.ok(count > 0, `Missing minimal pairs for required phonological domain '${domain}'`);
}

// 2. Validate 20 Nepali-vs-Hindi Devanagari cognates fixture
const cognatesFixture = loadCognatesFixture();
assert.equal(cognatesFixture.cognate_count, 20, `Expected 20 cognates, got ${cognatesFixture.cognate_count}`);
assert.equal(cognatesFixture.cognates.length, 20, `Expected 20 cognate entries`);
const cognateWords = new Set(cognatesFixture.cognates.map((c) => c.word));
for (const requiredWord of ["सुलोचना", "अन्त", "सम्बन्ध", "रामले"]) {
  assert.ok(cognateWords.has(requiredWord), `Missing required cognate '${requiredWord}'`);
}
for (const cog of cognatesFixture.cognates) {
  assert.ok(Array.isArray(cog.nepali_phones) && cog.nepali_phones.length > 0, `${cog.id}: missing nepali_phones`);
  assert.ok(Array.isArray(cog.hindi_drift_phones) && cog.hindi_drift_phones.length > 0, `${cog.id}: missing hindi_drift_phones`);
  assert.notDeepEqual(cog.nepali_phones, cog.hindi_drift_phones, `${cog.id}: nepali_phones must differ from hindi_drift_phones`);
  assert.deepEqual(
    devanagariWordToNepaliPhones(cog.word),
    cog.nepali_phones,
    `${cog.id} (${cog.word}): pure-JS Nepali G2P diverged from fixture nepali_phones`
  );
}

// 3. Reproduce +8.00 pp lite and +3.56 pp flagship bilingual regressions from docs/tiers.json
const tiers = loadTiersManifest().tiers;
const baselineRepro = reproduceManifestBaselines(tiers);
const liteComp = baselineRepro.comparisons.find((c) => c.candidate_id === "sakhiya-2-lite-bi");
const layaComp = baselineRepro.comparisons.find((c) => c.candidate_id === "sakhiya-laya-bi");
assert.ok(liteComp, "Missing sakhiya-2-lite-bi baseline comparison");
assert.ok(layaComp, "Missing sakhiya-laya-bi baseline comparison");
assert.equal(liteComp.baseline_id, "sakhiya-2-lite");
assert.equal(liteComp.wer_delta_pp, 8.0, `Expected +8.00 pp lite regression, got ${liteComp.wer_delta_pp}`);
assert.equal(liteComp.passed, false, "sakhiya-2-lite-bi (+8.00 pp) must FAIL <= 1.5 pp gate");
assert.equal(layaComp.baseline_id, "sakhiya-laya");
assert.equal(layaComp.wer_delta_pp, 3.56, `Expected +3.56 pp flagship regression, got ${layaComp.wer_delta_pp}`);
assert.equal(layaComp.passed, false, "sakhiya-laya-bi (+3.56 pp) must FAIL <= 1.5 pp gate");

// Verify baseline tier resolution for all 4 Nepali-only tiers
for (const [cand, expectedBase] of [
  ["sakhiya-laya-tri", "sakhiya-laya"],
  ["sakhiya-2-lite-ne-en-hi", "sakhiya-2-lite"],
  ["sakhiya-2-nano-tri", "sakhiya-2-nano"],
  ["sakhiya-2-femto-tri", "sakhiya-2-femto"],
]) {
  const resolved = resolveBaselineTier(cand, tiers);
  assert.equal(resolved.id, expectedBase, `Expected ${cand} -> ${expectedBase}, got ${resolved.id}`);
  assert.ok(NEPALI_BASELINE_TIERS.includes(resolved.id));
}

// 4. Verify cognate schwa mis-deletion detection (ASR phoneme comparison & forced alignment)
const sulochana = cognatesFixture.cognates.find((c) => c.word === "सुलोचना");
const anta = cognatesFixture.cognates.find((c) => c.word === "अन्त");
const sambandha = cognatesFixture.cognates.find((c) => c.word === "सम्बन्ध");
const ramle = cognatesFixture.cognates.find((c) => c.word === "रामले");

assert.equal(detectCognateSchwaError(sulochana, { asrText: "सुलोचना आज विद्यालय गइन्" }).flagged, false);
assert.equal(detectCognateSchwaError(sulochana, { asrText: "सुलोच्ना आज विद्यालय गइन्" }).flagged, true);
assert.equal(detectCognateSchwaError(anta, { asrText: "कथाको अन्त् निकै रोचक छ" }).flagged, true);
assert.equal(detectCognateSchwaError(sambandha, { asrText: "हाम्रो सम्बन्ध् धेरै पुरानो हो" }).flagged, true);
assert.equal(detectCognateSchwaError(ramle, { asrText: "रामले किताब पढे" }).flagged, false);
assert.equal(detectCognateSchwaError(ramle, { asrText: "राम ले किताब पढे" }).flagged, true);

// Forced alignment phone duration checks
assert.equal(
  detectCognateSchwaError(sulochana, {
    alignedPhones: [
      { phone: "s", duration_ms: 80 }, { phone: "u", duration_ms: 70 },
      { phone: "l", duration_ms: 60 }, { phone: "o", duration_ms: 90 },
      { phone: "ts", duration_ms: 75 }, { phone: "ʌ", duration_ms: 55 },
      { phone: "n", duration_ms: 65 }, { phone: "a", duration_ms: 95 },
    ],
  }).flagged,
  false
);
assert.equal(
  detectCognateSchwaError(sulochana, {
    alignedPhones: [
      { phone: "s", duration_ms: 80 }, { phone: "u", duration_ms: 70 },
      { phone: "l", duration_ms: 60 }, { phone: "o", duration_ms: 90 },
      { phone: "ts", duration_ms: 75 },
      { phone: "n", duration_ms: 65 }, { phone: "a", duration_ms: 95 },
    ],
  }).flagged,
  true
);
assert.equal(
  detectCognateSchwaError(ramle, {
    alignedPhones: [
      { phone: "r", duration_ms: 50 }, { phone: "a", duration_ms: 90 },
      { phone: "m", duration_ms: 65 }, { phone: "ʌ", duration_ms: 45 },
      { phone: "l", duration_ms: 55 }, { phone: "e", duration_ms: 85 },
    ],
  }).flagged,
  true
);

// Threshold boundary: 2/20 (10.0%) PASS vs 3/20 (15.0%) FAIL
const cleanObs = Object.fromEntries(cognatesFixture.cognates.map((c) => [c.id, { asrText: c.carrier_sentence }]));
const twoDriftObs = {
  ...cleanObs,
  cog01_sulochana: { asrText: "सुलोच्ना आज विद्यालय गइन्" },
  cog02_anta: { asrText: "कथाको अन्त् निकै रोचक छ" },
};
const threeDriftObs = {
  ...twoDriftObs,
  cog03_sambandha: { asrText: "हाम्रो सम्बन्ध् धेरै पुरानो हो" },
};
const scoreAt10 = scoreCognates(cognatesFixture, twoDriftObs);
const scoreAt15 = scoreCognates(cognatesFixture, threeDriftObs);
assert.equal(scoreAt10.mis_deletion_pct, 10.0);
assert.equal(scoreAt10.passed, true, "10.0% cognate schwa mis-deletion must PASS <= 10% threshold");
assert.equal(scoreAt15.mis_deletion_pct, 15.0);
assert.equal(scoreAt15.passed, false, "15.0% cognate schwa mis-deletion must FAIL > 10% threshold");

// 5. Minimal-pair scorer across all 77 pairs / 149 sentences
const perfectMpTranscripts = {};
for (const p of pairsFixture.pairs) {
  for (const item of p.items) perfectMpTranscripts[item.sent_id] = item.text_devanagari;
}
const mpScores = scoreMinimalPairs(pairsFixture, perfectMpTranscripts);
assert.equal(mpScores.pair_count, 77);
assert.equal(mpScores.sentence_count, 149);
assert.equal(mpScores.wer, 0);
assert.equal(mpScores.contrast_word_accuracy_pct, 100);
for (const domain of MINIMAL_PAIR_DOMAINS) {
  assert.ok(mpScores.by_domain[domain], `Missing domain summary for ${domain}`);
  assert.equal(mpScores.by_domain[domain].contrast_word_accuracy_pct, 100);
}

// 6. Gate decision engine: WER boundary, schwa boundary, native review fail-closed, SCOREQ/UTMOS guardrail
assert.equal(computeWerDeltaPp(0.1172, 0.1022), 1.5);
assert.equal(computeWerDeltaPp(0.1173, 0.1022), 1.51);

const passingReport = evaluateGate({
  candidateId: "sakhiya-2-lite-tri",
  baselineId: "sakhiya-2-lite",
  candidateWer: 0.1172, // +1.50 pp (boundary PASS)
  baselineWer: 0.1022,
  minimalPairScores: mpScores,
  cognateScores: scoreAt10, // 10.0% (boundary PASS)
  nativeReview: { reviewer: "native-ne-1", reviewed_at: "2026-12-27T00:00:00Z", decision: "PASS" },
  requireNativeReview: true,
});
assert.equal(passingReport.passed, true);
assert.equal(passingReport.failed_reasons.length, 0);
assert.deepEqual(passingReport.disallowed_metrics, ["scoreq", "utmos"]);

const failWerReport = evaluateGate({
  candidateId: "sakhiya-2-lite-tri",
  baselineId: "sakhiya-2-lite",
  candidateWer: 0.1173, // +1.51 pp -> FAIL
  baselineWer: 0.1022,
  minimalPairScores: mpScores,
  cognateScores: scoreAt10,
  nativeReview: { reviewer: "native-ne-1", decision: "PASS" },
  requireNativeReview: true,
});
assert.equal(failWerReport.passed, false);
assert.equal(failWerReport.closed_loop_wer.passed, false);

const failSchwaReport = evaluateGate({
  candidateId: "sakhiya-2-lite-tri",
  baselineId: "sakhiya-2-lite",
  candidateWer: 0.1050, // +0.28 pp -> PASS
  baselineWer: 0.1022,
  minimalPairScores: mpScores,
  cognateScores: scoreAt15, // 15.0% -> FAIL
  nativeReview: { reviewer: "native-ne-1", decision: "PASS" },
  requireNativeReview: true,
});
assert.equal(failSchwaReport.passed, false);
assert.equal(failSchwaReport.cognate_schwa.passed, false);

const failNativeReport = evaluateGate({
  candidateId: "sakhiya-2-lite-tri",
  baselineId: "sakhiya-2-lite",
  candidateWer: 0.1050,
  baselineWer: 0.1022,
  minimalPairScores: mpScores,
  cognateScores: scoreAt10,
  nativeReview: { reviewer: "native-ne-1", decision: "FAIL", notes: "Hindi schwa deletion on सुलोचना" },
  requireNativeReview: true,
});
assert.equal(failNativeReport.passed, false);
assert.equal(failNativeReport.automated_passed, true);
assert.equal(failNativeReport.native_review.status, "FAIL");

const missingNativeReport = evaluateGate({
  candidateId: "sakhiya-2-lite-tri",
  baselineId: "sakhiya-2-lite",
  candidateWer: 0.1050,
  baselineWer: 0.1022,
  minimalPairScores: mpScores,
  cognateScores: scoreAt10,
  nativeReview: null,
  requireNativeReview: true,
});
assert.equal(missingNativeReport.passed, false);
assert.equal(missingNativeReport.native_review.status, "PENDING");

// Guardrail: SCOREQ and UTMOS must throw if passed as gate criteria
assert.throws(
  () => assertNoProhibitedMetrics({ pass_signal: "scoreq", min_scoreq: 3.5 }),
  /Prohibited metric 'scoreq'/
);
assert.throws(
  () => assertNoProhibitedMetrics({ utmos_min: 3.0 }),
  /Prohibited metric 'utmos'/
);
assert.throws(
  () => evaluateGate({
    candidateId: "sakhiya-2-lite-tri",
    baselineId: "sakhiya-2-lite",
    candidateWer: 0.1050,
    baselineWer: 0.1022,
    cognateScores: scoreAt10,
    gateCriteria: { utmos: 3.2 },
  }),
  /Prohibited metric 'utmos'/
);

// 7. Real CPU synthesis & blind A/B bundle export integration test (sakhiya-2-lite vs sakhiya-2-lite-bi)
const tmpBundleDir = fs.mkdtempSync(path.join(os.tmpdir(), "sakhiya-neptts-ab-"));
try {
  const baseEngine = await hostWorker(DOCS, "micro-am2");
  const candEngine = await hostWorker(DOCS, "sakhiya-2-lite-bi");
  const bundle = await exportBlindAbBundle({
    outDir: tmpBundleDir,
    candidateId: "sakhiya-2-lite-bi",
    baselineId: "sakhiya-2-lite",
    candidateEngine: candEngine,
    baselineEngine: baseEngine,
    minimalPairsFixture: pairsFixture,
    cognatesFixture,
    seed: 12345,
    maxMinimalPairItems: 2,
    maxCognateItems: 2,
  });

  assert.equal(bundle.item_count, 4);
  assert.ok(bundle.total_audio_sec > 2.0, `Expected >2s synthesized audio, got ${bundle.total_audio_sec}s`);

  const packetRaw = fs.readFileSync(bundle.review_packet_path, "utf-8");
  assert.ok(!packetRaw.includes("sakhiya-2-lite-bi"), "Blind review_packet.json leaked candidate model ID");
  assert.ok(!packetRaw.includes("sakhiya-2-lite"), "Blind review_packet.json leaked baseline model ID");

  const packet = JSON.parse(packetRaw);
  const key = JSON.parse(fs.readFileSync(bundle.answer_key_path, "utf-8"));
  assert.equal(packet.items.length, 4);
  assert.equal(Object.keys(key.mapping).length, 4);

  for (const item of packet.items) {
    assert.ok(key.mapping[item.id], `Missing answer key entry for ${item.id}`);
    for (const rel of [item.clip_a, item.clip_b]) {
      const wavPath = path.join(tmpBundleDir, rel);
      assert.ok(fs.existsSync(wavPath), `Missing exported WAV clip: ${rel}`);
      const buf = fs.readFileSync(wavPath);
      assert.equal(buf.subarray(0, 4).toString("ascii"), "RIFF", `${rel}: invalid RIFF header`);
      assert.equal(buf.subarray(8, 12).toString("ascii"), "WAVE", `${rel}: invalid WAVE header`);
      assert.equal(buf.readUInt32LE(24), 24000, `${rel}: expected 24 kHz sample rate`);
      assert.ok(buf.length > 44 + 4800, `${rel}: WAV unexpectedly short (${buf.length} bytes)`);
    }
  }

  const html = fs.readFileSync(bundle.review_html_path, "utf-8");
  assert.ok(html.includes("exportVerdict('PASS')"), "review.html missing PASS verdict button");
  assert.ok(html.includes("exportVerdict('FAIL')"), "review.html missing FAIL verdict button");
  assert.ok(!html.includes("sakhiya-2-lite-bi"), "Blind review.html leaked candidate model ID");
} finally {
  fs.rmSync(tmpBundleDir, { recursive: true, force: true });
}

assert.equal(MAX_WER_REGRESSION_PP, 1.5);
assert.equal(MAX_SCHWA_MIS_DELETION_PCT, 10.0);

console.log("PASS: NepTTS-Bench 77 minimal pairs, 20 cognates, baseline reproduction (+8.00/+3.56 pp), schwa detector, guardrails, and CPU blind A/B bundle tests succeeded.");
process.exit(0);

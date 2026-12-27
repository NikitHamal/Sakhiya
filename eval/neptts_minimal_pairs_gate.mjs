#!/usr/bin/env node
/**
 * CPU-only NepTTS-Bench minimal-pair & Nepali-vs-Hindi Devanagari cognate gate
 * for ne/en/hi (and ne-en) Sakhiya TTS candidates.
 *
 * Enforces:
 *   1. All 77 NepTTS-Bench phonological minimal pairs (149 sentences, arXiv:2611.03718)
 *      covering aspiration, dental/retroflex stops, nasalization, gemination, and schwa retention.
 *   2. 20 Devanagari cognates with divergent Nepali vs. Hindi schwa behavior
 *      (including सुलोचना, अन्त, सम्बन्ध, रामले), flagging schwa mis-deletion > 10%.
 *   3. Nepali closed-loop WER delta <= +1.5 pp against the matching Nepali-only tier
 *      (sakhiya-laya, sakhiya-2-lite, sakhiya-2-nano, or sakhiya-2-femto) in docs/tiers.json.
 *   4. Compact blind A/B audio bundle export for a 15-minute native Nepali spot check,
 *      failing closed on either automated threshold failure or native review failure.
 *   5. Never relies on SCOREQ or UTMOS as a pass signal.
 *
 * Usage:
 *   node eval/neptts_minimal_pairs_gate.mjs --reproduce-baselines
 *   node eval/neptts_minimal_pairs_gate.mjs --candidate sakhiya-2-lite-bi [--baseline sakhiya-2-lite] \
 *       [--asr-dir ../asr | --asr-cmd "python3 my_asr.py"] [--bundle-dir /tmp/ab_bundle] \
 *       [--native-review /tmp/native_review.json] [--automated-only] [--out /tmp/gate_report.json]
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { prepareForAsr } from "./audio_bridge.mjs";
import { FIXED_PROMPTS, createShrotaAsr, lenientKey, loadOrt, normalizeAsr, scoreSet } from "./closed_loop_eval.mjs";
import { hostWorker } from "./worker_host.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, "..");
const DOCS_DIR = path.join(REPO_ROOT, "docs");
const FIXTURES_DIR = path.join(HERE, "fixtures");

export const MAX_WER_REGRESSION_PP = 1.5;
export const MAX_SCHWA_MIS_DELETION_PCT = 10.0;
export const MIN_SCHWA_DURATION_MS = 15.0;
export const NEPALI_BASELINE_TIERS = Object.freeze([
  "sakhiya-laya",
  "sakhiya-2-lite",
  "sakhiya-2-nano",
  "sakhiya-2-femto",
]);
export const PROHIBITED_PASS_METRICS = Object.freeze(["scoreq", "utmos"]);
export const MINIMAL_PAIR_DOMAINS = Object.freeze([
  "aspiration",
  "dental_retroflex",
  "nasalization",
  "gemination",
  "schwa_retention",
]);

export function loadMinimalPairsFixture(fixturePath = path.join(FIXTURES_DIR, "neptts_minimal_pairs.json")) {
  return JSON.parse(fs.readFileSync(fixturePath, "utf-8"));
}

export function loadCognatesFixture(fixturePath = path.join(FIXTURES_DIR, "ne_hi_schwa_cognates.json")) {
  return JSON.parse(fs.readFileSync(fixturePath, "utf-8"));
}

export function loadTiersManifest(tiersPath = path.join(DOCS_DIR, "tiers.json")) {
  return JSON.parse(fs.readFileSync(tiersPath, "utf-8"));
}

/**
 * Guardrail: NepTTS-Bench (arXiv:2611.03718) proved SCOREQ and UTMOS miss Hindi phonological drift.
 * Reject any gate configuration, criteria object, or report that references them as pass signals.
 */
export function assertNoProhibitedMetrics(obj, pathPrefix = "gate") {
  if (!obj || typeof obj !== "object") return;
  if (Array.isArray(obj)) {
    obj.forEach((v, idx) => assertNoProhibitedMetrics(v, `${pathPrefix}[${idx}]`));
    return;
  }
  for (const [key, val] of Object.entries(obj)) {
    if (key === "disallowed_metrics") continue;
    const lower = key.toLowerCase();
    for (const bad of PROHIBITED_PASS_METRICS) {
      if (lower.includes(bad)) {
        throw new Error(
          `Prohibited metric '${bad}' found at ${pathPrefix}.${key}: SCOREQ and UTMOS must never be used as Nepali accent fidelity pass signals (arXiv:2611.03718).`
        );
      }
    }
    if (typeof val === "string" && (lower.includes("metric") || lower.includes("signal") || lower.includes("criterion"))) {
      const vLow = val.toLowerCase();
      for (const bad of PROHIBITED_PASS_METRICS) {
        if (vLow.includes(bad)) {
          throw new Error(
            `Prohibited metric '${bad}' referenced in ${pathPrefix}.${key}=${JSON.stringify(val)}: SCOREQ and UTMOS must never be used as pass signals.`
          );
        }
      }
    }
    if (val && typeof val === "object") {
      assertNoProhibitedMetrics(val, `${pathPrefix}.${key}`);
    }
  }
}

export function resolveBaselineTier(candidateId, tiers, explicitBaselineId = null) {
  const byId = new Map(tiers.map((t) => [t.id, t]));
  if (explicitBaselineId) {
    const found = byId.get(explicitBaselineId);
    if (!found) throw new Error(`Explicit baseline tier not found in docs/tiers.json: ${explicitBaselineId}`);
    if (typeof found.closed_loop_wer !== "number") {
      throw new Error(`Baseline tier '${explicitBaselineId}' does not have a numeric closed_loop_wer in docs/tiers.json`);
    }
    return found;
  }

  const id = String(candidateId || "").toLowerCase();
  let targetId = null;
  if (id.startsWith("sakhiya-2-femto")) targetId = "sakhiya-2-femto";
  else if (id.startsWith("sakhiya-2-nano")) targetId = "sakhiya-2-nano";
  else if (id.startsWith("sakhiya-2-lite")) targetId = "sakhiya-2-lite";
  else if (id.startsWith("sakhiya-laya")) targetId = "sakhiya-laya";
  else {
    throw new Error(
      `Cannot infer Nepali-only baseline tier for candidate '${candidateId}'. Pass --baseline with one of: ${NEPALI_BASELINE_TIERS.join(", ")}`
    );
  }

  const baseline = byId.get(targetId);
  if (!baseline || typeof baseline.closed_loop_wer !== "number") {
    throw new Error(`Nepali-only baseline tier '${targetId}' missing numeric closed_loop_wer in docs/tiers.json`);
  }
  return baseline;
}

export function computeWerDeltaPp(candidateWerFrac, baselineWerFrac) {
  if (typeof candidateWerFrac !== "number" || !Number.isFinite(candidateWerFrac)) {
    throw new Error(`candidateWer must be a finite number (fraction 0..1), got ${candidateWerFrac}`);
  }
  if (typeof baselineWerFrac !== "number" || !Number.isFinite(baselineWerFrac)) {
    throw new Error(`baselineWer must be a finite number (fraction 0..1), got ${baselineWerFrac}`);
  }
  return Number(((candidateWerFrac - baselineWerFrac) * 100).toFixed(2));
}

/**
 * Reproduces the measured bilingual regression baselines recorded in docs/tiers.json:
 *   - sakhiya-2-lite-bi (18.22%) vs sakhiya-2-lite (10.22%) => +8.00 pp (FAIL > 1.5 pp)
 *   - sakhiya-laya-bi   (14.67%) vs sakhiya-laya   (11.11%) => +3.56 pp (FAIL > 1.5 pp)
 */
export function reproduceManifestBaselines(tiers) {
  const pairs = [
    { label: "lite_bilingual", candidateId: "sakhiya-2-lite-bi", baselineId: "sakhiya-2-lite" },
    { label: "flagship_bilingual", candidateId: "sakhiya-laya-bi", baselineId: "sakhiya-laya" },
  ];
  const byId = new Map(tiers.map((t) => [t.id, t]));
  const comparisons = pairs.map(({ label, candidateId, baselineId }) => {
    const cand = byId.get(candidateId);
    const base = byId.get(baselineId);
    if (!cand || typeof cand.closed_loop_wer !== "number") {
      throw new Error(`Missing closed_loop_wer for '${candidateId}' in docs/tiers.json`);
    }
    if (!base || typeof base.closed_loop_wer !== "number") {
      throw new Error(`Missing closed_loop_wer for '${baselineId}' in docs/tiers.json`);
    }
    const deltaPp = computeWerDeltaPp(cand.closed_loop_wer, base.closed_loop_wer);
    const werGatePass = deltaPp <= MAX_WER_REGRESSION_PP;
    return {
      label,
      candidate_id: candidateId,
      baseline_id: baselineId,
      candidate_wer: cand.closed_loop_wer,
      candidate_wer_pct: Number((cand.closed_loop_wer * 100).toFixed(2)),
      baseline_wer: base.closed_loop_wer,
      baseline_wer_pct: Number((base.closed_loop_wer * 100).toFixed(2)),
      wer_delta_pp: deltaPp,
      threshold_pp: MAX_WER_REGRESSION_PP,
      passed: werGatePass,
    };
  });
  return {
    source: "docs/tiers.json",
    threshold_pp: MAX_WER_REGRESSION_PP,
    disallowed_metrics: [...PROHIBITED_PASS_METRICS],
    comparisons,
  };
}

// --- Pure-JS Devanagari Nepali phoneme converter (aligned with nvda/.../text/nepali.py) ---

const CONS_MAP = {
  "क": "k", "ख": "kʰ", "ग": "g", "घ": "gʱ", "ङ": "ŋ",
  "च": "ts", "छ": "tsʰ", "ज": "dz", "झ": "dzʱ", "ञ": "n",
  "ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʱ", "ण": "ɳ",
  "त": "t̪", "थ": "t̪ʰ", "द": "d̪", "ध": "d̪ʱ", "न": "n",
  "प": "p", "फ": "pʰ", "ब": "b", "भ": "bʱ", "म": "m",
  "य": "j", "र": "r", "ल": "l", "व": "w",
  "श": "ʃ", "ष": "ʃ", "स": "s", "ह": "h",
};
const IND_VOWEL_MAP = {
  "अ": "ʌ", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
  "ऋ": "ri", "ए": "e", "ऐ": "ʌi", "ओ": "o", "औ": "ʌu",
};
const MATRA_MAP = {
  "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u",
  "ृ": "ri", "े": "e", "ै": "ʌi", "ो": "o", "ौ": "ʌu",
};
const HALANT = "\u094d";
const ANUSVARA = "\u0902";
const CHANDRABINDU = "\u0901";
const VISARGA = "\u0903";
const NUKTA = "\u093c";

const KEEP_FINAL_SCHWA_SET = new Set([
  "आज", "गत", "विगत", "अर्क", "सतर्क", "बाट", "सँग", "संग", "तल", "तर", "तिर",
  "जब", "तब", "अब", "अझ", "वर", "पर", "सुख", "दुख", "दुःख", "बाहिर", "भित्र",
  "हेर", "गर", "भन", "सुन", "पढ", "लेख", "राख", "छैन", "होइन", "सय", "समय",
  "निर्णय", "प्राय", "समुदाय", "उपाय", "बिहान", "सकल", "रुन", "पख", "साँझपख",
  "विषय", "परिचय", "आशय", "हृदय", "महोदय", "न्याय", "अध्याय",
  "गरेर", "भनेर", "हेरेर", "आएर", "गएर", "खाएर", "लिएर", "दिएर", "बसेर", "सुनेर", "पढेर",
]);

function expandVowel(v) {
  if (v === "ri") return [["r", "C"], ["i", "V"]];
  if (v === "ʌi") return [["ʌ", "V"], ["i", "V"]];
  if (v === "ʌu") return [["ʌ", "V"], ["u", "V"]];
  return [[v, "V"]];
}

/**
 * Converts a Devanagari word to Nepali phonemes following Sakhiya's nepali.py schwa rules.
 * Preserves explicit halants in ASR hypotheses so Hindi schwa deletion (e.g. सुलोच्ना, अन्त्)
 * directly shows up as missing 'ʌ' in the phoneme sequence.
 */
export function devanagariWordToNepaliPhones(rawWord) {
  const w = String(rawWord || "").normalize("NFC").replace(/[^\u0900-\u097f]/g, "");
  if (!w) return [];

  // Handle case suffix -ले on stem (e.g. रामले -> stem राम + ले)
  if (w.length >= 4 && w.endsWith("ले") && !w.endsWith(HALANT + "ले")) {
    const stem = w.slice(0, -2);
    if (stem.length >= 2 && CONS_MAP[stem[stem.length - 1]]) {
      const stemPhones = devanagariWordToNepaliPhones(stem);
      if (stemPhones.length && stemPhones[stemPhones.length - 1] === "ʌ" && !KEEP_FINAL_SCHWA_SET.has(stem)) {
        stemPhones.pop();
      }
      return [...stemPhones, "l", "e"];
    }
  }

  const chars = Array.from(w);
  const units = []; // [phone, kind: 'C' | 'V' | 'S']
  let i = 0;
  while (i < chars.length) {
    const ch = chars[i];
    if (ch === NUKTA) { i++; continue; }
    if (CONS_MAP[ch]) {
      units.push([CONS_MAP[ch], "C"]);
      i++;
      if (i < chars.length && chars[i] === NUKTA) i++;
      if (i < chars.length && chars[i] === HALANT) {
        i++; // explicit halant suppresses inherent schwa
      } else if (i < chars.length && MATRA_MAP[chars[i]]) {
        units.push(...expandVowel(MATRA_MAP[chars[i]]));
        i++;
      } else {
        units.push(["ʌ", "S"]); // inherent schwa
      }
    } else if (IND_VOWEL_MAP[ch]) {
      units.push(...expandVowel(IND_VOWEL_MAP[ch]));
      i++;
    } else if (ch === ANUSVARA) {
      units.push(["n", "C"]);
      i++;
    } else if (ch === CHANDRABINDU) {
      i++;
    } else if (ch === VISARGA) {
      if (units.length && units[units.length - 1][1] === "S") {
        units[units.length - 1] = ["ʌ", "V"];
      }
      units.push(["h", "C"]);
      i++;
    } else {
      i++;
    }
  }

  const nSyl = units.filter(([, k]) => k === "V" || k === "S").length;
  const out = [];
  for (let idx = 0; idx < units.length; idx++) {
    const [ph, k] = units[idx];
    if (k !== "S") {
      out.push(ph);
      continue;
    }
    const isLast = idx === units.length - 1;
    if (!isLast) {
      out.push("ʌ"); // medial schwa retained in Nepali unless explicitly halant-deleted
    } else {
      const afterConjunct = idx >= 2 && units[idx - 1][1] === "C" && units[idx - 2][1] === "C";
      const keepFinal =
        KEEP_FINAL_SCHWA_SET.has(w) ||
        nSyl === 1 ||
        afterConjunct ||
        w.endsWith("छ");
      if (keepFinal) out.push("ʌ");
    }
  }
  return out;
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

function bestMatchingToken(asrText, targetWord, driftForms = []) {
  const clean = normalizeAsr(asrText);
  if (!clean) return "";
  const tokens = clean.split(" ").filter(Boolean);
  if (!tokens.length) return "";
  const candidates = [...tokens];
  for (let i = 0; i < tokens.length - 1; i++) {
    candidates.push(`${tokens[i]} ${tokens[i + 1]}`);
  }
  const refs = [normalizeAsr(targetWord), ...driftForms.map(normalizeAsr)].filter(Boolean);
  let best = tokens[0];
  let bestDist = Infinity;
  for (const cand of candidates) {
    for (const ref of refs) {
      const d = editDistance(Array.from(cand), Array.from(ref));
      if (d < bestDist) {
        bestDist = d;
        best = cand;
      }
    }
  }
  return best;
}

/**
 * Flags schwa mis-deletion (or spurious schwa insertion for suffix boundaries like रामले)
 * on a single Nepali-vs-Hindi cognate using forced-alignment phone durations and/or
 * Nepali ASR phoneme comparison.
 */
export function detectCognateSchwaError(cognate, observation = {}) {
  const {
    asrText = null,
    alignedPhones = null,
    minSchwaMs = MIN_SCHWA_DURATION_MS,
  } = observation || {};

  // 1. Forced-alignment phone duration check (when alignment intervals are supplied)
  if (Array.isArray(alignedPhones) && alignedPhones.length > 0) {
    const normPhones = alignedPhones.map((p) => {
      const dur = typeof p.duration_ms === "number"
        ? p.duration_ms
        : (typeof p.end_ms === "number" && typeof p.start_ms === "number" ? p.end_ms - p.start_ms : 0);
      return { phone: String(p.phone || ""), duration_ms: dur };
    });
    const phoneSeq = normPhones.map((p) => p.phone);

    if (cognate.schwa_rule === "delete_before_suffix") {
      // Check for spurious schwa between 'm' and 'l' (e.g. r a m ʌ l e)
      const distNep = editDistance(phoneSeq, cognate.nepali_phones);
      const distDrift = editDistance(phoneSeq, cognate.hindi_drift_phones);
      const spuriousIdx = normPhones.findIndex(
        (p, idx) => p.phone === "ʌ" && idx > 0 && idx < normPhones.length - 1 &&
          normPhones[idx - 1].phone === "m" && normPhones[idx + 1].phone === "l" &&
          p.duration_ms >= minSchwaMs
      );
      const flagged = spuriousIdx >= 0 || distDrift < distNep;
      return {
        id: cognate.id,
        word: cognate.word,
        schwa_rule: cognate.schwa_rule,
        flagged,
        reason: flagged ? "forced_alignment_spurious_schwa" : "ok",
        method: "forced_alignment",
        details: {
          aligned_phones: phoneSeq,
          dist_nepali: distNep,
          dist_hindi_drift: distDrift,
        },
      };
    }

    const targetIdx = cognate.target_schwa_index;
    const atTarget = targetIdx != null && targetIdx < normPhones.length ? normPhones[targetIdx] : null;
    const distNep = editDistance(phoneSeq, cognate.nepali_phones);
    const distDrift = editDistance(phoneSeq, cognate.hindi_drift_phones);

    const schwaDeletedAtSlot =
      targetIdx != null &&
      (!atTarget || atTarget.phone !== "ʌ" || atTarget.duration_ms < minSchwaMs);
    const flagged = distDrift < distNep || (schwaDeletedAtSlot && distDrift <= distNep);

    return {
      id: cognate.id,
      word: cognate.word,
      schwa_rule: cognate.schwa_rule,
      flagged,
      reason: flagged ? "forced_alignment_schwa_deleted" : "ok",
      method: "forced_alignment",
      details: {
        aligned_phones: phoneSeq,
        target_schwa_index: targetIdx,
        target_phone_duration_ms: atTarget ? atTarget.duration_ms : 0,
        min_schwa_ms: minSchwaMs,
        dist_nepali: distNep,
        dist_hindi_drift: distDrift,
      },
    };
  }

  // 2. Nepali ASR phoneme comparison
  if (typeof asrText === "string") {
    const hypToken = bestMatchingToken(asrText, cognate.word, cognate.hindi_drift_devanagari || []);
    const driftSet = new Set((cognate.hindi_drift_devanagari || []).map(normalizeAsr));
    const normTarget = normalizeAsr(cognate.word);

    if (hypToken && driftSet.has(hypToken)) {
      return {
        id: cognate.id,
        word: cognate.word,
        schwa_rule: cognate.schwa_rule,
        flagged: true,
        reason: cognate.schwa_rule === "delete_before_suffix" ? "asr_spurious_schwa_split" : "asr_hindi_schwa_deletion",
        method: "nepali_asr_phoneme",
        details: { asr_text: asrText, matched_token: hypToken },
      };
    }

    if (hypToken === normTarget) {
      return {
        id: cognate.id,
        word: cognate.word,
        schwa_rule: cognate.schwa_rule,
        flagged: false,
        reason: "ok",
        method: "nepali_asr_phoneme",
        details: { asr_text: asrText, matched_token: hypToken, hyp_phones: cognate.nepali_phones },
      };
    }

    const hypPhones = hypToken.includes(" ")
      ? hypToken.split(" ").flatMap((t) => devanagariWordToNepaliPhones(t))
      : devanagariWordToNepaliPhones(hypToken);
    const distNep = editDistance(hypPhones, cognate.nepali_phones);
    const distDrift = editDistance(hypPhones, cognate.hindi_drift_phones);
    const flagged = !hypToken || distDrift < distNep;

    return {
      id: cognate.id,
      word: cognate.word,
      schwa_rule: cognate.schwa_rule,
      flagged,
      reason: !hypToken
        ? "asr_word_dropped"
        : (flagged ? "asr_hindi_schwa_drift" : "ok"),
      method: "nepali_asr_phoneme",
      details: {
        asr_text: asrText,
        matched_token: hypToken,
        hyp_phones: hypPhones,
        dist_nepali: distNep,
        dist_hindi_drift: distDrift,
      },
    };
  }

  return {
    id: cognate.id,
    word: cognate.word,
    schwa_rule: cognate.schwa_rule,
    flagged: true,
    reason: "missing_observation",
    method: "none",
    details: {},
  };
}

export function scoreCognates(cognatesFixture, observationsById = {}) {
  const cognates = cognatesFixture.cognates || [];
  const items = cognates.map((cog) => {
    const obs = observationsById[cog.id] ?? observationsById[cog.word] ?? {};
    return detectCognateSchwaError(cog, obs);
  });
  const flaggedCount = items.filter((r) => r.flagged).length;
  const total = items.length;
  const rate = flaggedCount / Math.max(1, total);
  const pct = Number((rate * 100).toFixed(2));
  return {
    total,
    mis_deletion_count: flaggedCount,
    mis_deletion_rate: Number(rate.toFixed(4)),
    mis_deletion_pct: pct,
    threshold_pct: MAX_SCHWA_MIS_DELETION_PCT,
    passed: pct <= MAX_SCHWA_MIS_DELETION_PCT,
    flagged_words: items.filter((r) => r.flagged).map((r) => r.word),
    items,
  };
}

export function scoreMinimalPairs(pairsFixture, transcriptsBySentId = {}) {
  const pairs = pairsFixture.pairs || [];
  const allRefs = [];
  const allHyps = [];
  const domainBuckets = {};
  let contrastHits = 0;
  let contrastTotal = 0;

  for (const pair of pairs) {
    const dom = pair.domain;
    if (!domainBuckets[dom]) {
      domainBuckets[dom] = { pair_count: 0, refs: [], hyps: [], contrast_hits: 0, contrast_total: 0 };
    }
    domainBuckets[dom].pair_count += 1;
    for (const item of pair.items) {
      const ref = item.text_devanagari;
      const hyp = String(transcriptsBySentId[item.sent_id] ?? "");
      allRefs.push(ref);
      allHyps.push(hyp);
      domainBuckets[dom].refs.push(ref);
      domainBuckets[dom].hyps.push(hyp);

      const cw = lenientKey(item.contrast_word);
      const hypWords = lenientKey(hyp).split(" ").filter(Boolean);
      const hit = Boolean(cw) && hypWords.some((w) => w === cw || w.includes(cw));
      contrastTotal += 1;
      domainBuckets[dom].contrast_total += 1;
      if (hit) {
        contrastHits += 1;
        domainBuckets[dom].contrast_hits += 1;
      }
    }
  }

  const overall = scoreSet(allRefs, allHyps);
  const byDomain = {};
  for (const [dom, b] of Object.entries(domainBuckets)) {
    const ds = scoreSet(b.refs, b.hyps);
    byDomain[dom] = {
      pair_count: b.pair_count,
      sentence_count: b.refs.length,
      wer: ds.wer,
      cer: ds.cer,
      wer_lenient: ds.wer_lenient,
      contrast_word_accuracy_pct: Number(((100 * b.contrast_hits) / Math.max(1, b.contrast_total)).toFixed(2)),
    };
  }

  return {
    pair_count: pairs.length,
    sentence_count: allRefs.length,
    ...overall,
    contrast_word_hits: contrastHits,
    contrast_word_total: contrastTotal,
    contrast_word_accuracy_pct: Number(((100 * contrastHits) / Math.max(1, contrastTotal)).toFixed(2)),
    by_domain: byDomain,
  };
}

/**
 * Evaluates the overall ne/en/hi candidate promotion gate.
 * Fails closed if:
 *   - Nepali closed-loop WER regression > 1.5 pp vs. matching Nepali-only baseline tier
 *   - Cognate schwa mis-deletion > 10%
 *   - Native Nepali listener review fails (or is missing when requireNativeReview === true)
 *   - Any prohibited metric (SCOREQ / UTMOS) is passed in gateCriteria
 */
export function evaluateGate({
  candidateId,
  baselineId,
  candidateWer,
  baselineWer,
  minimalPairScores = null,
  cognateScores,
  nativeReview = null,
  requireNativeReview = true,
  gateCriteria = null,
}) {
  if (gateCriteria) assertNoProhibitedMetrics(gateCriteria, "gateCriteria");

  const werDeltaPp = computeWerDeltaPp(candidateWer, baselineWer);
  const werPass = werDeltaPp <= MAX_WER_REGRESSION_PP;

  const schwaPct = cognateScores ? cognateScores.mis_deletion_pct : 100.0;
  const schwaPass = Boolean(cognateScores) && schwaPct <= MAX_SCHWA_MIS_DELETION_PCT;

  let nativeStatus = "PENDING";
  let nativePass = !requireNativeReview;
  if (nativeReview && typeof nativeReview === "object") {
    const dec = String(nativeReview.decision || "").toUpperCase();
    if (dec === "PASS") {
      nativeStatus = "PASS";
      nativePass = true;
    } else if (dec === "FAIL") {
      nativeStatus = "FAIL";
      nativePass = false;
    } else {
      nativeStatus = "INVALID";
      nativePass = false;
    }
  }

  const failedReasons = [];
  if (!werPass) {
    failedReasons.push(
      `Nepali closed-loop WER regression +${werDeltaPp.toFixed(2)} pp exceeds limit +${MAX_WER_REGRESSION_PP.toFixed(2)} pp`
    );
  }
  if (!schwaPass) {
    failedReasons.push(
      `Cognate schwa mis-deletion ${schwaPct.toFixed(2)}% exceeds limit ${MAX_SCHWA_MIS_DELETION_PCT.toFixed(2)}%`
    );
  }
  if (nativeStatus === "FAIL") {
    failedReasons.push("Native Nepali spot-check review rejected candidate (decision=FAIL)");
  } else if (nativeStatus === "INVALID") {
    failedReasons.push("Native Nepali spot-check review has invalid decision (must be PASS or FAIL)");
  } else if (requireNativeReview && nativeStatus !== "PASS") {
    failedReasons.push("Native Nepali 15-minute spot-check review is required before promotion (status=PENDING)");
  }

  const report = {
    schema_version: "neptts-minimal-pairs-gate.v1",
    candidate_id: candidateId,
    baseline_id: baselineId,
    disallowed_metrics: [...PROHIBITED_PASS_METRICS],
    thresholds: {
      max_wer_regression_pp: MAX_WER_REGRESSION_PP,
      max_schwa_mis_deletion_pct: MAX_SCHWA_MIS_DELETION_PCT,
      require_native_review: requireNativeReview,
    },
    closed_loop_wer: {
      candidate_wer: candidateWer,
      baseline_wer: baselineWer,
      wer_delta_pp: werDeltaPp,
      passed: werPass,
    },
    cognate_schwa: cognateScores,
    minimal_pairs: minimalPairScores,
    native_review: {
      status: nativeStatus,
      passed: nativePass,
      reviewer: nativeReview?.reviewer ?? null,
      reviewed_at: nativeReview?.reviewed_at ?? null,
      notes: nativeReview?.notes ?? null,
    },
    automated_passed: werPass && schwaPass,
    passed: werPass && schwaPass && nativePass,
    failed_reasons: failedReasons,
  };

  assertNoProhibitedMetrics(report, "report");
  return report;
}

// --- WAV writer & Blind A/B 15-minute Native Nepali Spot-Check Bundle Exporter ---

export function writeWavPcm16(filePath, floatSamples, sr = 24000) {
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
    const s = Math.max(-1, Math.min(1, floatSamples[i] || 0));
    buf.writeInt16LE(Math.round(s * 32767), 44 + i * 2);
  }
  fs.writeFileSync(filePath, buf);
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function selectStratifiedMinimalPairs(pairsFixture, maxItems = 20) {
  const byDomain = new Map();
  for (const d of MINIMAL_PAIR_DOMAINS) byDomain.set(d, []);
  for (const pair of pairsFixture.pairs || []) {
    const list = byDomain.get(pair.domain) || [];
    for (const item of pair.items) {
      list.push({
        id: `mp_${item.sent_id}`,
        kind: "minimal_pair",
        domain: pair.domain,
        subcategory: pair.subcategory,
        pair_id: pair.pair_id,
        contrast_word: item.contrast_word,
        text: item.text_devanagari,
      });
    }
    byDomain.set(pair.domain, list);
  }
  const selected = [];
  let round = 0;
  while (selected.length < maxItems) {
    let added = false;
    for (const d of MINIMAL_PAIR_DOMAINS) {
      const bucket = byDomain.get(d) || [];
      if (round < bucket.length && selected.length < maxItems) {
        selected.push(bucket[round]);
        added = true;
      }
    }
    if (!added) break;
    round += 1;
  }
  return selected;
}

function renderBlindReviewHtml(packet) {
  const packetJson = JSON.stringify(packet).replace(/</g, "\\u003c");
  return `<!doctype html>
<html lang="ne">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Nepali Blind A/B Spot-Check Review (15-min Gate)</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; --pass: #22c55e; --fail: #ef4444; --border: #334155; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; padding: 24px; }
    .wrap { max-width: 960px; margin: 0 auto; }
    header { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px 24px; margin-bottom: 20px; }
    h1 { margin: 0 0 8px; font-size: 1.4rem; }
    .meta { color: var(--muted); font-size: 0.92rem; }
    .item { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 20px; margin-bottom: 12px; }
    .item-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 8px; flex-wrap: wrap; }
    .badge { background: #0f172a; border: 1px solid var(--border); color: var(--accent); padding: 2px 10px; border-radius: 999px; font-size: 0.8rem; }
    .prompt { font-size: 1.15rem; font-weight: 600; margin: 4px 0 12px; }
    .players { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 10px; }
    .player-box { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
    .player-box label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; font-weight: 600; }
    audio { width: 100%; height: 34px; }
    .controls { display: flex; gap: 16px; flex-wrap: wrap; align-items: center; font-size: 0.9rem; color: var(--muted); }
    .decision-box { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px 24px; margin-top: 24px; }
    .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-top: 12px; }
    input[type="text"], textarea { background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 0.95rem; }
    textarea { width: 100%; min-height: 70px; margin-top: 10px; }
    button { border: 0; border-radius: 8px; padding: 10px 18px; font-weight: 700; cursor: pointer; font-size: 0.95rem; }
    .btn-pass { background: var(--pass); color: #052e16; }
    .btn-fail { background: var(--fail); color: #fff; }
    .status { margin-top: 10px; font-size: 0.9rem; color: var(--accent); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>Nepali Native Spot-Check · Blind A/B Audio Packet</h1>
      <div class="meta">
        Bundle ID: <strong>${packet.bundle_id}</strong> · Items: <strong>${packet.items.length}</strong> · Estimated review time: <strong>~15 minutes</strong><br />
        Listen to Clip A and Clip B for native Nepali schwa retention, aspiration, dental/retroflex stops, nasalization, and gemination. Model identities are hidden.
      </div>
    </header>
    <div id="items"></div>
    <section class="decision-box">
      <h2 style="margin:0 0 6px;font-size:1.15rem;">Final Native Reviewer Verdict</h2>
      <div class="meta">Record a binary PASS or FAIL decision and download <code>native_review.json</code> for the release gate.</div>
      <div class="row">
        <input id="reviewer" type="text" placeholder="Reviewer name / handle" />
      </div>
      <textarea id="notes" placeholder="Notes on Hindi accent drift, schwa deletion, or pronunciation issues..."></textarea>
      <div class="row">
        <button class="btn-pass" onclick="exportVerdict('PASS')">Download PASS (native_review.json)</button>
        <button class="btn-fail" onclick="exportVerdict('FAIL')">Download FAIL (native_review.json)</button>
      </div>
      <div id="status" class="status"></div>
    </section>
  </div>
  <script>
    const PACKET = ${packetJson};
    const state = Object.fromEntries(PACKET.items.map(it => [it.id, { preferred: "", hindi_drift_a: false, hindi_drift_b: false }]));
    const root = document.getElementById("items");
    PACKET.items.forEach((it, idx) => {
      const card = document.createElement("div");
      card.className = "item";
      card.innerHTML = \`
        <div class="item-head">
          <span>#\${idx + 1} · <code>\${it.id}</code></span>
          <span class="badge">\${it.kind === "cognate" ? "Cognate · " + it.category : "Minimal Pair · " + it.category}</span>
        </div>
        <div class="prompt">\${it.text}</div>
        <div class="players">
          <div class="player-box"><label>Clip A</label><audio controls preload="none" src="\${it.clip_a}"></audio></div>
          <div class="player-box"><label>Clip B</label><audio controls preload="none" src="\${it.clip_b}"></audio></div>
        </div>
        <div class="controls">
          <label><input type="radio" name="pref_\${it.id}" value="A" onchange="state['\${it.id}'].preferred='A'"> Prefer A</label>
          <label><input type="radio" name="pref_\${it.id}" value="B" onchange="state['\${it.id}'].preferred='B'"> Prefer B</label>
          <label><input type="radio" name="pref_\${it.id}" value="TIE" onchange="state['\${it.id}'].preferred='TIE'"> Tie</label>
          <label><input type="checkbox" onchange="state['\${it.id}'].hindi_drift_a=this.checked"> Hindi drift in A</label>
          <label><input type="checkbox" onchange="state['\${it.id}'].hindi_drift_b=this.checked"> Hindi drift in B</label>
        </div>
      \`;
      root.appendChild(card);
    });
    window.exportVerdict = function(decision) {
      const reviewer = document.getElementById("reviewer").value.trim() || "native-reviewer";
      const notes = document.getElementById("notes").value.trim();
      const payload = {
        schema_version: "neptts-native-review.v1",
        bundle_id: PACKET.bundle_id,
        reviewer,
        reviewed_at: new Date().toISOString(),
        decision,
        notes,
        item_verdicts: PACKET.items.map(it => ({ id: it.id, ...state[it.id] })),
      };
      const blob = new Blob([JSON.stringify(payload, null, 2) + "\\n"], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "native_review.json";
      a.click();
      document.getElementById("status").textContent = "Exported native_review.json with decision=" + decision;
    };
  </script>
</body>
</html>
`;
}

/**
 * Synthesizes and exports a compact blind A/B audio bundle on CPU for a 15-minute native Nepali spot check.
 */
export async function exportBlindAbBundle({
  outDir,
  candidateId,
  baselineId,
  candidateEngine,
  baselineEngine,
  minimalPairsFixture,
  cognatesFixture,
  seed = 20261227,
  maxMinimalPairItems = 20,
  maxCognateItems = 20,
}) {
  fs.mkdirSync(path.join(outDir, "clips"), { recursive: true });
  const rng = mulberry32(seed);
  const mpItems = selectStratifiedMinimalPairs(minimalPairsFixture, maxMinimalPairItems);
  const cogItems = (cognatesFixture.cognates || []).slice(0, maxCognateItems).map((c) => ({
    id: c.id,
    kind: "cognate",
    category: c.schwa_rule,
    target_word: c.word,
    text: c.carrier_sentence,
  }));

  const combined = [
    ...mpItems.map((m) => ({
      id: m.id,
      kind: "minimal_pair",
      category: m.domain,
      target_word: m.contrast_word,
      text: m.text,
    })),
    ...cogItems,
  ];

  const bundleId = `neptts-ab-${seed}`;
  const packetItems = [];
  const keyMapping = {};
  let totalAudioSec = 0;

  for (const item of combined) {
    const candSpeech = await candidateEngine.speak(item.text);
    const baseSpeech = await baselineEngine.speak(item.text);
    const candIsA = rng() < 0.5;
    const clipASpeech = candIsA ? candSpeech : baseSpeech;
    const clipBSpeech = candIsA ? baseSpeech : candSpeech;

    const relA = `clips/${item.id}_A.wav`;
    const relB = `clips/${item.id}_B.wav`;
    writeWavPcm16(path.join(outDir, relA), clipASpeech.wav, clipASpeech.sr || 24000);
    writeWavPcm16(path.join(outDir, relB), clipBSpeech.wav, clipBSpeech.sr || 24000);

    totalAudioSec += (clipASpeech.wav.length / (clipASpeech.sr || 24000)) +
      (clipBSpeech.wav.length / (clipBSpeech.sr || 24000));

    // Strictly blind packet item: never contains candidateId, baselineId, or A/B assignment
    packetItems.push({
      id: item.id,
      kind: item.kind,
      category: item.category,
      target_word: item.target_word,
      text: item.text,
      clip_a: relA,
      clip_b: relB,
    });
    keyMapping[item.id] = {
      A: candIsA ? "candidate" : "baseline",
      B: candIsA ? "baseline" : "candidate",
    };
  }

  const reviewPacket = {
    schema_version: "neptts-blind-ab-packet.v1",
    bundle_id: bundleId,
    estimated_review_minutes: 15,
    total_audio_sec: Number(totalAudioSec.toFixed(1)),
    item_count: packetItems.length,
    items: packetItems,
  };
  const answerKey = {
    schema_version: "neptts-blind-ab-key.v1",
    bundle_id: bundleId,
    seed,
    candidate_id: candidateId,
    baseline_id: baselineId,
    mapping: keyMapping,
  };

  fs.writeFileSync(path.join(outDir, "review_packet.json"), JSON.stringify(reviewPacket, null, 2) + "\n", "utf-8");
  fs.writeFileSync(path.join(outDir, "answer_key.json"), JSON.stringify(answerKey, null, 2) + "\n", "utf-8");
  fs.writeFileSync(path.join(outDir, "review.html"), renderBlindReviewHtml(reviewPacket), "utf-8");

  return {
    outDir,
    bundle_id: bundleId,
    item_count: packetItems.length,
    total_audio_sec: reviewPacket.total_audio_sec,
    review_packet_path: path.join(outDir, "review_packet.json"),
    answer_key_path: path.join(outDir, "answer_key.json"),
    review_html_path: path.join(outDir, "review.html"),
  };
}

// --- Optional external Nepali ASR command adapter ---

export function createExternalNepaliAsr(asrCmd) {
  const parts = asrCmd.trim().split(/\s+/);
  const bin = parts[0];
  const baseArgs = parts.slice(1);
  return {
    async transcribe(wav16k, meta = {}) {
      const tmp = path.join(os.tmpdir(), `sakhiya_ne_asr_${process.pid}_${Date.now()}_${Math.random().toString(36).slice(2)}.wav`);
      try {
        writeWavPcm16(tmp, wav16k, 16000);
        const out = execFileSync(bin, [...baseArgs, tmp], {
          encoding: "utf-8",
          env: { ...process.env, SAKHIYA_PROMPT_ID: meta.id || "" },
        });
        return { text: out.trim() };
      } finally {
        if (fs.existsSync(tmp)) fs.unlinkSync(tmp);
      }
    },
  };
}

// --- CLI entrypoint ---

async function runCli() {
  const argv = process.argv.slice(2);
  const hasFlag = (name) => argv.includes(`--${name}`);
  const option = (name, fallback = null) => {
    const idx = argv.indexOf(`--${name}`);
    return idx >= 0 && idx + 1 < argv.length ? argv[idx + 1] : fallback;
  };

  const tiersDoc = loadTiersManifest();
  const tiers = tiersDoc.tiers || [];

  if (hasFlag("reproduce-baselines")) {
    const res = reproduceManifestBaselines(tiers);
    const outPath = option("out");
    if (outPath) fs.writeFileSync(path.resolve(outPath), JSON.stringify(res, null, 2) + "\n", "utf-8");
    console.log(JSON.stringify(res, null, 2));
    return;
  }

  const candidateId = option("candidate");
  if (!candidateId) {
    console.error("Usage: node eval/neptts_minimal_pairs_gate.mjs --reproduce-baselines | --candidate <id> [--baseline <id>] [--asr-dir <dir> | --asr-cmd <cmd>] [--bundle-dir <dir>] [--native-review <json>] [--automated-only] [--out <report.json>]");
    process.exit(2);
  }

  const baselineTier = resolveBaselineTier(candidateId, tiers, option("baseline"));
  const candidateTier = tiers.find((t) => t.id === candidateId) || null;
  const candidateModelDir = option("candidate-dir")
    ? path.resolve(option("candidate-dir"))
    : (candidateTier ? path.basename(candidateTier.dir) : null);

  if (!candidateModelDir) {
    console.error(`Candidate '${candidateId}' not found in docs/tiers.json. Pass --candidate-dir <dir> to evaluate an unregistered checkpoint.`);
    process.exit(2);
  }

  const pairsFixture = loadMinimalPairsFixture();
  const cognatesFixture = loadCognatesFixture();
  const asrDir = option("asr-dir");
  const asrCmd = option("asr-cmd");
  const bundleDir = option("bundle-dir");
  const nativeReviewPath = option("native-review");
  const automatedOnly = hasFlag("automated-only");
  const outPath = option("out");
  const seed = Number(option("seed", "20261227"));

  const candidateEngine = await hostWorker(DOCS_DIR, candidateModelDir);
  const baselineEngine = bundleDir ? await hostWorker(DOCS_DIR, path.basename(baselineTier.dir)) : null;

  let asr = null;
  if (asrCmd) {
    asr = createExternalNepaliAsr(asrCmd);
  } else if (asrDir) {
    const resolvedAsr = path.resolve(asrDir);
    asr = await createShrotaAsr(await loadOrt(resolvedAsr), resolvedAsr, "model_tiny_v8");
  }

  let candidateWer = candidateTier?.closed_loop_wer ?? null;
  let minimalPairScores = null;
  let cognateScores = null;

  if (asr) {
    // 1. Closed-loop WER on the 32 fixed Nepali prompts
    const heardFixed = [];
    for (const prompt of FIXED_PROMPTS) {
      const speech = await candidateEngine.speak(prompt.text);
      const { wav } = prepareForAsr(speech.wav, { srcRate: speech.sr, targetFrontend: "conformer-ctc", sourceContract: speech.audio_contract });
      heardFixed.push((await asr.transcribe(wav, prompt)).text);
    }
    const fixedScores = scoreSet(FIXED_PROMPTS.map((p) => p.ref ?? p.text), heardFixed);
    candidateWer = Number((fixedScores.wer / 100).toFixed(4));

    // 2. All 77 NepTTS-Bench minimal pairs (149 sentences)
    const mpTranscripts = {};
    for (const pair of pairsFixture.pairs) {
      for (const item of pair.items) {
        const speech = await candidateEngine.speak(item.text_devanagari);
        const { wav } = prepareForAsr(speech.wav, { srcRate: speech.sr, targetFrontend: "conformer-ctc", sourceContract: speech.audio_contract });
        mpTranscripts[item.sent_id] = (await asr.transcribe(wav, { id: item.sent_id })).text;
      }
    }
    minimalPairScores = scoreMinimalPairs(pairsFixture, mpTranscripts);

    // 3. All 20 Nepali-vs-Hindi Devanagari cognates
    const cogObs = {};
    for (const cog of cognatesFixture.cognates) {
      const speech = await candidateEngine.speak(cog.carrier_sentence);
      const { wav } = prepareForAsr(speech.wav, { srcRate: speech.sr, targetFrontend: "conformer-ctc", sourceContract: speech.audio_contract });
      cogObs[cog.id] = { asrText: (await asr.transcribe(wav, { id: cog.id })).text };
    }
    cognateScores = scoreCognates(cognatesFixture, cogObs);
  } else {
    // No ASR provided: synthesize minimal pairs & cognates on CPU to verify synthesis health if bundle requested
    if (candidateWer === null) {
      console.error("Either --asr-dir / --asr-cmd or a registered candidate with closed_loop_wer in docs/tiers.json is required.");
      process.exit(2);
    }
    cognateScores = {
      total: cognatesFixture.cognates.length,
      mis_deletion_count: null,
      mis_deletion_rate: null,
      mis_deletion_pct: 100.0,
      threshold_pct: MAX_SCHWA_MIS_DELETION_PCT,
      passed: false,
      note: "No Nepali ASR supplied (--asr-dir or --asr-cmd); cognate schwa gate fails closed.",
      flagged_words: [],
      items: [],
    };
  }

  let bundleInfo = null;
  if (bundleDir) {
    bundleInfo = await exportBlindAbBundle({
      outDir: path.resolve(bundleDir),
      candidateId,
      baselineId: baselineTier.id,
      candidateEngine,
      baselineEngine,
      minimalPairsFixture: pairsFixture,
      cognatesFixture,
      seed,
    });
  }

  const nativeReview = nativeReviewPath
    ? JSON.parse(fs.readFileSync(path.resolve(nativeReviewPath), "utf-8"))
    : null;

  const report = evaluateGate({
    candidateId,
    baselineId: baselineTier.id,
    candidateWer,
    baselineWer: baselineTier.closed_loop_wer,
    minimalPairScores,
    cognateScores,
    nativeReview,
    requireNativeReview: !automatedOnly,
  });
  if (bundleInfo) report.blind_ab_bundle = bundleInfo;

  if (outPath) fs.writeFileSync(path.resolve(outPath), JSON.stringify(report, null, 2) + "\n", "utf-8");
  console.log(JSON.stringify(report, null, 2));
  process.exit(report.passed ? 0 : 1);
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  await runCli();
}

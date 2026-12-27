// Self-contained G2P parity snapshot verifier for Sakhiya CI (no private tts checkout needed).
// Verifies SHA-256 hashes of voca_frontend.js & en_lexicon.v2.bin.gz, lexicon size budget (< 1 MB),
// and exact symbol + stress parity on Nepali compounds, bilingual numbers, and hyphenated English.
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DOCS = path.join(ROOT, 'docs');
const SNAPSHOT_PATH = path.join(ROOT, 'eval', 'fixtures', 'g2p_parity_snapshot.json');
const MANIFEST_PATH = path.join(ROOT, 'shared_js_manifest.json');

const sha256 = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');

const snapshot = JSON.parse(fs.readFileSync(SNAPSHOT_PATH, 'utf8'));
const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));

// 1. Verify artifact hashes & size budget
const vocaPath = path.join(DOCS, 'voca_frontend.js');
const lexPath = path.join(DOCS, 'data', 'en_lexicon.v2.bin.gz');
const vocaHash = sha256(vocaPath);
const lexHash = sha256(lexPath);
const lexBytes = fs.statSync(lexPath).size;

assert.equal(vocaHash, snapshot.artifacts['voca_frontend.js'].sha256,
  `voca_frontend.js SHA-256 diverged from parity snapshot (got ${vocaHash.slice(0, 12)}, expected ${snapshot.artifacts['voca_frontend.js'].sha256.slice(0, 12)})`);
assert.equal(vocaHash, manifest.tts['voca_frontend.js'],
  `voca_frontend.js SHA-256 diverged from shared_js_manifest.json`);
assert.equal(lexHash, snapshot.artifacts['data/en_lexicon.v2.bin.gz'].sha256,
  `en_lexicon.v2.bin.gz SHA-256 diverged from parity snapshot`);
if (manifest.assets && manifest.assets['data/en_lexicon.v2.bin.gz']) {
  assert.equal(lexHash, manifest.assets['data/en_lexicon.v2.bin.gz'],
    `en_lexicon.v2.bin.gz SHA-256 diverged from shared_js_manifest.json`);
}
assert.ok(lexBytes < 1_000_000, `en_lexicon.v2.bin.gz exceeds 1 MB budget: ${lexBytes} bytes`);

// 2. Load unified voca_frontend.js + SLX1 lexicon v2
globalThis.window = globalThis;
globalThis.self = globalThis;
globalThis.document = {};
vm.runInThisContext(fs.readFileSync(path.join(DOCS, 'g2p.js'), 'utf8'), { filename: 'g2p.js' });
const feJson = JSON.parse(fs.readFileSync(path.join(DOCS, 'data', 'frontend.json'), 'utf8'));
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => feJson });
await SK.load('data/frontend.json');
vm.runInThisContext(fs.readFileSync(vocaPath, 'utf8'), { filename: 'voca_frontend.js' });
SK.setEnLexicon(new Uint8Array(zlib.gunzipSync(fs.readFileSync(lexPath))));

// 3. Verify all Nepali compound seam-splitting fixtures (10 cases)
let neCount = 0;
for (const [word, exp] of Object.entries(snapshot.nepali_compounds)) {
  const got = SK.vocaSymbols(word, 'ne');
  assert.deepEqual(Array.from(got.sym), exp.sym, `Nepali compound sym mismatch for ${word}`);
  assert.deepEqual(Array.from(got.stress), exp.stress, `Nepali compound stress mismatch for ${word}`);
  neCount++;
}

// 4. Verify all context-aware bilingual number fixtures (6 cases)
let biCount = 0;
for (const [text, exp] of Object.entries(snapshot.bilingual_numbers)) {
  const got = SK.vocaSymbolsBi(text, 'auto', SK.BILINGUAL_SYMBOLS);
  assert.deepEqual(Array.from(got.sym), exp.sym, `Bilingual number sym mismatch for ${text}`);
  assert.deepEqual(Array.from(got.stress), exp.stress, `Bilingual number stress mismatch for ${text}`);
  biCount++;
}

// 5. Verify all hyphenated English compound fixtures (6 cases, both bi81 and en76)
let hyCount = 0;
for (const [text, exp] of Object.entries(snapshot.hyphenated_english)) {
  const gotBi = SK.vocaSymbolsBi(text, 'auto', SK.BILINGUAL_SYMBOLS);
  assert.deepEqual(Array.from(gotBi.sym), exp.bi.sym, `Hyphenated EN (bi81) sym mismatch for ${text}`);
  assert.deepEqual(Array.from(gotBi.stress), exp.bi.stress, `Hyphenated EN (bi81) stress mismatch for ${text}`);
  const gotEn = SK.vocaSymbolsEn(text);
  assert.deepEqual(Array.from(gotEn.sym), exp.en.sym, `Hyphenated EN (en76) sym mismatch for ${text}`);
  assert.deepEqual(Array.from(gotEn.stress), exp.en.stress, `Hyphenated EN (en76) stress mismatch for ${text}`);
  hyCount++;
}

// 6. Verify all 23 double-r words plus 5 lexicon overrides in explicit en mode
assert.ok(snapshot.bilingual_en_regressions && Object.keys(snapshot.bilingual_en_regressions).length >= 28,
  'Snapshot missing bilingual_en_regressions (23 double-r + 5 overrides)');
let biEnCount = 0;
for (const [word, exp] of Object.entries(snapshot.bilingual_en_regressions)) {
  const got = SK.vocaSymbolsBi(word, 'en', SK.BILINGUAL_SYMBOLS);
  const syms = Array.from(got.sym);
  assert.deepEqual(syms, exp.sym, `Bilingual EN regression sym mismatch for ${word}`);
  assert.deepEqual(Array.from(got.stress), exp.stress, `Bilingual EN regression stress mismatch for ${word}`);
  for (let i = 0; i < syms.length - 2; i++) {
    assert.ok(!(syms[i] === 'ɜ' && syms[i + 1] === 'ɹ' && syms[i + 2] === 'ɹ'),
      `Double-r regression detected for ${word}: ${syms.join(' ')}`);
  }
  biEnCount++;
}

console.log(JSON.stringify({
  status: 'PASS',
  voca_sha256: vocaHash.slice(0, 12),
  lex_sha256: lexHash.slice(0, 12),
  lex_bytes: lexBytes,
  nepali_compounds: `${neCount}/${neCount}`,
  bilingual_numbers: `${biCount}/${biCount}`,
  hyphenated_english: `${hyCount}/${hyCount}`,
  bilingual_en_regressions: `${biEnCount}/${biEnCount}`,
}));

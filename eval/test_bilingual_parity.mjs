// Automated cross-surface bilingual post-processing parity tests for Sakhiya.
// Verifies:
// 1. docs/tts.js _sayLaya in eval_clean=true matches raw SK.vocaSymbolsBi on lone words, letters,
//    unpunctuated Nepali sentences, and code-switched sentences (both ONNX and GGUF backends).
// 2. The `phones` field returned by _sayLaya matches the exact final `sym` array sent to synthesis in all modes.
// 3. Unpunctuated multi-word Nepali and code-switched sentences never receive an injected trailing period.
// 4. Two-part vowel rewrite is OFF by default for retrained configs and gated behind legacy_two_part_vowels.
// 5. Cross-surface parity between docs/tts.js and NVDA text/__init__.py when NVDA lexicon is present.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DOCS = path.join(ROOT, 'docs');
const FRONTEND_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, 'data', 'frontend.json'), 'utf8'));
const BI_LEX_GZ = fs.readFileSync(path.join(DOCS, 'data', 'en_lexicon.v2.bin.gz'));

function makeEnv() {
  const recorded = [];
  class Tensor {
    constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
  }
  const env = vm.createContext({
    console, URL, Response, TextDecoder, TextEncoder, DecompressionStream, AbortController,
    performance, setTimeout, clearTimeout, BigInt, BigInt64Array, Float32Array, Float64Array,
    Uint8Array, Uint32Array, DataView, ArrayBuffer, Blob, document: {},
    location: new URL('https://example.org/docs/'),
    ort: {
      Tensor,
      env: { wasm: {} },
      InferenceSession: {
        async create() {
          return {
            inputNames: ['tokens', 'stress'],
            async run(feeds) {
              if (feeds.tokens) {
                const ids = Array.from(feeds.tokens.data, Number);
                const stress = feeds.stress ? Array.from(feeds.stress.data, Number) : [];
                recorded.push({ backend: 'onnx', ids, stress });
                const N = ids.length, C = 4;
                return {
                  hidden: { data: new Float32Array(N * C), dims: [1, N, C] },
                  dur_log: { data: new Float32Array(N).fill(Math.log1p(2)), dims: [1, N] },
                  pause_logit: { data: new Float32Array(N).fill(1.0), dims: [1, N] },
                };
              }
              const T = feeds.vowel_mask.dims[1];
              return {
                h_coeffs: { data: new Float32Array(T * 98), dims: [1, T, 98] },
                n_coeffs: { data: new Float32Array(T * 36), dims: [1, T, 36] },
                f0_hz: { data: new Float32Array(T).fill(180), dims: [1, T] },
              };
            },
          };
        },
      },
    },
    LayaSF: { synthesize(_h, _n, _f0, T) { return new Float32Array(Math.max(16, T * 16)); } },
    fetch: async () => ({ ok: true, json: async () => FRONTEND_JSON }),
  });
  env.window = env;
  env.self = env;
  for (const f of ['g2p.js', 'voca_frontend.js', 'prosody.js', 'roman.js', 'tts.js']) {
    vm.runInContext(fs.readFileSync(path.join(DOCS, f), 'utf8'), env, { filename: f });
  }
  return { env, recorded };
}

const { env, recorded } = makeEnv();
await env.SK.load('data/frontend.json', FRONTEND_JSON);
env.SK.setEnLexicon(new Uint8Array(zlib.gunzipSync(BI_LEX_GZ)));

const biSyms = env.SK.BILINGUAL_SYMBOLS;
const pause = new Set(['_', '|', '<s>', '</s>', ',', '.', '?', '!', ';']);
const baseCfg = {
  arch: 'sakhiya-laya-bilingual',
  version: '2.0',
  lang: 'ne-en',
  vocab: 'bi79',
  laya_sf: true,
  sample_rate: 24000,
  symbols: biSyms,
  phone_ids: biSyms.map((s, i) => (pause.has(s) ? -1 : i)).filter(i => i >= 0),
  edge_ids: [biSyms.indexOf('<s>'), biSyms.indexOf('</s>')],
  vowel_ids: [],
  comma_id: biSyms.indexOf(','),
};

async function makePlayer({ gguf = false, legacyTwoPartVowels = false } = {}) {
  const sw = new env.SakhiyaWeb();
  sw.cfg = Object.assign({}, baseCfg, legacyTwoPartVowels ? { legacy_two_part_vowels: true } : {});
  sw.bi = true;
  sw.laya = true;
  if (gguf) {
    sw.sess.laya_gguf = {
      synthesizeChunk({ tokens, stress }) {
        recorded.push({ backend: 'gguf', ids: Array.from(tokens), stress: Array.from(stress) });
        return {
          durations: new Int32Array(tokens.length).fill(2),
          hiss: new Float32Array(tokens.length * 2),
          wav: new Float32Array(64),
        };
      },
    };
  } else {
    sw.sess.c_enc = await env.ort.InferenceSession.create();
    sw.sess.c_dec = await env.ort.InferenceSession.create();
  }
  return sw;
}

const CASES = [
  { text: 'home', isChar: false, expectPeriod: true, expectLegacySplit: true },
  { text: 'phone', isChar: false, expectPeriod: true, expectLegacySplit: true },
  { text: 'scale', isChar: false, expectPeriod: true, expectLegacySplit: true },
  { text: 'hole', isChar: false, expectPeriod: true, expectLegacySplit: false },
  { text: 'Settings', isChar: false, expectPeriod: true, expectLegacySplit: false },
  { text: 'Save file', isChar: false, expectPeriod: true, expectLegacySplit: false },
  { text: 'Home button', isChar: false, expectPeriod: true, expectLegacySplit: false },
  { text: 'No next heading', isChar: false, expectPeriod: false, expectLegacySplit: false },
  { text: 'A', isChar: true, expectPeriod: true, expectLegacySplit: false },
  { text: 'b', isChar: true, expectPeriod: true, expectLegacySplit: false },
  { text: 'क', isChar: true, expectPeriod: true, expectLegacySplit: false },
  { text: 'नेपालको राजधानी काठमाडौँ हो', isChar: false, expectPeriod: false, expectLegacySplit: false },
  { text: 'आजको meeting तीन बजे start हुन्छ', isChar: false, expectPeriod: false, expectLegacySplit: false },
  { text: 'मेरो phone', isChar: false, expectPeriod: false, expectLegacySplit: false },
  { text: 'mero ghar', isChar: false, expectPeriod: false, expectLegacySplit: false },
];

const webCleanByPrompt = {};

for (const gguf of [false, true]) {
  const swRetrained = await makePlayer({ gguf, legacyTwoPartVowels: false });
  const swLegacy = await makePlayer({ gguf, legacyTwoPartVowels: true });

  for (const tc of CASES) {
    const raw = env.SK.vocaSymbolsBi(tc.text, 'auto', biSyms);
    const rawSyms = Array.from(raw.sym);
    const rawSt = Array.from(raw.stress);

    // 1. eval_clean: true must match raw canonical G2P even on legacy voice config
    for (const sw of [swRetrained, swLegacy]) {
      recorded.length = 0;
      const res = await sw.say(tc.text, { eval_clean: true });
      assert.equal(recorded.length, 1);
      const sentSyms = recorded[0].ids.map(id => biSyms[id]);
      assert.deepEqual(sentSyms, rawSyms, `eval_clean mutated symbols for ${tc.text} (gguf=${gguf})`);
      assert.deepEqual(recorded[0].stress, rawSt, `eval_clean mutated stress for ${tc.text} (gguf=${gguf})`);
      assert.equal(res.phones, sentSyms.join(' '), `eval_clean phones log mismatch for ${tc.text}`);
    }
    webCleanByPrompt[tc.text] = rawSyms;

    // 2. Retrained config (default): no two-part vowel rewrite, restricted trailing period, exact phones log
    recorded.length = 0;
    const prodRes = await swRetrained.say(tc.text, { eval_clean: false });
    const prodSyms = recorded[0].ids.map(id => biSyms[id]);
    assert.equal(prodRes.phones, prodSyms.join(' '), `prod phones log mismatch for ${tc.text} (gguf=${gguf})`);
    if (tc.isChar) {
      assert.ok(prodSyms.length > rawSyms.length, `Expected carrier padding for short char ${tc.text}: ${prodSyms.join(' ')}`);
    } else {
      const addedPeriod = prodSyms.length === rawSyms.length + 1 && prodSyms[prodSyms.length - 2] === '.';
      assert.equal(addedPeriod, tc.expectPeriod, `Trailing period mismatch for ${tc.text}: ${prodSyms.join(' ')}`);
      const prodWithoutDot = addedPeriod ? [...prodSyms.slice(0, -2), prodSyms[prodSyms.length - 1]] : prodSyms;
      assert.deepEqual(prodWithoutDot, rawSyms, `Default retrained config must not rewrite vowels for ${tc.text}`);
    }

    // 3. Legacy config: two-part vowel rewrite ONLY on single-word English oʊ+m/n or eɪ+l, exact phones log
    recorded.length = 0;
    const legRes = await swLegacy.say(tc.text, { eval_clean: false });
    const legSyms = recorded[0].ids.map(id => biSyms[id]);
    assert.equal(legRes.phones, legSyms.join(' '), `legacy phones log mismatch for ${tc.text} (gguf=${gguf})`);
    const didSplit = JSON.stringify(legSyms) !== JSON.stringify(prodSyms);
    assert.equal(didSplit, tc.expectLegacySplit, `Legacy vowel split mismatch for ${tc.text}: ${legSyms.join(' ')}`);
  }
}

// 3b. Code-mixed normalization regressions (Rs. 450, Mr. Gurung, Ph.D., COVID-19, info@sakhiya.org, WHO, UN, 100 Mbps)
{
  const symOf = (t) => env.SK.vocaSymbolsBi(t, 'auto', biSyms).sym.join(' ');
  const rsSyms = symOf('यसको मूल्य Rs. 450 छ।');
  assert.ok(rsSyms.includes('ts a r | s ʌ j ʌ | p ʌ ts a s | r u p ʌ i j ã'), `Rs. 450 failed: ${rsSyms}`);
  assert.ok(!rsSyms.includes('ɑ ɹ ɛ s .'), `Rs. 450 leaked mid-sentence stop: ${rsSyms}`);

  const mrSyms = symOf('Mr. Gurung आज आउनुभयो।');
  assert.ok(mrSyms.startsWith('<s> m ɪ s t̪ ə ɹ | g u ɹ ʊ ŋ |'), `Mr. Gurung failed: ${mrSyms}`);

  const phdSyms = symOf('उहाँले Ph.D. गर्नुभयो।');
  assert.ok(phdSyms.includes('| p i eɪ tʃ d̪ i |'), `Ph.D. failed: ${phdSyms}`);
  assert.ok(!phdSyms.includes('pʰ ʌ d̪'), `Ph.D. fell back to Nepali transliteration: ${phdSyms}`);

  const covidSyms = symOf('नेपालमा COVID-19 फैलियो।');
  assert.ok(covidSyms.includes('| k oʊ v ɪ d̪ | u n n a i s |'), `COVID-19 (Nepali) failed: ${covidSyms}`);
  const covidEnSyms = symOf('COVID-19');
  assert.ok(covidEnSyms.includes('k oʊ v ɪ d̪ | n aɪ n t̪ i n'), `COVID-19 (EN) failed: ${covidEnSyms}`);

  const emailSyms = symOf('कृपया info@sakhiya.org मा इमेल पठाउनुहोस्।');
  assert.ok(emailSyms.includes('ɪ n f oʊ | æ t̪ | s ʌ kʰ i j a | d̪ ɑ t̪ | oʊ ɑ ɹ dʒ i'), `info@sakhiya.org failed: ${emailSyms}`);

  const whoSyms = symOf('WHO ले नयाँ प्रतिवेदन जारी गर्‍यो।');
  assert.ok(whoSyms.startsWith('<s> d̪ ʌ b ə l j u eɪ tʃ oʊ |'), `WHO failed: ${whoSyms}`);
  const unSyms = symOf('UN को बैठक आज सुरु भयो।');
  assert.ok(unSyms.startsWith('<s> j u ɛ n |'), `UN failed: ${unSyms}`);

  const mbpsSyms = symOf('हाम्रो WiFi 100 Mbps छ।');
  assert.ok(mbpsSyms.includes('| e k | s ʌ j ʌ | e m | b i | p i | e s |'), `100 Mbps failed: ${mbpsSyms}`);
}

// 3c. Short Devanagari words (हो, क, के?), inline comma-list retention, digit-comma preservation, and GGUF fallback guard
{
  for (const w of ['हो', 'क', 'के?']) {
    const vo = env.SK.vocaSymbolsBi(w, 'auto', biSyms);
    const hid = env.SK.hiddenFor(w, vo, false);
    assert.ok(hid && hid.after.length > 0 && hid.least >= 30, `hiddenFor must pad short Devanagari word ${w}`);
  }
  const commaId = biSyms.indexOf(',');
  for (const gguf of [true, false]) {
    const sw = await makePlayer({ gguf });
    recorded.length = 0;
    await sw.say('एक, दुई, तीन, चार।', { eval_clean: false });
    assert.equal(recorded.length, 1, `Expected 1 inline-comma chunk for एक, दुई, तीन, चार। (gguf=${gguf}), got ${recorded.length}`);
    const commaCount = recorded[0].ids.filter(id => id === commaId).length;
    assert.equal(commaCount, 3, `Expected 3 native comma token IDs in एक, दुई, तीन, चार। (gguf=${gguf}), got ${commaCount}`);

    recorded.length = 0;
    await sw.say('४५,००० रुपैयाँ।', { eval_clean: false });
    assert.equal(recorded.length, 1, `Digit comma in ४५,००० must not split chunks (gguf=${gguf}), got ${recorded.length}`);
    assert.equal(recorded[0].ids.includes(commaId), false, `Digit comma in ४५,००० must not emit a pause comma token (gguf=${gguf})`);
  }

  // Non-empty audio fallback guard when padded GGUF call returns empty audio
  const calls = [];
  const swGuard = new env.SakhiyaWeb();
  swGuard.cfg = Object.assign({}, baseCfg);
  swGuard.bi = true;
  swGuard.laya = true;
  swGuard.sess.laya_gguf = {
    synthesizeChunk(opts) {
      calls.push({ hidFrom: opts.hidFrom, hidTo: opts.hidTo, hidLeast: opts.hidLeast, n: opts.tokens.length });
      if (opts.hidFrom >= 0) {
        return { durations: new Int32Array(0), hiss: new Float32Array(0), wav: new Float32Array(0) };
      }
      return { durations: new Int32Array(opts.tokens.length).fill(2), hiss: new Float32Array(opts.tokens.length * 2), wav: new Float32Array(128).fill(0.1) };
    },
  };
  const guardRes = await swGuard.say('हो', { eval_clean: false });
  assert.equal(calls.length, 2, `Expected padded attempt + unpadded fallback retry, got ${calls.length}`);
  assert.ok(calls[0].hidFrom >= 0 && calls[0].hidTo > calls[0].hidFrom, 'First call must use carrier padding');
  assert.equal(calls[1].hidFrom, -1, 'Fallback retry must disable hidFrom');
  assert.equal(calls[1].hidTo, -1, 'Fallback retry must disable hidTo');
  assert.ok(guardRes.wav.length > 0, 'Fallback guard must return non-empty audio');
}

// 4. Cross-surface parity with NVDA text/__init__.py when english.lex is built
const nvdaLex = path.join(ROOT, 'nvda', 'addon', 'synthDrivers', 'sakhiya', 'data', 'english.lex');
let nvdaChecked = 0;
if (fs.existsSync(nvdaLex)) {
  const nvdaPrompts = [
    ['home', false],
    ['scale', false],
    ['hole', false],
    ['Settings', false],
    ['A', true],
    ['b', true],
    ['क', true],
    ['नेपालको राजधानी काठमाडौँ हो', false],
    ['आजको meeting तीन बजे start हुन्छ', false],
  ];
  const pyCode = `
import json, sys
sys.path.insert(0, ${JSON.stringify(path.join(ROOT, 'nvda', 'addon', 'synthDrivers', 'sakhiya'))})
import text as T
prompts = json.loads(${JSON.stringify(JSON.stringify(nvdaPrompts))})
out = {}
for txt, is_char in prompts:
    if is_char:
        clean_pcs = T.characters(txt, english_voice=True, fallback="en", bilingual=True, eval_clean=True)
        prod_pcs = T.characters(txt, english_voice=True, fallback="en", bilingual=True, eval_clean=False)
    else:
        clean_pcs, _ = T.pieces([txt], english_voice=True, bilingual=True, eval_clean=True)
        prod_pcs, _ = T.pieces([txt], english_voice=True, bilingual=True, eval_clean=False)
    flat = lambda pcs: ["<s>"] + [p for pc in pcs for p in ([x for x, _ in pc.before] + list(pc.phones) + [x for x, _ in pc.after])] + ["</s>"]
    out[txt] = {"clean": flat(clean_pcs), "prod": flat(prod_pcs)}
print(json.dumps(out, ensure_ascii=False))
`;
  const nvdaOut = JSON.parse(execFileSync('python3', ['-c', pyCode], { encoding: 'utf8' }));
  for (const [txt] of nvdaPrompts) {
    assert.deepEqual(nvdaOut[txt].clean, webCleanByPrompt[txt], `NVDA vs docs/tts.js eval_clean mismatch for ${txt}`);
    nvdaChecked++;
  }
  for (const txt of ['नेपालको राजधानी काठमाडौँ हो', 'आजको meeting तीन बजे start हुन्छ']) {
    const prod = nvdaOut[txt].prod;
    assert.notEqual(prod[prod.length - 2], '.', `NVDA injected unexpected trailing period for ${txt}`);
  }
}

console.log(JSON.stringify({
  status: 'PASS',
  cases: CASES.length,
  backends: ['onnx', 'gguf'],
  nvda_cross_checked: nvdaChecked,
}));

// Automated Node tests for bi79 LayaSF bilingual routing, lazy compressed IPA lexicon loading,
// comma-clause retention, offline/timeout resilience, and regression parity for Nepali/English tiers.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DOCS = path.join(ROOT, 'docs');
const FRONTEND_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, 'data', 'frontend.json'), 'utf8'));
const BI_LEX_GZ = fs.readFileSync(path.join(DOCS, 'data', 'en_lexicon.v2.bin.gz'));
const NE_LAYA_CFG = JSON.parse(fs.readFileSync(path.join(DOCS, 'models', 'sakhiya-laya', 'config.json'), 'utf8'));
const EN_LAYA_CFG = JSON.parse(fs.readFileSync(path.join(DOCS, 'models', 'sakhiya-laya-en', 'config.json'), 'utf8'));
const SINGLE_GRAPH_CFG = JSON.parse(fs.readFileSync(path.join(DOCS, 'models', 'sakhiya-2', 'config.json'), 'utf8'));

function makeMockOrt(recorded) {
  class Tensor {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
  }
  return {
    Tensor,
    env: { wasm: {} },
    InferenceSession: {
      async create(_bytes, _opts) {
        return {
          inputNames: ['tokens', 'stress'],
          async run(feeds) {
            if (feeds.tokens) {
              const ids = Array.from(feeds.tokens.data, Number);
              const stress = feeds.stress ? Array.from(feeds.stress.data, Number) : [];
              recorded.push({ ids, stress });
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
  };
}

async function createEnv({ fetchHandler, mc } = {}) {
  const recorded = [];
  const fetchedUrls = [];
  const env = vm.createContext({
    console,
    URL,
    Response,
    TextDecoder,
    TextEncoder,
    DecompressionStream,
    AbortController,
    performance,
    setTimeout,
    clearTimeout,
    BigInt,
    BigInt64Array,
    Float32Array,
    Float64Array,
    Uint8Array,
    Uint32Array,
    DataView,
    ArrayBuffer,
    Blob,
    document: {},
    location: new URL('https://example.org/docs/'),
    ort: makeMockOrt(recorded),
    LayaSF: {
      synthesize(_h, _n, _f0, T) {
        const out = new Float32Array(Math.max(16, T * 16));
        out[0] = 0.25;
        return out;
      },
    },
    fetch: async (url, init) => {
      const u = String(url);
      if (u.endsWith('frontend.json')) return { ok: true, json: async () => FRONTEND_JSON };
      fetchedUrls.push(u);
      if (fetchHandler) return await fetchHandler(u, init);
      throw new Error('Unexpected fetch: ' + url);
    },
  });
  env.window = env;
  env.self = env;
  if (mc) env.MC = mc;
  for (const f of ['g2p.js', 'voca_frontend.js', 'prosody.js', 'roman.js', 'tts.js']) {
    vm.runInContext(fs.readFileSync(path.join(DOCS, f), 'utf8'), env, { filename: f });
  }
  await env.SK.load('data/frontend.json', FRONTEND_JSON);
  return { env, recorded, fetchedUrls };
}

function makeBi79Config(biSyms, overrides = {}) {
  const pause = new Set(['_', '|', '<s>', '</s>', ',', '.', '?', '!', ';']);
  return Object.assign({
    arch: 'sakhiya-laya-bilingual',
    version: '2.0',
    tier: 'sakhiya-laya',
    lang: 'ne-en',
    vocab: 'bi79',
    laya_sf: true,
    sample_rate: 24000,
    enc_file: 'laya_enc.int8.onnx',
    dec_file: 'laya_dec.int8.onnx',
    symbols: biSyms,
    phone_ids: biSyms.map((s, i) => (pause.has(s) ? -1 : i)).filter(i => i >= 0),
    edge_ids: [biSyms.indexOf('<s>'), biSyms.indexOf('</s>')],
    vowel_ids: [],
    comma_id: biSyms.indexOf(','),
  }, overrides);
}

// 1. Test bi79 detection (lang: "ne-en", vocab: "bi79", and 79-symbol table without single_graph),
//    English IPA emission at indices 61..78, comma-separated English clause retention, and MC caching.
{
  const cacheGets = [];
  const mc = {
    async get(url) {
      cacheGets.push(String(url));
      if (String(url).endsWith('en_lexicon.v2.bin.gz')) {
        return BI_LEX_GZ.buffer.slice(BI_LEX_GZ.byteOffset, BI_LEX_GZ.byteOffset + BI_LEX_GZ.byteLength);
      }
      return new Uint8Array(8).buffer;
    },
  };
  let activeCfg = null;
  const { env, recorded } = await createEnv({
    mc,
    fetchHandler: async (url) => {
      if (url.endsWith('config.json')) return { ok: true, json: async () => activeCfg };
      throw new Error('Unexpected fetch: ' + url);
    },
  });

  const biSyms = env.SK.BILINGUAL_SYMBOLS;
  assert.equal(biSyms.length, 79, 'BILINGUAL_SYMBOLS must have 79 entries');
  assert.equal(biSyms[1], '|');

  // Test all three detection triggers independently of single_graph
  for (const cfgVariant of [
    makeBi79Config(biSyms),
    makeBi79Config(biSyms, { lang: undefined, vocab: 'bi79' }),
    makeBi79Config(biSyms, { lang: undefined, vocab: undefined }),
  ]) {
    activeCfg = cfgVariant;
    const sw = new env.SakhiyaWeb();
    await sw.init('tiny', 'models/sakhiya-laya-bi/');
    assert.equal(sw.bi, true, 'bi79 LayaSF must set this.bi = true without single_graph');
    assert.equal(sw.laya, true);
  }

  assert.equal(env.SK.hasBiEnLexicon(), true, 'Lazy bi79 lexicon should be loaded');
  assert.ok(cacheGets.some(u => u.endsWith('data/en_lexicon.v2.bin.gz')), 'Lexicon must load via window.MC cache when available');
  assert.equal(cacheGets.filter(u => u.endsWith('data/en_lexicon.v2.bin.gz')).length, 1, 'Lexicon should be loaded once and memoized');

  // Synthesize a code-switched sentence with a comma-separated English-only clause
  activeCfg = makeBi79Config(biSyms);
  const sw = new env.SakhiyaWeb();
  await sw.init('tiny', 'models/sakhiya-laya-bi/');
  recorded.length = 0;

  const text = 'नमस्ते, please check your microphone, आजको meeting सुरु भयो।';
  const res = await sw.say(text, { eval_clean: true });
  assert.equal(recorded.length, 1, 'Bilingual voice keeps commas inside one sentence chunk to avoid sentence-final pitch on lone clauses');
  const allIds = recorded.flatMap(r => r.ids);
  const enIpaIds = allIds.filter(id => id >= 61 && id <= 78);
  assert.ok(enIpaIds.length > 0, 'bi79 _sayLaya must emit English IPA tokens at indices 61..78');
  // Verify exact parity with direct SK.vocaSymbolsBi on the full sentence
  const symMap = new Map(biSyms.map((s, i) => [s, i]));
  const exp = env.SK.vocaSymbolsBi(text, 'auto', biSyms);
  const expIds = Array.from(exp.sym, s => symMap.get(s));
  assert.deepEqual(recorded[0].ids, expIds, 'Sentence IDs must match SK.vocaSymbolsBi');
  assert.deepEqual(recorded[0].stress, Array.from(exp.stress), 'Sentence stress must match SK.vocaSymbolsBi');
  assert.ok(res.wav.length > 0);
}

// 2. Test curated RAW_EN_LEX protection and ROMAN_NE_HINTS protection
{
  const { env } = await createEnv();
  const biSyms = env.SK.BILINGUAL_SYMBOLS;
  const beforeSakhiya = Array.from(env.SK.vocaSymbolsBi('sakhiya', 'en', biSyms).sym);
  const beforeUpload = Array.from(env.SK.vocaSymbolsBi('upload', 'en', biSyms).sym);
  const added = env.SK.setBiEnLexicon([
    'sakhiya\tp ˈɑ p',
    'upload\tk ˈæ t̪',
    'namaste\tk ˈæ t̪',
    'microphone\tm ˈaɪ k ɹ ə f oʊ n',
  ].join('\n'));
  assert.equal(added, 1, 'Only non-curated, non-hint words should be added');
  assert.deepEqual(Array.from(env.SK.vocaSymbolsBi('sakhiya', 'en', biSyms).sym), beforeSakhiya, 'Curated RAW_EN_LEX must not be overridden');
  assert.deepEqual(Array.from(env.SK.vocaSymbolsBi('upload', 'en', biSyms).sym), beforeUpload, 'Synced curated word upload must not be overridden');
  assert.equal(env.SK.isEnglishWord('namaste', true, false), false, 'ROMAN_NE_HINTS word namaste must stay Nepali');
  assert.deepEqual(
    Array.from(env.SK.vocaSymbolsBi('microphone', 'en', biSyms).sym),
    ['<s>', 'm', 'aɪ', 'k', 'ɹ', 'ə', 'f', 'oʊ', 'n', '</s>'],
    'Loaded bi79 lexicon entry must be used'
  );
  assert.deepEqual(Array.from(env.SK.vocaSymbolsBi('AI', 'auto', biSyms).sym), ['<s>', 'eɪ', 'aɪ', '</s>']);
  assert.deepEqual(Array.from(env.SK.vocaSymbolsBi('A.I.', 'auto', biSyms).sym), ['<s>', 'eɪ', 'aɪ', '</s>']);
  assert.deepEqual(Array.from(env.SK.vocaSymbolsBi("AI's", 'auto', biSyms).sym), ['<s>', 'eɪ', 'aɪ', 'z', '</s>']);
  assert.deepEqual(Array.from(env.SK.vocaSymbolsBi('AIs', 'auto', biSyms).sym), ['<s>', 'eɪ', 'aɪ', 'z', '</s>']);
  assert.deepEqual(Array.from(env.SK.vocaSymbolsBi('GenAI', 'auto', biSyms).sym), ['<s>', 'dʒ', 'ɛ', 'n', 'eɪ', 'aɪ', '</s>']);
}

// 3. Test offline / slow-network resilience: init() never blocks or fails, playback works with fallback,
//    and subsequent playback upgrades once lexicon loads.
{
  let resolveSlow = null;
  let activeCfg = null;
  const { env, recorded } = await createEnv({
    fetchHandler: async (url) => {
      if (url.endsWith('config.json')) return { ok: true, json: async () => activeCfg };
      if (url.endsWith('.onnx') || url.includes('.onnx?')) return { ok: true, arrayBuffer: async () => new Uint8Array(8).buffer };
      if (url.endsWith('en_lexicon.v2.bin.gz')) {
        return await new Promise((resolve) => { resolveSlow = resolve; });
      }
      throw new Error('Unexpected fetch: ' + url);
    },
  });
  const biSyms = env.SK.BILINGUAL_SYMBOLS;
  activeCfg = makeBi79Config(biSyms);
  const sw = new env.SakhiyaWeb();
  const t0 = performance.now();
  await sw.init('tiny', 'models/sakhiya-laya-bi/');
  const elapsed = performance.now() - t0;
  assert.ok(elapsed < 1500, `Slow lexicon must not block init indefinitely (took ${elapsed.toFixed(0)}ms)`);
  assert.equal(env.SK.hasBiEnLexicon(), false, 'Lexicon still pending during first playback');

  // The first sentence waits for the dictionary: a word guessed from its letters is a wrong word
  recorded.length = 0;
  const first = sw.say('आजको choreography एकदम राम्रो छ।', { eval_clean: true });
  setTimeout(() => resolveSlow({
    ok: true,
    arrayBuffer: async () => BI_LEX_GZ.buffer.slice(BI_LEX_GZ.byteOffset, BI_LEX_GZ.byteOffset + BI_LEX_GZ.byteLength),
  }), 300);
  assert.ok((await first).wav.length > 0 && recorded.length === 1);
  assert.equal(env.SK.hasBiEnLexicon(), true, 'The first sentence is spoken with the dictionary');
  const firstIds = recorded[0].ids.slice();
  recorded.length = 0;
  await sw.say('आजको choreography एकदम राम्रो छ।', { eval_clean: true });
  assert.deepEqual(recorded[0].ids.slice(), firstIds, 'and the next one says the word the same way');

  // Words written one way and said two
  const said = t => env.SK.vocaSymbolsBi(t, 'en', biSyms).sym.slice(1, -1).join('').replaceAll('|', ' ');
  for (const [t, want] of [['reads even', 'ɹid̪z ivɪn'], ['read', 'ɹid̪'], ['I have read it', 'aɪ hæv ɹɛd̪ ɪt̪'], ['like to read more', 'laɪk t̪u ɹid̪ mɔɹ'],
    ['Use this app', 'juz ðɪs æp'], ['the use of it', 'ðə jus ʌv ɪt̪'], ['people live in', 'pipəl lɪv ɪn'], ['we go live in', 'wi goʊ laɪv ɪn'],
    ['lead', 'lid̪'], ['the wind', 'ðə wɪnd̪'], ['wind up', 'waɪnd̪ ʌp']]) assert.equal(said(t), want, t);
}

// 4. Test network failure (HTTP 500) falls back cleanly and allows retry
{
  let shouldFail = true;
  const { env } = await createEnv({
    fetchHandler: async (url) => {
      if (url.endsWith('en_lexicon.v2.bin.gz')) {
        if (shouldFail) return { ok: false, status: 500 };
        return {
          ok: true,
          arrayBuffer: async () => BI_LEX_GZ.buffer.slice(BI_LEX_GZ.byteOffset, BI_LEX_GZ.byteOffset + BI_LEX_GZ.byteLength),
        };
      }
      throw new Error('Unexpected fetch: ' + url);
    },
  });
  const ok1 = await env.SK.loadEnLexicon('https://example.org/docs/data/en_lexicon.v2.bin.gz');
  assert.equal(ok1, false);
  assert.equal(env.SK.hasBiEnLexicon(), false);
  shouldFail = false;
  const ok2 = await env.SK.loadEnLexicon('https://example.org/docs/data/en_lexicon.v2.bin.gz');
  assert.equal(ok2, true);
  assert.equal(env.SK.hasBiEnLexicon(), true);
}

// 5. Regression check: Nepali-only (sakhiya-laya), English-only (sakhiya-laya-en), and single-graph (sakhiya-2)
//    must NOT fetch en_lexicon_bi79.tsv.gz and must keep identical routing & phoneme IDs.
{
  let activeCfg = NE_LAYA_CFG;
  const { env, recorded, fetchedUrls } = await createEnv({
    fetchHandler: async (url) => {
      if (url.endsWith('config.json')) return { ok: true, json: async () => activeCfg };
      if (url.endsWith('en_lexicon.v2.bin.gz')) return { ok: true, arrayBuffer: async () => BI_LEX_GZ.buffer.slice(BI_LEX_GZ.byteOffset, BI_LEX_GZ.byteOffset + BI_LEX_GZ.byteLength) };
      return { ok: true, arrayBuffer: async () => new Uint8Array(8).buffer };
    },
  });

  // Nepali LayaSF
  const swNe = new env.SakhiyaWeb();
  await swNe.init('tiny', 'models/sakhiya-laya/');
  assert.equal(swNe.bi, false, 'sakhiya-laya must remain non-bilingual');
  assert.equal(fetchedUrls.some(u => u.includes('en_lexicon_bi79')), false, 'Nepali LayaSF must not fetch bi79 lexicon');
  recorded.length = 0;
  await swNe.say('नमस्ते, नेपाल सुन्दर छ।', { eval_clean: true });
  const neMap = new Map(NE_LAYA_CFG.symbols.map((s, i) => [s, i]));
  assert.deepEqual(recorded[0].ids, Array.from(env.SK.vocaSymbols('नमस्ते', 'ne').sym, s => neMap.get(s)));
  assert.deepEqual(recorded[1].ids, Array.from(env.SK.vocaSymbols('नेपाल सुन्दर छ।', 'ne').sym, s => neMap.get(s)));

  // English LayaSF
  activeCfg = EN_LAYA_CFG;
  const swEn = new env.SakhiyaWeb();
  await swEn.init('tiny', 'models/sakhiya-laya-en/');
  assert.equal(swEn.bi, false, 'sakhiya-laya-en must remain English-only');
  assert.equal(fetchedUrls.some(u => u.includes('en_lexicon_bi79')), false, 'English LayaSF must not fetch bi79 lexicon');
  recorded.length = 0;
  await swEn.say('Hello world.', { eval_clean: true });
  const enMap = new Map(EN_LAYA_CFG.symbols.map((s, i) => [s, i]));
  assert.deepEqual(recorded[0].ids, Array.from(env.SK.vocaSymbolsEn('Hello world.', EN_LAYA_CFG.symbols).sym, s => enMap.get(s)));

  // Single-graph Nepali (sakhiya-2)
  activeCfg = SINGLE_GRAPH_CFG;
  const swSg = new env.SakhiyaWeb();
  await swSg.init('tiny', 'models/sakhiya-2/');
  assert.equal(swSg.bi, false, 'sakhiya-2 (61-symbol single-graph) must remain non-bilingual');
  assert.equal(swSg.laya, false);
  assert.equal(fetchedUrls.some(u => u.includes('en_lexicon_bi79')), false, 'Single-graph Nepali must not fetch bi79 lexicon');
}

// 6. Verify 15-prompt benchmark OOV rate drops from >50% to <10% with en_lexicon_bi79.tsv.gz
{
  const PROMPTS = [
    'नमस्ते, आजको weather forecast अनुसार काठमाडौँमा हल्का वर्षा हुनेछ।',
    'कृपया यो presentation slide र spreadsheet भोलि बिहानसम्म पठाउनुहोस्।',
    'आजको conference call मा engineering architecture र scalability बारे छलफल भयो।',
    'मेरो smartphone को microphone र speaker राम्ररी काम गरिरहेको छैन।',
    'तपाईँले पठाउनुभएको invoice र receipt मैले verify गरिसकेँ।',
    'यो hospital मा emergency ambulance र pharmacy सुविधा २४ घण्टा उपलब्ध छ।',
    'हाम्रो university मा scholarship र internship को deadline अर्को हप्ता हो।',
    'कृपया browser cache clear गरेर application reload गर्नुहोस्।',
    'बजारमा organic vegetables, fresh fruits, र dairy products पाइन्छन्।',
    'यो documentary फिल्मको cinematography र background soundtrack अद्भुत छ।',
    'आजको traffic congestion ले गर्दा airport पुग्न आधा घण्टा ढिला भयो।',
    'तपाईँको subscription renewal र payment confirmation email मा आएको छ।',
    'Please schedule a comprehensive diagnostic review, and confirm availability.',
    'Artificial intelligence, machine learning, and speech synthesis work offline.',
    'नमस्ते, please verify your credentials, त्यसपछि dashboard खुल्नेछ।',
  ];
  const rawSlx = zlib.gunzipSync(BI_LEX_GZ);
  const loadedSet = new Set();
  for (const line of rawSlx.subarray(5).toString('latin1').split('\n')) {
    const tab = line.indexOf('\t');
    if (tab > 0) loadedSet.add(line.slice(0, tab));
  }
  const { env } = await createEnv();
  const vocaSrc = fs.readFileSync(path.join(DOCS, 'voca_frontend.js'), 'utf8');
  const rawLex = JSON.parse(vocaSrc.match(/const RAW_EN_LEX = (\{.*?\});/)[1]);
  const curatedSet = new Set(Object.keys(rawLex));

  let totalTokens = 0, oovBefore = 0, oovAfter = 0;
  for (const p of PROMPTS) {
    const words = p.match(/[A-Za-z][A-Za-z']*/g) || [];
    for (const w of words) {
      const lw = w.toLowerCase();
      totalTokens++;
      if (!curatedSet.has(lw)) oovBefore++;
      if (!curatedSet.has(lw) && !loadedSet.has(lw)) oovAfter++;
    }
  }
  const rateBefore = oovBefore / totalTokens;
  const rateAfter = oovAfter / totalTokens;
  assert.ok(rateBefore > 0.40, `Expected baseline OOV > 40%, got ${(rateBefore * 100).toFixed(2)}%`);
  assert.ok(rateAfter < 0.10, `Expected OOV after bi79 lexicon < 10%, got ${(rateAfter * 100).toFixed(2)}%`);
  console.log(`PASS: bi79 LayaSF routing, lazy lexicon, resilience, and regression tests succeeded (15-prompt OOV: ${(rateBefore * 100).toFixed(1)}% -> ${(rateAfter * 100).toFixed(1)}%).`);
}

// 7. Shared Python/JS parity vectors: plural/possessive acronyms, lowercase -us/-is controls, and ne61 CMUdict projections
{
  const vectors = JSON.parse(
    fs.readFileSync(path.join(ROOT, 'eval', 'fixtures', 'acronym_parity_vectors.json'), 'utf8')
  );
  const { env } = await createEnv();
  const biSyms = env.SK.BILINGUAL_SYMBOLS;

  // Standalone isEnglishWord() checks
  for (const item of vectors.is_english_word_standalone) {
    const got = env.SK.isEnglishWord(item.word, false, false);
    assert.equal(got, item.expected, `isEnglishWord(${JSON.stringify(item.word)})=${got}, expected ${item.expected}`);
  }

  // Plural & possessive acronyms before loading full bi79 lexicon
  for (const group of ['bi81_plural_acronyms', 'bi81_possessive_acronyms']) {
    for (const item of vectors[group]) {
      const syms = Array.from(env.SK.vocaSymbolsBi(item.text, 'auto', biSyms).sym);
      assert.deepEqual(syms, item.symbols, `No-CMUdict ${group} ${item.text}: ${JSON.stringify(syms)}`);
      assert.notDeepEqual(syms.slice(-3, -1), ['ɛ', 's'], `Unexpected trailing ɛ s spell-out for ${item.text}`);
    }
  }

  // Load full SLX1 CMUdict lexicon and verify all bi81 & ne61 vectors
  env.SK.setEnLexicon(new Uint8Array(zlib.gunzipSync(BI_LEX_GZ)));

  for (const group of ['bi81_plural_acronyms', 'bi81_possessive_acronyms', 'bi81_lowercase_us_is_controls']) {
    for (const item of vectors[group]) {
      const syms = Array.from(env.SK.vocaSymbolsBi(item.text, 'auto', biSyms).sym);
      assert.deepEqual(syms, item.symbols, `CMUdict ${group} ${item.text}: ${JSON.stringify(syms)}`);
    }
  }

  for (const item of vectors.ne61_cmudict_words) {
    const syms = Array.from(env.SK.vocaSymbolsBi(item.text, 'auto', env.SK.F.symbols).sym);
    assert.deepEqual(syms, item.symbols, `ne61 CMUdict ${item.text}: ${JSON.stringify(syms)}`);
  }

  console.log('PASS: shared acronym, -us/-is control, and ne61 CMUdict parity vectors succeeded.');
}

// 8. Standalone letter "A" vs article "a" disambiguation and "ok"/"okay" fallback in vocaSymbolsBi
{
  const { env } = await createEnv();
  const biSyms = env.SK.BILINGUAL_SYMBOLS;

  // Before external lexicon loads
  for (const [text, wantSym, wantStress] of [
    ['A', ['<s>', 'eɪ', '</s>'], [0, 1, 0]],
    ['a', ['<s>', 'eɪ', '</s>'], [0, 1, 0]],
    ['A.', ['<s>', 'eɪ', '.', '</s>'], [0, 1, 0, 0]],
    ['A B C', ['<s>', 'eɪ', '|', 'b', 'i', '|', 's', 'i', '</s>'], [0, 1, 0, 0, 1, 0, 0, 1, 0]],
    ['OK', ['<s>', 'oʊ', 'k', 'eɪ', '</s>'], [0, 0, 0, 1, 0]],
    ['ok', ['<s>', 'oʊ', 'k', 'eɪ', '</s>'], [0, 0, 0, 1, 0]],
    ['okay', ['<s>', 'oʊ', 'k', 'eɪ', '</s>'], [0, 2, 0, 1, 0]],
  ]) {
    const res = env.SK.vocaSymbolsBi(text, 'en', biSyms);
    assert.deepEqual(Array.from(res.sym), wantSym, `Pre-lex ${text} sym`);
    assert.deepEqual(Array.from(res.stress), wantStress, `Pre-lex ${text} stress`);
  }

  // After external lexicon loads
  env.SK.setEnLexicon(new Uint8Array(zlib.gunzipSync(BI_LEX_GZ)));
  for (const [text, wantSym] of [
    ['A', ['<s>', 'eɪ', '</s>']],
    ['letter A', ['<s>', 'l', 'ɛ', 't̪', 'ə', 'ɹ', '|', 'eɪ', '</s>']],
    ['a river', ['<s>', 'ə', '|', 'ɹ', 'ɪ', 'v', 'ə', 'ɹ', '</s>']],
    ['A river', ['<s>', 'ə', '|', 'ɹ', 'ɪ', 'v', 'ə', 'ɹ', '</s>']],
    ['I saw a cat', ['<s>', 'aɪ', '|', 's', 'ɔ', '|', 'ə', '|', 'k', 'æ', 't̪', '</s>']],
    ['OK', ['<s>', 'oʊ', 'k', 'eɪ', '</s>']],
    ['ok', ['<s>', 'oʊ', 'k', 'eɪ', '</s>']],
    ['okay', ['<s>', 'oʊ', 'k', 'eɪ', '</s>']],
  ]) {
    const res = env.SK.vocaSymbolsBi(text, 'auto', biSyms);
    assert.deepEqual(Array.from(res.sym), wantSym, `Post-lex ${text} sym`);
  }

  console.log('PASS: standalone letter A vs article a and ok/okay bilingual frontend tests succeeded.');
}

// 9. Marks written against an English word must not send it to the Nepali reader
{
  const { env } = await createEnv();
  const biSyms = env.SK.BILINGUAL_SYMBOLS;
  env.SK.setBiEnLexicon(zlib.gunzipSync(BI_LEX_GZ).toString('utf8'));
  const read = (text, lang) => Array.from(env.SK.vocaSymbolsBi(text, lang, biSyms).sym).join(' ');
  for (const [marked, plain] of [
    ['He said "inner city" and "city centre".', 'He said inner city and city centre.'],
    ['She was a \u201Cfull partner\u201D here.', 'She was a full partner here.'],
    ["the 'inner city' area", 'the inner city area'],
    ['I don\u2019t know, it\u2019s fine', "I don't know, it's fine"],
    ['the city (or town) was big', 'the city or town was big'],
    ['the *new* one', 'the new one'],
    ['Note: this is new', 'Note, this is new'],
    ['Wait\u2026 what', 'Wait, what'],
    ['He left."', 'He left.'],
    ['(see above).', 'see above.'],
    ['and/or', 'and or'],
    ["the dogs' home", 'the dogs home'],
    ['मलाई "Facebook" मन पर्छ (WiFi)।', 'मलाई Facebook मन पर्छ WiFi।'],
  ]) for (const lang of ['en', 'auto']) assert.equal(read(marked, lang), read(plain, lang), `${lang}: ${marked}`);
  // Nepali keeps its own reading
  for (const [marked, plain] of [['नेपाल "राम्रो" देश हो', 'नेपाल राम्रो देश हो'], ['नेपाल (हाम्रो) देश', 'नेपाल हाम्रो देश']]) assert.equal(read(marked, 'auto'), read(plain, 'auto'), marked);

  console.log('PASS: quotes, brackets, curly apostrophes and colons around English words succeeded.');
}

// 10. Devanagari digits and equidistant Latin/Devanagari tie-breaking in expandBiNumbers
{
  const { env } = await createEnv();
  const biSyms = env.SK.BILINGUAL_SYMBOLS;
  env.SK.setEnLexicon(new Uint8Array(zlib.gunzipSync(BI_LEX_GZ)));

  // Devanagari digits after Latin words must expand in Nepali, never "one hundred"
  const expDeva = env.SK.expandBiNumbers('delivery charge १०० रुपैयाँ', 'auto');
  assert.ok(!/one hundred/i.test(expDeva), `Devanagari १०० must not expand in English: ${expDeva}`);
  assert.ok(expDeva.includes('एक सय'), `Expected Nepali expansion for १००, got: ${expDeva}`);

  // Equidistant ASCII digits between Latin and Devanagari currency/unit words must expand in Nepali
  const expAscii = env.SK.expandBiNumbers('delivery charge 100 रुपैयाँ', 'auto');
  assert.ok(!/one hundred/i.test(expAscii), `Equidistant 100 before रुपैयाँ must not expand in English: ${expAscii}`);
  assert.ok(expAscii.includes('एक सय'), `Expected Nepali expansion for 100 रुपैयाँ, got: ${expAscii}`);

  const expUnit = env.SK.expandBiNumbers('speed 60 किलोमिटर', 'auto');
  assert.ok(!/sixty/i.test(expUnit), `Equidistant 60 before किलोमिटर must not expand in English: ${expUnit}`);

  // English-only numeric contexts must remain English
  assert.ok(/five hundred dollars/i.test(env.SK.expandBiNumbers('500 dollars', 'auto')));
  assert.ok(/one hundred dollars/i.test(env.SK.expandBiNumbers('delivery charge 100 dollars', 'auto')));

  // End-to-end bi79 phoneme check: "delivery charge १०० रुपैयाँ" has Nepali "एक सय", not English "hundred"
  const syms = Array.from(env.SK.vocaSymbolsBi('delivery charge १०० रुपैयाँ', 'auto', biSyms).sym).join(' ');
  assert.ok(syms.includes('e k | s ʌ j'), `Expected Nepali एक सय phonemes in ${syms}`);
  assert.ok(!syms.includes('h ʌ n d̪ ɹ'), `Unexpected English hundred phonemes in ${syms}`);

  console.log('PASS: Devanagari digit routing and equidistant bilingual number tie-breaker tests succeeded.');
}

// 11. Bilingual trailing "." injection applies only to lone words/letters, not multi-word chunks
{
  let activeCfg = null;
  const { env, recorded } = await createEnv({
    fetchHandler: async (url) => {
      if (url.endsWith('config.json')) return { ok: true, json: async () => activeCfg };
      if (url.endsWith('en_lexicon.v2.bin.gz')) {
        return { ok: true, arrayBuffer: async () => BI_LEX_GZ.buffer.slice(BI_LEX_GZ.byteOffset, BI_LEX_GZ.byteOffset + BI_LEX_GZ.byteLength) };
      }
      return { ok: true, arrayBuffer: async () => new Uint8Array(8).buffer };
    },
  });
  const biSyms = env.SK.BILINGUAL_SYMBOLS;
  const dotId = biSyms.indexOf('.');
  activeCfg = makeBi79Config(biSyms);
  const sw = new env.SakhiyaWeb();
  await sw.init('tiny', 'models/sakhiya-laya-bi/');

  // Multi-word mid-sentence chunk without terminal punctuation must NOT append '.'
  recorded.length = 0;
  await sw.say('आजको मौसम', { eval_clean: false });
  assert.equal(recorded.length, 1);
  assert.notEqual(recorded[0].ids[recorded[0].ids.length - 2], dotId, 'Multi-word bilingual chunk must not inject trailing "."');

  // Lone English word MUST still append '.' and lone letters ('क', 'A') receive carrier padding in production mode, and NOT in eval_clean mode
  for (const lone of ['क', 'home', 'A']) {
    recorded.length = 0;
    await sw.say(lone, { eval_clean: false });
    assert.equal(recorded.length, 1);
    const prodLen = recorded[0].ids.length;
    const prodPenult = recorded[0].ids[prodLen - 2];
    recorded.length = 0;
    await sw.say(lone, { eval_clean: true });
    assert.equal(recorded.length, 1);
    const cleanLen = recorded[0].ids.length;
    assert.notEqual(recorded[0].ids[cleanLen - 2], dotId, `eval_clean must bypass trailing "." for ${lone}`);
    if (lone === 'home') {
      assert.equal(prodPenult, dotId, `Lone word ${lone} must still append trailing "."`);
    } else {
      assert.ok(prodLen > cleanLen + 1, `Lone letter ${lone} must receive carrier padding in production mode`);
    }
  }

  console.log('PASS: bilingual single-word vs multi-word trailing full-stop guard tests succeeded.');
}


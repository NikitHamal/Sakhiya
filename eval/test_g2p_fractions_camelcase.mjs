// Regression tests for CamelCase tech terms, English prefix compounds, Nepal domains, and Nepali fractions.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const at = f => fileURLToPath(new URL('../docs/' + f, import.meta.url));
const box = {
  console, TextDecoder, TextEncoder, URL, performance, setTimeout, clearTimeout,
  fetch: async u => ({
    ok: true,
    json: async () => JSON.parse(fs.readFileSync(at(String(u)), 'utf8')),
    text: async () => fs.readFileSync(at(String(u)), 'utf8'),
  }),
};
box.window = box.self = box;
vm.createContext(box);
for (const f of ['g2p.js', 'voca_frontend.js', 'prosody.js']) {
  vm.runInContext(fs.readFileSync(at(f), 'utf8'), box, { filename: f });
}
await box.SK.load('data/frontend.json');
box.SK.setEnLexicon(new Uint8Array(zlib.gunzipSync(fs.readFileSync(at('data/en_lexicon.v2.bin.gz')))));

const { vocaSymbolsBi, normalize, spellSigns, BILINGUAL_SYMBOLS } = box.SK;
const biSyms = t => Array.from(vocaSymbolsBi(t, 'auto', BILINGUAL_SYMBOLS).sym).join(' ');

// 1. CamelCase tech terms and compound prefix splitting
assert.equal(biSyms('Kubernetes'), '<s> k u b ə ɹ n ɛ t̪ i z </s>');
assert.equal(biSyms('PostgreSQL'), '<s> p oʊ s t̪ g ɹ ə ɛ s k j u ɛ l </s>');
assert.equal(biSyms('TypeScript'), '<s> t̪ aɪ p s k ɹ ɪ p t̪ </s>');
assert.equal(biSyms('microservice'), '<s> m aɪ k ɹ oʊ s ɜ ɹ v ɪ s </s>');
assert.equal(biSyms('macOS'), '<s> m æ k oʊ ɛ s </s>');
assert.equal(biSyms('GraphQL'), '<s> g ɹ æ f k j u ɛ l </s>');
assert.equal(biSyms('XMLParser'), '<s> ɛ k s ɛ m ɛ l p ɑ ɹ s ə ɹ </s>');

// Code-switched tech sentence (s_cs7 pattern)
const cs7 = biSyms('हामी Kubernetes र PostgreSQL प्रयोग गरेर TypeScript microservice बनाउँछौं।');
assert.ok(cs7.includes('k u b ə ɹ n ɛ t̪ i z'), 's_cs7 Kubernetes: ' + cs7);
assert.ok(cs7.includes('p oʊ s t̪ g ɹ ə ɛ s k j u ɛ l'), 's_cs7 PostgreSQL: ' + cs7);
assert.ok(cs7.includes('t̪ aɪ p s k ɹ ɪ p t̪'), 's_cs7 TypeScript: ' + cs7);
assert.ok(cs7.includes('m aɪ k ɹ oʊ s ɜ ɹ v ɪ s'), 's_cs7 microservice: ' + cs7);

// Romanized Nepali hints & proper nouns must stay Nepali (non-regression)
assert.equal(biSyms('mero ghar kathmandu ma chha'), '<s> m e r o | gʱ ʌ r | k a ʈʰ m a ɖ ʌ̃ ũ | m ʌ | tsʰ ʌ </s>');
assert.equal(biSyms('Namaste Pokhara'), '<s> n ʌ m ʌ s t̪ e | p o kʰ ʌ r a </s>');

// 2. Nepal second-level domain spelling (.gov.np, .edu.np, .org.np) + .com/.org/.co.uk non-regression
assert.equal(spellSigns('https://moest.gov.np').replace(/\s+/g, ' ').trim(), 'HTTPS colon slash slash moest dot GOV dot NP');
assert.equal(spellSigns('info@tu.edu.np').replace(/\s+/g, ' ').trim(), 'info at tu dot EDU dot NP');
assert.equal(spellSigns('www.npc.org.np').replace(/\s+/g, ' ').trim(), 'WWW dot npc dot ORG dot NP');
assert.equal(spellSigns('example.com').replace(/\s+/g, ' ').trim(), 'example dot com');
assert.equal(spellSigns('first.last@sub.example.co.uk').replace(/\s+/g, ' ').trim(), 'first dot last at sub dot example dot co dot uk');

const cs6 = biSyms('कृपया https://moest.gov.np हेर्नुहोस् वा info@tu.edu.np मा इमेल पठाउनुहोस्।');
assert.ok(cs6.includes('dʒ i oʊ v i | d̪ ɑ t̪ | ɛ n p i'), 's_cs6 gov.np: ' + cs6);
assert.ok(cs6.includes('i d̪ i j u | d̪ ɑ t̪ | ɛ n p i'), 's_cs6 edu.np: ' + cs6);

// 3. Nepali fraction expansion (idioms + small general fractions)
assert.equal(normalize('१/२ भाग', 'ne'), 'आधा भाग');
assert.equal(normalize('1/2', 'ne'), 'आधा');
assert.equal(normalize('१/४', 'ne'), 'एक चौथाइ');
assert.equal(normalize('३/४', 'ne'), 'तीन चौथाइ');
assert.equal(normalize('१/३', 'ne'), 'एक तिहाइ');
assert.equal(normalize('२/३', 'ne'), 'दुई तिहाइ');
assert.equal(normalize('२/५', 'ne'), 'दुई बटा पाँच');
assert.equal(normalize('३/८', 'ne'), 'तीन बटा आठ');

const num2 = biSyms('यो जग्गाको १/२ भाग बिक्री भयो।');
assert.ok(num2.includes('a d̪ʱ a | bʱ a g'), 's_num2 1/2 must pronounce as आधा भाग: ' + num2);
assert.ok(!num2.includes('e k | d̪ u i | bʱ a g'), 's_num2 must not split 1/2 into एक दुई: ' + num2);

// 4. Non-regression: dates, fiscal years, and URL paths must NOT trigger fraction expansion
assert.equal(normalize('आर्थिक वर्ष २०८१/८२', 'ne'), 'आर्थिक वर्ष दुई हजार एकासी बयासी');
assert.equal(normalize('आर्थिक वर्ष २०८१/०८२', 'ne'), 'आर्थिक वर्ष दुई हजार एकासी बयासी');
assert.equal(normalize('२०८१/०५/१२', 'ne'), 'दुई हजार एकासी साल भदौ बाह्र गते');
assert.equal(normalize('2024/05/12', 'ne'), 'दुई हजार चौबिस मे बाह्र');
assert.ok(!normalize('https://moest.gov.np/1/2', 'ne').includes('आधा'), 'URL path /1/2 must not expand to आधा');

console.log('PASS: CamelCase tech terms, Nepal domains, and Nepali fraction G2P regression tests succeeded.');

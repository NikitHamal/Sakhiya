// Signs such as & are read out, and in the language of the words beside them
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const at = f => fileURLToPath(new URL('../docs/' + f, import.meta.url));
const box = { console, TextDecoder, TextEncoder, URL, performance, setTimeout, clearTimeout, fetch: async u => ({ ok: true, json: async () => JSON.parse(fs.readFileSync(at(String(u)), 'utf8')), text: async () => fs.readFileSync(at(String(u)), 'utf8') }) };
box.window = box.self = box;
vm.createContext(box);
for (const f of ['g2p.js', 'voca_frontend.js', 'prosody.js']) vm.runInContext(fs.readFileSync(at(f), 'utf8'), box, { filename: f });
await box.SK.load('data/frontend.json');
const { spellSigns, vocaSymbolsBi, normalizeEn, normalize } = box.SK;
const tidy = (t, nepali) => spellSigns(t, nepali).replace(/\s+/g, ' ').trim();

for (const [text, both, nepali] of [
  ['Salt & pepper', 'Salt and pepper', 'Salt एन्ड pepper'],
  ['Q&A', 'Q and A', 'Q एन्ड A'],
  ['&', 'and', 'र'],
  ['राम & सीता', 'राम र सीता', 'राम र सीता'],
  ['राम&सीता', 'राम र सीता', 'राम र सीता'],
  ['Tom &amp; Jerry', 'Tom and Jerry', 'Tom एन्ड Jerry'],
  ['a+b=c', 'a plus b equals c', 'a प्लस b बराबर c'],
  ['५ + ३', '५ प्लस ३', '५ प्लस ३'],
  ['me@site.com', 'me at site dot com', 'me एट site डट com'],
  ['ME@SITE.COM', 'ME at SITE dot COM', 'ME एट SITE डट COM'],
  ['C++', 'C plus plus', 'C प्लस प्लस'],
  ['C#', 'C sharp', 'C शार्प'],
  ['A+', 'A plus', 'A प्लस'],
  ['A-', 'A minus', 'A माइनस'],
  ['v2.0.1', 'v 2 dot 0 dot 1', 'v 2 डट 0 डट 1'],
  ['https://sakhiya.org/docs/index.html', 'HTTPS colon slash slash sakhiya dot ORG slash docs slash index dot html', 'HTTPS कोलन स्ल्याश स्ल्याश sakhiya डट ORG स्ल्याश docs स्ल्याश index डट html'],
  ['info@sakhiya.org', 'info at sakhiya dot ORG', 'info एट sakhiya डट ORG'],
  ['https://moest.gov.np', 'HTTPS colon slash slash moest dot GOV dot NP', 'HTTPS कोलन स्ल्याश स्ल्याश moest डट GOV डट NP'],
  ['info@tu.edu.np', 'info at tu dot EDU dot NP', 'info एट tu डट EDU डट NP'],
  ['www.npc.org.np', 'WWW dot npc dot ORG dot NP', 'WWW डट npc डट ORG डट NP'],
  ['moest.gov.np', 'moest dot GOV dot NP', 'moest डट GOV डट NP'],
  ['Hello.world test', 'Hello.world test', 'Hello.world test'],
  ['e.g. this. That.', 'e.g. this. That.', 'e.g. this. That.'],
  ['वि.सं. २०८२ डा. राम २०० कि.मि.', 'वि.सं. २०८२ डा. राम २०० कि.मि.', 'वि.सं. २०८२ डा. राम २०० कि.मि.'],
  ['+977', '+977', '+977'],
  ['== heading ==', '== heading ==', '== heading =='],
]) {
  assert.equal(tidy(text), both, text);
  assert.equal(tidy(text, true), nepali, text + ' (Nepali voice)');
}
assert.equal(normalize('A+', 'ne').replace(/\s+/g, ' ').trim(), 'ए प्लस');
assert.equal(normalize('A-', 'ne').replace(/\s+/g, ' ').trim(), 'ए माइनस');
assert.equal(normalize('C++', 'ne').replace(/\s+/g, ' ').trim(), 'सी प्लस प्लस');
assert.equal(normalize('C#', 'ne').replace(/\s+/g, ' ').trim(), 'सी शार्प');
assert.equal(normalize('v2.0.1', 'ne').replace(/\s+/g, ' ').trim(), 'भी दुई डट शून्य डट एक');
const gradeBi = vocaSymbolsBi('A+', 'auto', box.SK.BILINGUAL_SYMBOLS);
assert.equal(gradeBi.sym[1], 'eɪ', 'A+ must pronounce A as stressed eɪ, not schwa ə');
assert.equal(gradeBi.stress[1], 1, 'A+ must stress A');
const artBi = vocaSymbolsBi('That is a plus.', 'auto', box.SK.BILINGUAL_SYMBOLS);
assert.ok(artBi.sym.includes('ə'), 'lowercase article "a plus" must remain unstressed schwa');
const helloBi = vocaSymbolsBi('Hello.world test', 'auto', box.SK.BILINGUAL_SYMBOLS).sym.join(' ');
assert.ok(!helloBi.includes('d̪ ɑ t̪'), 'Hello.world test must not speak "dot"');
const govNpBi = vocaSymbolsBi('https://moest.gov.np', 'auto', box.SK.BILINGUAL_SYMBOLS).sym.join(' ');
assert.ok(govNpBi.includes('dʒ i oʊ v i | d̪ ɑ t̪ | ɛ n p i'), 'moest.gov.np must spell GOV and NP: ' + govNpBi);
const eduNpBi = vocaSymbolsBi('info@tu.edu.np', 'auto', box.SK.BILINGUAL_SYMBOLS).sym.join(' ');
assert.ok(eduNpBi.includes('i d̪ i j u | d̪ ɑ t̪ | ɛ n p i'), 'tu.edu.np must spell EDU and NP: ' + eduNpBi);
const orgNpBi = vocaSymbolsBi('www.npc.org.np', 'auto', box.SK.BILINGUAL_SYMBOLS).sym.join(' ');
assert.ok(orgNpBi.includes('oʊ ɑ ɹ dʒ i | d̪ ɑ t̪ | ɛ n p i'), 'npc.org.np must spell ORG and NP: ' + orgNpBi);
const sounds = t => Array.from(vocaSymbolsBi(t, 'ne').sym).join(' ');
assert.equal(sounds('राम & सीता'), sounds('राम र सीता'));
assert.equal(sounds('Salt & pepper'), sounds('Salt and pepper'));
assert.match(normalizeEn('Salt & pepper'), /Salt and pepper/);
console.log('signs ok');

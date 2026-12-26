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
const { spellSigns, vocaSymbolsBi, normalizeEn } = box.SK;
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
  ['e.g. this. That.', 'e.g. this. That.', 'e.g. this. That.'],
  ['+977', '+977', '+977'],
  ['== heading ==', '== heading ==', '== heading =='],
]) {
  assert.equal(tidy(text), both, text);
  assert.equal(tidy(text, true), nepali, text + ' (Nepali voice)');
}
const sounds = t => Array.from(vocaSymbolsBi(t, 'ne').sym).join(' ');
assert.equal(sounds('राम & सीता'), sounds('राम र सीता'));
assert.equal(sounds('Salt & pepper'), sounds('Salt and pepper'));
assert.match(normalizeEn('Salt & pepper'), /Salt and pepper/);
console.log('signs ok');

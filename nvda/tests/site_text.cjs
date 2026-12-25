// Phonemes the website makes: node site_text.cjs in.json out.json, with in = [nepali words, english words, english words for a nepali voice, nepali in english letters]
const fs = require("fs"), path = require("path"), vm = require("vm"), zlib = require("zlib");
const docs = path.join(__dirname, "../../docs/");
globalThis.window = globalThis.self = globalThis;
globalThis.fetch = async u => { const b = fs.readFileSync(docs + String(u).split("?")[0], "utf8"); return { ok: true, json: async () => JSON.parse(b), text: async () => b }; };
for (const f of ["g2p.js", "voca_frontend.js"]) vm.runInThisContext(fs.readFileSync(docs + f, "utf8") + (f === "g2p.js" ? "\nglobalThis.SK = SK;" : ""), { filename: f });
(async () => {
  await SK.load("data/frontend.json");
  if (SK.loadLinguisticRules) await SK.loadLinguisticRules("data/linguistic-rules.v1.json");
  SK.setEnLexicon(new Uint8Array(zlib.gunzipSync(fs.readFileSync(docs + "data/en_lexicon.v2.bin.gz"))));
  const [ne, en, latin = [], roman = []] = JSON.parse(fs.readFileSync(process.argv[2]));
  const mid = r => r.sym.slice(1, -1).join(" ");
  fs.writeFileSync(process.argv[3], JSON.stringify([ne.map(w => mid(SK.vocaSymbols(w, "ne"))), en.map(w => mid(SK.vocaSymbolsEn(w))), ne.map(w => SK.vocaSymbols(w, "ne").stress.slice(1, -1).join("")),
    latin.map(w => mid(SK.vocaSymbols(SK.englishToDeva(w), "ne")).replace(/[ |]/g, "")), roman.map(w => SK.englishToDeva(w))]));
})();

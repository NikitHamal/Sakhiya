// Dumps the browser bilingual G2P (docs/g2p.js + docs/voca_frontend.js) for the parity sentences -> JSON (compared with sakhiya.voca.frontend.phonemize_bilingual by scripts/v20_parity.py).
const fs = require("fs"), path = require("path"), vm = require("vm");
const D = path.join(__dirname, "..", "docs");
const win = { SK: undefined }; win.window = win; win.self = win; win.document = { addEventListener() {} }; win.console = console; win.fetch = async u => ({ json: async () => JSON.parse(fs.readFileSync(path.join(D, String(u)), "utf8")) });
vm.createContext(win);
for (const f of ["g2p.js", "voca_frontend.js"]) vm.runInContext(fs.readFileSync(path.join(D, f), "utf8"), win, { filename: f });
const SK = win.SK;
(async () => {
await SK.load("data/frontend.json");
const cfg = JSON.parse(fs.readFileSync(path.join(D, "models_sakhiya_bi/config.json"), "utf8"));
const sents = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const out = sents.map(t => { const r = SK.vocaSymbolsBi(t, "auto", cfg.symbols); return { text: t, sym: r.sym, stress: r.stress }; });
process.stdout.write(JSON.stringify(out));
})();

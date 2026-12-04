// Runs the REAL browser code path (docs/tts.js + prosody.js + g2p.js + voca_frontend.js) in Node with onnxruntime-web and writes WAVs.
// (uses onnxruntime-web WASM: the same backend the browser uses)
// usage: NODE_PATH=<dir with onnxruntime-web> node scripts/node_say_test.js <outdir>
const fs = require("fs"), path = require("path"), vm = require("vm");
const D = path.join(__dirname, "..", "docs"), OUT = process.argv[2] || "/tmp/node_out"; fs.mkdirSync(OUT, { recursive: true });
const ort = require("onnxruntime-web");
try { Object.defineProperty(ort.env.wasm, "wasmPaths", { get() { return undefined; }, set() {} }); } catch (e) {}
const _create = ort.InferenceSession.create.bind(ort.InferenceSession);
ort.InferenceSession.create = (p, o) => _create(typeof p === "string" ? new Uint8Array(fs.readFileSync(path.join(D, p))) : p, o);
const win = { ort, console, performance, navigator: { hardwareConcurrency: 1 }, crossOriginIsolated: false };
for (const k of ["Float32Array", "Float64Array", "Int32Array", "Uint32Array", "Uint8Array", "Int16Array", "BigInt64Array"]) win[k] = globalThis[k];   // same-realm typed arrays (ORT checks constructors)
win.window = win; win.self = win; win.document = { addEventListener() {} };
win.fetch = async u => { const p = path.join(D, String(u)); if (!fs.existsSync(p)) return { ok: false, json: async () => ({}) }; return { ok: true, json: async () => JSON.parse(fs.readFileSync(p, "utf8")), arrayBuffer: async () => fs.readFileSync(p).buffer }; };
vm.createContext(win);
for (const f of ["g2p.js", "voca_frontend.js", "prosody.js", "roman.js", "mixed.js", "tts.js"]) { try { vm.runInContext(fs.readFileSync(path.join(D, f), "utf8"), win, { filename: f }); } catch (e) { console.log("load", f, e.message); } }
function wav(f32, sr) { const n = f32.length, b = Buffer.alloc(44 + n * 2); b.write("RIFF", 0); b.writeUInt32LE(36 + n * 2, 4); b.write("WAVEfmt ", 8); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(sr, 24); b.writeUInt32LE(sr * 2, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write("data", 36); b.writeUInt32LE(n * 2, 40); for (let i = 0; i < n; i++) b.writeInt16LE(Math.round(Math.max(-1, Math.min(1, f32[i])) * 32767), 44 + i * 2); return b; }
(async () => {
  await win.SK.load("data/frontend.json");
  const cases = [["models_sakhiya_bi/", 2, "auto", "Good morning, welcome to the evening news. आजको artificial intelligence र cloud computing को बारेमा कुरा गरौं।"], ["models_sakhiya_bi/", 1, "en", "A small model can still sound natural and clear."], ["models_sakhiya_bi/", 2, "ne", "नमस्ते, म सखिया हुँ। म तपाईंको लागि नेपाली बोल्छु।"],
    ["models_sakhiya_nano250/", 2, "ne", "नमस्ते, म सखिया हुँ। नेपालको राजधानी काठमाडौँ हो।"], ["models_sakhiya_femto100/", 2, "ne", "नमस्ते, म सखिया हुँ। नेपालको राजधानी काठमाडौँ हो।"]];
  let bad = 0;
  for (const [dir, spk, lang, text] of cases) {
    const t = new win.SakhiyaWeb();
    win.ort = ort; await t.init("tiny", dir);
    const r = await t.say(text, { lang, spk, rate: 1.12, pitch_shift: -0.02, pitch_scale: 1.12, pause_scale: 1, energy_scale: 1 });
    const sec = r.wav.length / r.sr, rms = Math.sqrt(r.wav.reduce((a, v) => a + v * v, 0) / r.wav.length), nan = r.wav.some(v => !isFinite(v));
    const ok = sec > 0.8 && rms > 0.01 && !nan; if (!ok) bad++;
    console.log(ok ? "OK " : "BAD", dir, "spk", spk, lang, sec.toFixed(2) + "s", "rms", rms.toFixed(3), "rtf", r.rtf.toFixed(3), "bi=" + t.bi);
    fs.writeFileSync(path.join(OUT, dir.replace(/\W/g, "") + "_" + spk + "_" + lang + ".wav"), wav(r.wav, r.sr));
  }
  console.log("NODE_SAY_BAD", bad); process.exit(bad ? 1 : 0);
})().catch(e => { console.log("ERR", e.stack); process.exit(2); });

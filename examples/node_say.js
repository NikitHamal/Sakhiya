// Synthesise Nepali speech from Node with the same code the website runs (docs/tts.js).
//
//   npm i onnxruntime-web@1.20.1
//   node examples/node_say.js [outdir] [model ...]      models: v2b micro-am2 nano femto
//
const fs = require("fs"), path = require("path"), vm = require("vm");
const D = path.join(__dirname, "..", "docs");
const OUT = process.argv[2] || "out";
const MODELS = process.argv.length > 3 ? process.argv.slice(3) : ["v2b", "micro-am2", "nano", "femto"];
const TEXT = "नमस्ते, म सखिया हुँ। नेपालको राजधानी काठमाडौँ हो। आजको मुख्य समाचार सुन्नुहोस्।";

fs.mkdirSync(OUT, { recursive: true });
const ort = require("onnxruntime-web");
try { Object.defineProperty(ort.env.wasm, "wasmPaths", { get() { return undefined; }, set() {} }); } catch (e) {}
const create = ort.InferenceSession.create.bind(ort.InferenceSession);
ort.InferenceSession.create = (p, o) => create(typeof p === "string" ? new Uint8Array(fs.readFileSync(path.join(D, p))) : p, o);

const win = { ort, console, performance, navigator: { hardwareConcurrency: 1 }, crossOriginIsolated: false };
for (const k of ["Float32Array", "Float64Array", "Int32Array", "Uint32Array", "Uint8Array", "Int16Array", "BigInt64Array"]) win[k] = globalThis[k];
win.window = win; win.self = win; win.document = { addEventListener() {} };
win.fetch = async u => {
  const p = path.join(D, String(u));
  if (!fs.existsSync(p)) return { ok: false, json: async () => ({}) };
  return { ok: true, json: async () => JSON.parse(fs.readFileSync(p, "utf8")), arrayBuffer: async () => fs.readFileSync(p).buffer };
};
vm.createContext(win);
for (const f of ["g2p.js", "voca_frontend.js", "prosody.js", "roman.js", "mixed.js", "tts.js"]) vm.runInContext(fs.readFileSync(path.join(D, f), "utf8"), win, { filename: f });

function wav(f32, sr) {
  const n = f32.length, b = Buffer.alloc(44 + n * 2);
  b.write("RIFF", 0); b.writeUInt32LE(36 + n * 2, 4); b.write("WAVEfmt ", 8); b.writeUInt32LE(16, 16);
  b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(sr, 24); b.writeUInt32LE(sr * 2, 28);
  b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write("data", 36); b.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) b.writeInt16LE(Math.round(Math.max(-1, Math.min(1, f32[i])) * 32767), 44 + i * 2);
  return b;
}

(async () => {
  await win.SK.load("data/frontend.json");
  let bad = 0;
  for (const m of MODELS) {
    const t = new win.SakhiyaWeb();
    await t.init("tiny", "models/" + m + "/");
    const t0 = Date.now();
    const r = await t.say(TEXT, { lang: "ne", rate: 1.0 });
    r.rtf = (Date.now() - t0) / 1000 / (r.wav.length / r.sr);
    const sec = r.wav.length / r.sr;
    const rms = Math.sqrt(r.wav.reduce((a, v) => a + v * v, 0) / r.wav.length);
    const ok = sec > 1 && rms > 0.01 && r.wav.every(Number.isFinite);
    if (!ok) bad++;
    console.log(ok ? "ok " : "BAD", m.padEnd(10), sec.toFixed(2) + " s audio", "rms", rms.toFixed(3), "rtf", r.rtf.toFixed(3));
    fs.writeFileSync(path.join(OUT, m + ".wav"), wav(r.wav, r.sr));
  }
  process.exit(bad ? 1 : 0);
})().catch(e => { console.error(e); process.exit(2); });

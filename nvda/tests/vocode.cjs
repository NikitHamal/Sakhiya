// Runs the website's own vocoder on dumped frames: node vocode.cjs config.json frames.json out.f32
const fs = require("fs"), path = require("path");
globalThis.self = globalThis;
eval(fs.readFileSync(path.join(__dirname, "../../docs/laya_sf.js"), "utf8"));
const [cfg, inp, out] = process.argv.slice(2);
const d = JSON.parse(fs.readFileSync(inp)), c = JSON.parse(fs.readFileSync(cfg));
const f = a => a ? Float32Array.from(a) : null;
const w = LayaSF.synthesize(f(d.h), f(d.n), f(d.f0), d.T, d.lead, d.trail, c, 42, f(d.vm), f(d.mvf));
fs.writeFileSync(out, Buffer.from(w.buffer));

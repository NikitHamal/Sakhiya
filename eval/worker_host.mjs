// Runs docs/sakhiya-worker.js, the worker every page uses, inside Node: same scripts, same WebAssembly engine, same files.
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";

const nodeRequire = createRequire(import.meta.url);
const plain = (url) => String(url).replace(/[?#].*$/, "").replace(/^file:\/\//, "");
// The engine's own loader opens its file with the ?v= of the page still on it.
const files = new Proxy(fs, {
  get: (target, key) => typeof target[key] === "function"
    ? (file, ...rest) => target[key](typeof file === "string" ? plain(file) : file, ...rest)
    : target[key],
});

/** `docs` is the folder with sakhiya-worker.js, `modelDir` a folder in docs/models. Gives { info, speak(text, options), normalize(text) }. */
export async function hostWorker(docs, modelDir) {
  const waiting = new Map();
  let last = 0;
  const env = {
    console: { ...console, warn() {} },
    URL, TextDecoder, TextEncoder, performance, setTimeout, clearTimeout, queueMicrotask, Blob, Response,
    DecompressionStream, ReadableStream, WebAssembly, Intl, ArrayBuffer, SharedArrayBuffer,
    Float32Array, Float64Array, Int32Array, Uint32Array, Uint8Array, Uint16Array, Int16Array, BigInt64Array,
    location: { href: `file://${docs}/` }, navigator: { hardwareConcurrency: 1 },
    require: (name) => (name.replace("node:", "") === "fs" ? files : nodeRequire(name)),
    process, __dirname: path.join(docs, "wasm"), __filename: path.join(docs, "wasm", "worker.js"),
    async fetch(url) {
      const file = plain(url);
      return fs.existsSync(file) ? new Response(fs.readFileSync(file)) : new Response("", { status: 404 });
    },
    postMessage(message) {
      if (message.type === "status" || message.type === "roman") return;
      const job = waiting.get(message.id);
      waiting.delete(message.id);
      if (message.type === "error") job.reject(new Error(message.message));
      else job.resolve(message);
    },
    importScripts(...urls) {
      for (const url of urls) {
        vm.runInContext(fs.readFileSync(plain(url), "utf-8"), context, { filename: plain(url) });
      }
    },
  };
  env.window = env.self = env.globalThis = env;
  const context = vm.createContext(env);
  env.importScripts(path.join(docs, "sakhiya-worker.js"));
  const call = (message) => new Promise((resolve, reject) => {
    message.id = ++last;
    waiting.set(message.id, { resolve, reject });
    env.onmessage({ data: message });
  });
  const { info } = await call({ type: "init", base: docs + "/", ort: "", v: "1", modelUrl: path.join(docs, "models", modelDir) + "/" });
  return { info, normalize: (text) => env.SK.normalize(text), speak: (text, opts = {}) => call({ type: "speak", text, opts, group: -1 }) };
}

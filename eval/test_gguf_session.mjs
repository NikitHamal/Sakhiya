#!/usr/bin/env node
/**
 * Regression tests for the hardened GGUF WebAssembly runtime and docs/gguf_session.js:
 *   1. Concurrent multi-session isolation: creating two sessions in the same WASM process
 *      and running distinct inputs leaves session A synthesis bit-identical to a single-session run.
 *   2. dispose() frees the handle and rejects subsequent run() calls.
 *   3. Input length validation: mismatched stress, dur_mult, pitch_add, or energy_add lengths
 *      throw descriptive RangeError before calling _malloc or writing to WASM memory.
 *   4. OOM protection: _malloc returning 0 throws an out-of-memory error without corrupting
 *      WASM heap address 0.
 *   5. Cache busting: ?v=<version> is appended to both sakhiya_voca_wasm.js and locateFile(.wasm).
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");

const GGUF_SESSION_SRC = fs.readFileSync(path.join(DOCS, "gguf_session.js"), "utf-8");
const WASM_JS_SRC = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_voca_wasm.js"), "utf-8");
const WASM_BIN = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_voca_wasm.wasm"));
const MODEL_BYTES = fs.readFileSync(path.join(DOCS, "models", "sakhiya-2", "model.q8_0.gguf"));

function createWasmFactory() {
  return new Function("require", "__dirname", "__filename", WASM_JS_SRC + "\nreturn SakhiyaVocaWasm;")(
    require,
    path.join(DOCS, "wasm"),
    path.join(DOCS, "wasm", "sakhiya_voca_wasm.js")
  );
}

function makeSandbox(extra = {}) {
  const sandbox = {
    window: null,
    self: null,
    globalThis: null,
    console,
    Uint8Array,
    Int32Array,
    Float32Array,
    RangeError,
    Error,
    encodeURIComponent,
    ...extra,
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(GGUF_SESSION_SRC, sandbox, { filename: "gguf_session.js" });
  return sandbox;
}

const SAMPLE_TOKENS = Int32Array.from([4, 12, 18, 25, 9, 31, 14, 22, 7, 19, 11, 28]);
const SAMPLE_TOKENS_B = Int32Array.from([6, 15, 21, 8, 17, 29, 10, 24, 5, 13, 20, 27]);

async function testConcurrentSessionsAndDispose() {
  // Single-session baseline for session A
  const factory1 = createWasmFactory();
  const sb1 = makeSandbox({
    SakhiyaVocaWasm: () => factory1({ wasmBinary: WASM_BIN }),
  });
  const sessAlone = await sb1.SakhiyaGGUF.createSession(MODEL_BYTES);
  const aloneOut = await sessAlone.run({ tokens: SAMPLE_TOKENS });
  assert.ok(aloneOut.audio.data.length > 0, "Expected non-empty baseline audio");
  sessAlone.dispose();

  // Multi-session test: create session A, THEN create session B in the same WASM instance
  const factory2 = createWasmFactory();
  const sb2 = makeSandbox({
    SakhiyaVocaWasm: () => factory2({ wasmBinary: WASM_BIN }),
  });
  const sessA = await sb2.SakhiyaGGUF.createSession(MODEL_BYTES);
  const sessB = await sb2.SakhiyaGGUF.createSession(MODEL_BYTES);
  assert.notEqual(sessA._handle, sessB._handle, "Expected distinct C++ handles");

  const outB = await sessB.run({ tokens: SAMPLE_TOKENS_B });
  assert.ok(outB.audio.data.length > 0, "Expected non-empty session B audio");

  const concurrentOutA = await sessA.run({ tokens: SAMPLE_TOKENS });
  assert.equal(
    concurrentOutA.audio.data.length,
    aloneOut.audio.data.length,
    "Concurrent session A audio length must match isolated run"
  );
  for (let i = 0; i < aloneOut.audio.data.length; i++) {
    assert.equal(
      concurrentOutA.audio.data[i],
      aloneOut.audio.data[i],
      `Concurrent session A sample ${i} diverged from isolated run`
    );
  }

  // Dispose session A; session B must keep working, while sessA.run() must reject
  sessA.dispose();
  assert.equal(sessA.disposed, true, "sessA.disposed must be true after dispose()");
  await assert.rejects(() => sessA.run({ tokens: SAMPLE_TOKENS }), /disposed/i);

  const outBAfterDispose = await sessB.run({ tokens: SAMPLE_TOKENS_B });
  assert.equal(outBAfterDispose.audio.data.length, outB.audio.data.length);
  sessB.dispose();
  assert.equal(sessB.disposed, true);
}

async function testLengthValidationBeforeMalloc() {
  let mallocCalls = 0;
  const mockMod = {
    HEAPU8: new Uint8Array(65536),
    HEAP32: new Int32Array(16384),
    HEAPF32: new Float32Array(16384),
    _malloc(n) { mallocCalls++; return 1024; },
    _free() {},
    _sv_create_from_buffer() { return 1; },
    _sv_get_default_voice() { return 2; },
    _sv_destroy() {},
  };
  const sb = makeSandbox({
    SakhiyaVocaWasm: async () => mockMod,
  });
  const sess = await sb.SakhiyaGGUF.createSession(new Uint8Array([1, 2, 3, 4]));
  mallocCalls = 0;

  for (const field of ["stress", "dur_mult", "pitch_add", "energy_add"]) {
    const feeds = { tokens: new Int32Array([4, 5, 6, 7]) };
    feeds[field] = field === "stress" ? new Int32Array([0, 0]) : new Float32Array([1, 1]);
    await assert.rejects(
      () => sess.run(feeds),
      (err) => err instanceof sb.RangeError && err.message.includes(field),
      `Expected RangeError mentioning "${field}"`
    );
    assert.equal(mallocCalls, 0, `_malloc must not be called when "${field}" length is invalid`);
  }
  sess.dispose();
}

async function testMallocZeroOomHandling() {
  const heapU8 = new Uint8Array(65536);
  const heap32 = new Int32Array(heapU8.buffer);
  const heapF32 = new Float32Array(heapU8.buffer);
  // Write sentinel values at address 0 to ensure OOM never corrupts heap[0]
  heap32[0] = 0x12345678;
  heap32[1] = 0x0badf00d;

  let failAlloc = false;
  let allocCount = 0;
  const freed = [];
  const mockMod = {
    HEAPU8: heapU8,
    HEAP32: heap32,
    HEAPF32: heapF32,
    _malloc(n) {
      allocCount++;
      if (failAlloc && allocCount >= 2) return 0;
      return 1024 + allocCount * 256;
    },
    _free(p) { freed.push(p); },
    _sv_create_from_buffer() { return 1; },
    _sv_get_default_voice() { return 2; },
    _sv_destroy() {},
  };

  const sb = makeSandbox({ SakhiyaVocaWasm: async () => mockMod });
  const sess = await sb.SakhiyaGGUF.createSession(new Uint8Array([1, 2, 3, 4]));

  // Fail on 2nd allocation inside run() — 1st allocation must be freed and address 0 untouched
  allocCount = 0;
  freed.length = 0;
  failAlloc = true;
  await assert.rejects(
    () => sess.run({ tokens: new Int32Array([4, 5, 6, 7]) }),
    /out of memory/i
  );
  assert.equal(heap32[0], 0x12345678, "Heap address 0 must not be corrupted on _malloc failure");
  assert.equal(heap32[1], 0x0badf00d, "Heap address 4 must not be corrupted on _malloc failure");
  assert.equal(freed.length, 1, "Previously allocated buffer must be freed when a later _malloc fails");
  sess.dispose();
}

async function testVersionedWasmLoads() {
  const loadedScripts = [];
  let locatedWasmUrl = null;
  const sb = makeSandbox({
    SAKHIYA_BASE: "https://cdn.example/sakhiya/",
    SAKHIYA_VERSION: "96",
    importScripts(url) {
      loadedScripts.push(url);
      sb.SakhiyaVocaWasm = async (opts) => {
        locatedWasmUrl = opts.locateFile("sakhiya_voca_wasm.wasm");
        return {
          HEAPU8: new Uint8Array(64),
          _malloc: () => 8,
          _free: () => {},
          _sv_create_from_buffer: () => 1,
          _sv_destroy: () => {},
        };
      };
    },
  });

  const sess = await sb.SakhiyaGGUF.createSession(new Uint8Array([1, 2, 3, 4]));
  assert.deepEqual(loadedScripts, ["https://cdn.example/sakhiya/wasm/sakhiya_voca_wasm.js?v=96"]);
  assert.equal(locatedWasmUrl, "https://cdn.example/sakhiya/wasm/sakhiya_voca_wasm.wasm?v=96");
  sess.dispose();
}

await testConcurrentSessionsAndDispose();
await testLengthValidationBeforeMalloc();
await testMallocZeroOomHandling();
await testVersionedWasmLoads();
console.log("PASS: GGUF WASM session handles, dispose, validation, OOM checks, and ?v= versioning tests succeeded.");

// Regression tests for offloaded ZIP packaging in audio-encoder-worker.js,
// slice-by-8 CRC-32, 1 MB chunked Blob retention, worker isolation, and SHA-256 parity.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const source = name => readFileSync(new URL('../docs/' + name, import.meta.url), 'utf8');

// Reference single-byte IEEE 802.3 CRC-32 and baseline buildZipBlob for byte-for-byte parity checks.
const REF_CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  REF_CRC_TABLE[i] = c >>> 0;
}
function refCrc32(bytes) {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = REF_CRC_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

async function baselineBuildZipBlob(entries) {
  const enc = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;
  let centralSize = 0;
  for (const entry of entries) {
    if (!entry || !entry.name) continue;
    const nameBytes = enc.encode(entry.name);
    const raw = entry.data !== undefined ? entry.data : entry.blob;
    let dataBytes;
    if (raw === undefined || raw === null) dataBytes = new Uint8Array(0);
    else if (raw instanceof Uint8Array) dataBytes = raw;
    else if (raw instanceof ArrayBuffer) dataBytes = new Uint8Array(raw);
    else if (typeof raw.arrayBuffer === 'function') dataBytes = new Uint8Array(await raw.arrayBuffer());
    else dataBytes = enc.encode(String(raw));
    const crc = refCrc32(dataBytes);
    const size = dataBytes.byteLength;
    const d = entry.lastModified instanceof Date ? entry.lastModified : new Date(Number(entry.lastModified) || Date.now());
    const year = Math.max(1980, Math.min(2107, d.getFullYear()));
    const dosTime = ((d.getHours() & 0x1f) << 11) | ((d.getMinutes() & 0x3f) << 5) | ((d.getSeconds() >> 1) & 0x1f);
    const dosDate = (((year - 1980) & 0x7f) << 9) | (((d.getMonth() + 1) & 0x0f) << 5) | (d.getDate() & 0x1f);

    const lh = new ArrayBuffer(30 + nameBytes.length);
    const lv = new DataView(lh);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0x0800, true);
    lv.setUint16(8, 0, true);
    lv.setUint16(10, dosTime, true);
    lv.setUint16(12, dosDate, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, size, true);
    lv.setUint32(22, size, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    new Uint8Array(lh, 30).set(nameBytes);

    const ch = new ArrayBuffer(46 + nameBytes.length);
    const cv = new DataView(ch);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, dosTime, true);
    cv.setUint16(14, dosDate, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, size, true);
    cv.setUint32(24, size, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    new Uint8Array(ch, 46).set(nameBytes);

    localParts.push(lh, dataBytes);
    centralParts.push(ch);
    offset += lh.byteLength + size;
    centralSize += ch.byteLength;
  }
  const eocd = new ArrayBuffer(22);
  const ev = new DataView(eocd);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, centralParts.length, true);
  ev.setUint16(10, centralParts.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);
  return new Blob([...localParts, ...centralParts, eocd], { type: 'application/zip' });
}

async function sha256Blob(blob) {
  const buf = Buffer.from(await blob.arrayBuffer());
  return createHash('sha256').update(buf).digest('hex');
}

function loadHistoryModule(extraGlobals = {}) {
  const ctx = vm.createContext({
    console, Date, Math, Number, String, Array, Object, Map, Set, Promise, Error,
    ArrayBuffer, DataView, Uint8Array, Int16Array, Int32Array, Uint32Array, TextEncoder, Blob,
    ...extraGlobals,
  });
  ctx.window = ctx;
  ctx.globalThis = ctx;
  vm.runInContext(source('history.js'), ctx, { filename: 'history.js' });
  return ctx.SakhiyaHistory;
}

function createWorkerEnv(onPostMessage, extraGlobals = {}) {
  const env = vm.createContext({
    console, Date, Math, Number, String, Array, Object, Map, Set, Promise, Error,
    Uint8Array, Int16Array, Int32Array, Float32Array, Uint32Array, DataView, ArrayBuffer, TextEncoder, Blob,
    postMessage: onPostMessage,
    importScripts() {
      env.lamejs = {
        Mp3Encoder: class {
          encodeBuffer() { return new Uint8Array([0xff, 0xfb, 0x90, 0x00]); }
          flush() { return new Uint8Array([0xff, 0xfb, 0x90, 0x00]); }
        },
      };
    },
    ...extraGlobals,
  });
  env.self = env;
  vm.runInContext(source('audio-encoder-worker.js'), env, { filename: 'audio-encoder-worker.js' });
  return env;
}

// 1. Slice-by-8 CRC-32 correctness across edge lengths, subarrays, and multi-MB buffers
{
  const H = loadHistoryModule();
  const workerEnv = createWorkerEnv(() => {});
  const W = workerEnv.SakhiyaAudioEncoder;

  assert.equal(H.crc32(new Uint8Array(0)), 0);
  assert.equal(W.crc32(new Uint8Array(0)), 0);
  const stdVec = new TextEncoder().encode('123456789');
  assert.equal(H.crc32(stdVec), 0xcbf43926);
  assert.equal(W.crc32(stdVec), 0xcbf43926);

  // Every length 1..64 bytes (covers all mod-8 remainder paths)
  for (let len = 1; len <= 64; len++) {
    const buf = new Uint8Array(len);
    for (let i = 0; i < len; i++) buf[i] = ((i * 73 + len * 19) ^ 0xa5) & 0xff;
    const expected = refCrc32(buf);
    assert.equal(H.crc32(buf), expected, `history.js slice-by-8 CRC-32 mismatch for len=${len}`);
    assert.equal(W.crc32(buf), expected, `worker slice-by-8 CRC-32 mismatch for len=${len}`);
  }

  // Unaligned subarray view (byteOffset !== 0)
  const backing = new Uint8Array(100);
  for (let i = 0; i < backing.length; i++) backing[i] = (i * 29 + 7) & 0xff;
  const sub = backing.subarray(3, 82);
  assert.equal(H.crc32(sub), refCrc32(sub), 'history.js CRC-32 must handle unaligned subarray');
  assert.equal(W.crc32(sub), refCrc32(sub), 'worker CRC-32 must handle unaligned subarray');

  // 2.5 MB buffer spanning multiple 1 MB chunks
  const big = new Uint8Array(2.5 * 1024 * 1024);
  for (let i = 0; i < big.length; i += 257) big[i] = (i * 17) & 0xff;
  const expectedBig = refCrc32(big);
  assert.equal(H.crc32(big), expectedBig, 'history.js CRC-32 mismatch on 2.5 MB buffer');
  assert.equal(W.crc32(big), expectedBig, 'worker CRC-32 mismatch on 2.5 MB buffer');
}

// 2. Chunked 1 MB Blob slicing and original Blob retention (no full Uint8Array materialization)
{
  const makeTrackedBlob = (bytes) => {
    const real = new Blob([bytes], { type: 'audio/wav' });
    const sliceCalls = [];
    let fullReadCount = 0;
    const tracked = {
      size: real.size,
      type: real.type,
      slice(start, end) {
        sliceCalls.push([start, end]);
        return real.slice(start, end);
      },
      async arrayBuffer() {
        fullReadCount++;
        return real.arrayBuffer();
      },
      _real: real,
      _sliceCalls: sliceCalls,
      get _fullReadCount() { return fullReadCount; },
    };
    return tracked;
  };

  const payload = new Uint8Array(2.5 * 1024 * 1024);
  for (let i = 0; i < payload.length; i += 509) payload[i] = (i * 13) & 0xff;

  for (const mode of ['history-fallback', 'worker']) {
    const capturedParts = [];
    class RecordingBlob extends Blob {
      constructor(parts, opts) {
        capturedParts.push(parts);
        super(parts.map(p => (p && p._real ? p._real : p)), opts);
      }
    }

    const trackedBlob = makeTrackedBlob(payload);
    const entry = { name: 'big-take.wav', data: trackedBlob, lastModified: Date.UTC(2026, 11, 24, 10, 0, 0) };
    let zipBlob;
    if (mode === 'history-fallback') {
      const H = loadHistoryModule({ Blob: RecordingBlob });
      zipBlob = await H.buildZipBlob([entry]);
    } else {
      const workerEnv = createWorkerEnv(() => {}, { Blob: RecordingBlob });
      zipBlob = await workerEnv.SakhiyaAudioEncoder.buildZipBlob([entry]);
    }

    assert.equal(trackedBlob._fullReadCount, 0, `${mode}: must not read full Blob into memory`);
    assert.deepEqual(
      trackedBlob._sliceCalls,
      [
        [0, 1024 * 1024],
        [1024 * 1024, 2 * 1024 * 1024],
        [2 * 1024 * 1024, 2.5 * 1024 * 1024],
      ],
      `${mode}: must read Blob in 1 MB chunks`
    );
    assert.equal(capturedParts.length, 1);
    assert.ok(
      capturedParts[0].includes(trackedBlob),
      `${mode}: must retain original Blob reference in localParts instead of materialized Uint8Array`
    );
    const expectedHash = await sha256Blob(await baselineBuildZipBlob([{ ...entry, data: trackedBlob._real }]));
    const actualHash = await sha256Blob(zipBlob);
    assert.equal(actualHash, expectedHash, `${mode}: chunked ZIP SHA-256 must match baseline byte for byte`);
  }
}

// 3. End-to-end worker delegation through sakhiya.js + audio-encoder-worker.js,
//    progress updates, concurrent encode+zip isolation, and fallback on worker failure.
{
  const workerMessagesSent = [];
  const workerMessagesReceived = [];
  let workerInstanceCount = 0;

  class BridgedEncoderWorker {
    constructor() {
      workerInstanceCount++;
      this._env = createWorkerEnv(msg => {
        workerMessagesReceived.push(msg);
        queueMicrotask(() => {
          if (this.onmessage) this.onmessage({ data: msg });
        });
      });
    }
    postMessage(msg) {
      workerMessagesSent.push(msg);
      queueMicrotask(() => {
        this._env.onmessage({ data: msg });
      });
    }
    terminate() {}
  }

  const appCtx = vm.createContext({
    console, Date, Math, Number, String, Array, Object, Map, Set, Promise, Error,
    ArrayBuffer, DataView, Uint8Array, Int16Array, Float32Array, Uint32Array,
    TextEncoder, Blob, URL, Worker: BridgedEncoderWorker,
    location: new URL('https://example.org/'), document: {}, setTimeout: queueMicrotask,
  });
  appCtx.window = appCtx;
  appCtx.globalThis = appCtx;
  vm.runInContext(source('sakhiya.js'), appCtx, { filename: 'sakhiya.js' });
  vm.runInContext(source('history.js'), appCtx, { filename: 'history.js' });

  const baseTs = Date.UTC(2026, 11, 24, 9, 5, 7);
  const bigBuf = new Uint8Array(1.5 * 1024 * 1024);
  for (let i = 0; i < bigBuf.length; i += 1021) bigBuf[i] = (i * 7) & 0xff;
  const takeBlob1 = new Blob([bigBuf], { type: 'audio/wav' });
  const takeBlob2 = new Blob([new TextEncoder().encode('second take audio')], { type: 'audio/wav' });
  const entries = [
    { name: 'sakhiya-laya-1.wav', data: takeBlob1, lastModified: baseTs },
    { name: 'सखिया-take-2.wav', data: takeBlob2, lastModified: baseTs + 2000 },
    { name: 'empty.wav', data: new Blob([]), lastModified: baseTs + 4000 },
  ];

  // Run concurrent MP3 encode and ZIP packaging on the shared encoder worker
  const progressEvents = [];
  const pcm16 = new Int16Array(2400);
  const [mp3Res, workerZipBlob] = await Promise.all([
    appCtx.Sakhiya.encodeAudio(pcm16, 24000, 'mp3'),
    appCtx.SakhiyaHistory.buildZipBlob(entries, {
      onProgress: p => progressEvents.push({ completed: p.completed, total: p.total }),
    }),
  ]);

  assert.equal(workerInstanceCount, 1, 'encode and zip must share a single encoder worker instance');
  assert.equal(mp3Res.format, 'mp3', 'concurrent MP3 encode must succeed without colliding with ZIP');
  assert.equal(mp3Res.fallback, false);
  assert.ok(mp3Res.blob.size > 0);
  assert.equal(workerZipBlob.type, 'application/zip');
  assert.deepEqual(progressEvents, [
    { completed: 1, total: 3 },
    { completed: 2, total: 3 },
    { completed: 3, total: 3 },
  ]);

  // Verify original Blob reference was passed to worker without main-thread conversion
  const zipReq = workerMessagesSent.find(m => m.type === 'zip');
  assert.ok(zipReq, 'must send type:"zip" message to audio-encoder-worker.js');
  assert.equal(zipReq.entries[0].data, takeBlob1, 'must pass original Blob reference to worker');
  assert.equal(zipReq.entries[1].data, takeBlob2, 'must pass original Blob reference to worker');

  // Byte-for-byte SHA-256 parity across baseline, worker, and local fallback
  const [baselineHash, workerHash, fallbackHash] = await Promise.all([
    sha256Blob(await baselineBuildZipBlob(entries)),
    sha256Blob(workerZipBlob),
    sha256Blob(await appCtx.SakhiyaHistory.buildZipBlob(entries, { useWorker: false })),
  ]);
  assert.equal(workerHash, baselineHash, 'worker ZIP SHA-256 must match baseline byte for byte');
  assert.equal(fallbackHash, baselineHash, 'fallback ZIP SHA-256 must match baseline byte for byte');

  // Worker failure falls back cleanly to local chunked ZIP builder
  const failingCtx = vm.createContext({
    console, Date, Math, Number, String, Array, Object, Map, Set, Promise, Error,
    ArrayBuffer, DataView, Uint8Array, Int16Array, Uint32Array, TextEncoder, Blob, URL,
    Worker: class FailingWorker {
      postMessage() { throw new Error('Simulated worker failure'); }
      terminate() {}
    },
    location: new URL('https://example.org/'), document: {}, setTimeout: queueMicrotask,
  });
  failingCtx.window = failingCtx;
  failingCtx.globalThis = failingCtx;
  vm.runInContext(source('sakhiya.js'), failingCtx, { filename: 'sakhiya.js' });
  vm.runInContext(source('history.js'), failingCtx, { filename: 'history.js' });

  const recoveredZip = await failingCtx.SakhiyaHistory.buildZipBlob(entries);
  assert.equal(await sha256Blob(recoveredZip), baselineHash, 'worker failure must fall back to byte-identical local ZIP');
}

// 4. Studio downloadHistoryZip progress and historyGen cancellation contract check
{
  const studioJs = source('studio.js');
  assert.match(
    studioJs,
    /H\.buildZipBlob\(entries,\s*\{\s*onProgress:/,
    'docs/studio.js must pass onProgress callback to H.buildZipBlob'
  );
  assert.match(
    studioJs,
    /onProgress:\s*progress\s*=>\s*\{\s*if\s*\(gen\s*!==\s*historyGen\)\s*return;/,
    'docs/studio.js must guard ZIP progress updates with gen !== historyGen'
  );
}

// 5. 25-take (50 MB) performance and SHA-256 regression check
{
  const H = loadHistoryModule();
  const takes = [];
  const baseTs = Date.UTC(2026, 11, 24, 9, 5, 0);
  for (let i = 0; i < 25; i++) {
    const buf = new Uint8Array(2 * 1024 * 1024);
    for (let j = 0; j < buf.length; j += 4096) buf[j] = (i * 31 + (j >>> 12)) & 0xff;
    takes.push({
      name: `take-${String(i + 1).padStart(2, '0')}.wav`,
      data: new Blob([buf], { type: 'audio/wav' }),
      lastModified: baseTs + i * 1000,
    });
  }

  // Warm up JIT for both baseline and slice-by-8 implementations before timing
  const warmTake = [{ name: 'warm.wav', data: new Blob([new Uint8Array(64 * 1024)]), lastModified: baseTs }];
  await baselineBuildZipBlob(warmTake);
  await H.buildZipBlob(warmTake);

  const tBase0 = performance.now();
  const baseZip = await baselineBuildZipBlob(takes);
  const baseMs = performance.now() - tBase0;

  const tNew0 = performance.now();
  const newZip = await H.buildZipBlob(takes);
  const newMs = performance.now() - tNew0;

  const [baseHash, newHash] = await Promise.all([sha256Blob(baseZip), sha256Blob(newZip)]);
  assert.equal(newHash, baseHash, '50 MB 25-take ZIP SHA-256 must match baseline byte for byte');
  const speedup = baseMs / Math.max(1, newMs);
  assert.ok(speedup >= 1.5, `Expected chunked slice-by-8 ZIP to be >= 1.5x faster than baseline (got ${speedup.toFixed(2)}x: ${baseMs.toFixed(1)}ms -> ${newMs.toFixed(1)}ms)`);
  console.log(`PASS: 25-take (50 MB) ZIP parity & speedup verified (${baseMs.toFixed(1)}ms -> ${newMs.toFixed(1)}ms, ${speedup.toFixed(2)}x, sha256=${newHash.slice(0, 12)})`);
}

console.log('PASS: ZIP worker offloading, slice-by-8 CRC-32, chunked Blob retention, isolation, and SHA-256 parity tests succeeded.');

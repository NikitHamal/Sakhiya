// Unit and contract tests for Studio IndexedDB history store, eviction, fallback, and WAV filenames.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const source = name => readFileSync(new URL('../docs/' + name, import.meta.url), 'utf8');

function loadHistoryModule() {
  const ctx = vm.createContext({
    console,
    Date,
    Math,
    Number,
    String,
    Array,
    Object,
    Map,
    Set,
    Promise,
    Error,
    ArrayBuffer,
    DataView,
    Uint8Array,
    Int16Array,
    Uint32Array,
    TextEncoder,
    Blob: typeof Blob !== 'undefined' ? Blob : class { constructor(parts) { this.size = parts.reduce((n, p) => n + p.length, 0); } },
  });
  ctx.window = ctx;
  ctx.globalThis = ctx;
  vm.runInContext(source('history.js'), ctx, { filename: 'history.js' });
  return ctx.SakhiyaHistory;
}

// Minimal async IndexedDB mock supporting open, createObjectStore, transaction(readonly/readwrite), getAll, put, delete, clear.
function createMockIndexedDB({ failOpen = false, quotaFail = false, quotaFailCount = 0 } = {}) {
  const databases = new Map();
  let remainingQuotaFails = quotaFailCount;

  function makeReq(executor) {
    const req = { result: undefined, error: null, onsuccess: null, onerror: null, onupgradeneeded: null, onblocked: null };
    queueMicrotask(() => executor(req));
    return req;
  }

  return {
    _databases: databases,
    open(name) {
      return makeReq(req => {
        if (failOpen) {
          req.error = Object.assign(new Error('SecurityError: IDB blocked'), { name: 'SecurityError' });
          if (req.onerror) req.onerror();
          return;
        }
        let storeMap = databases.get(name);
        const isNew = !storeMap;
        if (isNew) {
          storeMap = new Map();
          databases.set(name, storeMap);
        }
        const db = {
          objectStoreNames: {
            contains: s => storeMap.has(s),
          },
          createObjectStore(s) {
            if (!storeMap.has(s)) storeMap.set(s, new Map());
            return { createIndex() {} };
          },
          close() {},
          transaction(storeName) {
            const table = storeMap.get(storeName);
            const ops = [];
            let aborted = false;
            const tx = {
              error: null,
              oncomplete: null,
              onerror: null,
              onabort: null,
              objectStore() {
                return {
                  getAll() {
                    return makeReq(r => {
                      r.result = [...table.values()];
                      if (r.onsuccess) r.onsuccess();
                    });
                  },
                  put(val) {
                    ops.push({ type: 'put', val });
                  },
                  delete(id) {
                    ops.push({ type: 'delete', id });
                  },
                  clear() {
                    ops.push({ type: 'clear' });
                  },
                };
              },
            };
            queueMicrotask(() => {
              if (aborted) return;
              const hasPut = ops.some(o => o.type === 'put');
              if (hasPut && (quotaFail || remainingQuotaFails > 0)) {
                if (remainingQuotaFails > 0) remainingQuotaFails--;
                tx.error = Object.assign(new Error('Quota exceeded'), { name: 'QuotaExceededError' });
                if (tx.onerror) tx.onerror();
                return;
              }
              for (const op of ops) {
                if (op.type === 'clear') table.clear();
                else if (op.type === 'delete') table.delete(op.id);
                else if (op.type === 'put') table.set(op.val.id, op.val);
              }
              if (tx.oncomplete) tx.oncomplete();
            });
            return tx;
          },
        };
        req.result = db;
        if (isNew && req.onupgradeneeded) req.onupgradeneeded();
        if (req.onsuccess) req.onsuccess();
      });
    },
  };
}

const H = loadHistoryModule();

// 1. Filename, snippet, and byte formatting tests
{
  const d = new Date(2026, 11, 24, 9, 5, 7); // 2026-12-24 09:05:07 local
  assert.equal(H.makeFilename('sakhiya-laya', d), 'sakhiya-laya-20261224-090507.wav');
  assert.equal(H.makeFilename('sakhiya-laya-en', d), 'sakhiya-laya-en-20261224-090507.wav');
  assert.equal(H.makeFilename('sakhiya-2-lite', d), 'sakhiya-2-lite-20261224-090507.wav');
  assert.equal(H.makeFilename('v2b', d), 'sakhiya-v2b-20261224-090507.wav');
  assert.equal(H.makeFilename('', d), 'sakhiya-voice-20261224-090507.wav');
  assert.equal(H.makeFilename('sakhiya-laya', d, 'mp3'), 'sakhiya-laya-20261224-090507.mp3');
  assert.equal(H.makeFilename('sakhiya-laya', d, '.Opus'), 'sakhiya-laya-20261224-090507.opus');
  assert.equal(H.makeFilename('history', d, 'zip'), 'sakhiya-history-20261224-090507.zip');
  assert.equal(H.makeFilename('sakhiya-laya', d, ''), 'sakhiya-laya-20261224-090507.wav');
  assert.equal(H.makeSnippet('  नमस्ते   सखिया  ', 40), 'नमस्ते सखिया');
  assert.equal(H.makeSnippet('a'.repeat(20), 10), 'a'.repeat(9) + '…');
  assert.equal(H.formatBytes(0), '0 B');
  assert.equal(H.formatBytes(2048), '2 KB');
  assert.equal(H.formatBytes(1572864), '1.5 MB');
  assert.equal(H.MAX_TAKES, 25);
  assert.equal(H.MAX_BYTES, 50 * 1024 * 1024);
}

// 2. IndexedDB persistence, reverse chronological ordering, reload persistence, delete, and clear
{
  const mockIdb = createMockIndexedDB();
  const store1 = H.createStore({ indexedDB: mockIdb, dbName: 'test-persist' });
  const initInfo = await store1.init();
  assert.equal(initInfo.mode, 'idb');
  assert.equal(initInfo.fallbackReason, null);

  const blob1 = new Blob([new Uint8Array(1000)], { type: 'audio/wav' });
  const blob2 = new Blob([new Uint8Array(2000)], { type: 'audio/wav' });

  const r1 = await store1.add({
    id: 'take-1',
    blob: blob1,
    text: 'First take',
    modelId: 'sakhiya-laya',
    modelLabel: 'Sakhiya Laya',
    settings: { speed: 1.0, pause: 1.0 },
    duration: 1.5,
    createdAt: 1000,
  });
  assert.equal(r1.items.length, 1);
  assert.equal(r1.totalBytes, 1000);

  const r2 = await store1.add({
    id: 'take-2',
    blob: blob2,
    text: 'Second take',
    modelId: 'sakhiya-laya-en',
    modelLabel: 'Sakhiya Laya EN',
    settings: { speed: 1.2, pause: 0.8 },
    duration: 2.5,
    createdAt: 2000,
  });
  assert.equal(r2.items.length, 2);
  assert.equal(r2.items[0].id, 'take-2', 'Newest take must be first');
  assert.equal(r2.items[1].id, 'take-1');
  assert.equal(r2.totalBytes, 3000);

  // Simulate page reload with a brand new store instance reading the same IndexedDB
  const store2 = H.createStore({ indexedDB: mockIdb, dbName: 'test-persist' });
  const reloaded = await store2.list();
  assert.equal(reloaded.length, 2);
  assert.equal(reloaded[0].id, 'take-2');
  assert.equal(reloaded[0].text, 'Second take');
  assert.equal(reloaded[0].settings.speed, 1.2);
  assert.match(reloaded[0].filename, /^sakhiya-laya-en-\d{8}-\d{6}\.wav$/);

  // Delete single item
  const afterDel = await store2.remove('take-2');
  assert.equal(afterDel.items.length, 1);
  assert.equal(afterDel.items[0].id, 'take-1');
  assert.equal(afterDel.totalBytes, 1000);

  // Clear history
  const afterClear = await store2.clear();
  assert.equal(afterClear.items.length, 0);
  assert.equal(afterClear.totalBytes, 0);
  assert.equal((await store2.list()).length, 0);
}

// 3. Oldest-first eviction by take count and by total byte cap
{
  const mockIdb = createMockIndexedDB();
  const countStore = H.createStore({ indexedDB: mockIdb, dbName: 'test-evict-count', maxTakes: 3, maxBytes: 10_000_000 });
  for (let i = 1; i <= 4; i++) {
    const res = await countStore.add({
      id: `t-${i}`,
      blob: new Blob([new Uint8Array(100)], { type: 'audio/wav' }),
      text: `Take ${i}`,
      modelId: 'sakhiya-laya',
      modelLabel: 'Sakhiya Laya',
      duration: 1,
      createdAt: i * 1000,
    });
    if (i === 4) {
      assert.deepEqual(Array.from(res.evictedIds), ['t-1']);
      assert.deepEqual(Array.from(res.items.map(x => x.id)), ['t-4', 't-3', 't-2']);
    }
  }

  const byteStore = H.createStore({ indexedDB: mockIdb, dbName: 'test-evict-bytes', maxTakes: 25, maxBytes: 2500 });
  await byteStore.add({ id: 'b-1', blob: new Blob([new Uint8Array(1000)]), text: '1', createdAt: 1000 });
  await byteStore.add({ id: 'b-2', blob: new Blob([new Uint8Array(1000)]), text: '2', createdAt: 2000 });
  const res = await byteStore.add({ id: 'b-3', blob: new Blob([new Uint8Array(1000)]), text: '3', createdAt: 3000 });
  assert.deepEqual(Array.from(res.evictedIds), ['b-1']);
  assert.deepEqual(Array.from(res.items.map(x => x.id)), ['b-3', 'b-2']);
  assert.equal(res.totalBytes, 2000);
}

// 4. Fallback to in-memory session storage when IndexedDB is unavailable or blocked
{
  const nullStore = H.createStore({ indexedDB: null });
  const info = await nullStore.init();
  assert.equal(info.mode, 'memory');
  assert.ok(info.fallbackReason);
  const res = await nullStore.add({ id: 'm-1', blob: new Blob([new Uint8Array(512)]), text: 'Session only', createdAt: 1000 });
  assert.equal(res.mode, 'memory');
  assert.equal(res.items.length, 1);
  assert.equal((await nullStore.list()).length, 1);

  const blockedStore = H.createStore({ indexedDB: createMockIndexedDB({ failOpen: true }) });
  const bInfo = await blockedStore.init();
  assert.equal(bInfo.mode, 'memory');
  assert.ok(bInfo.fallbackReason);
  const bRes = await blockedStore.add({ id: 'b-1', blob: new Blob([new Uint8Array(256)]), text: 'Blocked IDB', createdAt: 1000 });
  assert.equal(bRes.items.length, 1);

  const quotaStore = H.createStore({ indexedDB: createMockIndexedDB({ quotaFail: true }) });
  const qRes = await quotaStore.add({ id: 'q-1', blob: new Blob([new Uint8Array(256)]), text: 'Quota hit', createdAt: 1000 });
  assert.equal(qRes.mode, 'memory');
  assert.ok(qRes.fallbackReason);
  assert.equal(qRes.items.length, 1);
}

// 5. WAV PCM16 parser tests (valid, extra/padded chunks, and malformed inputs)
{
  function makeWavBytes(samples, { sampleRate = 22050, audioFormat = 1, channels = 1, bitsPerSample = 16, extraChunk = null } = {}) {
    const dataSize = samples.length * 2;
    const extraBytes = extraChunk ? (8 + extraChunk.data.length + (extraChunk.data.length & 1)) : 0;
    const totalLen = 12 + 24 + extraBytes + 8 + dataSize;
    const buf = new ArrayBuffer(totalLen);
    const view = new DataView(buf);
    const u8 = new Uint8Array(buf);
    const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) u8[off + i] = s.charCodeAt(i); };

    writeStr(0, 'RIFF');
    view.setUint32(4, totalLen - 8, true);
    writeStr(8, 'WAVE');
    let off = 12;

    writeStr(off, 'fmt ');
    view.setUint32(off + 4, 16, true);
    view.setUint16(off + 8, audioFormat, true);
    view.setUint16(off + 10, channels, true);
    view.setUint32(off + 12, sampleRate, true);
    view.setUint32(off + 16, sampleRate * channels * (bitsPerSample / 8), true);
    view.setUint16(off + 20, channels * (bitsPerSample / 8), true);
    view.setUint16(off + 22, bitsPerSample, true);
    off += 24;

    if (extraChunk) {
      writeStr(off, extraChunk.id);
      view.setUint32(off + 4, extraChunk.data.length, true);
      u8.set(extraChunk.data, off + 8);
      off += 8 + extraChunk.data.length + (extraChunk.data.length & 1);
    }

    writeStr(off, 'data');
    view.setUint32(off + 4, dataSize, true);
    off += 8;
    for (let i = 0; i < samples.length; i++) {
      view.setInt16(off + i * 2, samples[i], true);
    }
    return u8;
  }

  const samples = [0, 1234, -5678, 32767, -32768, 42];
  const validWav = new Blob([makeWavBytes(samples, { sampleRate: 24000 })], { type: 'audio/wav' });
  const parsed = await H.parseWavPcm16(validWav);
  assert.equal(parsed.sampleRate, 24000);
  assert.deepEqual(Array.from(parsed.pcm16), samples);

  // Odd-sized JUNK chunk before data chunk must respect RIFF word-alignment padding.
  const paddedWav = new Blob([
    makeWavBytes(samples, { sampleRate: 22050, extraChunk: { id: 'JUNK', data: new Uint8Array([1, 2, 3]) } })
  ], { type: 'audio/wav' });
  const parsedPadded = await H.parseWavPcm16(paddedWav);
  assert.equal(parsedPadded.sampleRate, 22050);
  assert.deepEqual(Array.from(parsedPadded.pcm16), samples);

  // Malformed inputs must reject cleanly.
  await assert.rejects(() => H.parseWavPcm16(new Blob([new Uint8Array(10)])), /too short/i);
  const badHeader = makeWavBytes(samples);
  badHeader[0] = 0x58; // 'X'IFF
  await assert.rejects(() => H.parseWavPcm16(new Blob([badHeader])), /RIFF\/WAVE/i);
  await assert.rejects(() => H.parseWavPcm16(new Blob([makeWavBytes(samples, { audioFormat: 3 })])), /format/i);
  await assert.rejects(() => H.parseWavPcm16(new Blob([makeWavBytes(samples, { channels: 2 })])), /channel/i);
  await assert.rejects(() => H.parseWavPcm16(new Blob([makeWavBytes(samples, { bitsPerSample: 8 })])), /bit depth/i);
  const truncated = makeWavBytes(samples).slice(0, 48);
  await assert.rejects(() => H.parseWavPcm16(new Blob([truncated])), /truncated/i);
}

// 6. PKZIP STORE archive builder and CRC-32 tests
{
  const enc = new TextEncoder();
  const dec = new TextDecoder();
  assert.equal(H.crc32(enc.encode('123456789')), 0xcbf43926, 'CRC-32 must match IEEE 802.3 standard vector');

  const payload1 = enc.encode('hello wav payload');
  const payload2 = new Uint8Array([0xff, 0xfb, 0x90, 0x00, 1, 2, 3, 4]);
  const zipBlob = await H.buildZipBlob([
    { name: 'sakhiya-laya-20261224-090507.wav', data: new Blob([payload1], { type: 'audio/wav' }), lastModified: Date.UTC(2026, 11, 24, 9, 5, 7) },
    { name: 'सखिया-take-2.mp3', data: payload2, lastModified: Date.UTC(2026, 11, 24, 9, 6, 0) },
  ]);
  assert.equal(zipBlob.type, 'application/zip');

  const zipBytes = new Uint8Array(await zipBlob.arrayBuffer());
  const dv = new DataView(zipBytes.buffer, zipBytes.byteOffset, zipBytes.byteLength);

  // Locate and verify EOCD (22 bytes at end with no comment).
  const eocdOff = zipBytes.byteLength - 22;
  assert.equal(dv.getUint32(eocdOff, true), 0x06054b50, 'EOCD signature must match');
  assert.equal(dv.getUint16(eocdOff + 8, true), 2, 'Disk entry count must be 2');
  assert.equal(dv.getUint16(eocdOff + 10, true), 2, 'Total entry count must be 2');
  const cdSize = dv.getUint32(eocdOff + 12, true);
  const cdOff = dv.getUint32(eocdOff + 16, true);
  assert.equal(cdOff + cdSize, eocdOff, 'Central directory must end right at EOCD');

  // Walk central directory and verify corresponding local headers and payloads.
  const expected = [
    { name: 'sakhiya-laya-20261224-090507.wav', bytes: payload1 },
    { name: 'सखिया-take-2.mp3', bytes: payload2 },
  ];
  let cursor = cdOff;
  for (const exp of expected) {
    assert.equal(dv.getUint32(cursor, true), 0x02014b50, 'Central directory signature must match');
    assert.equal(dv.getUint16(cursor + 8, true), 0x0800, 'UTF-8 flag bit 11 must be set');
    assert.equal(dv.getUint16(cursor + 10, true), 0, 'Compression method must be STORE (0)');
    const expCrc = H.crc32(exp.bytes);
    assert.equal(dv.getUint32(cursor + 16, true), expCrc, 'Central directory CRC-32 must match');
    assert.equal(dv.getUint32(cursor + 20, true), exp.bytes.length, 'Compressed size must match');
    assert.equal(dv.getUint32(cursor + 24, true), exp.bytes.length, 'Uncompressed size must match');
    const nameLen = dv.getUint16(cursor + 28, true);
    const localOff = dv.getUint32(cursor + 42, true);
    const cdName = dec.decode(zipBytes.subarray(cursor + 46, cursor + 46 + nameLen));
    assert.equal(cdName, exp.name);
    cursor += 46 + nameLen;

    // Verify local file header at localOff.
    assert.equal(dv.getUint32(localOff, true), 0x04034b50, 'Local file header signature must match');
    assert.equal(dv.getUint16(localOff + 6, true), 0x0800, 'Local UTF-8 flag must be set');
    assert.equal(dv.getUint16(localOff + 8, true), 0, 'Local compression method must be STORE (0)');
    assert.equal(dv.getUint32(localOff + 14, true), expCrc, 'Local CRC-32 must match');
    const localNameLen = dv.getUint16(localOff + 26, true);
    const localName = dec.decode(zipBytes.subarray(localOff + 30, localOff + 30 + localNameLen));
    assert.equal(localName, exp.name);
    const dataStart = localOff + 30 + localNameLen;
    const actualData = zipBytes.subarray(dataStart, dataStart + exp.bytes.length);
    assert.deepEqual(Array.from(actualData), Array.from(exp.bytes));
  }
  assert.equal(cursor, eocdOff);

  // Empty ZIP archive is still a valid 22-byte EOCD record.
  const emptyZip = await H.buildZipBlob([]);
  assert.equal(emptyZip.size, 22);
}

// 6b. Client-side search and voice filter helpers (filterTakes & listVoices)
{
  const takes = [
    {
      id: 't1',
      text: 'नमस्ते नेपाल! आजको मौसम राम्रो छ।',
      snippet: 'नमस्ते नेपाल! आजको मौसम…',
      modelId: 'sakhiya-laya',
      modelLabel: 'Sakhiya Laya',
      createdAt: 3000,
    },
    {
      id: 't2',
      text: 'Welcome to Sakhiya Studio on-device speech synthesis.',
      snippet: 'Welcome to Sakhiya Studio…',
      modelId: 'sakhiya-laya-en',
      modelLabel: 'Sakhiya Laya EN',
      createdAt: 2000,
    },
    {
      id: 't3',
      text: 'काठमाडौं उपत्यकामा सखिया आवाज परीक्षण।',
      snippet: '',
      modelId: 'sakhiya-laya',
      modelLabel: 'Sakhiya Laya',
      createdAt: 1500,
    },
    {
      id: 't4',
      text: undefined,
      snippet: null,
      modelId: 'micro-am2',
      modelLabel: 'Sakhiya Lite',
      createdAt: 1000,
    },
  ];

  // listVoices returns unique { modelId, modelLabel } entries
  const voices = H.listVoices(takes);
  assert.deepEqual(
    Array.from(voices, v => ({ modelId: v.modelId, modelLabel: v.modelLabel })),
    [
      { modelId: 'sakhiya-laya', modelLabel: 'Sakhiya Laya' },
      { modelId: 'sakhiya-laya-en', modelLabel: 'Sakhiya Laya EN' },
      { modelId: 'micro-am2', modelLabel: 'Sakhiya Lite' },
    ]
  );
  assert.deepEqual(Array.from(H.listVoices([])), []);
  assert.deepEqual(Array.from(H.listVoices(null)), []);
  assert.deepEqual(
    Array.from(H.listVoices([{ modelId: '', modelLabel: 'Ignored' }, { modelId: 'v2b' }]), v => ({
      modelId: v.modelId,
      modelLabel: v.modelLabel,
    })),
    [{ modelId: 'v2b', modelLabel: 'v2b' }]
  );

  // Empty / whitespace queries and default criteria return all items
  assert.equal(H.filterTakes(takes).length, 4);
  assert.equal(H.filterTakes(takes, { query: '   ', modelId: 'all' }).length, 4);
  assert.equal(H.filterTakes(takes, null).length, 4);
  assert.deepEqual(Array.from(H.filterTakes(null, { query: 'test' })), []);

  // Case-insensitive English text query
  assert.deepEqual(
    Array.from(H.filterTakes(takes, { query: '  STUDIO  ' }), t => t.id),
    ['t2']
  );

  // Devanagari Unicode text query (including take with empty snippet)
  assert.deepEqual(
    Array.from(H.filterTakes(takes, { query: 'नमस्ते' }), t => t.id),
    ['t1']
  );
  assert.deepEqual(
    Array.from(H.filterTakes(takes, { query: 'सखिया' }), t => t.id),
    ['t3']
  );

  // Query matches modelLabel and modelId too (handles missing text/snippet without throwing)
  assert.deepEqual(
    Array.from(H.filterTakes(takes, { query: 'micro-am2' }), t => t.id),
    ['t4']
  );
  assert.deepEqual(
    Array.from(H.filterTakes(takes, { query: 'sakhiya lite' }), t => t.id),
    ['t4']
  );

  // Voice filter alone
  assert.deepEqual(
    Array.from(H.filterTakes(takes, { modelId: 'sakhiya-laya' }), t => t.id),
    ['t1', 't3']
  );
  assert.deepEqual(
    Array.from(H.filterTakes(takes, { modelId: 'sakhiya-laya-en' }), t => t.id),
    ['t2']
  );

  // Combined text query and voice filter
  assert.deepEqual(
    Array.from(H.filterTakes(takes, { query: 'मौसम', modelId: 'sakhiya-laya' }), t => t.id),
    ['t1']
  );
  assert.deepEqual(
    Array.from(H.filterTakes(takes, { query: 'मौसम', modelId: 'sakhiya-laya-en' }), t => t.id),
    []
  );

  // Zero-match query
  assert.deepEqual(
    Array.from(H.filterTakes(takes, { query: 'nonexistent-phrase-xyz' })),
    []
  );
}

// 6c. Multi-voice persistence, canonical listVoices, and multi-voice / secondary speaker filterTakes
{
  // IndexedDB persistence of normalized item.voices across save and reload
  const mockIdb = createMockIndexedDB();
  const store1 = H.createStore({ indexedDB: mockIdb, dbName: 'test-multivoice-persist' });
  await store1.init();

  const singleRes = await store1.add({
    id: 'mv-single',
    blob: new Blob([new Uint8Array(256)], { type: 'audio/wav' }),
    text: 'नमस्ते नेपाल।',
    modelId: 'sakhiya-laya',
    modelLabel: 'Sakhiya Laya',
    duration: 1.0,
    createdAt: 1000,
  });
  assert.equal('voices' in singleRes.item, false, 'Single-voice take without voices must not add an empty voices array');

  const multiRes = await store1.add({
    id: 'mv-bilingual',
    blob: new Blob([new Uint8Array(512)], { type: 'audio/wav' }),
    text: '[voice:sakhiya-laya] नमस्ते! [voice:sakhiya-laya-en] Hello!',
    modelId: 'sakhiya-laya',
    modelLabel: 'Multi-voice (2)',
    voices: ['sakhiya-laya', '  sakhiya-laya-en  ', 'sakhiya-laya', '', null],
    duration: 2.0,
    createdAt: 2000,
  });
  assert.deepEqual(
    Array.from(multiRes.item.voices),
    ['sakhiya-laya', 'sakhiya-laya-en'],
    'normalizeRecord must preserve deduplicated, trimmed speaker IDs in order'
  );
  assert.equal(multiRes.item.modelId, 'sakhiya-laya', 'item.modelId must stay the primary base voice ID');

  // Reload from a fresh store instance backed by the same IndexedDB
  const store2 = H.createStore({ indexedDB: mockIdb, dbName: 'test-multivoice-persist' });
  const reloaded = await store2.list();
  assert.equal(reloaded.length, 2);
  assert.equal(reloaded[0].id, 'mv-bilingual');
  assert.deepEqual(Array.from(reloaded[0].voices), ['sakhiya-laya', 'sakhiya-laya-en']);
  assert.equal(reloaded[1].id, 'mv-single');

  // In-memory fallback also preserves item.voices
  const memStore = H.createStore({ indexedDB: null });
  const memRes = await memStore.add({
    id: 'mv-mem',
    blob: new Blob([new Uint8Array(128)], { type: 'audio/wav' }),
    text: 'Test',
    modelId: 'sakhiya-laya',
    modelLabel: 'Multi-voice (2)',
    voices: ['sakhiya-laya', 'sakhiya-laya-en', 'sakhiya-laya'],
    createdAt: 3000,
  });
  assert.deepEqual(Array.from(memRes.item.voices), ['sakhiya-laya', 'sakhiya-laya-en']);

  // listVoices with single-voice + newer multi-voice take + labelMap
  const labelMap = {
    'sakhiya-laya': 'Sakhiya Laya',
    'sakhiya-laya-en': 'Sakhiya Laya EN',
    'micro-am2': 'Sakhiya Lite',
  };
  const voicesWithMap = H.listVoices(reloaded, labelMap);
  assert.deepEqual(
    Array.from(voicesWithMap, v => ({ modelId: v.modelId, modelLabel: v.modelLabel })),
    [
      { modelId: 'multi-voice', modelLabel: 'Multi-voice' },
      { modelId: 'sakhiya-laya', modelLabel: 'Sakhiya Laya' },
      { modelId: 'sakhiya-laya-en', modelLabel: 'Sakhiya Laya EN' },
    ]
  );

  // Map instance also works as labelMap
  const voicesWithJsMap = H.listVoices(reloaded, new Map(Object.entries(labelMap)));
  assert.deepEqual(
    Array.from(voicesWithJsMap, v => ({ modelId: v.modelId, modelLabel: v.modelLabel })),
    [
      { modelId: 'multi-voice', modelLabel: 'Multi-voice' },
      { modelId: 'sakhiya-laya', modelLabel: 'Sakhiya Laya' },
      { modelId: 'sakhiya-laya-en', modelLabel: 'Sakhiya Laya EN' },
    ]
  );

  // Without labelMap, single-voice take still supplies canonical base label and never Multi-voice (2)
  const voicesNoMap = H.listVoices(reloaded);
  assert.deepEqual(
    Array.from(voicesNoMap, v => ({ modelId: v.modelId, modelLabel: v.modelLabel })),
    [
      { modelId: 'multi-voice', modelLabel: 'Multi-voice' },
      { modelId: 'sakhiya-laya', modelLabel: 'Sakhiya Laya' },
      { modelId: 'sakhiya-laya-en', modelLabel: 'sakhiya-laya-en' },
    ]
  );

  // Legacy multi-voice take without item.voices still produces Multi-voice option and never mislabels base voice
  const legacyItems = [
    {
      id: 'legacy-mv',
      text: 'Legacy bilingual take',
      snippet: 'Legacy bilingual take',
      modelId: 'sakhiya-laya',
      modelLabel: 'Multi-voice (2)',
      createdAt: 4000,
    },
  ];
  assert.deepEqual(
    Array.from(H.listVoices(legacyItems), v => ({ modelId: v.modelId, modelLabel: v.modelLabel })),
    [
      { modelId: 'multi-voice', modelLabel: 'Multi-voice' },
      { modelId: 'sakhiya-laya', modelLabel: 'sakhiya-laya' },
    ]
  );
  assert.deepEqual(
    Array.from(H.listVoices(legacyItems, labelMap), v => ({ modelId: v.modelId, modelLabel: v.modelLabel })),
    [
      { modelId: 'multi-voice', modelLabel: 'Multi-voice' },
      { modelId: 'sakhiya-laya', modelLabel: 'Sakhiya Laya' },
    ]
  );

  // filterTakes: multi-voice filter, secondary speaker filter, legacy multi-voice, and text search
  const mixed = [
    ...reloaded,
    {
      id: 'legacy-mv',
      text: 'Legacy dialogue',
      snippet: 'Legacy dialogue',
      modelId: 'micro-am2',
      modelLabel: 'Multi-voice (3)',
      createdAt: 1500,
    },
  ];
  assert.deepEqual(
    Array.from(H.filterTakes(mixed, { modelId: 'multi-voice' }), t => t.id),
    ['mv-bilingual', 'legacy-mv'],
    'modelId: "multi-voice" must match takes with >=2 voices or legacy Multi-voice (N) labels'
  );
  assert.deepEqual(
    Array.from(H.filterTakes(mixed, { modelId: 'sakhiya-laya-en' }), t => t.id),
    ['mv-bilingual'],
    'Filtering by secondary speaker ID must return multi-voice takes containing that speaker'
  );
  assert.deepEqual(
    Array.from(H.filterTakes(mixed, { modelId: 'sakhiya-laya' }), t => t.id),
    ['mv-bilingual', 'mv-single'],
    'Filtering by base voice ID must return both multi-voice and single-voice takes'
  );
  assert.deepEqual(
    Array.from(H.filterTakes(mixed, { query: 'sakhiya-laya-en' }), t => t.id),
    ['mv-bilingual'],
    'Text search must match secondary speaker voice IDs'
  );
  assert.deepEqual(
    Array.from(H.filterTakes(mixed, { query: 'Sakhiya Laya EN', voiceLabels: labelMap }), t => t.id),
    ['mv-bilingual'],
    'Text search must match resolved secondary speaker display labels'
  );
  assert.deepEqual(
    Array.from(H.filterTakes(mixed, { query: 'Sakhiya Lite', voiceLabels: labelMap }), t => t.id),
    ['legacy-mv'],
    'Text search must match resolved base speaker label on legacy multi-voice takes'
  );
}

// 7. Contract checks on docs/app.js, docs/studio.js, and docs/index.html
{
  const appJs = source('app.js');
  const studioJs = source('studio.js');
  const indexHtml = source('index.html');
  const workspaceCss = source('styles/workspace.css');

  assert.ok(!/download\s*=\s*["']sakhiya\.wav["']/.test(appJs), 'docs/app.js must not hardcode sakhiya.wav');
  assert.ok(!/download\s*=\s*["']sakhiya\.wav["']/.test(studioJs), 'docs/studio.js must not hardcode sakhiya.wav');
  assert.ok(indexHtml.includes('id="tabSettings"'), 'docs/index.html must include Settings tab');
  assert.ok(indexHtml.includes('id="tabHistory"'), 'docs/index.html must include History tab');
  assert.ok(/id="tabSettings"[^>]*tabindex="0"/.test(indexHtml), 'docs/index.html must set tabindex="0" on #tabSettings');
  assert.ok(/id="tabHistory"[^>]*tabindex="-1"/.test(indexHtml), 'docs/index.html must set tabindex="-1" on #tabHistory');
  assert.ok(indexHtml.includes('id="historyPanel"'), 'docs/index.html must include History panel');
  assert.ok(indexHtml.includes('id="historyFilters"'), 'docs/index.html must include #historyFilters container');
  assert.ok(/<input[^>]*type="search"[^>]*id="historySearch"[^>]*aria-label="Search history takes"/.test(indexHtml), 'docs/index.html must include #historySearch search input with aria-label');
  assert.ok(/<select[^>]*id="historyVoiceFilter"[^>]*class="select history-select"/.test(indexHtml), 'docs/index.html must include #historyVoiceFilter voice dropdown');
  assert.ok(indexHtml.indexOf('id="historyFilters"') < indexHtml.indexOf('id="historyToolbar"'), 'docs/index.html must place #historyFilters above #historyToolbar');
  assert.ok(indexHtml.includes('id="historyExportFmt"'), 'docs/index.html must include #historyExportFmt selector');
  assert.ok(/id="historyExportFmt"[\s\S]*?<option value="wav">[\s\S]*?<option value="mp3">[\s\S]*?<option value="opus">/.test(indexHtml), 'docs/index.html must include WAV, MP3, and Opus options in #historyExportFmt');
  assert.ok(indexHtml.includes('id="downloadHistoryZip"'), 'docs/index.html must include #downloadHistoryZip button');
  assert.ok(!/<div[^>]*id="historyList"[^>]*aria-live=/.test(indexHtml), 'docs/index.html must not set aria-live on #historyList');
  assert.ok(indexHtml.includes('id="historyStatus"'), 'docs/index.html must include dedicated #historyStatus live region');
  assert.ok(indexHtml.includes('id="clearHistory"'), 'docs/index.html must include Clear history button');
  assert.ok(indexHtml.includes('id="confirmClearHistory"') && indexHtml.includes('id="cancelClearHistory"'), 'docs/index.html must include inline clear confirmation buttons');
  assert.ok(studioJs.includes("setSidebarTab('settings')"), 'docs/studio.js must initialize sidebar tab state at startup');
  assert.ok(studioJs.includes('historySearch') && studioJs.includes('historyVoiceFilter'), 'docs/studio.js must wire #historySearch and #historyVoiceFilter');
  assert.ok(studioJs.includes('filterTakes') && studioJs.includes('listVoices') && studioJs.includes('resetHistoryFilters'), 'docs/studio.js must use filterTakes, listVoices, and #resetHistoryFilters');
  assert.ok(studioJs.includes('historyExportFmt') && studioJs.includes('downloadHistoryZip'), 'docs/studio.js must wire #historyExportFmt and #downloadHistoryZip');
  assert.ok(studioJs.includes('AUDIO_FORMATS') && studioJs.includes('selectedAudioFormat'), 'docs/studio.js must decouple History audio format selection from caption formats');
  assert.ok(studioJs.includes("el('label', 'history-head-main')"), 'docs/studio.js must wrap .history-check in <label class="history-head-main">');
  assert.match(workspaceCss, /\.history-head-main\s*\{[^}]*cursor:\s*pointer/, 'docs/styles/workspace.css must set cursor:pointer on .history-head-main');
  const mobileMediaRules = [...workspaceCss.matchAll(/@media\s*\(max-width:839px\),\(pointer:coarse\)\s*\{((?:[^{}]|\{[^{}]*\})*)\}/g)]
    .map(m => m[1])
    .join('\n');
  assert.match(mobileMediaRules, /\.history-head-main\s*\{[^}]*min-width:\s*44px;[^}]*min-height:\s*44px/, 'docs/styles/workspace.css must enforce a 44x44 px mobile touch target on .history-head-main');
  assert.ok(studioJs.includes('parseWavPcm16') && studioJs.includes('encodeAudio') && studioJs.includes('buildZipBlob'), 'docs/studio.js must use parseWavPcm16, Sakhiya.encodeAudio, and buildZipBlob');
  assert.ok(studioJs.includes('takeEncodedUrls'), 'docs/studio.js must cache and revoke encoded take object URLs');
  assert.ok(
    indexHtml.indexOf('history.js') < indexHtml.indexOf('app.js') &&
      indexHtml.indexOf('app.js') < indexHtml.indexOf('studio.js'),
    'docs/index.html must load history.js before app.js and studio.js'
  );
  assert.ok(indexHtml.includes('id="exportBitrate"') && indexHtml.includes('id="exportNormalize"'), 'docs/index.html must include player bitrate and normalize controls');
  assert.ok(indexHtml.includes('id="historyExportBitrate"') && indexHtml.includes('id="historyExportNormalize"'), 'docs/index.html must include history bitrate and normalize controls');
  assert.match(workspaceCss, /\.history-toolbar\s*\{[^}]*flex-wrap:\s*wrap/, 'docs/styles/workspace.css must wrap .history-toolbar cleanly on narrow viewports');
  assert.ok(studioJs.includes('sakhiya-export-prefs-v1'), 'docs/studio.js must persist export prefs under sakhiya-export-prefs-v1');
  const indexDts = readFileSync(new URL('../index.d.ts', import.meta.url), 'utf8');
  assert.match(indexDts, /interface AudioExportOptions\s*\{[^}]*normalize\?:\s*boolean/, 'index.d.ts AudioExportOptions must declare optional normalize?: boolean');
}

// 8. Studio History bitrate & normalization sync, encodeTakeBlob option forwarding, composite cache isolation, and revocation
{
  const makeClassList = () => {
    const set = new Set();
    return {
      add(...xs) { for (const x of xs) set.add(x); },
      remove(...xs) { for (const x of xs) set.delete(x); },
      toggle(x, f) { const on = f === undefined ? !set.has(x) : Boolean(f); if (on) set.add(x); else set.delete(x); return on; },
      contains(x) { return set.has(x); }
    };
  };
  const makeEl = (tag = 'div', id = '') => {
    const attrs = new Map();
    const listeners = new Map();
    const node = {
      tagName: tag.toUpperCase(),
      id,
      hidden: false,
      disabled: false,
      checked: false,
      value: '',
      textContent: '',
      title: '',
      className: '',
      dataset: {},
      classList: makeClassList(),
      children: [],
      get options() { return node.children; },
      set innerHTML(v) { if (v === '') node.children = []; },
      get innerHTML() { return ''; },
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
      removeAttribute(k) { attrs.delete(k); },
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      dispatchEvent(ev) {
        const type = typeof ev === 'string' ? ev : ev.type;
        for (const fn of listeners.get(type) || []) fn(ev);
        if (type === 'change' && typeof node.onchange === 'function') node.onchange(ev);
        if (type === 'click' && typeof node.onclick === 'function') node.onclick(ev);
      },
      querySelector(sel) {
        const walk = n => {
          for (const c of n.children || []) {
            if (sel === '[data-action="download"]' && c.dataset && c.dataset.action === 'download') return c;
            if (sel === '[data-action="delete"]' && c.dataset && c.dataset.action === 'delete') return c;
            if (sel === '.history-check' && c.className && c.className.includes('history-check')) return c;
            const found = walk(c);
            if (found) return found;
          }
          return null;
        };
        return walk(node);
      },
      querySelectorAll(sel) {
        const out = [];
        const walk = n => {
          for (const c of n.children || []) {
            if (sel === '.history-item' && c.className && c.className.includes('history-item')) out.push(c);
            walk(c);
          }
        };
        walk(node);
        return out;
      },
      closest() { return null; },
      append(...xs) { node.children.push(...xs); },
      appendChild(x) { node.children.push(x); return x; },
      remove() {},
      click() {}
    };
    return node;
  };

  const els = new Map();
  const reg = (sel, tag = 'div', id = '') => { const n = makeEl(tag, id); els.set(sel, n); return n; };
  reg('#go', 'button', 'go');
  reg('#dl', 'button', 'dl');
  reg('#dlLbl', 'span', 'dlLbl');
  reg('#exportSplit', 'div', 'exportSplit');
  const exportFmt = reg('#exportFmt', 'select', 'exportFmt'); exportFmt.value = 'wav';
  const exportBitrateWrap = reg('#exportBitrateWrap', 'label', 'exportBitrateWrap');
  const exportBitrate = reg('#exportBitrate', 'select', 'exportBitrate');
  const exportNormalizeWrap = reg('#exportNormalizeWrap', 'label', 'exportNormalizeWrap');
  const exportNormalize = reg('#exportNormalize', 'input', 'exportNormalize');
  const historyToolbar = reg('#historyToolbar', 'div', 'historyToolbar');
  const historyExportFmt = reg('#historyExportFmt', 'select', 'historyExportFmt'); historyExportFmt.value = 'wav';
  const historyExportBitrateWrap = reg('#historyExportBitrateWrap', 'label', 'historyExportBitrateWrap');
  const historyExportBitrate = reg('#historyExportBitrate', 'select', 'historyExportBitrate');
  const historyExportNormalizeWrap = reg('#historyExportNormalizeWrap', 'label', 'historyExportNormalizeWrap');
  const historyExportNormalize = reg('#historyExportNormalize', 'input', 'historyExportNormalize');
  const downloadHistoryZip = reg('#downloadHistoryZip', 'button', 'downloadHistoryZip');
  reg('#downloadHistoryZipLbl', 'span', 'downloadHistoryZipLbl');
  const historyList = reg('#historyList', 'div', 'historyList');
  reg('#historyUsage', 'span', 'historyUsage');
  reg('#historyCount', 'span', 'historyCount');
  reg('#historyNotice', 'p', 'historyNotice');
  reg('#historyStatus', 'div', 'historyStatus');
  reg('#historyFilters', 'div', 'historyFilters');
  reg('#clearHistory', 'button', 'clearHistory');
  reg('#player', 'div', 'player');
  const toggleBtn = reg('#playerToggle', 'button', 'playerToggle');
  toggleBtn.querySelector = () => makeEl('span');
  reg('#playerReplay', 'button', 'playerReplay');
  reg('#playerWave', 'm3-wave', 'playerWave');
  reg('#playerScrub', 'input', 'playerScrub');
  reg('#playerTime', 'span', 'playerTime');
  reg('#playerMeta', 'p', 'playerMeta');

  // Build a real valid WAV blob for take-1
  const pcmSamples = Int16Array.of(0, 2000, -2000, 1000);
  const wavBuf = new ArrayBuffer(44 + pcmSamples.length * 2);
  const dv = new DataView(wavBuf);
  const u8 = new Uint8Array(wavBuf);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) u8[o + i] = s.charCodeAt(i); };
  ws(0, 'RIFF'); dv.setUint32(4, 36 + pcmSamples.length * 2, true); ws(8, 'WAVEfmt ');
  dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
  dv.setUint32(24, 24000, true); dv.setUint32(28, 48000, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
  ws(36, 'data'); dv.setUint32(40, pcmSamples.length * 2, true);
  for (let i = 0; i < pcmSamples.length; i++) dv.setInt16(44 + i * 2, pcmSamples[i], true);
  const takeBlob = new Blob([u8], { type: 'audio/wav' });

  let takes = [{
    id: 'take-hist-1',
    blob: takeBlob,
    bytes: takeBlob.size,
    text: 'नमस्ते सखिया',
    snippet: 'नमस्ते सखिया',
    modelId: 'sakhiya-laya',
    modelLabel: 'Sakhiya Laya',
    duration: 1.0,
    createdAt: 1700000000000,
    filename: 'sakhiya-laya-20261224-090507.wav'
  }];

  const encodeCalls = [];
  const downloads = [];
  const liveUrls = new Set();
  const revokedUrls = [];
  let urlSeq = 0;
  const MockURL = {
    createObjectURL() { const u = `blob:hist/${++urlSeq}`; liveUrls.add(u); return u; },
    revokeObjectURL(u) { revokedUrls.push(u); liveUrls.delete(u); }
  };

  const mockHistoryApi = {
    init: async () => ({ mode: 'memory', fallbackReason: null }),
    list: async () => takes.slice(),
    remove: async id => { takes = takes.filter(t => t.id !== id); return { items: takes.slice(), mode: 'memory', fallbackReason: null }; },
    clear: async () => { takes = []; return { items: [], mode: 'memory', fallbackReason: null }; },
    parseWavPcm16: H.parseWavPcm16,
    buildZipBlob: H.buildZipBlob,
    makeFilename: H.makeFilename,
    makeSnippet: H.makeSnippet,
    formatBytes: H.formatBytes,
    filterTakes: H.filterTakes,
    listVoices: H.listVoices
  };

  const storageMap = new Map();
  const studioEnv = vm.createContext({
    console, Map, Set, Date, Math, Number, String, Array, Boolean, JSON, Promise, Blob,
    URL: MockURL,
    localStorage: {
      getItem: k => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v))
    },
    setTimeout: () => 1,
    clearTimeout: () => {},
    Event: class { constructor(type) { this.type = type; } },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    document: {
      createElement(tag) {
        const n = makeEl(tag);
        n.click = () => downloads.push({ href: n.href, download: n.download });
        return n;
      },
      body: { appendChild() {} }
    },
    window: null,
    $: sel => els.get(sel) || null,
    el: (tag, cls, txt) => { const n = makeEl(tag); n.className = cls || ''; n.textContent = txt || ''; return n; },
    TIERS: [{ id: 'sakhiya-laya', label: 'Sakhiya Laya', lang: 'ne', int8_bytes: 1000 }],
    st: { tier: 'sakhiya-laya' },
    playback: null,
    renderTiers: () => {},
    tier: () => studioEnv.TIERS[0],
    sliderValues: () => ({ speed: 1 }),
    setBusy: () => {},
    stopPlayback: () => {},
    speak: async () => {},
    Sakhiya: {
      models: { 'sakhiya-laya': { label: 'Sakhiya Laya', bytes: 1000 } },
      supportedExportFormats: () => ({ wav: true, mp3: true, opus: true }),
      encodeAudio: async (pcm, sr, fmt, opts) => {
        encodeCalls.push({ sr, fmt, opts: Object.assign({}, opts), len: pcm.length });
        return {
          blob: new Blob([`enc-${fmt}-${opts?.bitrate || 0}-${opts?.normalize ? 1 : 0}`]),
          format: fmt,
          ext: fmt,
          fallback: false
        };
      }
    },
    SakhiyaHistory: mockHistoryApi,
    fmtBytes: b => `${b} B`,
    makeWavFilename: (m, ts) => `sakhiya-${m}-${ts}.wav`
  });
  studioEnv.window = studioEnv;
  studioEnv.addEventListener = () => {};
  vm.runInContext(source('studio.js'), studioEnv, { filename: 'studio.js' });

  // Let async history init & render settle
  await new Promise(r => setImmediate(r));
  await new Promise(r => setImmediate(r));

  assert.equal(historyToolbar.hidden, false);
  assert.equal(historyExportBitrateWrap.hidden, true, 'History bitrate selector must be hidden for WAV');
  assert.equal(historyExportNormalizeWrap.hidden, false);

  const getDlBtn = () => historyList.querySelector('[data-action="download"]');
  const getDelBtn = () => historyList.querySelector('[data-action="delete"]');

  // History WAV with normalize=true must transcode via Sakhiya.encodeAudio('wav', { normalize: true })
  historyExportNormalize.checked = true;
  historyExportNormalize.dispatchEvent({ type: 'change' });
  assert.equal(exportNormalize.checked, true, 'History normalize toggle must sync to player');
  await getDlBtn().onclick();
  assert.equal(encodeCalls.length, 1);
  assert.deepEqual(encodeCalls[0].opts, { normalize: true });
  assert.equal(encodeCalls[0].fmt, 'wav');

  // Switch History format to MP3 -> syncs to player, shows MP3 bitrates, encodes at 128k normalized
  historyExportFmt.value = 'mp3';
  historyExportFmt.dispatchEvent({ type: 'change' });
  assert.equal(exportFmt.value, 'mp3');
  assert.equal(historyExportBitrateWrap.hidden, false);
  assert.equal(historyExportBitrate.value, '128000');
  await getDlBtn().onclick();
  assert.equal(encodeCalls.length, 2);
  assert.deepEqual(encodeCalls[1].opts, { bitrate: 128000, normalize: true });

  // Change History bitrate to 192k -> must NOT reuse 128k cached blob (composite cache key)
  historyExportBitrate.value = '192000';
  historyExportBitrate.dispatchEvent({ type: 'change' });
  assert.equal(exportBitrate.value, '192000');
  await getDlBtn().onclick();
  assert.equal(encodeCalls.length, 3);
  assert.deepEqual(encodeCalls[2].opts, { bitrate: 192000, normalize: true });

  // Repeat download with same settings -> hits composite cache
  await getDlBtn().onclick();
  assert.equal(encodeCalls.length, 3, 'Repeat History download with same bitrate+normalize must hit cache');

  // ZIP export forwards bitrate & normalize when uncached (disable normalize -> triggers new encode)
  const check = historyList.querySelector('.history-check');
  check.checked = true;
  check.onchange();
  historyExportNormalize.checked = false;
  historyExportNormalize.dispatchEvent({ type: 'change' });
  await downloadHistoryZip.onclick();
  assert.equal(encodeCalls.length, 4);
  assert.deepEqual(encodeCalls[3].opts, { bitrate: 192000, normalize: false });

  // Deleting take revokes all cached encoded URLs for that take
  const liveBeforeDelete = liveUrls.size;
  assert.ok(liveBeforeDelete >= 4, 'Expected cached URLs for normalized WAV + 3 MP3 variants');
  await getDelBtn().onclick();
  assert.ok(revokedUrls.length >= 4, 'Deleting a take must revoke all composite cached URLs');
}

console.log('PASS: Studio IndexedDB history, eviction, fallback, WAV/MP3/Opus/ZIP export, and filename tests succeeded.');

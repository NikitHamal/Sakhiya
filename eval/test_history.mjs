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

// 5. Contract checks on docs/app.js, docs/studio.js, and docs/index.html
{
  const appJs = source('app.js');
  const studioJs = source('studio.js');
  const indexHtml = source('index.html');

  assert.ok(!/download\s*=\s*["']sakhiya\.wav["']/.test(appJs), 'docs/app.js must not hardcode sakhiya.wav');
  assert.ok(!/download\s*=\s*["']sakhiya\.wav["']/.test(studioJs), 'docs/studio.js must not hardcode sakhiya.wav');
  assert.ok(indexHtml.includes('id="tabSettings"'), 'docs/index.html must include Settings tab');
  assert.ok(indexHtml.includes('id="tabHistory"'), 'docs/index.html must include History tab');
  assert.ok(/id="tabSettings"[^>]*tabindex="0"/.test(indexHtml), 'docs/index.html must set tabindex="0" on #tabSettings');
  assert.ok(/id="tabHistory"[^>]*tabindex="-1"/.test(indexHtml), 'docs/index.html must set tabindex="-1" on #tabHistory');
  assert.ok(indexHtml.includes('id="historyPanel"'), 'docs/index.html must include History panel');
  assert.ok(!/<div[^>]*id="historyList"[^>]*aria-live=/.test(indexHtml), 'docs/index.html must not set aria-live on #historyList');
  assert.ok(indexHtml.includes('id="historyStatus"'), 'docs/index.html must include dedicated #historyStatus live region');
  assert.ok(indexHtml.includes('id="clearHistory"'), 'docs/index.html must include Clear history button');
  assert.ok(indexHtml.includes('id="confirmClearHistory"') && indexHtml.includes('id="cancelClearHistory"'), 'docs/index.html must include inline clear confirmation buttons');
  assert.ok(studioJs.includes("setSidebarTab('settings')"), 'docs/studio.js must initialize sidebar tab state at startup');
  assert.ok(
    indexHtml.indexOf('history.js') < indexHtml.indexOf('app.js') &&
      indexHtml.indexOf('app.js') < indexHtml.indexOf('studio.js'),
    'docs/index.html must load history.js before app.js and studio.js'
  );
}

console.log('PASS: Studio IndexedDB history, eviction, fallback, and descriptive WAV filename tests succeeded.');

/* On-device Studio take history backed by IndexedDB with in-memory fallback.
   All audio blobs and metadata stay strictly on the user's device. */
(function () {
  "use strict";

  const DB_NAME = "sakhiya-history-v1";
  const STORE_NAME = "takes";
  const DB_VERSION = 1;
  const MAX_TAKES = 25;
  const MAX_BYTES = 50 * 1024 * 1024; // 50 MB

  function pad2(n) {
    return String(n).padStart(2, "0");
  }

  function modelSlug(modelId) {
    const raw = String(modelId || "").trim().toLowerCase();
    const stripped = raw.replace(/^sakhiya-/, "");
    const clean = stripped.replace(/[^a-z0-9-]+/g, "-").replace(/-+/g, "-").replace(/^-|-$/g, "");
    return clean || "voice";
  }

  function makeFilename(modelId, dateInput) {
    const d = dateInput instanceof Date ? dateInput : new Date(dateInput || Date.now());
    const valid = Number.isFinite(d.getTime()) ? d : new Date();
    const stamp =
      valid.getFullYear() +
      pad2(valid.getMonth() + 1) +
      pad2(valid.getDate()) +
      "-" +
      pad2(valid.getHours()) +
      pad2(valid.getMinutes()) +
      pad2(valid.getSeconds());
    return `sakhiya-${modelSlug(modelId)}-${stamp}.wav`;
  }

  function makeSnippet(text, maxLen = 140) {
    const compact = String(text || "").trim().replace(/\s+/g, " ");
    if (compact.length <= maxLen) return compact;
    return compact.slice(0, Math.max(1, maxLen - 1)).trimEnd() + "…";
  }

  function formatBytes(bytes) {
    const b = Math.max(0, Number(bytes) || 0);
    if (b < 1024) return b + " B";
    if (b < 1048576) return Math.round(b / 1024) + " KB";
    return (b / 1048576).toFixed(1) + " MB";
  }

  function isQuotaError(err) {
    if (!err) return false;
    const name = String(err.name || "");
    const msg = String(err.message || "");
    return name === "QuotaExceededError" || name === "NS_ERROR_DOM_QUOTA_REACHED" || /quota/i.test(msg);
  }

  function sortNewestFirst(items) {
    return items.slice().sort((a, b) => {
      const dt = (Number(b.createdAt) || 0) - (Number(a.createdAt) || 0);
      if (dt !== 0) return dt;
      return String(b.id || "").localeCompare(String(a.id || ""));
    });
  }

  function computeBytes(items) {
    return items.reduce((sum, item) => sum + (Number(item.bytes) || 0), 0);
  }

  function createStore(options = {}) {
    const maxTakes = Number(options.maxTakes) > 0 ? Number(options.maxTakes) : MAX_TAKES;
    const maxBytes = Number(options.maxBytes) > 0 ? Number(options.maxBytes) : MAX_BYTES;
    const dbName = options.dbName || DB_NAME;
    const idbFactory =
      "indexedDB" in options
        ? options.indexedDB
        : (typeof indexedDB !== "undefined" ? indexedDB : null);

    let dbPromise = null;
    let mode = "idb";
    let fallbackReason = null;
    let memoryItems = [];

    function switchToMemory(reason, seedItems) {
      mode = "memory";
      fallbackReason = reason || "On-device browser storage is unavailable. History is kept for this session only.";
      dbPromise = null;
      if (Array.isArray(seedItems)) {
        memoryItems = sortNewestFirst(seedItems);
      }
    }

    function openDb() {
      if (mode === "memory") return Promise.resolve(null);
      if (!idbFactory || typeof idbFactory.open !== "function") {
        switchToMemory("IndexedDB is unavailable in this browser. History is kept for this session only.");
        return Promise.resolve(null);
      }
      if (dbPromise) return dbPromise;

      dbPromise = new Promise((resolve) => {
        let req;
        try {
          req = idbFactory.open(dbName, DB_VERSION);
        } catch (err) {
          switchToMemory("IndexedDB could not be opened. History is kept for this session only.");
          resolve(null);
          return;
        }
        req.onupgradeneeded = () => {
          try {
            const db = req.result;
            if (!db.objectStoreNames.contains(STORE_NAME)) {
              const store = db.createObjectStore(STORE_NAME, { keyPath: "id" });
              store.createIndex("by_createdAt", "createdAt", { unique: false });
            }
          } catch (_) {}
        };
        req.onsuccess = () => {
          const db = req.result;
          db.onversionchange = () => {
            try { db.close(); } catch (_) {}
            dbPromise = null;
          };
          resolve(db);
        };
        req.onerror = () => {
          switchToMemory("IndexedDB is blocked or unavailable. History is kept for this session only.");
          resolve(null);
        };
        req.onblocked = () => {
          switchToMemory("IndexedDB is blocked. History is kept for this session only.");
          resolve(null);
        };
      });
      return dbPromise;
    }

    function idbGetAll(db) {
      return new Promise((resolve, reject) => {
        try {
          const tx = db.transaction(STORE_NAME, "readonly");
          const store = tx.objectStore(STORE_NAME);
          const req = store.getAll();
          req.onsuccess = () => resolve(sortNewestFirst(req.result || []));
          req.onerror = () => reject(req.error || new Error("IndexedDB read failed"));
        } catch (err) {
          reject(err);
        }
      });
    }

    function idbPutAndDelete(db, itemToPut, idsToDelete) {
      return new Promise((resolve, reject) => {
        try {
          const tx = db.transaction(STORE_NAME, "readwrite");
          const store = tx.objectStore(STORE_NAME);
          for (const id of idsToDelete) {
            store.delete(id);
          }
          if (itemToPut) {
            store.put(itemToPut);
          }
          tx.oncomplete = () => resolve();
          tx.onerror = () => reject(tx.error || new Error("IndexedDB write failed"));
          tx.onabort = () => reject(tx.error || new Error("IndexedDB transaction aborted"));
        } catch (err) {
          reject(err);
        }
      });
    }

    function idbClear(db) {
      return new Promise((resolve, reject) => {
        try {
          const tx = db.transaction(STORE_NAME, "readwrite");
          tx.objectStore(STORE_NAME).clear();
          tx.oncomplete = () => resolve();
          tx.onerror = () => reject(tx.error || new Error("IndexedDB clear failed"));
          tx.onabort = () => reject(tx.error || new Error("IndexedDB clear aborted"));
        } catch (err) {
          reject(err);
        }
      });
    }

    function planRetention(allItems) {
      const sorted = sortNewestFirst(allItems);
      const kept = [];
      const evicted = [];
      let usedBytes = 0;

      for (const item of sorted) {
        const size = Math.max(0, Number(item.bytes) || 0);
        const fitsCount = kept.length < maxTakes;
        const fitsBytes = kept.length === 0 || usedBytes + size <= maxBytes;
        if (fitsCount && fitsBytes) {
          kept.push(item);
          usedBytes += size;
        } else {
          evicted.push(item);
        }
      }

      return { kept, evicted, totalBytes: usedBytes };
    }

    function normalizeRecord(entry) {
      const createdAt = Number(entry.createdAt) || Date.now();
      const rand = Math.random().toString(36).slice(2, 8);
      const id = entry.id || `${createdAt}-${rand}`;
      const blob = entry.blob || null;
      const bytes = Number.isFinite(entry.bytes)
        ? Math.max(0, entry.bytes)
        : (blob && typeof blob.size === "number" ? blob.size : 0);
      const text = String(entry.text || "");
      const modelId = String(entry.modelId || "sakhiya-laya");
      const modelLabel = String(entry.modelLabel || modelId);
      const settings = entry.settings && typeof entry.settings === "object" ? { ...entry.settings } : {};
      const duration = Math.max(0, Number(entry.duration) || 0);
      const filename = entry.filename || makeFilename(modelId, createdAt);
      const snippet = entry.snippet || makeSnippet(text);

      return {
        id,
        blob,
        bytes,
        text,
        snippet,
        modelId,
        modelLabel,
        lang: entry.lang || "ne",
        settings,
        duration,
        createdAt,
        filename
      };
    }

    async function init() {
      await openDb();
      return { mode, fallbackReason };
    }

    async function list() {
      const db = await openDb();
      if (!db) {
        return memoryItems.slice();
      }
      try {
        const items = await idbGetAll(db);
        memoryItems = items;
        return items;
      } catch (err) {
        switchToMemory("Could not read saved history from IndexedDB. Using session memory instead.");
        return memoryItems.slice();
      }
    }

    async function add(entry) {
      const item = normalizeRecord(entry);
      const db = await openDb();

      if (!db) {
        const { kept, evicted, totalBytes } = planRetention([item, ...memoryItems]);
        memoryItems = kept;
        return {
          item,
          evictedIds: evicted.map(x => x.id),
          items: kept.slice(),
          totalBytes,
          mode,
          fallbackReason
        };
      }

      let existing = [];
      try {
        existing = await idbGetAll(db);
      } catch (err) {
        switchToMemory("Could not read IndexedDB history. Using session memory instead.");
        const { kept, evicted, totalBytes } = planRetention([item, ...memoryItems]);
        memoryItems = kept;
        return {
          item,
          evictedIds: evicted.map(x => x.id),
          items: kept.slice(),
          totalBytes,
          mode,
          fallbackReason
        };
      }

      const plan = planRetention([item, ...existing]);
      let kept = plan.kept;
      const evictedIds = plan.evicted.map(x => x.id);

      try {
        await idbPutAndDelete(db, item, evictedIds);
        memoryItems = kept;
        return {
          item,
          evictedIds,
          items: kept.slice(),
          totalBytes: computeBytes(kept),
          mode,
          fallbackReason
        };
      } catch (err) {
        if (isQuotaError(err)) {
          // Try evicting oldest kept takes until the write succeeds or only the new item remains.
          const extraEvicted = [...evictedIds];
          const remaining = kept.slice();
          while (remaining.length > 1) {
            const oldest = remaining.pop();
            extraEvicted.push(oldest.id);
            try {
              await idbPutAndDelete(db, item, extraEvicted);
              memoryItems = remaining;
              return {
                item,
                evictedIds: extraEvicted,
                items: remaining.slice(),
                totalBytes: computeBytes(remaining),
                mode,
                fallbackReason
              };
            } catch (retryErr) {
              if (!isQuotaError(retryErr)) break;
            }
          }
          switchToMemory(
            "Browser storage quota reached. New takes are kept for this session only.",
            [item, ...existing]
          );
        } else {
          switchToMemory(
            "IndexedDB write failed. History is kept for this session only.",
            [item, ...existing]
          );
        }

        const memPlan = planRetention(memoryItems);
        memoryItems = memPlan.kept;
        return {
          item,
          evictedIds: memPlan.evicted.map(x => x.id),
          items: memPlan.kept.slice(),
          totalBytes: memPlan.totalBytes,
          mode,
          fallbackReason
        };
      }
    }

    async function remove(id) {
      const db = await openDb();
      if (!db) {
        memoryItems = memoryItems.filter(x => x.id !== id);
        return {
          items: memoryItems.slice(),
          totalBytes: computeBytes(memoryItems),
          mode,
          fallbackReason
        };
      }
      try {
        await idbPutAndDelete(db, null, [id]);
        const items = await idbGetAll(db);
        memoryItems = items;
        return {
          items: items.slice(),
          totalBytes: computeBytes(items),
          mode,
          fallbackReason
        };
      } catch (err) {
        switchToMemory("Could not update IndexedDB history. Using session memory instead.");
        memoryItems = memoryItems.filter(x => x.id !== id);
        return {
          items: memoryItems.slice(),
          totalBytes: computeBytes(memoryItems),
          mode,
          fallbackReason
        };
      }
    }

    async function clear() {
      const db = await openDb();
      memoryItems = [];
      if (db) {
        try {
          await idbClear(db);
        } catch (err) {
          switchToMemory("Could not clear IndexedDB history. Using session memory instead.");
        }
      }
      return {
        items: [],
        totalBytes: 0,
        mode,
        fallbackReason
      };
    }

    function getMode() {
      return { mode, fallbackReason };
    }

    return {
      init,
      list,
      add,
      remove,
      clear,
      getMode,
      maxTakes,
      maxBytes
    };
  }

  const defaultStore = createStore();
  const api = {
    DB_NAME,
    STORE_NAME,
    MAX_TAKES,
    MAX_BYTES,
    makeFilename,
    makeSnippet,
    formatBytes,
    createStore,
    init: () => defaultStore.init(),
    list: () => defaultStore.list(),
    add: entry => defaultStore.add(entry),
    remove: id => defaultStore.remove(id),
    clear: () => defaultStore.clear(),
    getMode: () => defaultStore.getMode()
  };

  if (typeof window !== "undefined") {
    window.SakhiyaHistory = api;
  } else if (typeof globalThis !== "undefined") {
    globalThis.SakhiyaHistory = api;
  }
})();

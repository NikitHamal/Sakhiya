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

  function makeFilename(modelId, dateInput, ext = "wav") {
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
    const cleanExt = String(ext || "wav").toLowerCase().replace(/^\.+/, "").replace(/[^a-z0-9]/g, "") || "wav";
    return `sakhiya-${modelSlug(modelId)}-${stamp}.${cleanExt}`;
  }

  function readAscii(bytes, offset, length) {
    let out = "";
    for (let i = 0; i < length; i++) {
      out += String.fromCharCode(bytes[offset + i]);
    }
    return out;
  }

  async function toUint8Array(input) {
    if (input instanceof Uint8Array) return input;
    if (input instanceof ArrayBuffer) return new Uint8Array(input);
    if (ArrayBuffer.isView(input)) {
      return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    }
    if (input && typeof input.arrayBuffer === "function") {
      return new Uint8Array(await input.arrayBuffer());
    }
    if (typeof input === "string") {
      return encodeUtf8(input);
    }
    throw new Error("Unsupported binary input");
  }

  function encodeUtf8(str) {
    const s = String(str || "");
    if (typeof TextEncoder !== "undefined") {
      return new TextEncoder().encode(s);
    }
    const out = [];
    for (let i = 0; i < s.length; i++) {
      let c = s.charCodeAt(i);
      if (c < 0x80) {
        out.push(c);
      } else if (c < 0x800) {
        out.push(0xc0 | (c >> 6), 0x80 | (c & 0x3f));
      } else if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length) {
        const c2 = s.charCodeAt(++i);
        const cp = 0x10000 + (((c & 0x3ff) << 10) | (c2 & 0x3ff));
        out.push(
          0xf0 | (cp >> 18),
          0x80 | ((cp >> 12) & 0x3f),
          0x80 | ((cp >> 6) & 0x3f),
          0x80 | (cp & 0x3f)
        );
      } else {
        out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
      }
    }
    return new Uint8Array(out);
  }

  async function parseWavPcm16(blob) {
    if (!blob) throw new Error("Missing WAV blob");
    const bytes = await toUint8Array(blob);
    if (bytes.byteLength < 44) {
      throw new Error("WAV data is too short");
    }
    if (readAscii(bytes, 0, 4) !== "RIFF" || readAscii(bytes, 8, 4) !== "WAVE") {
      throw new Error("Invalid WAV header (expected RIFF/WAVE)");
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let offset = 12;
    let foundFmt = false;
    let sampleRate = 0;
    let dataOffset = -1;
    let dataSize = 0;

    while (offset + 8 <= bytes.byteLength) {
      const id = readAscii(bytes, offset, 4);
      const chunkSize = view.getUint32(offset + 4, true);
      const chunkDataStart = offset + 8;
      if (chunkDataStart + chunkSize > bytes.byteLength) {
        throw new Error(`Truncated WAV chunk: ${id}`);
      }
      if (id === "fmt ") {
        if (chunkSize < 16) throw new Error("Invalid WAV fmt chunk");
        const audioFormat = view.getUint16(chunkDataStart, true);
        const numChannels = view.getUint16(chunkDataStart + 2, true);
        sampleRate = view.getUint32(chunkDataStart + 4, true);
        const bitsPerSample = view.getUint16(chunkDataStart + 14, true);
        if (audioFormat !== 1) throw new Error(`Unsupported WAV format: ${audioFormat}`);
        if (numChannels !== 1) throw new Error(`Unsupported WAV channel count: ${numChannels}`);
        if (bitsPerSample !== 16) throw new Error(`Unsupported WAV bit depth: ${bitsPerSample}`);
        if (!sampleRate) throw new Error("Invalid WAV sample rate");
        foundFmt = true;
      } else if (id === "data") {
        if (chunkSize % 2 !== 0) throw new Error("Invalid WAV PCM16 data length");
        dataOffset = chunkDataStart;
        dataSize = chunkSize;
      }
      offset = chunkDataStart + chunkSize + (chunkSize & 1);
    }

    if (!foundFmt) throw new Error("WAV missing fmt chunk");
    if (dataOffset < 0) throw new Error("WAV missing data chunk");

    const sampleCount = dataSize >>> 1;
    const pcm16 = new Int16Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
      pcm16[i] = view.getInt16(dataOffset + i * 2, true);
    }
    return { pcm16, sampleRate };
  }

  const ZIP_CHUNK_SIZE = 1024 * 1024; // 1 MB
  const IS_LITTLE_ENDIAN = (new Uint8Array(new Uint32Array([1]).buffer)[0] === 1);
  let crcTable = null;
  function getCrcTable() {
    if (crcTable) return crcTable;
    const flat = new Int32Array(2048);
    for (let i = 0; i < 256; i++) {
      let c = i;
      for (let k = 0; k < 8; k++) {
        c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      }
      flat[i] = c | 0;
    }
    for (let s = 1; s < 8; s++) {
      const prevOff = (s - 1) * 256;
      const currOff = s * 256;
      for (let j = 0; j < 256; j++) {
        const p = flat[prevOff + j];
        flat[currOff + j] = ((p >>> 8) ^ flat[p & 0xff]) | 0;
      }
    }
    crcTable = flat;
    return crcTable;
  }

  function crc32Update(crc, bytes) {
    const t = getCrcTable();
    let c = crc | 0;
    let i = 0;
    const len = bytes.length;
    if (IS_LITTLE_ENDIAN && bytes instanceof Uint8Array && len >= 16) {
      const align = (4 - (bytes.byteOffset & 3)) & 3;
      while (i < align) {
        c = t[(c ^ bytes[i++]) & 0xff] ^ (c >>> 8);
      }
      const rem = len - i;
      if (rem >= 8) {
        const u32 = new Uint32Array(bytes.buffer, bytes.byteOffset + i, rem >>> 2);
        const u32Limit = u32.length - 1;
        let w = 0;
        while (w < u32Limit) {
          const lo = c ^ u32[w];
          const hi = u32[w + 1];
          c =
            t[1792 + (lo & 0xff)] ^
            t[1536 + ((lo >>> 8) & 0xff)] ^
            t[1280 + ((lo >>> 16) & 0xff)] ^
            t[1024 + (lo >>> 24)] ^
            t[768 + (hi & 0xff)] ^
            t[512 + ((hi >>> 8) & 0xff)] ^
            t[256 + ((hi >>> 16) & 0xff)] ^
            t[hi >>> 24];
          w += 2;
        }
        i += w << 2;
      }
    } else {
      const limit = len - 7;
      while (i < limit) {
        c ^= bytes[i] | (bytes[i + 1] << 8) | (bytes[i + 2] << 16) | (bytes[i + 3] << 24);
        c =
          t[1792 + (c & 0xff)] ^
          t[1536 + ((c >>> 8) & 0xff)] ^
          t[1280 + ((c >>> 16) & 0xff)] ^
          t[1024 + (c >>> 24)] ^
          t[768 + bytes[i + 4]] ^
          t[512 + bytes[i + 5]] ^
          t[256 + bytes[i + 6]] ^
          t[bytes[i + 7]];
        i += 8;
      }
    }
    while (i < len) {
      c = t[(c ^ bytes[i++]) & 0xff] ^ (c >>> 8);
    }
    return c >>> 0;
  }

  function crc32(bytes) {
    return (crc32Update(0xffffffff, bytes) ^ 0xffffffff) >>> 0;
  }

  function dosDateTime(ts) {
    const d = ts instanceof Date ? ts : new Date(Number(ts) || Date.now());
    const valid = Number.isFinite(d.getTime()) ? d : new Date();
    const year = Math.max(1980, Math.min(2107, valid.getFullYear()));
    const dosTime =
      ((valid.getHours() & 0x1f) << 11) |
      ((valid.getMinutes() & 0x3f) << 5) |
      ((valid.getSeconds() >> 1) & 0x1f);
    const dosDate =
      (((year - 1980) & 0x7f) << 9) |
      (((valid.getMonth() + 1) & 0x0f) << 5) |
      (valid.getDate() & 0x1f);
    return { dosTime, dosDate };
  }

  function isBlobLike(input) {
    return !!(
      input &&
      typeof input === "object" &&
      typeof input.slice === "function" &&
      typeof input.arrayBuffer === "function" &&
      typeof input.size === "number"
    );
  }

  async function buildZipBlobLocal(entries, opts) {
    const rawList = Array.isArray(entries) ? entries : [];
    const list = [];
    for (const entry of rawList) {
      if (entry && entry.name) list.push(entry);
    }
    const total = list.length;
    const onProgress = opts && typeof opts.onProgress === "function" ? opts.onProgress : null;
    const localParts = [];
    const centralParts = [];
    let offset = 0;
    let centralSize = 0;

    for (let i = 0; i < total; i++) {
      const entry = list[i];
      const nameBytes = encodeUtf8(entry.name);
      const rawData = entry.data !== undefined ? entry.data : entry.blob;
      let crc;
      let size;
      let payloadPart;

      if (rawData === undefined || rawData === null) {
        payloadPart = new Uint8Array(0);
        size = 0;
        crc = 0;
      } else if (isBlobLike(rawData)) {
        size = rawData.size;
        let running = 0xffffffff;
        for (let pos = 0; pos < size; pos += ZIP_CHUNK_SIZE) {
          const slice = rawData.slice(pos, Math.min(size, pos + ZIP_CHUNK_SIZE));
          const chunkBytes = new Uint8Array(await slice.arrayBuffer());
          running = crc32Update(running, chunkBytes);
        }
        crc = (running ^ 0xffffffff) >>> 0;
        payloadPart = rawData;
      } else {
        const dataBytes = await toUint8Array(rawData);
        size = dataBytes.byteLength;
        crc = crc32(dataBytes);
        payloadPart = dataBytes;
      }

      const { dosTime, dosDate } = dosDateTime(entry.lastModified);

      const localHeader = new ArrayBuffer(30 + nameBytes.length);
      const lv = new DataView(localHeader);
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
      new Uint8Array(localHeader, 30).set(nameBytes);

      const centralHeader = new ArrayBuffer(46 + nameBytes.length);
      const cv = new DataView(centralHeader);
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
      new Uint8Array(centralHeader, 46).set(nameBytes);

      localParts.push(localHeader, payloadPart);
      centralParts.push(centralHeader);
      offset += localHeader.byteLength + size;
      centralSize += centralHeader.byteLength;

      if (onProgress) {
        try { onProgress({ completed: i + 1, total }); } catch (_) {}
      }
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

    return new Blob([...localParts, ...centralParts, eocd], { type: "application/zip" });
  }

  async function buildZipBlob(entries, opts) {
    const options = opts && typeof opts === "object" ? opts : {};
    const sakhiyaGlobal =
      (typeof window !== "undefined" && window.Sakhiya) ||
      (typeof globalThis !== "undefined" && globalThis.Sakhiya) ||
      null;
    if (
      typeof Worker !== "undefined" &&
      options.useWorker !== false &&
      sakhiyaGlobal &&
      typeof sakhiyaGlobal._buildZipBlob === "function"
    ) {
      try {
        return await sakhiyaGlobal._buildZipBlob(entries, options);
      } catch (_) {
        // Fall back to local chunked ZIP builder when Web Worker is unavailable or fails.
      }
    }
    return buildZipBlobLocal(entries, options);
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

  const MULTI_VOICE_ID = "multi-voice";
  const MULTI_VOICE_LABEL = "Multi-voice";
  const MULTI_VOICE_LABEL_RE = /^multi-voice\s*\(/i;

  function isMultiVoiceLabel(label) {
    return MULTI_VOICE_LABEL_RE.test(String(label || "").trim());
  }

  function normalizeVoices(voices) {
    if (!Array.isArray(voices)) return [];
    const out = [];
    const seen = new Set();
    for (const v of voices) {
      const id = String(v || "").trim();
      if (!id || seen.has(id)) continue;
      seen.add(id);
      out.push(id);
    }
    return out;
  }

  function isMultiVoiceTake(item) {
    if (!item || typeof item !== "object") return false;
    if (normalizeVoices(item.voices).length >= 2) return true;
    return isMultiVoiceLabel(item.modelLabel);
  }

  function getTakeVoiceIds(item) {
    if (!item || typeof item !== "object") return [];
    const out = [];
    const seen = new Set();
    const primary = String(item.modelId || "").trim();
    if (primary) {
      seen.add(primary);
      out.push(primary);
    }
    for (const id of normalizeVoices(item.voices)) {
      if (!seen.has(id)) {
        seen.add(id);
        out.push(id);
      }
    }
    return out;
  }

  function resolveLabelMap(input) {
    if (!input || typeof input !== "object") return null;
    if (typeof input.get === "function") return input;
    if (input.voiceLabels && typeof input.voiceLabels === "object") return input.voiceLabels;
    if (input.labelMap && typeof input.labelMap === "object") return input.labelMap;
    return input;
  }

  function lookupVoiceLabel(labelMap, id) {
    const map = resolveLabelMap(labelMap);
    if (!map || !id) return "";
    let raw = "";
    if (typeof map.get === "function") {
      raw = map.get(id);
    } else if (Object.prototype.hasOwnProperty.call(map, id)) {
      raw = map[id];
    }
    const label = String(raw || "").trim();
    return label && !isMultiVoiceLabel(label) ? label : "";
  }

  function listVoices(items, voiceLabels) {
    if (!Array.isArray(items)) return [];
    const ids = new Set();
    const singleVoiceLabels = new Map();
    let hasMultiVoice = false;

    for (const item of items) {
      if (!item || typeof item !== "object") continue;
      const multi = isMultiVoiceTake(item);
      if (multi) hasMultiVoice = true;
      for (const id of getTakeVoiceIds(item)) {
        if (id.toLowerCase() === MULTI_VOICE_ID) continue;
        ids.add(id);
      }
      if (!multi) {
        const primary = String(item.modelId || "").trim();
        const label = String(item.modelLabel || "").trim();
        if (primary && label && !isMultiVoiceLabel(label) && !singleVoiceLabels.has(primary)) {
          singleVoiceLabels.set(primary, label);
        }
      }
    }

    const voices = [];
    for (const modelId of ids) {
      const fromTake = singleVoiceLabels.get(modelId) || "";
      const fromMap = lookupVoiceLabel(voiceLabels, modelId);
      const modelLabel = (fromTake && fromTake !== modelId ? fromTake : "") || fromMap || fromTake || modelId;
      voices.push({ modelId, modelLabel });
    }
    voices.sort((a, b) => a.modelLabel.localeCompare(b.modelLabel));
    if (hasMultiVoice) {
      voices.unshift({ modelId: MULTI_VOICE_ID, modelLabel: MULTI_VOICE_LABEL });
    }
    return voices;
  }

  function filterTakes(items, criteria = {}) {
    if (!Array.isArray(items)) return [];
    const opts = criteria && typeof criteria === "object" ? criteria : {};
    const query = String(opts.query || "").trim().toLowerCase();
    const rawModelId = String(opts.modelId || "all").trim();
    const modelId = rawModelId && rawModelId.toLowerCase() !== "all" ? rawModelId : "";
    const labelMap = opts.voiceLabels || opts.labelMap || null;

    const singleVoiceLabels = new Map();
    if (query) {
      for (const item of items) {
        if (!item || typeof item !== "object" || isMultiVoiceTake(item)) continue;
        const primary = String(item.modelId || "").trim();
        const label = String(item.modelLabel || "").trim();
        if (primary && label && !isMultiVoiceLabel(label) && !singleVoiceLabels.has(primary)) {
          singleVoiceLabels.set(primary, label);
        }
      }
    }

    return items.filter((item) => {
      if (!item || typeof item !== "object") return false;
      const voiceIds = getTakeVoiceIds(item);
      if (modelId) {
        if (modelId.toLowerCase() === MULTI_VOICE_ID) {
          if (!isMultiVoiceTake(item)) return false;
        } else if (!voiceIds.includes(modelId)) {
          return false;
        }
      }
      if (!query) return true;
      const fields = [item.text, item.snippet, item.modelLabel, item.modelId];
      for (const id of voiceIds) {
        fields.push(id);
        const mapped = lookupVoiceLabel(labelMap, id);
        if (mapped) fields.push(mapped);
        const fromTake = singleVoiceLabels.get(id);
        if (fromTake) fields.push(fromTake);
      }
      return fields.some((val) => String(val || "").toLowerCase().includes(query));
    });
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
      const voices = normalizeVoices(entry.voices);

      const record = {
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
      if (voices.length > 0) {
        record.voices = voices;
      }
      return record;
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
    filterTakes,
    listVoices,
    parseWavPcm16,
    crc32,
    buildZipBlob,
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

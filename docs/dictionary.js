/* On-device Studio pronunciation alias dictionary backed by localStorage
   with automatic in-memory fallback when browser storage is blocked.
   All rules stay strictly on the user's device. */
(function () {
  "use strict";

  const STORAGE_KEY = "sakhiya-pronunciations-v1";
  const SCHEMA_VERSION = 1;
  const MAX_IMPORT_BYTES = 1024 * 1024;
  const VALID_LANGS = new Set(["all", "ne", "en", "ne-en"]);

  function normalizeLang(lang) {
    const s = typeof lang === "string" ? lang.trim().toLowerCase() : "all";
    return VALID_LANGS.has(s) ? s : "all";
  }

  function makeId() {
    return Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
  }

  function byteLengthUtf8(str) {
    if (typeof TextEncoder === "function") {
      return new TextEncoder().encode(str).byteLength;
    }
    return str.length * 3;
  }

  function dedupKey(rule) {
    const fromKey = rule.caseSensitive ? rule.from : rule.from.toLowerCase();
    return fromKey + "\0" + normalizeLang(rule.lang) + "\0" + (rule.caseSensitive ? "1" : "0");
  }

  function normalizeRule(raw) {
    if (!raw || typeof raw !== "object") return null;
    if (typeof raw.from !== "string" || typeof raw.to !== "string") return null;
    const from = raw.from.normalize("NFC").trim();
    const to = raw.to.normalize("NFC").trim();
    if (!from || !to) return null;
    return {
      id: typeof raw.id === "string" && raw.id.trim() ? raw.id.trim() : makeId(),
      from,
      to,
      caseSensitive: !!raw.caseSensitive,
      wholeWord: raw.wholeWord !== false,
      lang: normalizeLang(raw.lang),
      enabled: raw.enabled !== false,
    };
  }

  function toSdkRule(rule) {
    return {
      from: rule.from.normalize("NFC"),
      to: rule.to.normalize("NFC"),
      caseSensitive: !!rule.caseSensitive,
      wholeWord: rule.wholeWord !== false,
      lang: normalizeLang(rule.lang),
      enabled: rule.enabled !== false,
    };
  }

  function resolveImportFormat(content, format) {
    const f = typeof format === "string" ? format.trim().toLowerCase() : "";
    if (f === "json" || f === ".json" || f === "application/json") return "json";
    if (f === "txt" || f === ".txt" || f === "text/plain") return "txt";
    if (f && f !== "auto") return null;
    const trimmed = String(content || "").replace(/^\uFEFF/, "").trim();
    if (trimmed.startsWith("{") || trimmed.startsWith("[")) return "json";
    return "txt";
  }

  function parseJsonRules(text) {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (_) {
      return {
        ok: false,
        error: 'Invalid JSON file. Expected { "version": 1, "rules": [...] } or a JSON array of rules.',
      };
    }
    let rawList = null;
    if (Array.isArray(parsed)) {
      rawList = parsed;
    } else if (parsed && typeof parsed === "object" && Array.isArray(parsed.rules)) {
      if (parsed.version !== undefined && parsed.version !== SCHEMA_VERSION) {
        return {
          ok: false,
          error: `Unsupported dictionary version (${parsed.version}). Expected version ${SCHEMA_VERSION}.`,
        };
      }
      rawList = parsed.rules;
    } else {
      return {
        ok: false,
        error: 'Invalid JSON dictionary format. Expected { "version": 1, "rules": [...] } or a JSON array of rules.',
      };
    }
    const items = [];
    let skipped = 0;
    for (const entry of rawList) {
      const norm = normalizeRule(entry);
      if (norm) items.push(norm);
      else skipped++;
    }
    if (items.length === 0) {
      return {
        ok: false,
        skipped,
        error: 'No valid pronunciation rules found in JSON file. Each rule needs non-empty "from" and "to" strings.',
      };
    }
    return { ok: true, items, skipped };
  }

  function parseTxtRules(text) {
    const lines = text.split("\n");
    const items = [];
    let skipped = 0;
    for (const rawLine of lines) {
      const trimmed = rawLine.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      let from = "";
      let to = "";
      const arrowIdx = rawLine.indexOf("=>");
      if (arrowIdx >= 0) {
        from = rawLine.slice(0, arrowIdx);
        to = rawLine.slice(arrowIdx + 2);
      } else {
        const tabIdx = rawLine.indexOf("\t");
        if (tabIdx >= 0) {
          from = rawLine.slice(0, tabIdx);
          to = rawLine.slice(tabIdx + 1);
        } else {
          skipped++;
          continue;
        }
      }
      const norm = normalizeRule({ from, to });
      if (norm) items.push(norm);
      else skipped++;
    }
    if (items.length === 0) {
      return {
        ok: false,
        skipped,
        error: 'No valid rules found in TXT file. Use one "word => spoken spelling" or tab-separated rule per line.',
      };
    }
    return { ok: true, items, skipped };
  }

  function createStore(options = {}) {
    const key = typeof options.storageKey === "string" && options.storageKey ? options.storageKey : STORAGE_KEY;
    let storage = null;
    let mode = "localStorage";
    let fallbackReason = null;
    let rules = [];

    function switchToMemory(reason) {
      mode = "memory";
      fallbackReason = reason || "Browser storage is unavailable. Dictionary rules are kept for this session only.";
      storage = null;
    }

    function resolveStorage() {
      if (mode === "memory") return null;
      if (storage) return storage;
      try {
        const candidate = "storage" in options
          ? options.storage
          : (typeof localStorage !== "undefined" ? localStorage : null);
        if (!candidate || typeof candidate.getItem !== "function" || typeof candidate.setItem !== "function") {
          switchToMemory("Browser localStorage is unavailable. Dictionary rules are kept for this session only.");
          return null;
        }
        storage = candidate;
        return storage;
      } catch (_) {
        switchToMemory("Browser storage is blocked. Dictionary rules are kept for this session only.");
        return null;
      }
    }

    function loadFromStorage() {
      const store = resolveStorage();
      if (!store) return rules.slice();
      try {
        const raw = store.getItem(key);
        if (!raw) {
          rules = [];
          return [];
        }
        const parsed = JSON.parse(raw);
        const list = Array.isArray(parsed)
          ? parsed
          : (parsed && typeof parsed === "object" && Array.isArray(parsed.rules) ? parsed.rules : []);
        const clean = [];
        const seenIds = new Set();
        for (const item of list) {
          const norm = normalizeRule(item);
          if (!norm) continue;
          if (seenIds.has(norm.id)) norm.id = makeId();
          seenIds.add(norm.id);
          clean.push(norm);
        }
        rules = clean;
      } catch (err) {
        if (err instanceof SyntaxError) {
          rules = [];
        } else {
          switchToMemory("Could not read saved dictionary rules. Using session memory instead.");
        }
      }
      return rules.slice();
    }

    function persist() {
      const store = resolveStorage();
      if (!store) return;
      try {
        store.setItem(key, JSON.stringify({ version: SCHEMA_VERSION, rules }));
      } catch (_) {
        switchToMemory("Browser storage is blocked or full. Dictionary changes are kept for this session only.");
      }
    }

    loadFromStorage();

    function list() {
      return rules.map(r => ({ ...r }));
    }

    function getActiveRules() {
      return rules.filter(r => r.enabled).map(toSdkRule);
    }

    function save(input) {
      const norm = normalizeRule(input);
      if (!norm) return { ok: false, error: "Enter both a word or phrase and its spoken spelling.", rules: list(), mode, fallbackReason };
      const idx = input && input.id ? rules.findIndex(r => r.id === input.id) : -1;
      if (idx >= 0) {
        rules[idx] = norm;
      } else {
        rules = [norm, ...rules];
      }
      persist();
      return { ok: true, rule: { ...norm }, rules: list(), mode, fallbackReason };
    }

    function toggle(id) {
      const idx = rules.findIndex(r => r.id === id);
      if (idx < 0) return { ok: false, rules: list(), mode, fallbackReason };
      rules[idx] = { ...rules[idx], enabled: !rules[idx].enabled };
      persist();
      return { ok: true, rule: { ...rules[idx] }, rules: list(), mode, fallbackReason };
    }

    function remove(id) {
      rules = rules.filter(r => r.id !== id);
      persist();
      return { ok: true, rules: list(), mode, fallbackReason };
    }

    function clear() {
      rules = [];
      const store = resolveStorage();
      if (store) {
        try {
          if (typeof store.removeItem === "function") store.removeItem(key);
          else store.setItem(key, JSON.stringify({ version: SCHEMA_VERSION, rules: [] }));
        } catch (_) {
          switchToMemory("Could not clear browser storage. Dictionary cleared for this session.");
        }
      }
      return { ok: true, rules: [], mode, fallbackReason };
    }

    function exportJson() {
      return JSON.stringify({
        version: SCHEMA_VERSION,
        rules: rules.map(toSdkRule),
      }, null, 2) + "\n";
    }

    function exportTxt() {
      if (!rules.length) return "";
      return rules
        .map(r => `${r.from.normalize("NFC")} => ${r.to.normalize("NFC")}`)
        .join("\n") + "\n";
    }

    function importRules(content, format) {
      const fail = (error, skipped = 0) => ({
        ok: false,
        error,
        added: 0,
        updated: 0,
        skipped,
        rules: list(),
        mode,
        fallbackReason,
      });

      if (typeof content !== "string") {
        return fail("Could not read dictionary content. Import a UTF-8 .json or .txt file.");
      }
      if (content.includes("\0")) {
        return fail("Binary files are not supported. Import a UTF-8 .json or .txt dictionary file.");
      }
      if (byteLengthUtf8(content) > MAX_IMPORT_BYTES) {
        return fail("Dictionary file exceeds the 1 MB limit.");
      }
      const normalized = content.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
      if (!normalized.trim()) {
        return fail("The selected dictionary file is empty.");
      }
      const resolvedFormat = resolveImportFormat(normalized, format);
      if (!resolvedFormat) {
        return fail("Unsupported dictionary format. Import a .json or .txt file.");
      }

      const parsed = resolvedFormat === "json" ? parseJsonRules(normalized) : parseTxtRules(normalized);
      if (!parsed.ok) {
        return fail(parsed.error, parsed.skipped || 0);
      }

      const nextExisting = rules.map(r => ({ ...r }));
      const existingByKey = new Map();
      const usedIds = new Set();
      for (let i = 0; i < nextExisting.length; i++) {
        existingByKey.set(dedupKey(nextExisting[i]), i);
        usedIds.add(nextExisting[i].id);
      }

      const addedRules = [];
      const addedByKey = new Map();
      let added = 0;
      let updated = 0;

      for (const item of parsed.items) {
        const k = dedupKey(item);
        if (existingByKey.has(k)) {
          const idx = existingByKey.get(k);
          nextExisting[idx] = {
            ...item,
            id: nextExisting[idx].id,
          };
          updated++;
        } else if (addedByKey.has(k)) {
          const idx = addedByKey.get(k);
          addedRules[idx] = {
            ...item,
            id: addedRules[idx].id,
          };
          updated++;
        } else {
          const nextRule = { ...item };
          while (usedIds.has(nextRule.id)) nextRule.id = makeId();
          usedIds.add(nextRule.id);
          addedByKey.set(k, addedRules.length);
          addedRules.push(nextRule);
          added++;
        }
      }

      rules = addedRules.length ? [...addedRules, ...nextExisting] : nextExisting;
      persist();
      return {
        ok: true,
        added,
        updated,
        skipped: parsed.skipped,
        rules: list(),
        mode,
        fallbackReason,
      };
    }

    function getMode() {
      return { mode, fallbackReason };
    }

    return {
      list,
      getActiveRules,
      save,
      toggle,
      remove,
      clear,
      exportJson,
      exportTxt,
      importRules,
      getMode,
    };
  }

  const defaultStore = createStore();
  const api = {
    STORAGE_KEY,
    SCHEMA_VERSION,
    MAX_IMPORT_BYTES,
    normalizeRule,
    createStore,
    list: () => defaultStore.list(),
    getActiveRules: () => defaultStore.getActiveRules(),
    save: input => defaultStore.save(input),
    toggle: id => defaultStore.toggle(id),
    remove: id => defaultStore.remove(id),
    clear: () => defaultStore.clear(),
    exportJson: () => defaultStore.exportJson(),
    exportTxt: () => defaultStore.exportTxt(),
    importRules: (content, format) => defaultStore.importRules(content, format),
    getMode: () => defaultStore.getMode(),
  };

  if (typeof window !== "undefined") {
    window.SakhiyaDictionary = api;
  } else if (typeof globalThis !== "undefined") {
    globalThis.SakhiyaDictionary = api;
  }
})();

/* On-device Studio pronunciation alias dictionary backed by localStorage
   with automatic in-memory fallback when browser storage is blocked.
   All rules stay strictly on the user's device. */
(function () {
  "use strict";

  const STORAGE_KEY = "sakhiya-pronunciations-v1";
  const SCHEMA_VERSION = 1;
  const VALID_LANGS = new Set(["all", "ne", "en", "ne-en"]);

  function normalizeLang(lang) {
    const s = typeof lang === "string" ? lang.trim().toLowerCase() : "all";
    return VALID_LANGS.has(s) ? s : "all";
  }

  function makeId() {
    return Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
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
      from: rule.from,
      to: rule.to,
      caseSensitive: !!rule.caseSensitive,
      wholeWord: rule.wholeWord !== false,
      lang: normalizeLang(rule.lang),
      enabled: rule.enabled !== false,
    };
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
      getMode,
    };
  }

  const defaultStore = createStore();
  const api = {
    STORAGE_KEY,
    SCHEMA_VERSION,
    normalizeRule,
    createStore,
    list: () => defaultStore.list(),
    getActiveRules: () => defaultStore.getActiveRules(),
    save: input => defaultStore.save(input),
    toggle: id => defaultStore.toggle(id),
    remove: id => defaultStore.remove(id),
    clear: () => defaultStore.clear(),
    getMode: () => defaultStore.getMode(),
  };

  if (typeof window !== "undefined") {
    window.SakhiyaDictionary = api;
  } else if (typeof globalThis !== "undefined") {
    globalThis.SakhiyaDictionary = api;
  }
})();

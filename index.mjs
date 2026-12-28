import "./docs/sakhiya.js";

export const DEFAULT_BASE = "https://nikithamal.github.io/Sakhiya/";

const rawSakhiya =
  (typeof window !== "undefined" && window.Sakhiya) ||
  (typeof globalThis !== "undefined" && globalThis.Sakhiya);

if (!rawSakhiya) {
  throw new Error("Sakhiya runtime failed to initialize.");
}

const hasCurrentScript =
  typeof document !== "undefined" &&
  Boolean(document.currentScript && document.currentScript.src);

const defaultBase = hasCurrentScript ? rawSakhiya.base : DEFAULT_BASE;

export const version = rawSakhiya.version;
export const models = rawSakhiya.models;
export const base = defaultBase;
export const DEFAULT_LOOKAHEAD = rawSakhiya.DEFAULT_LOOKAHEAD;
export const chunkText = rawSakhiya.chunkText;
export const floatToPcm16 = rawSakhiya.floatToPcm16;
export const wavBlob = rawSakhiya.wavBlob;
export const wavFromParts = rawSakhiya.wavFromParts;
export const encodeAudio = rawSakhiya.encodeAudio;
export const supportedExportFormats = rawSakhiya.supportedExportFormats;
export const formatCaptions = rawSakhiya.formatCaptions;

export function resolveModelUrls(baseUrl, id) {
  return rawSakhiya.resolveModelUrls(baseUrl || defaultBase, id);
}

export function load(opts) {
  const resolved = opts ? { ...opts } : {};
  if (!resolved.base) resolved.base = defaultBase;
  return rawSakhiya.load(resolved);
}

export function warm(model, baseUrl) {
  return rawSakhiya.warm(model, baseUrl || defaultBase);
}

export const Sakhiya = {
  version,
  models,
  base,
  DEFAULT_LOOKAHEAD,
  resolveModelUrls,
  chunkText,
  floatToPcm16,
  wavBlob,
  wavFromParts,
  encodeAudio,
  supportedExportFormats,
  formatCaptions,
  load,
  warm
};

export default Sakhiya;

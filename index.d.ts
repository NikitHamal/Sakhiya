export type CanonicalModelId =
  | "sakhiya-laya"
  | "sakhiya-laya-v2"
  | "sakhiya-laya-en"
  | "sakhiya-laya-bi"
  | "sakhiya-2-lite"
  | "sakhiya-2-lite-bi"
  | "sakhiya-2"
  | "sakhiya-2-nano"
  | "sakhiya-2-femto";

export type ModelAliasId = "v2b" | "micro-am2" | "nano" | "femto";

export type ModelId = CanonicalModelId | ModelAliasId;

export interface ModelInfo {
  label: string;
  bytes: number;
  note: string;
  lang?: "ne" | "en" | "ne-en";
}

export type StatusStage = "runtime" | "model" | "roman" | (string & {});

export interface StatusDetail {
  type?: string;
  stage?: string;
  loaded?: number;
  total?: number;
  cached?: boolean;
  state?: string;
  [key: string]: unknown;
}

export interface RomanStatusEvent {
  type: "roman";
  state?: string;
  loaded?: number;
  total?: number;
  [key: string]: unknown;
}

export interface LoadOptions {
  /** Model ID from `Sakhiya.models`. Defaults to `"sakhiya-laya"`. */
  model?: ModelId | (string & {});
  /** Base URL containing runtime scripts, WASM, and `models/`. Defaults to the hosted GitHub Pages runtime in ESM. */
  base?: string;
  /** Base URL for ONNX Runtime Web assets (`ort.wasm.min.js`, WASM binaries). */
  ort?: string;
  /** Cache-busting version query parameter appended to worker script URLs. */
  v?: string;
  /** Override the model directory URL directly. */
  modelUrl?: string;
  /** Optional expected byte size for model download progress reporting. */
  expectedBytes?: number;
  /** Progress callback receiving `"runtime"`, `"model"`, and `"roman"` updates. */
  onStatus?: (stage: StatusStage, detail?: StatusDetail) => void;
  /** Callback for Romanized Nepali transliteration model status updates. */
  onRoman?: (detail: RomanStatusEvent) => void;
}

export interface SwitchModelOptions {
  model?: ModelId | (string & {});
  modelUrl?: string;
  expectedBytes?: number;
  onStatus?: (stage: StatusStage, detail?: StatusDetail) => void;
}

export type SpeechLanguage = "ne" | "en" | "auto";

export interface SpeechOptions {
  /** Speaking rate multiplier (typically 0.7 - 1.5, default 1). */
  speed?: number;
  /** Pause length multiplier (typically 0.3 - 2.5, default 1). */
  pause?: number;
  /** Pitch expressiveness multiplier (typically 0.5 - 1.8, default 1). */
  expression?: number;
  /** Additive pitch offset (typically -0.6 - 0.6, default 0). */
  pitch?: number;
  /** Loudness shaping multiplier (typically 0.6 - 1.5, default 1). */
  energy?: number;
  /** Language routing mode: `"ne"` (Nepali), `"en"` (English), or `"auto"` (bilingual clause routing). */
  lang?: SpeechLanguage;
}

export interface SpeakResult {
  samples: Float32Array;
  sampleRate: number;
  duration: number;
  ms: number;
  rtf: number;
  normalized?: string;
  phones?: string;
  blob(): Blob;
  url(): string;
}

export type PlaybackStatus = "playing" | "paused" | "ended" | "stopped" | "error";

export interface PlaybackState {
  state: PlaybackStatus;
  currentTime: number;
  duration: number;
  bufferedDuration: number;
  estimatedDuration: number;
  bufferedChunks: number;
  totalChunks: number;
  bufferingComplete: boolean;
  synthesizing: boolean;
  currentChunkIndex: number;
}

export interface PlaybackStartEvent {
  latencyMs: number;
}

export interface PlaybackChunkEvent {
  index: number;
  total: number;
  text: string;
  norm?: string;
  buffer: AudioBuffer;
  duration: number;
}

export interface PlaybackEndEvent {
  stopped: boolean;
}

export interface PlaybackEventMap {
  start: PlaybackStartEvent;
  chunk: PlaybackChunkEvent;
  state: PlaybackState;
  end: PlaybackEndEvent;
  error: Error;
}

export type AudioExportFormat = "wav" | "mp3" | "opus";

export interface AudioExportOptions {
  base?: string;
  bitrate?: number;
  [key: string]: unknown;
}

export interface AudioExportResult {
  blob: Blob;
  format: AudioExportFormat;
  ext: string;
  mime: string;
  fallback?: boolean;
}

export interface Playback {
  readonly done: Promise<void>;
  on<K extends keyof PlaybackEventMap>(
    event: K,
    fn: (payload: PlaybackEventMap[K]) => void
  ): this;
  stop(): void;
  cancel(): void;
  pause(): void;
  resume(): void;
  seek(seconds: number): void;
  replay(): void;
  getPcm16(): { pcm16: Int16Array; sampleRate: number } | null;
  wavBlob(): Blob | null;
  exportAudio(format?: AudioExportFormat, options?: AudioExportOptions): Promise<AudioExportResult>;
  readonly playing: boolean;
  readonly paused: boolean;
  readonly currentTime: number;
  readonly duration: number;
  readonly bufferedDuration: number;
  readonly estimatedDuration: number;
  readonly bufferedChunks: number;
  readonly totalChunks: number;
  readonly bufferingComplete: boolean;
  readonly synthesizing: boolean;
  readonly currentChunkIndex: number;
}

export interface VoiceInfo {
  sampleRate?: number;
  loadMs?: number;
  params?: number;
  [key: string]: unknown;
}

export interface Voice {
  model: ModelId | (string & {}) | null;
  base: string;
  sampleRate: number;
  info?: VoiceInfo | null;
  speak(text: string, options?: SpeechOptions): Promise<SpeakResult>;
  play(text: string, options?: SpeechOptions): Playback;
  stop(): void;
  cancel(): void;
  switchModel(options?: ModelId | (string & {}) | SwitchModelOptions): Promise<Voice>;
  dispose(): void;
}

export interface TextChunk {
  text: string;
  para: boolean;
}

export interface SakhiyaSDK {
  readonly version: string;
  readonly models: Record<ModelId, ModelInfo>;
  readonly base: string;
  readonly DEFAULT_LOOKAHEAD: number;
  resolveModelUrls(base: string | undefined, id: ModelId | (string & {})): string[];
  chunkText(text: string): TextChunk[];
  floatToPcm16(f32: Float32Array): Int16Array;
  wavBlob(f32: Float32Array, sr: number): Blob;
  wavFromParts(parts: BlobPart[], n: number, sr: number): Blob;
  encodeAudio(pcm16: Int16Array, sr: number, format?: AudioExportFormat, options?: AudioExportOptions): Promise<AudioExportResult>;
  supportedExportFormats(): AudioExportFormat[];
  load(options?: LoadOptions): Promise<Voice>;
  warm(model?: ModelId | (string & {}), base?: string): void;
}

export declare const DEFAULT_BASE: string;
export declare const Sakhiya: SakhiyaSDK;
export declare const version: SakhiyaSDK["version"];
export declare const models: SakhiyaSDK["models"];
export declare const base: SakhiyaSDK["base"];
export declare const DEFAULT_LOOKAHEAD: SakhiyaSDK["DEFAULT_LOOKAHEAD"];
export declare const resolveModelUrls: SakhiyaSDK["resolveModelUrls"];
export declare const chunkText: SakhiyaSDK["chunkText"];
export declare const floatToPcm16: SakhiyaSDK["floatToPcm16"];
export declare const wavBlob: SakhiyaSDK["wavBlob"];
export declare const wavFromParts: SakhiyaSDK["wavFromParts"];
export declare const encodeAudio: SakhiyaSDK["encodeAudio"];
export declare const supportedExportFormats: SakhiyaSDK["supportedExportFormats"];
export declare const load: SakhiyaSDK["load"];
export declare const warm: SakhiyaSDK["warm"];

export default Sakhiya;

declare global {
  interface Window {
    Sakhiya?: SakhiyaSDK;
  }
}

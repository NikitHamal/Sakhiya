// Canonical model-manifest.v1 read adapter for browser and Node.js consumers.
// Accepts either dual-written v1 tiers.json or legacy ASR/TTS tiers.json formats.
export const MANIFEST_SCHEMA_VERSION = "model-manifest.v1";

export function readCanonicalManifest(doc) {
  if (!doc || typeof doc !== "object") {
    return { schema_version: MANIFEST_SCHEMA_VERSION, modality: "asr", default_model: null, models: [] };
  }
  if (doc.schema_version === MANIFEST_SCHEMA_VERSION && doc.manifest_v1 && Array.isArray(doc.manifest_v1.models)) {
    return doc.manifest_v1;
  }
  if (Array.isArray(doc.tiers)) {
    return {
      schema_version: MANIFEST_SCHEMA_VERSION,
      modality: "tts",
      default_model: doc.tiers[0] ? doc.tiers[0].id : null,
      note: doc.note || null,
      models: doc.tiers.map((t) => ({
        id: String(t.id),
        label: t.label || String(t.id),
        modality: "tts",
        dir: t.dir || null,
        precision: t.prec || "int8",
        ready: t.ready !== false,
        desc: t.desc || null,
        size: {
          bytes: t.int8_bytes ?? (t.mb ? Math.round(t.mb * 1e6) : null),
          int8_bytes: t.int8_bytes ?? null,
          fp16_bytes: t.fp16_bytes ?? null,
          mb: Number(t.mb ?? t.onnx_mb ?? 0),
          onnx_mb: t.onnx_mb ?? t.mb ?? null,
          gguf_exact_mb: t.gguf_exact_mb ?? null,
          gguf_f16_mb: t.gguf_f16_mb ?? null,
        },
        latency: { rtf: t.rtf ?? null, rtf_onnx: t.rtf_onnx ?? t.rtf ?? null, rtf_ggml_mt: t.rtf_ggml_mt ?? null },
        metrics: {
          wer: null, wer_all: null, cer: null,
          utmos: t.utmos ?? null, ne_pcer: t.ne_pcer ?? null, sa_pcer: t.sa_pcer ?? null,
          ggml_min_cosine_exact: t.ggml_min_cosine_exact ?? null,
          closed_loop_wer: t.closed_loop_wer ?? null, closed_loop_cer: t.closed_loop_cer ?? null,
        },
        voices: Array.isArray(t.voices) && t.voices.length ? t.voices : [{ id: "sakhiya", label: "Sakhiya", gender: "f", language: "ne" }],
        artifacts: { variant: t.variant ?? null, params: t.params ?? null, gguf_file: t.gguf_file ?? null, parts: null },
        audio_contract: { sample_rate_hz: 24000, channels: 1, amplitude_range: [-1, 1], amplitude_scale: 1, mastering: "peak_0.89_rms_0.085_roomtone_-62db", eval_clean_supported: true },
      })),
    };
  }
  const ids = Array.isArray(doc.models) && doc.models.length ? doc.models : [doc.default || "model"];
  return {
    schema_version: MANIFEST_SCHEMA_VERSION,
    modality: "asr",
    default_model: doc.default || ids[0] || null,
    note: doc.note || null,
    models: ids.map((id) => ({
      id: String(id),
      label: String(id),
      modality: "asr",
      dir: `${id}/`,
      precision: "int8",
      ready: true,
      desc: null,
      size: {
        bytes: null, int8_bytes: null, fp16_bytes: null,
        mb: id === "model" ? Number(doc.pro_size_mb ?? 0) : (id === "model_base_v4" ? Number(doc.base_v4_size_mb ?? 0) : 0),
        onnx_mb: id === "model" ? (doc.pro_size_mb ?? null) : (id === "model_base_v4" ? (doc.base_v4_size_mb ?? null) : null),
      },
      latency: { rtf: null, rtf_onnx: null, rtf_ggml_mt: null },
      metrics: {
        wer: id === "model" ? (doc.pro_mean_wer ?? null) : (id === "model_fast" ? (doc.fast_mean_wer ?? null) : null),
        wer_all: id === "model" ? (doc.pro_mean_wer_all ?? null) : null,
        cer: null, utmos: null, ne_pcer: null, sa_pcer: null, closed_loop_wer: null, closed_loop_cer: null,
      },
      voices: [],
      artifacts: { variant: id === "model" ? "w2v-ctc" : "conformer-ctc", params: null, gguf_file: null, parts: null },
      audio_contract: { sample_rate_hz: 16000, channels: 1, amplitude_range: [-1, 1], amplitude_scale: id === "model" ? 32768 : 1, mastering: id === "model" ? "kaldi_fbank_32768" : "logmel_cmvn", eval_clean_supported: true },
    })),
  };
}

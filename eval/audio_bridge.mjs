/**
 * Deterministic 24 kHz -> 16 kHz audio resampling & amplitude-contract bridge
 * connecting Sakhiya TTS (24 kHz mono) to Shrota ASR frontends:
 *   - conformer-ctc (asr/js/features.js): 16 kHz mono [-1, 1] + global CMVN
 *   - w2v-ctc (asr/js/fbank_w2v.js): 16 kHz mono [-1, 1] (scaled internally by 32768)
 */

export const ASR_CONTRACTS = {
  "conformer-ctc": {
    schema_version: "audio-contract.v1",
    sample_rate_hz: 16000,
    channels: 1,
    amplitude_range: [-1, 1],
    internal_scale: 1.0,
    frontend: "asr/js/features.js",
  },
  "w2v-ctc": {
    schema_version: "audio-contract.v1",
    sample_rate_hz: 16000,
    channels: 1,
    amplitude_range: [-1, 1],
    internal_scale: 32768.0,
    frontend: "asr/js/fbank_w2v.js",
  },
};

function sinc(x) {
  if (Math.abs(x) < 1e-12) return 1.0;
  const px = Math.PI * x;
  return Math.sin(px) / px;
}

/**
 * Deterministic windowed-sinc resampler (exact rational 24 kHz -> 16 kHz = 2/3,
 * or general srcRate -> dstRate) with anti-alias low-pass cutoff.
 *
 * @param {Float32Array} input mono PCM in [-1, 1]
 * @param {number} srcRate source sample rate (default 24000)
 * @param {number} dstRate target sample rate (default 16000)
 * @param {number} halfWidth sinc kernel half-width in source samples (default 16)
 * @returns {Float32Array}
 */
export function resampleLinearPhase(input, srcRate = 24000, dstRate = 16000, halfWidth = 16) {
  if (!(input instanceof Float32Array)) input = Float32Array.from(input);
  if (srcRate === dstRate) return input.slice();
  const nIn = input.length;
  if (nIn === 0) return new Float32Array(0);

  const ratio = dstRate / srcRate; // 2/3 for 24k -> 16k
  const nOut = Math.max(1, Math.floor(nIn * ratio));
  const out = new Float32Array(nOut);
  // Anti-alias cutoff at 0.95 * Nyquist of lower rate (7600 Hz for 16 kHz, matching features.js FMAX)
  const cutoff = Math.min(1.0, ratio) * 0.95;

  for (let i = 0; i < nOut; i++) {
    const center = i / ratio;
    const j0 = Math.ceil(center - halfWidth);
    const j1 = Math.floor(center + halfWidth);
    let acc = 0.0;
    let wsum = 0.0;
    for (let j = j0; j <= j1; j++) {
      const dx = j - center;
      // Blackman-Harris / Hann window over [-halfWidth, halfWidth]
      const u = (dx + halfWidth) / (2 * halfWidth);
      const win = 0.5 - 0.5 * Math.cos(2 * Math.PI * u);
      const w = win * cutoff * sinc(dx * cutoff);
      wsum += w;
      if (j >= 0 && j < nIn) acc += input[j] * w;
    }
    const v = wsum !== 0 ? acc / wsum : 0;
    out[i] = v < -1 ? -1 : v > 1 ? 1 : v;
  }
  return out;
}

/**
 * Convenience exact 24 kHz -> 16 kHz bridge.
 * @param {Float32Array} wav24k
 * @returns {Float32Array}
 */
export function resample24kTo16k(wav24k) {
  return resampleLinearPhase(wav24k, 24000, 16000, 16);
}

/**
 * Prepare TTS output waveform for a specific Shrota ASR frontend according to declared contracts.
 * Both `conformer-ctc` and `w2v-ctc` expect 16 kHz mono Float32Array in [-1, 1]
 * (`W2VFbank.features` applies the *32768 scaling internally).
 *
 * @param {Float32Array} wav
 * @param {{srcRate?: number, targetFrontend?: "conformer-ctc"|"w2v-ctc", sourceContract?: object}} opts
 */
export function prepareForAsr(wav, { srcRate = 24000, targetFrontend = "conformer-ctc", sourceContract = null } = {}) {
  const target = ASR_CONTRACTS[targetFrontend];
  if (!target) throw new Error(`Unknown ASR frontend contract: ${targetFrontend}`);
  const effectiveSrcRate = (sourceContract && sourceContract.sample_rate_hz) || srcRate;
  const wav16k = resampleLinearPhase(wav, effectiveSrcRate, target.sample_rate_hz, 16);

  let peak = 0;
  let sumSq = 0;
  for (let i = 0; i < wav16k.length; i++) {
    const a = Math.abs(wav16k[i]);
    if (a > peak) peak = a;
    sumSq += wav16k[i] * wav16k[i];
  }
  const rms = Math.sqrt(sumSq / Math.max(1, wav16k.length));
  return {
    wav: wav16k,
    sr: target.sample_rate_hz,
    target_contract: target,
    source_contract: sourceContract,
    stats: {
      src_samples: wav.length,
      dst_samples: wav16k.length,
      duration_sec: Number((wav16k.length / target.sample_rate_hz).toFixed(4)),
      peak: Number(peak.toFixed(6)),
      rms: Number(rms.toFixed(6)),
    },
  };
}

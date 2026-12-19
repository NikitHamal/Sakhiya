/* Pure-JS SourceFilter DSP for Sakhiya Chibi (exact port of chibi-tts SourceFilter + phase_field).
 * Zero dependencies, zero WASM needed, runs fast in a Web Worker.
 * Exposes window.ChibiSF = { synthesize(hCoeffs, nCoeffs, f0Hz, frames, leadFrames, trailFrames, cfg, seed) }.
 */
(function (root) {
  "use strict";

  var PHASE_STEPS = 1 << 24;

  function makeFFT(n) {
    var half = n >> 1;
    var bitrev = new Uint16Array(n);
    var bits = Math.round(Math.log2(n));
    for (var i = 0; i < n; i++) {
      var x = i, r = 0;
      for (var b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
      bitrev[i] = r;
    }
    var cosT = new Float32Array(half);
    var sinT = new Float32Array(half);
    for (var k = 0; k < half; k++) {
      var ang = -2.0 * Math.PI * k / n;
      cosT[k] = Math.cos(ang);
      sinT[k] = Math.sin(ang);
    }
    return {
      n: n,
      forward: function (re, im) {
        var i, j, tmp;
        for (i = 0; i < n; i++) {
          j = bitrev[i];
          if (j > i) {
            tmp = re[i]; re[i] = re[j]; re[j] = tmp;
            tmp = im[i]; im[i] = im[j]; im[j] = tmp;
          }
        }
        for (var size = 2; size <= n; size <<= 1) {
          var hs = size >> 1;
          var step = n / size;
          for (i = 0; i < n; i += size) {
            for (var k = 0; k < hs; k++) {
              var idx = k * step;
              var wr = cosT[idx], wi = sinT[idx];
              var a = i + k, b = a + hs;
              var tr = wr * re[b] - wi * im[b];
              var ti = wr * im[b] + wi * re[b];
              re[b] = re[a] - tr;
              im[b] = im[a] - ti;
              re[a] += tr;
              im[a] += ti;
            }
          }
        }
      },
      inverse: function (re, im) {
        var i;
        for (i = 0; i < n; i++) im[i] = -im[i];
        this.forward(re, im);
        var inv = 1.0 / n;
        for (i = 0; i < n; i++) {
          re[i] *= inv;
          im[i] = -im[i] * inv;
        }
      }
    };
  }

  var FFT_CACHE = {};
  function getFFT(n) {
    if (!FFT_CACHE[n]) FFT_CACHE[n] = makeFFT(n);
    return FFT_CACHE[n];
  }

  function hannWindow(n) {
    var w = new Float32Array(n);
    for (var i = 0; i < n; i++) w[i] = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * i / n));
    return w;
  }

  function makeLifter(size, first) {
    var s = new Float32Array(size);
    for (var i = 0; i < size; i++) s[i] = 1.0 / (1.0 + (first + i) / 4.0);
    if (first === 0) s[0] = 2.0;
    return s;
  }

  function makeRng(seed) {
    var s = (seed >>> 0) || 1;
    var spare = null;
    function uni() {
      s = (s + 0x6D2B79F5) >>> 0;
      var t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
    }
    return function gaussian() {
      if (spare !== null) { var v = spare; spare = null; return v; }
      var u1 = Math.max(1e-7, uni()), u2 = uni();
      var r = Math.sqrt(-2.0 * Math.log(u1));
      var ang = 2.0 * Math.PI * u2;
      spare = r * Math.sin(ang);
      return r * Math.cos(ang);
    };
  }

  function pulseTrain(f0, sr, hop, limit) {
    var frames = f0.length;
    var samples = frames * hop;
    var out = new Float32Array(samples);
    var cycleInt = 0;
    var twoPi = 2.0 * Math.PI;
    for (var f = 0; f < frames; f++) {
      var l0 = Math.log(Math.max(1.0, f0[f]));
      var l1 = Math.log(Math.max(1.0, f + 1 < frames ? f0[f + 1] : f0[f]));
      var within = 0.0;
      var base = f * hop;
      var startFrac = cycleInt / PHASE_STEPS;
      for (var s = 0; s < hop; s++) {
        var r = s / hop;
        var freq = Math.exp(l0 * (1.0 - r) + l1 * r);
        within += freq / sr;
        var cyc = within + startFrac;
        var theta = twoPi * (cyc - Math.floor(cyc));
        var harm = Math.max(1.0, limit * sr / freq);
        var whole = Math.floor(harm);
        var denom = 2.0 * Math.sin(theta * 0.5);
        var core = Math.abs(denom) < 1e-6
          ? whole
          : Math.sin((whole + 0.5) * theta) / denom - 0.5;
        var val = core + (harm - whole) * Math.cos((whole + 1.0) * theta);
        out[base + s] = val * Math.sqrt(2.0 / harm);
      }
      var frac = within - Math.floor(within);
      cycleInt = (cycleInt + Math.round(frac * PHASE_STEPS)) % PHASE_STEPS;
    }
    return out;
  }

  function hannKernel(smooth) {
    var width = 2 * smooth + 1;
    var k = new Float32Array(width);
    var sumSq = 0.0;
    for (var i = 0; i < width; i++) {
      var v = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * (i + 1) / (width + 1)));
      k[i] = v;
      sumSq += v * v;
    }
    var nrm = Math.sqrt(sumSq);
    for (var j = 0; j < width; j++) k[j] /= nrm;
    return k;
  }

  function filterBranch(src, frames, nSub, fftSize, hopSize, window, isHarmonic, coeffs, c, phaseDepth, rng) {
    var fft = getFFT(fftSize);
    var half = fftSize >> 1;
    var bins = half + 1;
    var samples = src.length;
    var pad = fftSize >> 1;
    var out = new Float32Array(samples);
    var wSum = new Float32Array(samples);
    var re = new Float32Array(fftSize);
    var im = new Float32Array(fftSize);
    var respRe = new Float32Array(bins);
    var respIm = new Float32Array(bins);

    var sr = c.sample_rate || 24000;
    var frameHop = c.hop || 256;
    var steps = frameHop / hopSize;
    var cepCausal = isHarmonic ? (c.cep_causal || 80) : (c.noise_cep || 32);
    var cepAnti = isHarmonic ? (c.cep_anti || 16) : 0;
    var split = cepCausal + cepAnti;
    var stride = split + steps;
    var cLift = isHarmonic ? makeLifter(cepCausal, 0) : makeLifter(cepCausal, 0);
    var aLift = isHarmonic && cepAnti > 0 ? makeLifter(cepAnti, 1) : null;

    var smooth = isHarmonic && phaseDepth > 0 ? (c.phase_noise_smooth || 2) : 0;
    var pKernel = smooth > 0 ? hannKernel(smooth) : null;
    var pnStart = c.phase_noise_start || 500.0;
    var pnFull = c.phase_noise_full || 2000.0;
    var pRamp = null, pRing = null;
    if (pKernel) {
      pRamp = new Float32Array(bins);
      for (var b = 0; b < bins; b++) {
        var hz = b * (sr / fftSize);
        var t = (hz - pnStart) / (pnFull - pnStart);
        pRamp[b] = (t < 0 ? 0 : (t > 1 ? 1 : t)) * phaseDepth;
      }
      var kw = pKernel.length;
      pRing = new Array(kw);
      for (var qi = 0; qi < kw; qi++) {
        var row = new Float32Array(bins);
        for (var qb = 0; qb < bins; qb++) row[qb] = rng();
        pRing[qi] = row;
      }
    }

    var last = Math.max(0, frames - 1);
    for (var sf = 0; sf < nSub; sf++) {
      var clampedSub = sf < steps * frames ? sf : steps * frames - 1;
      var here = Math.min(Math.floor(clampedSub / steps), last);
      var follow = isHarmonic ? Math.min(Math.floor((clampedSub + 1) / steps), last) : here;
      var subOff = clampedSub % steps;
      var hBase = here * stride;
      var fBase = follow * stride;

      re.fill(0); im.fill(0);
      if (isHarmonic) {
        re[0] = 0.5 * (coeffs[hBase] + coeffs[fBase]) * cLift[0] + coeffs[hBase + split + subOff];
        for (var i = 1; i < cepCausal; i++) {
          re[i] = 0.5 * (coeffs[hBase + i] + coeffs[fBase + i]) * cLift[i];
        }
        for (var a = 0; a < cepAnti; a++) {
          re[fftSize - 1 - a] = 0.5 * (coeffs[hBase + cepCausal + a] + coeffs[fBase + cepCausal + a]) * aLift[a];
        }
      } else {
        re[0] = coeffs[hBase] * cLift[0] + coeffs[hBase + split + subOff];
        for (var ni = 1; ni < cepCausal; ni++) {
          re[ni] = coeffs[hBase + ni] * cLift[ni];
        }
      }
      fft.forward(re, im);

      if (pKernel) {
        var kw2 = pKernel.length;
        for (var b2 = 0; b2 < bins; b2++) {
          var mag = Math.exp(Math.max(-14, Math.min(6, re[b2])));
          var ph = im[b2];
          var sm = 0.0;
          for (var ki = 0; ki < kw2; ki++) sm += pKernel[ki] * pRing[ki][b2];
          ph += sm * pRamp[b2];
          respRe[b2] = mag * Math.cos(ph);
          respIm[b2] = mag * Math.sin(ph);
        }
        var recycled = pRing.shift();
        for (var rb = 0; rb < bins; rb++) recycled[rb] = rng();
        pRing.push(recycled);
      } else {
        for (var b3 = 0; b3 < bins; b3++) {
          var mag3 = Math.exp(Math.max(-14, Math.min(6, re[b3])));
          var ph3 = im[b3];
          respRe[b3] = mag3 * Math.cos(ph3);
          respIm[b3] = mag3 * Math.sin(ph3);
        }
      }

      // Windowed frame centered on sf * hopSize with pad = fftSize / 2
      var center = sf * hopSize - pad;
      for (var t2 = 0; t2 < fftSize; t2++) {
        var si = center + t2;
        re[t2] = (si >= 0 && si < samples) ? src[si] * window[t2] : 0.0;
        im[t2] = 0.0;
      }
      fft.forward(re, im);

      // Multiply by complex frequency response (conjugate symmetry)
      re[0] *= respRe[0]; im[0] = 0.0;
      re[half] *= respRe[half]; im[half] = 0.0;
      for (var k = 1; k < half; k++) {
        var xr = re[k], xi = im[k];
        var rr = respRe[k], ri = respIm[k];
        var yr = xr * rr - xi * ri;
        var yi = xr * ri + xi * rr;
        re[k] = yr; im[k] = yi;
        re[fftSize - k] = yr; im[fftSize - k] = -yi;
      }
      fft.inverse(re, im);

      for (var o = 0; o < fftSize; o++) {
        var di = center + o;
        if (di >= 0 && di < samples) {
          var w = window[o];
          out[di] += re[o] * w;
          wSum[di] += w * w;
        }
      }
    }
    for (var idx = 0; idx < samples; idx++) {
      out[idx] = wSum[idx] > 1e-8 ? out[idx] / wSum[idx] : 0.0;
    }
    return out;
  }

  function applyEdgeFade(wav, leadFrames, trailFrames, totalFrames, hop) {
    var samples = wav.length;
    var qLead = leadFrames * hop / 4.0;
    var qTrail = trailFrames * hop / 4.0;
    var end = totalFrames * hop;
    for (var i = 0; i < samples; i++) {
      var up = qLead > 0 ? Math.max(0, Math.min(1, (i - qLead) / Math.max(1.0, qLead))) : 1.0;
      var dn = qTrail > 0 ? Math.max(0, Math.min(1, (end - qTrail - i) / Math.max(1.0, qTrail))) : (end - i > 0 ? 1.0 : 0.0);
      var g = (0.5 - 0.5 * Math.cos(Math.PI * up)) * (0.5 - 0.5 * Math.cos(Math.PI * dn));
      wav[i] *= g;
    }
  }

  function synthesize(hCoeffs, nCoeffs, f0Hz, frames, leadFrames, trailFrames, cfg, seed) {
    var sr = cfg.sample_rate || 24000;
    var hop = cfg.hop || 256;
    var synthFft = cfg.synth_fft || 512;
    var synthHop = cfg.synth_hop || 128;
    var noiseFft = cfg.noise_fft || 256;
    var noiseHop = cfg.noise_hop || 64;
    var limit = cfg.harmonic_limit || 0.47;
    var pnDepth = (typeof cfg.phase_noise === "number") ? cfg.phase_noise : 0.35;
    var samples = frames * hop;

    var pulses = pulseTrain(f0Hz, sr, hop, limit);
    var nzRng = makeRng((seed | 0) + 17);
    var nz = new Float32Array(samples);
    for (var i = 0; i < samples; i++) nz[i] = nzRng();
    var pRng = makeRng((seed | 0) + 104729);

    var hSteps = Math.floor(hop / synthHop);
    var nSteps = Math.floor(hop / noiseHop);
    var hOut = filterBranch(pulses, frames, hSteps * frames + 3, synthFft, synthHop, hannWindow(synthFft), true, hCoeffs, cfg, pnDepth, pRng);
    var nOut = filterBranch(nz, frames, nSteps * frames + 3, noiseFft, noiseHop, hannWindow(noiseFft), false, nCoeffs, cfg, 0.0, null);

    var wav = new Float32Array(samples);
    for (var k = 0; k < samples; k++) wav[k] = hOut[k] + nOut[k];
    applyEdgeFade(wav, leadFrames, trailFrames, frames, hop);

    var pk = 1e-6;
    for (var p = 0; p < samples; p++) { var a = Math.abs(wav[p]); if (a > pk) pk = a; }
    if (pk > 0.90) {
      var sc = 0.90 / pk;
      for (var q = 0; q < samples; q++) wav[q] *= sc;
    }
    return wav;
  }

  root.ChibiSF = { synthesize: synthesize };
})(typeof self !== "undefined" ? self : (typeof window !== "undefined" ? window : globalThis));

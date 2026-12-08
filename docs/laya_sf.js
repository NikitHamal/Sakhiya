/* Sakhiya Laya source-filter harmonic+noise vocoder in pure JS.
 * Exposes window.LayaSF = { synthesize(hCoeffs, nCoeffs, f0Hz, frames, leadFrames, trailFrames, cfg, seed, vowelMask, mvfHz, hissMask) }.
 * Matches NepaliSourceFilterHead (adaptive lifter, raised-cosine noise taper, smoothed sub-frame gains,
 * split-band voicing-gated pulse zeroing & noise cross-fade, optional formant sharpening & vowel noise_cap_db)
 * with Real-FFT (N/2 CFFT), cached Hann, LUT trig, and Marsaglia RNG.
 */
(function (root) {
  "use strict";
  var PHASE_STEPS = 1 << 24;

  // Real-FFT of size N using N/2 complex FFT
  function makeRFFT(n) {
    var m = n >> 1;
    var q = m >> 1;
    var bitrev = new Uint16Array(m);
    var bits = Math.round(Math.log2(m));
    for (var i = 0; i < m; i++) {
      var x = i, r = 0;
      for (var b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
      bitrev[i] = r;
    }
    var cosM = new Float32Array(q);
    var sinM = new Float32Array(q);
    for (var k = 0; k < q; k++) {
      var ang = -2.0 * Math.PI * k / m;
      cosM[k] = Math.cos(ang);
      sinM[k] = Math.sin(ang);
    }
    var cosN = new Float32Array(q + 1);
    var sinN = new Float32Array(q + 1);
    for (var k2 = 0; k2 <= q; k2++) {
      var ang2 = -2.0 * Math.PI * k2 / n;
      cosN[k2] = Math.cos(ang2);
      sinN[k2] = Math.sin(ang2);
    }
    var cRe = new Float32Array(m);
    var cIm = new Float32Array(m);

    function cfft(re, im, inv) {
      var i, j, tmp;
      for (i = 0; i < m; i++) {
        j = bitrev[i];
        if (j > i) {
          tmp = re[i]; re[i] = re[j]; re[j] = tmp;
          tmp = im[i]; im[i] = im[j]; im[j] = tmp;
        }
      }
      for (i = 0; i < m; i += 2) {
        var r0 = re[i], i0 = im[i], r1 = re[i + 1], i1 = im[i + 1];
        re[i] = r0 + r1; im[i] = i0 + i1;
        re[i + 1] = r0 - r1; im[i + 1] = i0 - i1;
      }
      var s4 = inv ? 1.0 : -1.0;
      for (i = 0; i < m; i += 4) {
        var a0r = re[i], a0i = im[i], a2r = re[i + 2], a2i = im[i + 2];
        re[i] = a0r + a2r; im[i] = a0i + a2i;
        re[i + 2] = a0r - a2r; im[i + 2] = a0i - a2i;
        var a1r = re[i + 1], a1i = im[i + 1], a3r = re[i + 3], a3i = im[i + 3];
        var t3r = -s4 * a3i, t3i = s4 * a3r;
        re[i + 1] = a1r + t3r; im[i + 1] = a1i + t3i;
        re[i + 3] = a1r - t3r; im[i + 3] = a1i - t3i;
      }
      var sign = inv ? -1.0 : 1.0;
      for (var size = 8; size <= m; size <<= 1) {
        var hs = size >> 1;
        var step = m / size;
        for (i = 0; i < m; i += size) {
          for (var k = 0, idx = 0; k < hs; k++, idx += step) {
            var wr = cosM[idx], wi = sign * sinM[idx];
            var a = i + k, b = a + hs;
            var rb = re[b], ib = im[b];
            var tr = wr * rb - wi * ib;
            var ti = wr * ib + wi * rb;
            var ra = re[a], ia = im[a];
            re[b] = ra - tr; im[b] = ia - ti;
            re[a] = ra + tr; im[a] = ia + ti;
          }
        }
      }
    }

    return {
      n: n,
      forwardReal: function (x, outRe, outIm) {
        for (var i = 0; i < m; i++) {
          cRe[i] = x[2 * i];
          cIm[i] = x[2 * i + 1];
        }
        cfft(cRe, cIm, false);
        outRe[0] = cRe[0] + cIm[0]; outIm[0] = 0.0;
        outRe[m] = cRe[0] - cIm[0]; outIm[m] = 0.0;
        for (var k = 1; k <= q; k++) {
          var k2 = m - k;
          var r1 = cRe[k], i1 = cIm[k];
          var r2 = cRe[k2], i2 = cIm[k2];
          var xr = 0.5 * (r1 + r2), xi = 0.5 * (i1 - i2);
          var yr = 0.5 * (i1 + i2), yi = -0.5 * (r1 - r2);
          var wr = cosN[k], wi = sinN[k];
          var tr = wr * yr - wi * yi;
          var ti = wr * yi + wi * yr;
          outRe[k] = xr + tr; outIm[k] = xi + ti;
          if (k2 !== k) {
            outRe[k2] = xr - tr; outIm[k2] = -(xi - ti);
          }
        }
      },
      inverseReal: function (specRe, specIm, out) {
        cRe[0] = 0.5 * (specRe[0] + specRe[m]);
        cIm[0] = 0.5 * (specRe[0] - specRe[m]);
        for (var k = 1; k <= q; k++) {
          var k2 = m - k;
          var ar = specRe[k], ai = specIm[k];
          var br = specRe[k2], bi = specIm[k2];
          var xr = 0.5 * (ar + br), xi = 0.5 * (ai - bi);
          var dr = 0.5 * (ar - br), di = 0.5 * (ai + bi);
          var wr = cosN[k], wi = -sinN[k];
          var yr = wr * dr - wi * di;
          var yi = wr * di + wi * dr;
          cRe[k] = xr - yi; cIm[k] = xi + yr;
          if (k2 !== k) {
            cRe[k2] = xr + yi; cIm[k2] = -(xi - yr);
          }
        }
        cfft(cRe, cIm, true);
        var inv = 1.0 / m;
        for (var i = 0; i < m; i++) {
          out[2 * i] = cRe[i] * inv;
          out[2 * i + 1] = cIm[i] * inv;
        }
      }
    };
  }

  var RFFT_CACHE = {};
  function getRFFT(n) {
    if (!RFFT_CACHE[n]) RFFT_CACHE[n] = makeRFFT(n);
    return RFFT_CACHE[n];
  }
  var WIN_CACHE = {};
  function getHann(n) {
    if (!WIN_CACHE[n]) {
      var w = new Float32Array(n);
      for (var i = 0; i < n; i++) w[i] = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * i / n));
      WIN_CACHE[n] = w;
    }
    return WIN_CACHE[n];
  }

  function makeLifter(size, first) {
    var s = new Float32Array(size);
    for (var i = 0; i < size; i++) s[i] = 1.0 / (1.0 + (first + i) / 4.0);
    if (first === 0) s[0] = 2.0;
    return s;
  }

  function makeNoiseLifter(size, sibTaper) {
    var s = makeLifter(size, 0);
    if (!sibTaper) return s;
    var denom = Math.max(size - 16.0, 1.0);
    for (var q = 1; q < size; q++) {
      var t = (q - 16.0) / denom;
      if (t < 0.0) t = 0.0; else if (t > 1.0) t = 1.0;
      var tap = 0.25 + 0.75 * 0.5 * (1.0 + Math.cos(Math.PI * t));
      s[q] *= tap;
    }
    return s;
  }

  function makeRng(seed) {
    var s = (seed >>> 0) || 1;
    var spare = 0.0, hasSpare = false;
    function uni() {
      s = (s + 0x6D2B79F5) >>> 0;
      var t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
    }
    return function gaussian() {
      if (hasSpare) { hasSpare = false; return spare; }
      var u, v, r2;
      do {
        u = 2.0 * uni() - 1.0;
        v = 2.0 * uni() - 1.0;
        r2 = u * u + v * v;
      } while (r2 >= 1.0 || r2 === 0.0);
      var mul = Math.sqrt(-2.0 * Math.log(r2) / r2);
      spare = v * mul;
      hasSpare = true;
      return u * mul;
    };
  }

  var LUT_N = 8192;
  var INV_2PI = 0.5 / Math.PI;
  // Two extra entries: a tiny negative phase rounds up to exactly one full cycle.
  var SIN_LUT = new Float32Array(LUT_N + 2);
  var COS_LUT = new Float32Array(LUT_N + 2);
  for (var li = 0; li <= LUT_N + 1; li++) {
    var la = 2.0 * Math.PI * li / LUT_N;
    SIN_LUT[li] = Math.sin(la);
    COS_LUT[li] = Math.cos(la);
  }
  function fastSinCyc(cyc) {
    var p = (cyc - Math.floor(cyc)) * LUT_N;
    var i = p | 0;
    var s0 = SIN_LUT[i];
    return s0 + (p - i) * (SIN_LUT[i + 1] - s0);
  }
  function fastCosCyc(cyc) {
    var p = (cyc - Math.floor(cyc)) * LUT_N;
    var i = p | 0;
    var c0 = COS_LUT[i];
    return c0 + (p - i) * (COS_LUT[i + 1] - c0);
  }
  var LN2 = Math.LN2;
  var INV_LN2 = 1.0 / Math.LN2;
  var POW2_TAB = new Float64Array(32);
  for (var pi = 0; pi < 32; pi++) POW2_TAB[pi] = Math.pow(2, pi - 21);
  function fastExp(x) {
    if (x < -14.0) x = -14.0;
    else if (x > 6.0) x = 6.0;
    var k = Math.round(x * INV_LN2);
    var f = x - k * LN2;
    var p = 1.0 + f * (1.0 + f * (0.5 + f * (0.16666666666666666 + f * (0.041666666666666664 + f * 0.008333333333333333))));
    return p * POW2_TAB[k + 21];
  }

  function pulseTrain(f0, sr, hop, limit, cfg, vowelMask, rng, thetaOut, useSplitBand) {
    var frames = f0.length;
    var samples = frames * hop;
    var out = new Float32Array(samples);
    var cycleInt = 0;
    var invSr = 1.0 / sr;
    var invHop = 1.0 / hop;
    var maxLimitSr = limit * sr;
    var hasDualLimit = !!(cfg && !useSplitBand && vowelMask && typeof cfg.open_limit === "number" && typeof cfg.consonant_limit === "number");
    var openLim = hasDualLimit ? Math.min(maxLimitSr, cfg.open_limit) : maxLimitSr;
    var consLim = hasDualLimit ? Math.min(maxLimitSr, cfg.consonant_limit) : maxLimitSr;
    var f0Min = (cfg && typeof cfg.f0_min === "number") ? cfg.f0_min : 1.0;
    var f0Max = (cfg && typeof cfg.f0_max === "number") ? cfg.f0_max : 0.0;
    var jitter = (cfg && typeof cfg.jitter === "number" && cfg.jitter > 0.0) ? cfg.jitter : 0.0;
    var shimmer = (cfg && typeof cfg.shimmer === "number" && cfg.shimmer > 0.0) ? cfg.shimmer : 0.0;
    var clampF0 = function (v) {
      if (v < f0Min) v = f0Min;
      if (f0Max > 0.0 && v > f0Max) v = f0Max;
      return v < 1.0 ? 1.0 : v;
    };
    for (var f = 0; f < frames; f++) {
      var f0Here = clampF0(f0[f]);
      var f0Next = clampF0(f + 1 < frames ? f0[f + 1] : f0[f]);
      if (jitter > 0.0 && rng) {
        f0Here = clampF0(f0Here * (1.0 + jitter * rng()));
      }
      var amp = (shimmer > 0.0 && rng) ? Math.max(0.2, 1.0 + shimmer * rng()) : 1.0;
      var limHere = hasDualLimit ? (consLim + (openLim - consLim) * Math.max(0.0, Math.min(1.0, vowelMask[f]))) : maxLimitSr;
      var limNext = hasDualLimit ? (consLim + (openLim - consLim) * Math.max(0.0, Math.min(1.0, vowelMask[f + 1 < frames ? f + 1 : f]))) : maxLimitSr;
      var limStep = (limNext - limHere) * invHop;
      var ratio = Math.pow(f0Next / f0Here, invHop);
      var freq = f0Here;
      var lim = limHere;
      var within = 0.0;
      var base = f * hop;
      var startFrac = cycleInt / PHASE_STEPS;
      for (var s = 0; s < hop; s++) {
        within += freq * invSr;
        var cyc = within + startFrac;
        var fracCyc = cyc - (cyc | 0);
        if (thetaOut) thetaOut[base + s] = 2.0 * Math.PI * fracCyc;
        var harm = lim / freq;
        if (harm < 1.0) harm = 1.0;
        var whole = harm | 0;
        var denom = 2.0 * fastSinCyc(0.5 * fracCyc);
        var core;
        if (denom > -1e-5 && denom < 1e-5) {
          core = whole;
        } else {
          core = fastSinCyc((whole + 0.5) * fracCyc) / denom - 0.5;
        }
        var val = core + (harm - whole) * fastCosCyc((whole + 1.0) * fracCyc);
        out[base + s] = val * Math.sqrt(2.0 / harm) * amp;
        freq *= ratio;
        lim += limStep;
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

  // Smooth sub-frame gains matching NepaliSourceFilterHead (gain_smooth_h / gain_smooth_n)
  function extractSmoothedGains(coeffs, frames, steps, split, stride, isHarmonic) {
    var n = frames * steps;
    var raw = new Float32Array(n);
    for (var f = 0; f < frames; f++) {
      var base = f * stride + split;
      for (var s = 0; s < steps; s++) raw[f * steps + s] = coeffs[base + s];
    }
    var out = new Float32Array(n);
    if (n <= 1) { if (n === 1) out[0] = raw[0]; return out; }
    if (isHarmonic) {
      // [0.25, 0.50, 0.25] with replicate pad
      for (var i = 0; i < n; i++) {
        var xm1 = i > 0 ? raw[i - 1] : raw[0];
        var xp1 = i + 1 < n ? raw[i + 1] : raw[n - 1];
        out[i] = 0.25 * xm1 + 0.50 * raw[i] + 0.25 * xp1;
      }
    } else {
      // [0.125, 0.25, 0.25, 0.25, 0.125] with replicate pad
      for (var j = 0; j < n; j++) {
        var m2 = j >= 2 ? raw[j - 2] : raw[0];
        var m1 = j >= 1 ? raw[j - 1] : raw[0];
        var p1 = j + 1 < n ? raw[j + 1] : raw[n - 1];
        var p2 = j + 2 < n ? raw[j + 2] : raw[n - 1];
        out[j] = 0.125 * m2 + 0.25 * m1 + 0.25 * raw[j] + 0.25 * p1 + 0.125 * p2;
      }
    }
    return out;
  }

  function filterBranch(src, frames, nSub, fftSize, hopSize, window, isHarmonic, coeffs, f0Hz, c, phaseDepth, rng) {
    var rfft = getRFFT(fftSize);
    var half = fftSize >> 1;
    var bins = half + 1;
    var samples = src.length;
    var pad = fftSize >> 1;
    var out = new Float32Array(samples);
    var wSum = new Float32Array(samples);
    var xBuf = new Float32Array(fftSize);
    var specRe = new Float32Array(bins);
    var specIm = new Float32Array(bins);
    var respRe = new Float32Array(bins);
    var respIm = new Float32Array(bins);

    var sr = c.sample_rate || 24000;
    var frameHop = c.hop || 256;
    var steps = frameHop / hopSize;
    var cepCausal = isHarmonic ? (c.cep_causal || 80) : (c.noise_cep || 32);
    var cepAnti = isHarmonic ? (c.cep_anti || 16) : 0;
    var split = cepCausal + cepAnti;
    var stride = split + steps;

    var useSibTaper = c.noise_sib_taper !== false;
    var useGainSmooth = c.gain_smooth !== false;
    var cLift = isHarmonic ? makeLifter(cepCausal, 0) : makeNoiseLifter(cepCausal, useSibTaper);
    var aLift = isHarmonic && cepAnti > 0 ? makeLifter(cepAnti, 1) : null;

    var adaptiveLifter = (isHarmonic && typeof c.adaptive_lifter === "number") ? c.adaptive_lifter : 0.0;
    var f0Min = c.f0_min || 50.0;
    var sharpen = (isHarmonic && typeof c.sharpen === "number") ? c.sharpen : 1.0;
    var sharpFrom = c.sharpen_from || 8;
    var sharpTo = Math.min(cepCausal, c.sharpen_to || 44);

    var gains = useGainSmooth ? extractSmoothedGains(coeffs, frames, steps, split, stride, isHarmonic) : null;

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
    var subTotal = frames * steps + 1;
    var scalePos = frames / subTotal;

    for (var sf = 0; sf < nSub; sf++) {
      var sfC = sf < subTotal ? sf : subTotal - 1;
      // Match PyTorch F.interpolate(..., mode="linear", align_corners=False)
      var srcPos = (sfC + 0.5) * scalePos - 0.5;
      if (srcPos < 0.0) srcPos = 0.0;
      else if (srcPos > last) srcPos = last;
      var i0 = srcPos | 0;
      var i1 = i0 < last ? i0 + 1 : last;
      var frac = srcPos - i0;
      var w0 = 1.0 - frac;
      var b0 = i0 * stride;
      var b1 = i1 * stride;

      var gIdx = sf < frames * steps ? sf : frames * steps - 1;
      var gainVal;
      if (gains) {
        gainVal = gains[gIdx];
      } else {
        var gHere = Math.min((gIdx / steps) | 0, last);
        gainVal = coeffs[gHere * stride + split + (gIdx % steps)];
      }

      if (isHarmonic) {
        xBuf.fill(0, cepCausal, fftSize - cepAnti);
        xBuf[0] = (w0 * coeffs[b0] + frac * coeffs[b1]) * cLift[0] + gainVal;
        if (adaptiveLifter > 0.0) {
          var f0Val = w0 * f0Hz[i0] + frac * f0Hz[i1];
          if (f0Val < f0Min) f0Val = f0Min;
          var t0 = sr / f0Val;
          var aStart = adaptiveLifter * t0;
          var aSpan = (1.0 - adaptiveLifter) * t0;
          if (aSpan < 1.0) aSpan = 1.0;
          var invSpan = 1.0 / aSpan;
          for (var i = 1; i < cepCausal; i++) {
            var v = (w0 * coeffs[b0 + i] + frac * coeffs[b1 + i]) * cLift[i];
            if (i > aStart) {
              var ph = (i - aStart) * invSpan;
              if (ph >= 1.0) v = 0.0;
              else v *= 0.5 * (1.0 + Math.cos(Math.PI * ph));
            }
            if (sharpen !== 1.0 && i >= sharpFrom && i < sharpTo) v *= sharpen;
            xBuf[i] = v;
          }
        } else {
          for (var i2 = 1; i2 < cepCausal; i2++) {
            var v2 = (w0 * coeffs[b0 + i2] + frac * coeffs[b1 + i2]) * cLift[i2];
            if (sharpen !== 1.0 && i2 >= sharpFrom && i2 < sharpTo) v2 *= sharpen;
            xBuf[i2] = v2;
          }
        }
        for (var a = 0; a < cepAnti; a++) {
          xBuf[fftSize - 1 - a] = (w0 * coeffs[b0 + cepCausal + a] + frac * coeffs[b1 + cepCausal + a]) * aLift[a];
        }
        rfft.forwardReal(xBuf, specRe, specIm);
        if (pKernel) {
          var kw2 = pKernel.length;
          if (kw2 === 5) {
            var pr0 = pRing[0], pr1 = pRing[1], pr2 = pRing[2], pr3 = pRing[3], pr4 = pRing[4];
            var pk0 = pKernel[0], pk1 = pKernel[1], pk2 = pKernel[2], pk3 = pKernel[3], pk4 = pKernel[4];
            for (var b2 = 0; b2 < bins; b2++) {
              var mag = fastExp(specRe[b2]);
              var sm = pk0 * pr0[b2] + pk1 * pr1[b2] + pk2 * pr2[b2] + pk3 * pr3[b2] + pk4 * pr4[b2];
              var cyc = (specIm[b2] + sm * pRamp[b2]) * INV_2PI;
              var p = (cyc - Math.floor(cyc)) * LUT_N;
              var idxL = p | 0;
              var fracL = p - idxL;
              var c0 = COS_LUT[idxL], s0 = SIN_LUT[idxL];
              respRe[b2] = mag * (c0 + fracL * (COS_LUT[idxL + 1] - c0));
              respIm[b2] = mag * (s0 + fracL * (SIN_LUT[idxL + 1] - s0));
            }
          } else {
            for (var b2b = 0; b2b < bins; b2b++) {
              var magB = fastExp(specRe[b2b]);
              var smB = 0.0;
              for (var ki = 0; ki < kw2; ki++) smB += pKernel[ki] * pRing[ki][b2b];
              var cycB = (specIm[b2b] + smB * pRamp[b2b]) * INV_2PI;
              respRe[b2b] = magB * fastCosCyc(cycB);
              respIm[b2b] = magB * fastSinCyc(cycB);
            }
          }
          var recycled = pRing.shift();
          for (var rb = 0; rb < bins; rb++) recycled[rb] = rng();
          pRing.push(recycled);
        } else {
          for (var b3 = 0; b3 < bins; b3++) {
            var mag3 = fastExp(specRe[b3]);
            var cyc3 = specIm[b3] * INV_2PI;
            respRe[b3] = mag3 * fastCosCyc(cyc3);
            respIm[b3] = mag3 * fastSinCyc(cyc3);
          }
        }
      } else {
        xBuf.fill(0, cepCausal, fftSize);
        xBuf[0] = (w0 * coeffs[b0] + frac * coeffs[b1]) * cLift[0] + gainVal;
        for (var ni = 1; ni < cepCausal; ni++) {
          xBuf[ni] = (w0 * coeffs[b0 + ni] + frac * coeffs[b1 + ni]) * cLift[ni];
        }
        rfft.forwardReal(xBuf, specRe, specIm);
        for (var b4 = 0; b4 < bins; b4++) {
          var mag4 = fastExp(specRe[b4]);
          var cyc4 = specIm[b4] * INV_2PI;
          respRe[b4] = mag4 * fastCosCyc(cyc4);
          respIm[b4] = mag4 * fastSinCyc(cyc4);
        }
      }

      var center = sf * hopSize - pad;
      for (var t2 = 0; t2 < fftSize; t2++) {
        var si = center + t2;
        xBuf[t2] = (si >= 0 && si < samples) ? src[si] * window[t2] : 0.0;
      }
      rfft.forwardReal(xBuf, specRe, specIm);

      specRe[0] *= respRe[0]; specIm[0] = 0.0;
      specRe[half] *= respRe[half]; specIm[half] = 0.0;
      for (var k = 1; k < half; k++) {
        var xr = specRe[k], xi = specIm[k];
        var rr = respRe[k], ri = respIm[k];
        specRe[k] = xr * rr - xi * ri;
        specIm[k] = xr * ri + xi * rr;
      }
      rfft.inverseReal(specRe, specIm, xBuf);

      for (var o = 0; o < fftSize; o++) {
        var di = center + o;
        if (di >= 0 && di < samples) {
          var w = window[o];
          out[di] += xBuf[o] * w;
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
    var leadEnd = qLead > 0 ? Math.min(samples, Math.ceil(qLead + Math.max(1.0, qLead))) : 0;
    var trailStart = qTrail > 0 ? Math.max(0, Math.floor(end - qTrail - Math.max(1.0, qTrail))) : Math.max(0, Math.floor(end));
    for (var i = 0; i < leadEnd; i++) {
      var up = Math.max(0, Math.min(1, (i - qLead) / Math.max(1.0, qLead)));
      var dn = qTrail > 0 ? Math.max(0, Math.min(1, (end - qTrail - i) / Math.max(1.0, qTrail))) : (end - i > 0 ? 1.0 : 0.0);
      wav[i] *= (0.5 - 0.5 * Math.cos(Math.PI * up)) * (0.5 - 0.5 * Math.cos(Math.PI * dn));
    }
    var i2 = Math.max(leadEnd, trailStart);
    for (var j = i2; j < samples; j++) {
      var dn2 = qTrail > 0 ? Math.max(0, Math.min(1, (end - qTrail - j) / Math.max(1.0, qTrail))) : (end - j > 0 ? 1.0 : 0.0);
      wav[j] *= 0.5 - 0.5 * Math.cos(Math.PI * dn2);
    }
  }

  function mixSplitBand(pulses, bNoise, mvfHz, fftSize, hopSize, sr) {
    var samples = pulses.length;
    var rfft = getRFFT(fftSize);
    var window = getHann(fftSize);
    var half = fftSize >> 1;
    var bins = half + 1;
    var pad = half;
    var tSpec = Math.floor(samples / hopSize) + 1;
    var mvfLen = mvfHz.length;

    var freqs = new Float32Array(bins);
    var rumble = new Float32Array(bins);
    var freqStep = sr / fftSize;
    for (var b = 0; b < bins; b++) {
      var f = b * freqStep;
      freqs[b] = f;
      rumble[b] = 1.0 / (1.0 + Math.exp(-(f - 90.0) / 12.0));
    }

    var xBuf = new Float32Array(fftSize);
    var pRe = new Float32Array(bins), pIm = new Float32Array(bins);
    var bRe = new Float32Array(bins), bIm = new Float32Array(bins);
    var out = new Float32Array(samples);
    var wSum = new Float32Array(samples);

    for (var sf = 0; sf < tSpec; sf++) {
      var mvfIdx = Math.floor(sf * mvfLen / tSpec);
      if (mvfIdx >= mvfLen) mvfIdx = mvfLen - 1;
      var lim = mvfHz[mvfIdx];
      var center = sf * hopSize - pad;

      for (var t2 = 0; t2 < fftSize; t2++) {
        var si2 = center + t2;
        xBuf[t2] = (si2 >= 0 && si2 < samples) ? bNoise[si2] * window[t2] : 0.0;
      }
      rfft.forwardReal(xBuf, bRe, bIm);

      if (lim <= 10.0) {
        for (var k0 = 0; k0 < bins; k0++) {
          var r0 = rumble[k0];
          pRe[k0] = bRe[k0] * r0;
          pIm[k0] = bIm[k0] * r0;
        }
      } else {
        for (var t = 0; t < fftSize; t++) {
          var si = center + t;
          xBuf[t] = (si >= 0 && si < samples) ? pulses[si] * window[t] : 0.0;
        }
        rfft.forwardReal(xBuf, pRe, pIm);

        var width = lim > 2000.0 ? 1600.0 : 400.0;
        var edgeLo = lim - 0.5 * width;
        var invW = 1.0 / width;
        for (var k = 0; k < bins; k++) {
          var u = (freqs[k] - edgeLo) * invW;
          var keep;
          if (u <= 0.0) keep = 1.0;
          else if (u >= 1.0) keep = 0.0;
          else keep = 0.5 * (1.0 + Math.cos(Math.PI * u));
          var otherSq = 1.0 - keep * keep;
          var other = (otherSq > 0.0 ? Math.sqrt(otherSq) : 0.0) * rumble[k];
          pRe[k] = pRe[k] * keep + bRe[k] * other;
          pIm[k] = pIm[k] * keep + bIm[k] * other;
        }
      }
      pIm[0] = 0.0;
      pIm[half] = 0.0;
      rfft.inverseReal(pRe, pIm, xBuf);

      for (var o = 0; o < fftSize; o++) {
        var di = center + o;
        if (di >= 0 && di < samples) {
          var w = window[o];
          out[di] += xBuf[o] * w;
          wSum[di] += w * w;
        }
      }
    }
    for (var idx = 0; idx < samples; idx++) {
      out[idx] = wSum[idx] > 1e-8 ? out[idx] / wSum[idx] : 0.0;
    }
    return out;
  }

  function synthesize(hCoeffs, nCoeffs, f0Hz, frames, leadFrames, trailFrames, cfg, seed, vowelMask, mvfHz, hissMask) {
    var sr = cfg.sample_rate || 24000;
    var hop = cfg.hop || 256;
    var synthFft = cfg.synth_fft || 512;
    var synthHop = cfg.synth_hop || 128;
    var noiseFft = cfg.noise_fft || 256;
    var noiseHop = cfg.noise_hop || 64;
    var limit = cfg.harmonic_limit || 0.47;
    var pnDepth = (typeof cfg.phase_noise === "number") ? cfg.phase_noise : 0.0;
    var samples = frames * hop;

    var breathDepth = (typeof cfg.breath_depth === "number" && cfg.breath_depth > 0.0) ? cfg.breath_depth : 0.0;
    var breathKappa = (typeof cfg.breath_kappa === "number" && cfg.breath_kappa > 0.0) ? cfg.breath_kappa : 0.0;
    var thetaOut = (breathDepth > 0.0 && breathKappa > 0.0) ? new Float32Array(samples) : null;

    var useSplitBand = !!(mvfHz && mvfHz.length > 0 && cfg.split_band !== false);

    var jsRng = ((typeof cfg.jitter === "number" && cfg.jitter > 0) || (typeof cfg.shimmer === "number" && cfg.shimmer > 0)) ? makeRng((seed | 0) + 7919) : null;
    var pulses = pulseTrain(f0Hz, sr, hop, limit, cfg, vowelMask, jsRng, thetaOut, useSplitBand);
    // no voice inside s, sh and ch (it sounds rough): noise of the same strength instead; split-band voices do this themselves
    if (hissMask && !useSplitBand) {
      var hRng = makeRng((seed | 0) + 31337), hScale = Math.sqrt(0.5 / limit);
      for (var hf = 1; hf + 1 < frames; hf++) {
        if (hissMask[hf - 1] && hissMask[hf] && hissMask[hf + 1]) {
          for (var hs = hf * hop, hEnd = hs + hop; hs < hEnd; hs++) pulses[hs] = hRng() * hScale;
        }
      }
    }
    var nzRng = makeRng((seed | 0) + 17);
    var nz = new Float32Array(samples);
    for (var i = 0; i < samples; i++) nz[i] = nzRng();
    if (breathDepth > 0.0) {
      if (thetaOut) {
        var gate = new Float32Array(samples);
        var gSq = 0.0;
        for (var gi = 0; gi < samples; gi++) {
          var gv = Math.exp(breathKappa * (Math.cos(thetaOut[gi] + 0.5 * Math.PI) - 1.0));
          gate[gi] = gv;
          gSq += gv * gv;
        }
        var gRms = Math.sqrt(gSq / Math.max(1, samples));
        if (gRms < 1e-6) gRms = 1e-6;
        var invG = 1.0 / gRms;
        var bKeep = 1.0 - breathDepth;
        for (var bi = 0; bi < samples; bi++) {
          nz[bi] *= bKeep + breathDepth * (gate[bi] * invG);
        }
      } else {
        var bMod = 1.0 - 0.5 * breathDepth;
        for (var bi2 = 0; bi2 < samples; bi2++) {
          nz[bi2] *= bMod + 0.5 * breathDepth * (1.0 + Math.tanh(pulses[bi2]));
        }
      }
    }

    var mixedSource = pulses;
    if (useSplitBand && samples > 0) {
      var bRng = makeRng((seed | 0) + 31337);
      var bScale = Math.sqrt(0.5 / limit);
      var bNoise = new Float32Array(samples);
      for (var bn = 0; bn < samples; bn++) bNoise[bn] = bRng() * bScale;
      mixedSource = mixSplitBand(pulses, bNoise, mvfHz, synthFft, synthHop, sr);
    }

    var pRng = pnDepth > 0 ? makeRng((seed | 0) + 104729) : null;

    var hSteps = Math.floor(hop / synthHop);
    var nSteps = Math.floor(hop / noiseHop);
    var hOut = filterBranch(mixedSource, frames, hSteps * frames + 3, synthFft, synthHop, getHann(synthFft), true, hCoeffs, f0Hz, cfg, pnDepth, pRng);
    var nOut = filterBranch(nz, frames, nSteps * frames + 3, noiseFft, noiseHop, getHann(noiseFft), false, nCoeffs, f0Hz, cfg, 0.0, null);

    var nScale = (typeof cfg.noise_scale === "number") ? cfg.noise_scale : 1.0;
    if (nScale !== 1.0) {
      for (var ns = 0; ns < samples; ns++) nOut[ns] *= nScale;
    }

    if (vowelMask && typeof cfg.noise_cap_db === "number" && frames > 0) {
      var capLin = Math.pow(10.0, cfg.noise_cap_db / 10.0);
      var capFrame = new Float32Array(frames);
      for (var f = 0; f < frames; f++) {
        if (vowelMask[f] > 0.5) {
          var hp = 0.0, np = 0.0, b0 = f * hop;
          for (var s = 0; s < hop; s++) {
            var hv = hOut[b0 + s], nv = nOut[b0 + s];
            hp += hv * hv; np += nv * nv;
          }
          var ratio = (hp * capLin) / Math.max(np, 1e-20 * hop);
          capFrame[f] = ratio < 1.0 ? Math.sqrt(ratio) : 1.0;
        } else {
          capFrame[f] = 1.0;
        }
      }
      var lastF = frames - 1;
      var invHop = 1.0 / hop;
      for (var si = 0; si < samples; si++) {
        var pos = (si + 0.5) * invHop - 0.5;
        if (pos < 0.0) pos = 0.0; else if (pos > lastF) pos = lastF;
        var fi0 = pos | 0;
        var fi1 = fi0 < lastF ? fi0 + 1 : lastF;
        var fr = pos - fi0;
        nOut[si] *= (1.0 - fr) * capFrame[fi0] + fr * capFrame[fi1];
      }
    }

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

  root.LayaSF = { synthesize: synthesize };
})(typeof self !== "undefined" ? self : (typeof window !== "undefined" ? window : globalThis));

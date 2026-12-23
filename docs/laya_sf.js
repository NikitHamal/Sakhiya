/* Sakhiya Laya source-filter harmonic+noise vocoder in pure JS.
 * Exposes window.LayaSF = { synthesize(hCoeffs, nCoeffs, f0Hz, frames, leadFrames, trailFrames, cfg, seed, vowelMask, mvfHz, hissMask) }.
 * Matches NepaliSourceFilterHead (adaptive lifter, raised-cosine noise taper, smoothed sub-frame gains,
 * split-band voicing-gated pulse zeroing & noise cross-fade, optional formant sharpening & vowel noise_cap_db)
 * with radix-4 Real-FFT (N/2 CFFT), cached Hann/lifters, LUT trig/exp, and batch Box-Muller RNG.
 */
(function (root) {
  "use strict";

  var PHASE_STEPS = 1 << 24;

  // High-resolution sine LUT (8192 entries + 1 guard) with linear interpolation (max error < 7.5e-8).
  var TRIG_SIZE = 8192;
  var TRIG_MASK = TRIG_SIZE - 1;
  var TRIG_QUARTER = TRIG_SIZE >> 2;
  var HALF_TRIG_SIZE = TRIG_SIZE * 0.5;
  var RAD_TO_LUT = TRIG_SIZE / (2.0 * Math.PI);
  var SIN_LUT = new Float64Array(TRIG_SIZE + 1);
  for (var _ti = 0; _ti <= TRIG_SIZE; _ti++) {
    SIN_LUT[_ti] = Math.sin(2.0 * Math.PI * _ti / TRIG_SIZE);
  }

  // Fast exp(x) for x in [-14, 6]: exp(x) = 2^k * 2^f via 2^k table + 1024-entry 2^f LUT (rel err < 6e-8).
  var EXP_LOG2E = Math.LOG2E;
  var EXP_INT_OFFSET = 22;
  var POW2_INT = new Float64Array(36);
  for (var _ei = 0; _ei < 36; _ei++) {
    POW2_INT[_ei] = Math.pow(2.0, _ei - EXP_INT_OFFSET);
  }
  var EXP_FRAC_SIZE = 1024;
  var POW2_FRAC = new Float64Array(EXP_FRAC_SIZE + 1);
  for (var _ef = 0; _ef <= EXP_FRAC_SIZE; _ef++) {
    POW2_FRAC[_ef] = Math.pow(2.0, _ef / EXP_FRAC_SIZE);
  }

  // Real-signal FFT of even length n = 2*m, computed via an m-point radix-4 complex FFT
  // (with optional initial radix-2 stage when log2(m) is odd) and fused digit-reversal on input packing.
  function makeRealFFT(n) {
    var m = n >> 1;
    var mHalf = m >> 1;
    var bits = Math.round(Math.log2(m));
    var oddBits = (bits & 1) === 1;

    // Radix-4 (and trailing radix-2 if oddBits) digit-reversal table for size m
    var perm = new Uint16Array(m);
    for (var i = 0; i < m; i++) {
      var x = i, r = 0, rem = bits;
      while (rem >= 2) {
        r = (r << 2) | (x & 3);
        x >>= 2;
        rem -= 2;
      }
      if (rem === 1) r = (r << 1) | (x & 1);
      perm[i] = r;
    }

    // Contiguous radix-4 stage twiddles: for each stage sz, store W^k, W^(2k), W^(3k) for k=0..q-1
    var firstR4 = oddBits ? 8 : 4;
    var r4Stages = [];
    for (var sz = firstR4; sz <= m; sz <<= 2) {
      var q = sz >> 2;
      var tw = new Float32Array(q * 6); // [c1, s1, c2, s2, c3, s3] per k
      var step = -2.0 * Math.PI / sz;
      for (var k = 0; k < q; k++) {
        var a1 = step * k;
        var a2 = a1 * 2.0;
        var a3 = a1 * 3.0;
        var o = k * 6;
        tw[o] = Math.cos(a1); tw[o + 1] = Math.sin(a1);
        tw[o + 2] = Math.cos(a2); tw[o + 3] = Math.sin(a2);
        tw[o + 4] = Math.cos(a3); tw[o + 5] = Math.sin(a3);
      }
      r4Stages.push({ sz: sz, q: q, tw: tw });
    }

    // Unpack/pack twiddles W_n^k = exp(-i * 2*pi*k / n) for k = 0..mHalf
    var uCos = new Float32Array(mHalf + 1);
    var uSin = new Float32Array(mHalf + 1);
    for (var uk = 0; uk <= mHalf; uk++) {
      var uang = -2.0 * Math.PI * uk / n;
      uCos[uk] = Math.cos(uang);
      uSin[uk] = Math.sin(uang);
    }

    var zRe = new Float32Array(m);
    var zIm = new Float32Array(m);
    var invM = 1.0 / m;

    // Assumes zRe/zIm are already stored in perm[] order!
    function complexForwardPermuted(re, im) {
      var i;
      if (oddBits) {
        // Initial radix-2 stage (size 2)
        for (i = 0; i < m; i += 2) {
          var a0r = re[i], a0i = im[i];
          var b0r = re[i + 1], b0i = im[i + 1];
          re[i] = a0r + b0r; im[i] = a0i + b0i;
          re[i + 1] = a0r - b0r; im[i + 1] = a0i - b0i;
        }
      } else {
        // Initial radix-4 stage (size 4, all twiddles = 1)
        for (i = 0; i < m; i += 4) {
          var r0 = re[i], i0 = im[i];
          var r1 = re[i + 1], i1 = im[i + 1];
          var r2 = re[i + 2], i2 = im[i + 2];
          var r3 = re[i + 3], i3 = im[i + 3];
          var t0r = r0 + r2, t0i = i0 + i2;
          var t1r = r0 - r2, t1i = i0 - i2;
          var t2r = r1 + r3, t2i = i1 + i3;
          var t3r = r1 - r3, t3i = i1 - i3;
          re[i] = t0r + t2r; im[i] = t0i + t2i;
          re[i + 1] = t1r + t3i; im[i + 1] = t1i - t3r;
          re[i + 2] = t0r - t2r; im[i + 2] = t0i - t2i;
          re[i + 3] = t1r - t3i; im[i + 3] = t1i + t3r;
        }
      }
      var startStage = oddBits ? 0 : 1;
      for (var st = startStage; st < r4Stages.length; st++) {
        var stage = r4Stages[st];
        var sz2 = stage.sz;
        var q2 = stage.q;
        var q2x2 = q2 << 1;
        var q2x3 = q2x2 + q2;
        var tw2 = stage.tw;
        for (i = 0; i < m; i += sz2) {
          // k = 0: all twiddles are (1, 0)
          var p0 = i, p1 = i + q2, p2 = i + q2x2, p3 = i + q2x3;
          var a0r0 = re[p0], a0i0 = im[p0];
          var a1r0 = re[p1], a1i0 = im[p1];
          var a2r0 = re[p2], a2i0 = im[p2];
          var a3r0 = re[p3], a3i0 = im[p3];
          var u0r0 = a0r0 + a2r0, u0i0 = a0i0 + a2i0;
          var u1r0 = a0r0 - a2r0, u1i0 = a0i0 - a2i0;
          var u2r0 = a1r0 + a3r0, u2i0 = a1i0 + a3i0;
          var u3r0 = a1r0 - a3r0, u3i0 = a1i0 - a3i0;
          re[p0] = u0r0 + u2r0; im[p0] = u0i0 + u2i0;
          re[p1] = u1r0 + u3i0; im[p1] = u1i0 - u3r0;
          re[p2] = u0r0 - u2r0; im[p2] = u0i0 - u2i0;
          re[p3] = u1r0 - u3i0; im[p3] = u1i0 + u3r0;

          for (var k2 = 1, to = 6; k2 < q2; k2++, to += 6) {
            var q0 = i + k2, q1 = q0 + q2, qp2 = q0 + q2x2, qp3 = q0 + q2x3;
            var x0r = re[q0], x0i = im[q0];
            var x1r = re[q1], x1i = im[q1];
            var x2r = re[qp2], x2i = im[qp2];
            var x3r = re[qp3], x3i = im[qp3];

            var c1 = tw2[to], s1 = tw2[to + 1];
            var c2 = tw2[to + 2], s2 = tw2[to + 3];
            var c3 = tw2[to + 4], s3 = tw2[to + 5];

            var b1r = c1 * x1r - s1 * x1i, b1i = c1 * x1i + s1 * x1r;
            var b2r = c2 * x2r - s2 * x2i, b2i = c2 * x2i + s2 * x2r;
            var b3r = c3 * x3r - s3 * x3i, b3i = c3 * x3i + s3 * x3r;

            var t0r2 = x0r + b2r, t0i2 = x0i + b2i;
            var t1r2 = x0r - b2r, t1i2 = x0i - b2i;
            var t2r2 = b1r + b3r, t2i2 = b1i + b3i;
            var t3r2 = b1r - b3r, t3i2 = b1i - b3i;

            re[q0] = t0r2 + t2r2; im[q0] = t0i2 + t2i2;
            re[q1] = t1r2 + t3i2; im[q1] = t1i2 - t3r2;
            re[qp2] = t0r2 - t2r2; im[qp2] = t0i2 - t2i2;
            re[qp3] = t1r2 - t3i2; im[qp3] = t1i2 + t3r2;
          }
        }
      }
    }

    function unpackForward(outRe, outIm) {
      complexForwardPermuted(zRe, zIm);
      var z0r = zRe[0], z0i = zIm[0];
      outRe[0] = z0r + z0i;
      outIm[0] = 0.0;
      outRe[m] = z0r - z0i;
      outIm[m] = 0.0;

      for (var k = 1; k < mHalf; k++) {
        var mk = m - k;
        var ar = zRe[k], ai = zIm[k];
        var br = zRe[mk], bi = -zIm[mk];
        var er = 0.5 * (ar + br);
        var ei = 0.5 * (ai + bi);
        var or = 0.5 * (ai - bi);
        var oi = -0.5 * (ar - br);
        var wr = uCos[k], wi = uSin[k];
        var tr = wr * or - wi * oi;
        var ti = wr * oi + wi * or;
        outRe[k] = er + tr;
        outIm[k] = ei + ti;
        outRe[mk] = er - tr;
        outIm[mk] = ti - ei;
      }
      var hr = zRe[mHalf], hi = zIm[mHalf];
      outRe[mHalf] = hr;
      outIm[mHalf] = -hi;
    }

    return {
      n: n,
      m: m,
      invM: invM,
      perm: perm,
      zRe: zRe,
      zIm: zIm,
      unpackForward: unpackForward,
      inverseRealIntoOLA: function (inRe, inIm, out, wSum, center, samples, winInvM, windowSq) {
        // Pack conj(Z[k]) directly into perm[] slots!
        var x0 = inRe[0], xm = inRe[m];
        zRe[0] = 0.5 * (x0 + xm);
        zIm[0] = -0.5 * (x0 - xm);

        for (var k = 1; k < mHalf; k++) {
          var mk = m - k;
          var xkr = inRe[k], xki = inIm[k];
          var xmr = inRe[mk], xmi = -inIm[mk];
          var er = 0.5 * (xkr + xmr);
          var ei = 0.5 * (xki + xmi);
          var dr = 0.5 * (xkr - xmr);
          var di = 0.5 * (xki - xmi);
          var wr = uCos[k], wi = uSin[k];
          var or = wr * dr + wi * di;
          var oi = wr * di - wi * dr;
          var pk = perm[k];
          var pmk = perm[mk];
          zRe[pk] = er - oi;
          zIm[pk] = -(ei + or);
          zRe[pmk] = er + oi;
          zIm[pmk] = ei - or;
        }
        var ph = perm[mHalf];
        zRe[ph] = inRe[mHalf];
        zIm[ph] = inIm[mHalf];

        complexForwardPermuted(zRe, zIm);

        if (center >= 0 && center + n <= samples) {
          for (var j = 0; j < m; j++) {
            var j2 = j << 1;
            var di0 = center + j2;
            out[di0] += zRe[j] * winInvM[j2];
            out[di0 + 1] -= zIm[j] * winInvM[j2 + 1];
            wSum[di0] += windowSq[j2];
            wSum[di0 + 1] += windowSq[j2 + 1];
          }
        } else {
          for (var jb = 0; jb < m; jb++) {
            var jb2 = jb << 1;
            var d0 = center + jb2;
            var d1 = d0 + 1;
            if (d0 >= 0 && d0 < samples) {
              out[d0] += zRe[jb] * winInvM[jb2];
              wSum[d0] += windowSq[jb2];
            }
            if (d1 >= 0 && d1 < samples) {
              out[d1] -= zIm[jb] * winInvM[jb2 + 1];
              wSum[d1] += windowSq[jb2 + 1];
            }
          }
        }
      }
    };
  }

  var FFT_CACHE = {};
  function getRealFFT(n) {
    if (!FFT_CACHE[n]) FFT_CACHE[n] = makeRealFFT(n);
    return FFT_CACHE[n];
  }

  var HANN_CACHE = {};
  function getHannWindow(n) {
    if (!HANN_CACHE[n]) {
      var w = new Float32Array(n);
      var w2 = new Float32Array(n);
      var wInvM = new Float32Array(n);
      var invM = 2.0 / n;
      var step = 2.0 * Math.PI / n;
      for (var i = 0; i < n; i++) {
        var v = 0.5 * (1.0 - Math.cos(step * i));
        w[i] = v;
        w2[i] = v * v;
        wInvM[i] = v * invM;
      }
      HANN_CACHE[n] = { w: w, w2: w2, wInvM: wInvM };
    }
    return HANN_CACHE[n];
  }

  var LIFTER_CACHE = {};
  function getLifter(size, first) {
    var key = size + ":" + first;
    if (!LIFTER_CACHE[key]) {
      var s = new Float32Array(size);
      for (var i = 0; i < size; i++) s[i] = 1.0 / (1.0 + (first + i) / 4.0);
      if (first === 0) s[0] = 2.0;
      LIFTER_CACHE[key] = s;
    }
    return LIFTER_CACHE[key];
  }

  function getNoiseLifter(size, sibTaper) {
    var key = size + ":n:" + (sibTaper ? 1 : 0);
    if (!LIFTER_CACHE[key]) {
      var base = getLifter(size, 0);
      if (!sibTaper) {
        LIFTER_CACHE[key] = base;
      } else {
        var s = new Float32Array(base);
        var denom = Math.max(size - 16.0, 1.0);
        for (var q = 1; q < size; q++) {
          var t = (q - 16.0) / denom;
          if (t < 0.0) t = 0.0; else if (t > 1.0) t = 1.0;
          var tap = 0.25 + 0.75 * 0.5 * (1.0 + Math.cos(Math.PI * t));
          s[q] *= tap;
        }
        LIFTER_CACHE[key] = s;
      }
    }
    return LIFTER_CACHE[key];
  }

  var KERNEL_CACHE = {};
  function getHannKernel(smooth) {
    if (!KERNEL_CACHE[smooth]) {
      var width = 2 * smooth + 1;
      var k = new Float32Array(width);
      var sumSq = 0.0;
      var step = 2.0 * Math.PI / (width + 1);
      for (var i = 0; i < width; i++) {
        var v = 0.5 * (1.0 - Math.cos(step * (i + 1)));
        k[i] = v;
        sumSq += v * v;
      }
      var nrm = Math.sqrt(sumSq);
      for (var j = 0; j < width; j++) k[j] /= nrm;
      KERNEL_CACHE[smooth] = k;
    }
    return KERNEL_CACHE[smooth];
  }

  // Deterministic Box-Muller Gaussian RNG matching exact Mulberry32 uniform sequence,
  // accelerated with SIN_LUT and batch fill.
  function makeRngState(seed) {
    return { s: (seed >>> 0) || 1, hasSpare: false, spare: 0.0 };
  }

  function fillGaussian(dst, n, st) {
    var s = st.s;
    var i = 0;
    var sinLut = SIN_LUT;
    if (st.hasSpare && n > 0) {
      dst[0] = st.spare;
      st.hasSpare = false;
      i = 1;
    }
    var nEnd = n - 1;
    while (i < nEnd) {
      s = (s + 0x6D2B79F5) >>> 0;
      var t1 = Math.imul(s ^ (s >>> 15), 1 | s);
      t1 = (t1 + Math.imul(t1 ^ (t1 >>> 7), 61 | t1)) ^ t1;
      var u1 = ((t1 ^ (t1 >>> 14)) >>> 0) * 2.3283064365386963e-10;
      if (u1 < 1e-7) u1 = 1e-7;

      s = (s + 0x6D2B79F5) >>> 0;
      var t2 = Math.imul(s ^ (s >>> 15), 1 | s);
      t2 = (t2 + Math.imul(t2 ^ (t2 >>> 7), 61 | t2)) ^ t2;
      var u2 = ((t2 ^ (t2 >>> 14)) >>> 0) * 2.3283064365386963e-10;

      var r = Math.sqrt(-2.0 * Math.log(u1));
      var pu = u2 * TRIG_SIZE;
      var pidx = pu | 0;
      var pfrac = pu - pidx;
      var is = pidx & TRIG_MASK;
      var ic = (pidx + TRIG_QUARTER) & TRIG_MASK;
      dst[i] = r * (sinLut[ic] + pfrac * (sinLut[ic + 1] - sinLut[ic]));
      dst[i + 1] = r * (sinLut[is] + pfrac * (sinLut[is + 1] - sinLut[is]));
      i += 2;
    }
    if (i < n) {
      s = (s + 0x6D2B79F5) >>> 0;
      var t3 = Math.imul(s ^ (s >>> 15), 1 | s);
      t3 = (t3 + Math.imul(t3 ^ (t3 >>> 7), 61 | t3)) ^ t3;
      var u3 = ((t3 ^ (t3 >>> 14)) >>> 0) * 2.3283064365386963e-10;
      if (u3 < 1e-7) u3 = 1e-7;

      s = (s + 0x6D2B79F5) >>> 0;
      var t4 = Math.imul(s ^ (s >>> 15), 1 | s);
      t4 = (t4 + Math.imul(t4 ^ (t4 >>> 7), 61 | t4)) ^ t4;
      var u4 = ((t4 ^ (t4 >>> 14)) >>> 0) * 2.3283064365386963e-10;

      var r2 = Math.sqrt(-2.0 * Math.log(u3));
      var pu2 = u4 * TRIG_SIZE;
      var pidx2 = pu2 | 0;
      var pfrac2 = pu2 - pidx2;
      var is2 = pidx2 & TRIG_MASK;
      var ic2 = (pidx2 + TRIG_QUARTER) & TRIG_MASK;
      dst[i] = r2 * (sinLut[ic2] + pfrac2 * (sinLut[ic2 + 1] - sinLut[ic2]));
      st.spare = r2 * (sinLut[is2] + pfrac2 * (sinLut[is2 + 1] - sinLut[is2]));
      st.hasSpare = true;
    }
    st.s = s;
  }

  function pulseTrain(f0, sr, hop, limit, cfg, vowelMask, rng, thetaOut, useSplitBand) {
    var frames = f0.length;
    var samples = frames * hop;
    var out = new Float32Array(samples);
    var cycleInt = 0;
    var invSr = 1.0 / sr;
    var invHop = 1.0 / hop;
    var invPhaseSteps = 1.0 / PHASE_STEPS;
    var maxLimitSr = limit * sr;
    var sinLut = SIN_LUT;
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
      var stepMul = f0Here === f0Next ? 1.0 : Math.pow(f0Next / f0Here, invHop);
      var freq = f0Here;
      var lim = limHere;
      var within = 0.0;
      var base = f * hop;
      var cyc = cycleInt * invPhaseSteps;

      for (var s = 0; s < hop; s++) {
        var inc = freq * invSr;
        within += inc;
        cyc += inc;
        if (cyc >= 1.0) cyc -= 1.0;
        if (thetaOut) thetaOut[base + s] = 2.0 * Math.PI * cyc;
        var harm = lim / freq;
        if (harm < 1.0) harm = 1.0;
        var whole = harm | 0;

        var u0 = cyc * HALF_TRIG_SIZE;
        var idx0 = u0 | 0;
        var denom = 2.0 * (sinLut[idx0] + (u0 - idx0) * (sinLut[idx0 + 1] - sinLut[idx0]));

        var core;
        if (denom < 1e-6 && denom > -1e-6) {
          core = whole;
        } else {
          var u1 = (whole + 0.5) * cyc * TRIG_SIZE;
          var idx1 = u1 | 0;
          var i1 = idx1 & TRIG_MASK;
          var s1 = sinLut[i1] + (u1 - idx1) * (sinLut[i1 + 1] - sinLut[i1]);
          core = s1 / denom - 0.5;
        }
        var u2 = (whole + 1.0) * cyc * TRIG_SIZE;
        var idx2 = u2 | 0;
        var i2 = (idx2 + TRIG_QUARTER) & TRIG_MASK;
        var c2 = sinLut[i2] + (u2 - idx2) * (sinLut[i2 + 1] - sinLut[i2]);

        out[base + s] = (core + (harm - whole) * c2) * Math.sqrt(2.0 / harm) * amp;
        freq *= stepMul;
        lim += limStep;
      }
      var frac = within - Math.floor(within);
      cycleInt = (cycleInt + Math.round(frac * PHASE_STEPS)) % PHASE_STEPS;
    }
    return out;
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

  function filterBranch(src, frames, nSub, fftSize, hopSize, winObj, isHarmonic, coeffs, f0Hz, c, phaseDepth, rngState) {
    var rfft = getRealFFT(fftSize);
    var half = fftSize >> 1;
    var bins = half + 1;
    var samples = src.length;
    var pad = half;
    var window = winObj.w;
    var windowSq = winObj.w2;
    var winInvM = winObj.wInvM;
    var out = new Float32Array(samples);
    var wSum = new Float32Array(samples);
    var specRe = new Float32Array(bins);
    var specIm = new Float32Array(bins);
    var respRe = new Float32Array(bins);
    var respIm = new Float32Array(bins);
    var zRe = rfft.zRe;
    var zIm = rfft.zIm;
    var perm = rfft.perm;

    var sr = c.sample_rate || 24000;
    var frameHop = c.hop || 256;
    var steps = frameHop / hopSize;
    var cepCausal = isHarmonic ? (c.cep_causal || 80) : (c.noise_cep || 32);
    var cepAnti = isHarmonic ? (c.cep_anti || 16) : 0;
    var split = cepCausal + cepAnti;
    var stride = split + steps;
    var useSibTaper = c.noise_sib_taper !== false;
    var useGainSmooth = c.gain_smooth !== false;
    var cLift = isHarmonic ? getLifter(cepCausal, 0) : getNoiseLifter(cepCausal, useSibTaper);
    var aLift = isHarmonic && cepAnti > 0 ? getLifter(cepAnti, 1) : null;

    var adaptiveLifter = (isHarmonic && typeof c.adaptive_lifter === "number") ? c.adaptive_lifter : 0.0;
    var f0Min = c.f0_min || 50.0;
    var sharpen = (isHarmonic && typeof c.sharpen === "number") ? c.sharpen : 1.0;
    var sharpFrom = c.sharpen_from || 8;
    var sharpTo = Math.min(cepCausal, c.sharpen_to || 44);

    var gains = useGainSmooth ? extractSmoothedGains(coeffs, frames, steps, split, stride, isHarmonic) : null;

    var smooth = isHarmonic && phaseDepth > 0 ? (c.phase_noise_smooth || 2) : 0;
    var pKernel = smooth > 0 ? getHannKernel(smooth) : null;
    var pnStart = c.phase_noise_start || 500.0;
    var pnFull = c.phase_noise_full || 2000.0;
    var pRamp = null, pRing = null, pHead = 0, kw = 0;
    if (pKernel) {
      pRamp = new Float32Array(bins);
      var hzStep = sr / fftSize;
      var invSpan = 1.0 / (pnFull - pnStart);
      for (var b = 0; b < bins; b++) {
        var t = (b * hzStep - pnStart) * invSpan;
        pRamp[b] = (t < 0 ? 0 : (t > 1 ? 1 : t)) * phaseDepth;
      }
      kw = pKernel.length;
      pRing = new Array(kw);
      for (var qi = 0; qi < kw; qi++) {
        var row = new Float32Array(bins);
        fillGaussian(row, bins, rngState);
        pRing[qi] = row;
      }
    }

    var sinLut = SIN_LUT;
    var pow2Int = POW2_INT;
    var pow2Frac = POW2_FRAC;
    var last = frames > 0 ? frames - 1 : 0;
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
        zRe.fill(0);
        zIm.fill(0);
        zRe[0] = (w0 * coeffs[b0] + frac * coeffs[b1]) * cLift[0] + gainVal;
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
              var phL = (i - aStart) * invSpan;
              if (phL >= 1.0) v = 0.0;
              else v *= 0.5 * (1.0 + Math.cos(Math.PI * phL));
            }
            if (sharpen !== 1.0 && i >= sharpFrom && i < sharpTo) v *= sharpen;
            var pi = perm[i >> 1];
            if (i & 1) zIm[pi] = v;
            else zRe[pi] = v;
          }
        } else {
          for (var i2 = 1; i2 < cepCausal; i2++) {
            var v2 = (w0 * coeffs[b0 + i2] + frac * coeffs[b1 + i2]) * cLift[i2];
            if (sharpen !== 1.0 && i2 >= sharpFrom && i2 < sharpTo) v2 *= sharpen;
            var pi2 = perm[i2 >> 1];
            if (i2 & 1) zIm[pi2] = v2;
            else zRe[pi2] = v2;
          }
        }
        for (var a = 0; a < cepAnti; a++) {
          var av = (w0 * coeffs[b0 + cepCausal + a] + frac * coeffs[b1 + cepCausal + a]) * aLift[a];
          var pos = fftSize - 1 - a;
          var pa = perm[pos >> 1];
          if (pos & 1) zIm[pa] = av;
          else zRe[pa] = av;
        }
        rfft.unpackForward(specRe, specIm);

        if (pKernel) {
          if (kw === 5) {
            var k0 = pKernel[0], k1 = pKernel[1], k2 = pKernel[2], k3 = pKernel[3], k4 = pKernel[4];
            var r0 = pRing[pHead];
            var r1 = pRing[pHead + 1 < 5 ? pHead + 1 : pHead - 4];
            var r2 = pRing[pHead + 2 < 5 ? pHead + 2 : pHead - 3];
            var r3 = pRing[pHead + 3 < 5 ? pHead + 3 : pHead - 2];
            var r4 = pRing[pHead + 4 < 5 ? pHead + 4 : pHead - 1];
            for (var b2 = 0; b2 < bins; b2++) {
              var x2 = specRe[b2];
              if (x2 < -14.0) x2 = -14.0;
              else if (x2 > 6.0) x2 = 6.0;
              var yf = x2 * EXP_LOG2E;
              var ek = Math.floor(yf);
              var ef = (yf - ek) * EXP_FRAC_SIZE;
              var ej = ef | 0;
              var mag = pow2Int[ek + EXP_INT_OFFSET] * (pow2Frac[ej] + (ef - ej) * (pow2Frac[ej + 1] - pow2Frac[ej]));

              var sm = k0 * r0[b2] + k1 * r1[b2] + k2 * r2[b2] + k3 * r3[b2] + k4 * r4[b2];
              var ph = specIm[b2] + sm * pRamp[b2];
              var pu = ph * RAD_TO_LUT;
              var pidx = Math.floor(pu);
              var pfrac = pu - pidx;
              var is2 = pidx & TRIG_MASK;
              var ic2 = (pidx + TRIG_QUARTER) & TRIG_MASK;
              respRe[b2] = mag * (sinLut[ic2] + pfrac * (sinLut[ic2 + 1] - sinLut[ic2]));
              respIm[b2] = mag * (sinLut[is2] + pfrac * (sinLut[is2 + 1] - sinLut[is2]));
            }
            fillGaussian(r0, bins, rngState);
            pHead = pHead + 1 < 5 ? pHead + 1 : 0;
          } else {
            for (var b2g = 0; b2g < bins; b2g++) {
              var x2g = specRe[b2g];
              if (x2g < -14.0) x2g = -14.0;
              else if (x2g > 6.0) x2g = 6.0;
              var yfg = x2g * EXP_LOG2E;
              var ekg = Math.floor(yfg);
              var efg = (yfg - ekg) * EXP_FRAC_SIZE;
              var ejg = efg | 0;
              var magg = pow2Int[ekg + EXP_INT_OFFSET] * (pow2Frac[ejg] + (efg - ejg) * (pow2Frac[ejg + 1] - pow2Frac[ejg]));

              var smg = 0.0;
              for (var ki = 0; ki < kw; ki++) {
                smg += pKernel[ki] * pRing[(pHead + ki) % kw][b2g];
              }
              var phg = specIm[b2g] + smg * pRamp[b2g];
              var pug = phg * RAD_TO_LUT;
              var pidxg = Math.floor(pug);
              var pfracg = pug - pidxg;
              var is2g = pidxg & TRIG_MASK;
              var ic2g = (pidxg + TRIG_QUARTER) & TRIG_MASK;
              respRe[b2g] = magg * (sinLut[ic2g] + pfracg * (sinLut[ic2g + 1] - sinLut[ic2g]));
              respIm[b2g] = magg * (sinLut[is2g] + pfracg * (sinLut[is2g + 1] - sinLut[is2g]));
            }
            fillGaussian(pRing[pHead], bins, rngState);
            pHead = (pHead + 1) % kw;
          }
        } else {
          for (var bh = 0; bh < bins; bh++) {
            var xh = specRe[bh];
            if (xh < -14.0) xh = -14.0;
            else if (xh > 6.0) xh = 6.0;
            var yfh = xh * EXP_LOG2E;
            var ekh = Math.floor(yfh);
            var efh = (yfh - ekh) * EXP_FRAC_SIZE;
            var ejh = efh | 0;
            var magh = pow2Int[ekh + EXP_INT_OFFSET] * (pow2Frac[ejh] + (efh - ejh) * (pow2Frac[ejh + 1] - pow2Frac[ejh]));

            var puh = specIm[bh] * RAD_TO_LUT;
            var pidxh = Math.floor(puh);
            var pfrach = puh - pidxh;
            var ish = pidxh & TRIG_MASK;
            var ich = (pidxh + TRIG_QUARTER) & TRIG_MASK;
            respRe[bh] = magh * (sinLut[ich] + pfrach * (sinLut[ich + 1] - sinLut[ich]));
            respIm[bh] = magh * (sinLut[ish] + pfrach * (sinLut[ish + 1] - sinLut[ish]));
          }
        }
      } else {
        zRe.fill(0);
        zIm.fill(0);
        zRe[0] = (w0 * coeffs[b0] + frac * coeffs[b1]) * cLift[0] + gainVal;
        for (var ni = 1; ni < cepCausal; ni++) {
          var nv = (w0 * coeffs[b0 + ni] + frac * coeffs[b1 + ni]) * cLift[ni];
          var pn = perm[ni >> 1];
          if (ni & 1) zIm[pn] = nv;
          else zRe[pn] = nv;
        }
        rfft.unpackForward(specRe, specIm);
        for (var b3 = 0; b3 < bins; b3++) {
          var x3 = specRe[b3];
          if (x3 < -14.0) x3 = -14.0;
          else if (x3 > 6.0) x3 = 6.0;
          var yf3 = x3 * EXP_LOG2E;
          var ek3 = Math.floor(yf3);
          var ef3 = (yf3 - ek3) * EXP_FRAC_SIZE;
          var ej3 = ef3 | 0;
          var mag3 = pow2Int[ek3 + EXP_INT_OFFSET] * (pow2Frac[ej3] + (ef3 - ej3) * (pow2Frac[ej3 + 1] - pow2Frac[ej3]));

          var pu3 = specIm[b3] * RAD_TO_LUT;
          var pidx3 = Math.floor(pu3);
          var pfrac3 = pu3 - pidx3;
          var is3 = pidx3 & TRIG_MASK;
          var ic3 = (pidx3 + TRIG_QUARTER) & TRIG_MASK;
          respRe[b3] = mag3 * (sinLut[ic3] + pfrac3 * (sinLut[ic3 + 1] - sinLut[ic3]));
          respIm[b3] = mag3 * (sinLut[is3] + pfrac3 * (sinLut[is3 + 1] - sinLut[is3]));
        }
      }

      // Windowed frame centered on sf * hopSize with pad = fftSize / 2, packed directly into perm[] slots
      var center = sf * hopSize - pad;
      if (center >= 0 && center + fftSize <= samples) {
        for (var k = 0; k < half; k++) {
          var k2 = k << 1;
          var si0 = center + k2;
          var pk2 = perm[k];
          zRe[pk2] = src[si0] * window[k2];
          zIm[pk2] = src[si0 + 1] * window[k2 + 1];
        }
      } else {
        for (var kb = 0; kb < half; kb++) {
          var kb2 = kb << 1;
          var s0 = center + kb2;
          var s1 = s0 + 1;
          var pkb = perm[kb];
          zRe[pkb] = (s0 >= 0 && s0 < samples) ? src[s0] * window[kb2] : 0.0;
          zIm[pkb] = (s1 >= 0 && s1 < samples) ? src[s1] * window[kb2 + 1] : 0.0;
        }
      }
      rfft.unpackForward(specRe, specIm);

      // Multiply by complex frequency response (bins 0..half only)
      specRe[0] *= respRe[0]; specIm[0] = 0.0;
      specRe[half] *= respRe[half]; specIm[half] = 0.0;
      for (var bk = 1; bk < half; bk++) {
        var xr = specRe[bk], xi = specIm[bk];
        var rr = respRe[bk], ri = respIm[bk];
        specRe[bk] = xr * rr - xi * ri;
        specIm[bk] = xr * ri + xi * rr;
      }
      rfft.inverseRealIntoOLA(specRe, specIm, out, wSum, center, samples, winInvM, windowSq);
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
    var invLead = 1.0 / (qLead > 1.0 ? qLead : 1.0);
    var invTrail = 1.0 / (qTrail > 1.0 ? qTrail : 1.0);
    var leadEnd = qLead > 0 ? Math.min(samples, Math.ceil(qLead + (qLead > 1.0 ? qLead : 1.0))) : 0;
    var trailStart = qTrail > 0 ? Math.max(0, Math.floor(end - qTrail - (qTrail > 1.0 ? qTrail : 1.0))) : end;

    for (var i = 0; i < leadEnd; i++) {
      var up = (i - qLead) * invLead;
      if (up < 0.0) up = 0.0;
      else if (up > 1.0) up = 1.0;
      wav[i] *= 0.5 - 0.5 * Math.cos(Math.PI * up);
    }
    for (var j = trailStart; j < samples; j++) {
      var dn = qTrail > 0 ? (end - qTrail - j) * invTrail : (end - j > 0 ? 1.0 : 0.0);
      if (dn < 0.0) dn = 0.0;
      else if (dn > 1.0) dn = 1.0;
      wav[j] *= 0.5 - 0.5 * Math.cos(Math.PI * dn);
    }
  }

  function mixSplitBand(pulses, bNoise, mvfHz, fftSize, hopSize, sr) {
    var samples = pulses.length;
    var rfft = getRealFFT(fftSize);
    var winObj = getHannWindow(fftSize);
    var window = winObj.w;
    var windowSq = winObj.w2;
    var winInvM = winObj.wInvM;
    var zRe = rfft.zRe;
    var zIm = rfft.zIm;
    var perm = rfft.perm;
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

    var pRe = new Float32Array(bins), pIm = new Float32Array(bins);
    var bRe = new Float32Array(bins), bIm = new Float32Array(bins);
    var out = new Float32Array(samples);
    var wSum = new Float32Array(samples);

    for (var sf = 0; sf < tSpec; sf++) {
      var mvfIdx = Math.floor(sf * mvfLen / tSpec);
      if (mvfIdx >= mvfLen) mvfIdx = mvfLen - 1;
      var lim = mvfHz[mvfIdx];
      var center = sf * hopSize - pad;

      if (center >= 0 && center + fftSize <= samples) {
        for (var t2 = 0; t2 < half; t2++) {
          var t2x = t2 << 1;
          var si2 = center + t2x;
          var pt2 = perm[t2];
          zRe[pt2] = bNoise[si2] * window[t2x];
          zIm[pt2] = bNoise[si2 + 1] * window[t2x + 1];
        }
      } else {
        for (var tb2 = 0; tb2 < half; tb2++) {
          var tb2x = tb2 << 1;
          var s20 = center + tb2x;
          var s21 = s20 + 1;
          var ptb2 = perm[tb2];
          zRe[ptb2] = (s20 >= 0 && s20 < samples) ? bNoise[s20] * window[tb2x] : 0.0;
          zIm[ptb2] = (s21 >= 0 && s21 < samples) ? bNoise[s21] * window[tb2x + 1] : 0.0;
        }
      }
      rfft.unpackForward(bRe, bIm);

      if (lim <= 10.0) {
        for (var k0 = 0; k0 < bins; k0++) {
          var r0 = rumble[k0];
          pRe[k0] = bRe[k0] * r0;
          pIm[k0] = bIm[k0] * r0;
        }
      } else {
        if (center >= 0 && center + fftSize <= samples) {
          for (var k = 0; k < half; k++) {
            var k2 = k << 1;
            var si0 = center + k2;
            var pk = perm[k];
            zRe[pk] = pulses[si0] * window[k2];
            zIm[pk] = pulses[si0 + 1] * window[k2 + 1];
          }
        } else {
          for (var kb = 0; kb < half; kb++) {
            var kb2 = kb << 1;
            var s0 = center + kb2;
            var s1 = s0 + 1;
            var pkb = perm[kb];
            zRe[pkb] = (s0 >= 0 && s0 < samples) ? pulses[s0] * window[kb2] : 0.0;
            zIm[pkb] = (s1 >= 0 && s1 < samples) ? pulses[s1] * window[kb2 + 1] : 0.0;
          }
        }
        rfft.unpackForward(pRe, pIm);

        var width = lim > 2000.0 ? 1600.0 : 400.0;
        var edgeLo = lim - 0.5 * width;
        var invW = 1.0 / width;
        for (var km = 0; km < bins; km++) {
          var u = (freqs[km] - edgeLo) * invW;
          var keep;
          if (u <= 0.0) keep = 1.0;
          else if (u >= 1.0) keep = 0.0;
          else keep = 0.5 * (1.0 + Math.cos(Math.PI * u));
          var otherSq = 1.0 - keep * keep;
          var other = (otherSq > 0.0 ? Math.sqrt(otherSq) : 0.0) * rumble[km];
          pRe[km] = pRe[km] * keep + bRe[km] * other;
          pIm[km] = pIm[km] * keep + bIm[km] * other;
        }
      }
      pIm[0] = 0.0;
      pIm[half] = 0.0;
      rfft.inverseRealIntoOLA(pRe, pIm, out, wSum, center, samples, winInvM, windowSq);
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

    var jsRng = null;
    if ((typeof cfg.jitter === "number" && cfg.jitter > 0) || (typeof cfg.shimmer === "number" && cfg.shimmer > 0)) {
      var jsState = makeRngState((seed | 0) + 7919);
      var jsBuf = new Float32Array(1);
      jsRng = function () {
        fillGaussian(jsBuf, 1, jsState);
        return jsBuf[0];
      };
    }
    var pulses = pulseTrain(f0Hz, sr, hop, limit, cfg, vowelMask, jsRng, thetaOut, useSplitBand);
    // no voice inside s, sh and ch (it sounds rough): noise of the same strength instead; split-band voices do this themselves
    if (hissMask && !useSplitBand) {
      var hState = makeRngState((seed | 0) + 31337), hScale = Math.sqrt(0.5 / limit);
      var hBuf = new Float32Array(hop);
      for (var hf = 1; hf + 1 < frames; hf++) {
        if (hissMask[hf - 1] && hissMask[hf] && hissMask[hf + 1]) {
          fillGaussian(hBuf, hop, hState);
          var hBase = hf * hop;
          for (var hs = 0; hs < hop; hs++) pulses[hBase + hs] = hBuf[hs] * hScale;
        }
      }
    }
    var nz = new Float32Array(samples);
    fillGaussian(nz, samples, makeRngState((seed | 0) + 17));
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
      var bScale = Math.sqrt(0.5 / limit);
      var bNoise = new Float32Array(samples);
      fillGaussian(bNoise, samples, makeRngState((seed | 0) + 31337));
      for (var bn = 0; bn < samples; bn++) bNoise[bn] *= bScale;
      mixedSource = mixSplitBand(pulses, bNoise, mvfHz, synthFft, synthHop, sr);
    }

    var pRngState = pnDepth > 0 ? makeRngState((seed | 0) + 104729) : null;

    var hSteps = Math.floor(hop / synthHop);
    var nSteps = Math.floor(hop / noiseHop);
    var hOut = filterBranch(mixedSource, frames, hSteps * frames + 3, synthFft, synthHop, getHannWindow(synthFft), true, hCoeffs, f0Hz, cfg, pnDepth, pRngState);
    var nOut = filterBranch(nz, frames, nSteps * frames + 3, noiseFft, noiseHop, getHannWindow(noiseFft), false, nCoeffs, f0Hz, cfg, 0.0, null);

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

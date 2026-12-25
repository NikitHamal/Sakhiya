/* Copyright (C) 2026 Nikit Hamal. SPDX-License-Identifier: GPL-2.0-or-later */
/* Compiled twice: with -DSK_AVX2 -mavx2 -mfma for newer processors, and plain SSE2 for everything else.
 * Written with GCC vector extensions, so both builds share one source and there is no assembly to maintain. */
#include "kernels.h"

#include <immintrin.h>
#include <string.h>

#ifdef SK_AVX2
#define VL 8
#define KERNELS sk_kernels_avx2
#define NAME "avx2"
#else
#define VL 4
#define KERNELS sk_kernels_sse2
#define NAME "sse2"
#endif

typedef float vf __attribute__((vector_size(VL * 4), aligned(4), may_alias));
typedef int vi __attribute__((vector_size(VL * 4), aligned(4), may_alias));
#define PV (SK_PANEL / VL) /* vectors per panel */
#define LD(p) (*(const vf *)(p))
#define ST(p, v) (*(vf *)(p) = (v))
#define INLINE static inline __attribute__((always_inline))

INLINE vf splat(float a) { return a - (vf){0}; }
INLINE vf pick(vi m, vf a, vf b) { return (vf)(((vi)a & m) | ((vi)b & ~m)); }
INLINE vf vmin(vf a, vf b) { return pick(a < b, a, b); }
INLINE vf vmax(vf a, vf b) { return pick(a > b, a, b); }

/* e^x, relative error about 2e-7 */
INLINE vf vexp(vf x) {
	x = vmax(vmin(x, splat(88.0f)), splat(-87.0f));
	vf t = x * 1.44269504088896341f;
	vf half = pick(t < 0.0f, splat(-0.5f), splat(0.5f));
	vi k = __builtin_convertvector(t + half, vi);
	vf n = __builtin_convertvector(k, vf);
	x = x - n * 0.693359375f;
	x = x + n * 2.12194440e-4f;
	vf p = splat(1.9875691500e-4f);
	p = p * x + 1.3981999507e-3f;
	p = p * x + 8.3334519073e-3f;
	p = p * x + 4.1665795894e-2f;
	p = p * x + 1.6666665459e-1f;
	p = p * x + 5.0000001201e-1f;
	p = p * x * x + x + 1.0f;
	return p * (vf)((k + 127) << 23);
}

/* ---- matrix product: micro kernel over R rows and one 16-column panel ---- */
#define MICRO(R)                                                                                                                 \
	static void micro##R(const float *x, int ldx, const float *w, int in, const float *bias, float *y, int ldy, int cols) {       \
		vf acc[R][PV];                                                                                                            \
		for (int r = 0; r < R; r++)                                                                                               \
			for (int v = 0; v < PV; v++) acc[r][v] = (vf){0};                                                                     \
		for (int k = 0; k < in; k++, w += SK_PANEL) {                                                                             \
			vf wv[PV];                                                                                                            \
			for (int v = 0; v < PV; v++) wv[v] = LD(w + v * VL);                                                                  \
			_Pragma("GCC unroll 8") for (int r = 0; r < R; r++) {                                                                 \
				vf a = splat(x[r * ldx + k]);                                                                                     \
				_Pragma("GCC unroll 4") for (int v = 0; v < PV; v++) acc[r][v] += a * wv[v];                                      \
			}                                                                                                                     \
		}                                                                                                                         \
		for (int r = 0; r < R; r++) {                                                                                             \
			if (cols == SK_PANEL && bias) {                                                                                       \
				for (int v = 0; v < PV; v++) ST(y + r * ldy + v * VL, acc[r][v] + LD(bias + v * VL));                             \
			} else {                                                                                                              \
				float tmp[SK_PANEL];                                                                                              \
				for (int v = 0; v < PV; v++) ST(tmp + v * VL, acc[r][v]);                                                         \
				for (int c = 0; c < cols; c++) y[r * ldy + c] = tmp[c] + (bias ? bias[c] : 0.0f);                                 \
			}                                                                                                                     \
		}                                                                                                                         \
	}
MICRO(1)
#ifdef SK_AVX2
MICRO(6)
#define MR 6
#define MICRO_FULL micro6
#else
MICRO(2)
#define MR 2
#define MICRO_FULL micro2
#endif

static void gemm(const float *x, int ldx, const float *packed, const float *bias, int in, int out, float *y, int ldy, int rows) {
	for (int c = 0; c < out; c += SK_PANEL) {
		const float *w = packed + (size_t)c * in;
		int cols = out - c < SK_PANEL ? out - c : SK_PANEL;
		int r = 0;
		for (; r + MR <= rows; r += MR) MICRO_FULL(x + (size_t)r * ldx, ldx, w, in, bias ? bias + c : 0, y + (size_t)r * ldy + c, ldy, cols);
		for (; r < rows; r++) micro1(x + (size_t)r * ldx, ldx, w, in, bias ? bias + c : 0, y + (size_t)r * ldy + c, ldy, cols);
	}
}

static void expand(const signed char *q, const float *by_row, const float *by_column, int in, float *out) {
	for (int k = 0; k < in; k++, q += SK_PANEL, out += SK_PANEL) {
#ifdef SK_AVX2
		__m256 a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)q)));
		__m256 b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 8))));
		__m256 s = by_row ? _mm256_set1_ps(by_row[k]) : _mm256_loadu_ps(by_column), t = by_row ? s : _mm256_loadu_ps(by_column + 8);
		_mm256_storeu_ps(out, _mm256_mul_ps(a, s));
		_mm256_storeu_ps(out + 8, _mm256_mul_ps(b, t));
#else
		__m128i v = _mm_loadu_si128((const __m128i *)q), lo = _mm_unpacklo_epi8(v, v), hi = _mm_unpackhi_epi8(v, v);
		__m128i w[4] = {_mm_unpacklo_epi16(lo, lo), _mm_unpackhi_epi16(lo, lo), _mm_unpacklo_epi16(hi, hi), _mm_unpackhi_epi16(hi, hi)};
		for (int i = 0; i < 4; i++)
			_mm_storeu_ps(out + i * 4, _mm_mul_ps(_mm_cvtepi32_ps(_mm_srai_epi32(w[i], 24)), by_row ? _mm_set1_ps(by_row[k]) : _mm_loadu_ps(by_column + i * 4)));
#endif
	}
}

INLINE float hsum(vf v) {
	float s = 0.0f;
	for (int i = 0; i < VL; i++) s += v[i];
	return s;
}

INLINE float root(float x) { return __builtin_sqrtf(x); }

/* every layer width in these models is a multiple of 8 */
static void layernorm(const float *x, const float *w, const float *b, int n, float *y) {
	vf s = {0}, q = {0};
	for (int i = 0; i < n; i += VL) s += LD(x + i);
	float mean = hsum(s) / n;
	for (int i = 0; i < n; i += VL) {
		vf d = LD(x + i) - mean;
		q += d * d;
	}
	float inv = 1.0f / root(hsum(q) / n + 1e-5f);
	for (int i = 0; i < n; i += VL) ST(y + i, (LD(x + i) - mean) * inv * LD(w + i) + LD(b + i));
}

/* exact (erf) GELU; erf from Abramowitz & Stegun 7.1.26, error below 1.5e-7 */
INLINE vf gelu1(vf x) {
	vf z = x * 0.70710678118654752f;
	vf a = pick(z < 0.0f, -z, z);
	vf t = 1.0f / (1.0f + 0.3275911f * a);
	vf p = splat(1.061405429f);
	p = p * t - 1.453152027f;
	p = p * t + 1.421413741f;
	p = p * t - 0.284496736f;
	p = p * t + 0.254829592f;
	vf tail = p * t * vexp(-a * a); /* 1 - erf(|z|) */
	vf half = 0.5f * tail;
	return x * pick(z < 0.0f, half, 1.0f - half);
}

INLINE vf silu1(vf x) { return x / (1.0f + vexp(-x)); }

#define MAP(name, fn)                                                                                                            \
	static void name(float *x, int n) {                                                                                           \
		int i = 0;                                                                                                                \
		for (; i + VL <= n; i += VL) ST(x + i, fn(LD(x + i)));                                                                    \
		if (i < n) {                                                                                                              \
			float t[VL] = {0};                                                                                                    \
			memcpy(t, x + i, (size_t)(n - i) * 4);                                                                                \
			ST(t, fn(LD(t)));                                                                                                     \
			memcpy(x + i, t, (size_t)(n - i) * 4);                                                                                \
		}                                                                                                                         \
	}
MAP(gelu, gelu1)
MAP(silu, silu1)

static void softmax(float *x, int n) {
	float m = x[0];
	for (int i = 1; i < n; i++) m = x[i] > m ? x[i] : m;
	vf s = {0};
	int i = 0;
	for (; i + VL <= n; i += VL) {
		vf e = vexp(LD(x + i) - m);
		s += e;
		ST(x + i, e);
	}
	float sum = hsum(s);
	if (i < n) {
		float t[VL];
		for (int j = 0; j < VL; j++) t[j] = i + j < n ? x[i + j] - m : -87.0f;
		ST(t, vexp(LD(t)));
		for (int j = 0; i + j < n; j++) sum += x[i + j] = t[j];
	}
	float inv = 1.0f / sum;
	for (int j = 0; j < n; j++) x[j] *= inv;
}

static void depthwise(const float *x, const float *w, const float *b, int rows, int ch, int k, int dil, int from, int to, float *y) {
	int pad = (k - 1) / 2 * dil;
	for (int t = from; t < to; t++, y += ch) {
		memcpy(y, b, (size_t)ch * 4);
		for (int j = 0; j < k; j++) {
			int s = t - pad + j * dil;
			if (s < 0 || s >= rows) continue;
			const float *xs = x + (size_t)s * ch, *wj = w + (size_t)j * ch;
			for (int c = 0; c < ch; c += VL) ST(y + c, LD(y + c) + LD(xs + c) * LD(wj + c));
		}
	}
}

/* (a, p) -> (e^a cos p, e^a sin p) */
INLINE void cexp1(vf *re, vf *im) {
	vf e = vexp(vmax(vmin(*re, splat(6.0f)), splat(-14.0f)));
	vf p = *im;
	vf q = p * 0.636619772367581343f;
	vi k = __builtin_convertvector(q + pick(q < 0.0f, splat(-0.5f), splat(0.5f)), vi);
	vf n = __builtin_convertvector(k, vf);
	p = ((p - n * 1.5703125f) - n * 4.837512969970703125e-4f) - n * 7.549789948768648e-8f;
	vf z = p * p;
	vf s = ((-1.9515295891e-4f * z + 8.3321608736e-3f) * z - 1.6666654611e-1f) * z * p + p;
	vf c = ((2.443315711809948e-5f * z - 1.388731625493765e-3f) * z + 4.166664568298827e-2f) * z * z - 0.5f * z + 1.0f;
	vi swap = (k & 1) != 0;
	vf cc = pick(swap, s, c), ss = pick(swap, c, s);
	cc = (vf)((vi)cc ^ (((k + 1) & 2) << 30));
	ss = (vf)((vi)ss ^ ((k & 2) << 30));
	*re = e * cc;
	*im = e * ss;
}

static void cexp_split(float *re, float *im, int n) {
	int i = 0;
	for (; i + VL <= n; i += VL) {
		vf a = LD(re + i), b = LD(im + i);
		cexp1(&a, &b);
		ST(re + i, a);
		ST(im + i, b);
	}
	if (i < n) {
		float ta[VL] = {0}, tb[VL] = {0};
		memcpy(ta, re + i, (size_t)(n - i) * 4);
		memcpy(tb, im + i, (size_t)(n - i) * 4);
		vf a = LD(ta), b = LD(tb);
		cexp1(&a, &b);
		ST(ta, a);
		ST(tb, b);
		memcpy(re + i, ta, (size_t)(n - i) * 4);
		memcpy(im + i, tb, (size_t)(n - i) * 4);
	}
}

/* twiddles for stage `size` are stored back to back at offset size/2 (cosm[size/2 + k]) so they load as vectors */
static void cfft(float *re, float *im, int m, const unsigned short *rev, const float *cosm, const float *sinm, float sign) {
	for (int i = 0; i < m; i++) {
		int j = rev[i];
		if (j > i) {
			float t = re[i];
			re[i] = re[j];
			re[j] = t;
			t = im[i];
			im[i] = im[j];
			im[j] = t;
		}
	}
	for (int i = 0; i < m; i += 4) {
		float ar = re[i] + re[i + 1], ai = im[i] + im[i + 1], br = re[i] - re[i + 1], bi = im[i] - im[i + 1];
		float cr = re[i + 2] + re[i + 3], ci = im[i + 2] + im[i + 3];
		float dr = -sign * (im[i + 2] - im[i + 3]), di = sign * (re[i + 2] - re[i + 3]);
		re[i] = ar + cr;
		im[i] = ai + ci;
		re[i + 2] = ar - cr;
		im[i + 2] = ai - ci;
		re[i + 1] = br + dr;
		im[i + 1] = bi + di;
		re[i + 3] = br - dr;
		im[i + 3] = bi - di;
	}
	for (int size = 8; size <= m; size <<= 1) {
		int hs = size >> 1;
		const float *cw = cosm + hs, *sw = sinm + hs;
		for (int i = 0; i < m; i += size) {
			float *ra = re + i, *ia = im + i, *rb = ra + hs, *ib = ia + hs;
			int k = 0;
			for (; k + VL <= hs; k += VL) {
				vf wr = LD(cw + k), wi = LD(sw + k) * sign;
				vf r = LD(rb + k), q = LD(ib + k), a = LD(ra + k), b = LD(ia + k);
				vf tr = wr * r - wi * q, ti = wr * q + wi * r;
				ST(rb + k, a - tr);
				ST(ib + k, b - ti);
				ST(ra + k, a + tr);
				ST(ia + k, b + ti);
			}
			for (; k < hs; k++) {
				float wr = cw[k], wi = sw[k] * sign;
				float tr = wr * rb[k] - wi * ib[k], ti = wr * ib[k] + wi * rb[k];
				rb[k] = ra[k] - tr;
				ib[k] = ia[k] - ti;
				ra[k] += tr;
				ia[k] += ti;
			}
		}
	}
}

const sk_kernels KERNELS = {gemm, expand, layernorm, gelu, silu, softmax, depthwise, cexp_split, cfft, NAME};

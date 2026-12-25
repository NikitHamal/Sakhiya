/* Copyright (C) 2026 Nikit Hamal. SPDX-License-Identifier: GPL-2.0-or-later */
/* The few number-crunching loops that decide how fast the voice is. Built once for SSE2 and once for AVX2; picked at run time. */
#ifndef SK_KERNELS_H
#define SK_KERNELS_H

#define SK_PANEL 16 /* columns per packed weight panel */

typedef struct {
	/* y[t][0..out) = x[t][0..in) * W + bias. W is packed in panels of SK_PANEL columns (see sk_pack). ldx / ldy are row strides. */
	void (*gemm)(const float *x, int ldx, const float *packed, const float *bias, int in, int out, float *y, int ldy, int rows);
	/* one packed panel of 8-bit weights to floats: rows of SK_PANEL, times one number per row or (if by_row is NULL) one per column */
	void (*expand)(const signed char *q, const float *by_row, const float *by_column, int in, float *out);
	void (*layernorm)(const float *x, const float *w, const float *b, int n, float *y);
	void (*gelu)(float *x, int n);
	void (*silu)(float *x, int n);
	void (*softmax)(float *x, int n);
	/* depthwise convolution over time for rows from..to: x is [rows][ch], w is [k][ch], y starts at row `from` */
	void (*depthwise)(const float *x, const float *w, const float *b, int rows, int ch, int k, int dil, int from, int to, float *y);
	/* re/im: log magnitude and phase in, complex response out */
	void (*cexp_split)(float *re, float *im, int n);
	/* radix-2 complex FFT on split arrays, length m, tables from sk_fft */
	void (*cfft)(float *re, float *im, int m, const unsigned short *rev, const float *cosm, const float *sinm, float sign);
	const char *name;
} sk_kernels;

extern const sk_kernels sk_kernels_sse2, sk_kernels_avx2;

#endif

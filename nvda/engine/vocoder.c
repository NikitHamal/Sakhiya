/* Copyright (C) 2026 Nikit Hamal. SPDX-License-Identifier: GPL-2.0-or-later */
/* Source-filter vocoder: a band-limited pulse train for the voiced part and white noise for the breathy part, each shaped by the
 * cepstra the network predicts. The same maths as docs/laya_sf.js, rearranged so that samples come out as soon as they are final:
 * the first ones after about a dozen frames, whatever the length of the sentence. */
#include "engine.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846
#define PHASE_STEPS (1 << 24)
#define LUT 8192
#define CELL 24 /* the level control works in 1 ms cells */

static float g_sin[LUT + 1], g_cos[LUT + 1];
static int g_lut;

/* table index is always clamped: a stray phase can never read outside the table,
   whatever a voice file or a predicted frame contains (GHSA-pw5w-pm5x-9qrf) */
static inline float lut_cyc(const float *tab, float c) {
	if (!isfinite(c)) return tab[0];
	float p = (c - floorf(c)) * LUT;
	int i = (int)p;
	if (i < 0) i = 0;
	if (i > LUT - 1) i = LUT - 1;
	float f = p - i;
	if (!(f >= 0.0f)) f = 0.0f;
	if (f > 1.0f) f = 1.0f;
	return tab[i] + f * (tab[i + 1] - tab[i]);
}

static inline float sin_cyc(float c) { return lut_cyc(g_sin, c); }
static inline float cos_cyc(float c) { return lut_cyc(g_cos, c); }

/* ---- noise ---- */

static void rng_seed(sk_rng *r, uint32_t s) {
	r->s = s ? s : 1;
	r->has = 0;
}

static double rng_uni(sk_rng *r) {
	r->s += 0x6D2B79F5u;
	uint32_t s = r->s, t = (s ^ (s >> 15)) * (1u | s);
	t = (t + (t ^ (t >> 7)) * (61u | t)) ^ t;
	return (t ^ (t >> 14)) / 4294967296.0;
}

static float rng_gauss(sk_rng *r) {
	if (r->has) {
		r->has = 0;
		return (float)r->spare;
	}
	double u, v, q;
	do {
		u = 2.0 * rng_uni(r) - 1.0;
		v = 2.0 * rng_uni(r) - 1.0;
		q = u * u + v * v;
	} while (q >= 1.0 || q == 0.0);
	double m = sqrt(-2.0 * log(q) / q);
	r->spare = v * m;
	r->has = 1;
	return (float)(u * m);
}

/* ---- real FFT ---- */

static int fft_init(sk_fft *f, int n) {
	int m = n / 2, bits = 0;
	while ((1 << bits) < m) bits++;
	f->n = n;
	f->rev = malloc((size_t)m * sizeof *f->rev);
	f->cosm = malloc((size_t)m * 4);
	f->sinm = malloc((size_t)m * 4);
	f->cosn = malloc((size_t)(m / 2 + 1) * 4);
	f->sinn = malloc((size_t)(m / 2 + 1) * 4);
	f->win = malloc((size_t)n * 4);
	if (!f->rev || !f->cosm || !f->sinm || !f->cosn || !f->sinn || !f->win) return 0;
	for (int i = 0; i < m; i++) {
		int x = i, r = 0;
		for (int b = 0; b < bits; b++, x >>= 1) r = r << 1 | (x & 1);
		f->rev[i] = (unsigned short)r;
	}
	f->cosm[0] = f->sinm[0] = 0;
	for (int hs = 1; hs < m; hs <<= 1)
		for (int k = 0; k < hs; k++) {
			f->cosm[hs + k] = (float)cos(PI * k / hs);
			f->sinm[hs + k] = (float)sin(PI * k / hs);
		}
	for (int k = 0; k <= m / 2; k++) {
		f->cosn[k] = (float)cos(2 * PI * k / n);
		f->sinn[k] = (float)-sin(2 * PI * k / n);
	}
	for (int i = 0; i < n; i++) f->win[i] = (float)(0.5 * (1.0 - cos(2 * PI * i / n)));
	return 1;
}

static void fft_free(sk_fft *f) {
	free(f->rev);
	free(f->cosm);
	free(f->sinm);
	free(f->cosn);
	free(f->sinn);
	free(f->win);
}

/* x[n] -> re, im [n/2 + 1] */
static void fft_forward(const sk_fft *f, const float *x, float *re, float *im) {
	int m = f->n / 2, q = m / 2;
	for (int i = 0; i < m; i++) {
		re[i] = x[2 * i];
		im[i] = x[2 * i + 1];
	}
	sk_kern()->cfft(re, im, m, f->rev, f->cosm, f->sinm, -1.0f);
	float r0 = re[0], i0 = im[0];
	re[0] = r0 + i0;
	re[m] = r0 - i0;
	im[0] = im[m] = 0.0f;
	for (int k = 1; k <= q; k++) {
		int j = m - k;
		float xr = 0.5f * (re[k] + re[j]), xi = 0.5f * (im[k] - im[j]), yr = 0.5f * (im[k] + im[j]), yi = -0.5f * (re[k] - re[j]);
		float wr = f->cosn[k], wi = f->sinn[k], tr = wr * yr - wi * yi, ti = wr * yi + wi * yr;
		re[k] = xr + tr;
		im[k] = xi + ti;
		if (j != k) {
			re[j] = xr - tr;
			im[j] = -(xi - ti);
		}
	}
}

/* re and im are overwritten */
static void fft_inverse(const sk_fft *f, float *re, float *im, float *x) {
	int m = f->n / 2, q = m / 2;
	float r0 = re[0], rm = re[m];
	re[0] = 0.5f * (r0 + rm);
	im[0] = 0.5f * (r0 - rm);
	for (int k = 1; k <= q; k++) {
		int j = m - k;
		float xr = 0.5f * (re[k] + re[j]), xi = 0.5f * (im[k] - im[j]), dr = 0.5f * (re[k] - re[j]), di = 0.5f * (im[k] + im[j]);
		float wr = f->cosn[k], wi = -f->sinn[k], yr = wr * dr - wi * di, yi = wr * di + wi * dr;
		re[k] = xr - yi;
		im[k] = xi + yr;
		if (j != k) {
			re[j] = xr + yi;
			im[j] = -(xi - yr);
		}
	}
	sk_kern()->cfft(re, im, m, f->rev, f->cosm, f->sinm, 1.0f);
	float s = 1.0f / m;
	for (int i = 0; i < m; i++) {
		x[2 * i] = re[i] * s;
		x[2 * i + 1] = im[i] * s;
	}
}

/* ---- set-up ---- */

/* ---- stage 6: clearer consonants (docs/tts.js clearSpeech does the same) ----
 * What tells one consonant from another sits above 2 kHz, where these voices are soft and small speakers in a noisy room lose it.
 * A shelf lifts it by 6 dB. A hiss is all treble and would stick out, so no moment gets louder than it was. */
static void shelf(float *c, double hz, double db, double sr) {
	double A = pow(10, db / 40), w = 2 * M_PI * hz / sr, k = cos(w);
	double q = sqrt(A) * sin(w) * sqrt((A + 1 / A) * (1 / 0.7 - 1) + 2), a0 = (A + 1) - (A - 1) * k + q;
	c[0] = (float)(A * ((A + 1) + (A - 1) * k + q) / a0);
	c[1] = (float)(-2 * A * ((A - 1) + (A + 1) * k) / a0);
	c[2] = (float)(A * ((A + 1) + (A - 1) * k - q) / a0);
	c[3] = (float)(2 * ((A - 1) - (A + 1) * k) / a0);
	c[4] = (float)(((A + 1) - (A - 1) * k - q) / a0);
}

#define STRAY 5
static const float STRAY_SMOOTH[STRAY] = {0.16666667f, 0.5f, 0.66666667f, 0.5f, 0.16666667f}; /* a Hann window with the power of one */

int sk_vocoder_init(sk_vocoder *v) {
	const sk_vocoder_cfg *c = &v->c;
	if (!g_lut) {
		for (int i = 0; i <= LUT; i++) {
			g_sin[i] = (float)sin(2 * PI * i / LUT);
			g_cos[i] = (float)cos(2 * PI * i / LUT);
		}
		g_lut = 1;
	}
	float slope = c->lifter_slope_k > 0 ? c->lifter_slope_k : 4.0f;
	v->hw = c->causal + c->anti + c->hop / c->hhop;
	v->nw = c->ncep + c->hop / c->nhop;
	int bins = c->hfft / 2 + 1;
	v->lift = malloc((size_t)c->causal * 4);
	v->anti = malloc((size_t)(c->anti + 1) * 4);
	v->nlift = malloc((size_t)c->ncep * 4);
	v->rumble = malloc((size_t)bins * 4);
	v->scratch = malloc((size_t)(c->hfft + bins * 4 + 64) * 4);
	if (!v->lift || !v->anti || !v->nlift || !v->rumble || !v->scratch || !fft_init(&v->fh, c->hfft) || !fft_init(&v->fn, c->nfft)) return 0;
	for (int i = 0; i < c->causal; i++) {
		v->lift[i] = i ? 1.0f / (1.0f + i / slope) : 2.0f;
		if (i >= c->sharpen_from && i < c->sharpen_to && c->sharpen > 0) v->lift[i] *= c->sharpen;
	}
	for (int i = 0; i < c->anti; i++) v->anti[i] = 1.0f / (1.0f + (1 + i) / slope);
	for (int i = 0; i < c->ncep; i++) {
		float t = (i - 16.0f) / (c->ncep - 16.0f);
		t = t < 0 ? 0 : t > 1 ? 1 : t;
		v->nlift[i] = i ? 1.0f / (1.0f + i / 4.0f) * (float)(0.25 + 0.375 * (1.0 + cos(PI * t))) : 2.0f;
	}
	for (int b = 0; b < bins; b++) v->rumble[b] = (float)(1.0 / (1.0 + exp(-((double)b * c->sr / c->hfft - 90.0) / 12.0)));
	/* average power of the breath gate over a pitch period: exp(-2k) I0(2k) */
	double k = 2.0 * c->breath_kappa, term = 1, sum = 1;
	for (int i = 1; i < 40; i++) {
		term *= (k / 2 / i) * (k / 2 / i);
		sum += term;
	}
	v->gate_norm = (float)(1.0 / sqrt(exp(-k) * sum));
	if (!(v->c.pre_gain > 0)) v->c.pre_gain = 1.0f;
	if (!(v->c.post_gain > 0)) v->c.post_gain = 1.0f;
	shelf(v->tone[0], 1900, 6, v->c.sr);
	shelf(v->tone[1], 8500, -5, v->c.sr);
	if (c->phase_noise > 0) {
		v->stray = malloc((size_t)bins * STRAY * 4);
		v->stray_most = malloc((size_t)bins * 4);
		if (!v->stray || !v->stray_most) return 0;
		float from = c->phase_from > 0 ? c->phase_from : 500.0f, full = c->phase_full > from ? c->phase_full : from + 1500.0f;
		for (int b = 0; b < bins; b++) {
			float t = ((float)b * c->sr / c->hfft - from) / (full - from);
			v->stray_most[b] = (t < 0 ? 0 : t > 1 ? 1 : t) * c->phase_noise;
		}
		double w = 2 * M_PI * 5000 / c->sr, alpha = sin(w) * M_SQRT1_2, a0 = 1 + alpha;
		v->soft_low[0] = v->soft_low[2] = (float)((1 - cos(w)) / 2 / a0);
		v->soft_low[1] = (float)((1 - cos(w)) / a0);
		v->soft_low[3] = (float)(-2 * cos(w) / a0);
		v->soft_low[4] = (float)((1 - alpha) / a0);
		shelf(v->soft[0], 7000, -2.5, c->sr);
		shelf(v->soft[1], 10500, -3.5, c->sr);
	}
	return 1;
}

static void free_frames(sk_vocoder *v) {
	float **all[] = {&v->h, &v->n, &v->f0, &v->vowel, &v->band, &v->hiss, &v->pulse, &v->white, &v->bnoise, &v->wav, &v->mix.out, &v->mix.wsum, &v->har.out,
	                 &v->har.wsum, &v->noi.out, &v->noi.wsum, &v->cap, &v->g_level, &v->g_smooth, &v->g_total};
	for (size_t i = 0; i < sizeof all / sizeof *all; i++) {
		free(*all[i]);
		*all[i] = NULL;
	}
	double **sums[] = {&v->e_sum, &v->g_sum, &v->f_sum, &v->l_sum, &v->v_sum};
	for (size_t i = 0; i < 5; i++) {
		free(*sums[i]);
		*sums[i] = NULL;
	}
	free(v->v_count);
	v->v_count = NULL;
	v->cap_frames = 0;
}

void sk_vocoder_free(sk_vocoder *v) {
	free_frames(v);
	fft_free(&v->fh);
	fft_free(&v->fn);
	free(v->lift);
	free(v->anti);
	free(v->nlift);
	free(v->rumble);
	free(v->scratch);
	free(v->stray);
	free(v->stray_most);
}

int sk_vocoder_reserve(sk_vocoder *v, int frames) {
	if (frames <= v->cap_frames) return 1;
	free_frames(v);
	int cap = frames + frames / 4 + 16, split = v->c.split_band;
	size_t s = (size_t)cap * v->c.hop * 4, cells = ((size_t)cap * v->c.hop / CELL + 2);
	int ok = 1;
#define GET(p, bytes) ok &= ((p) = malloc(bytes)) != NULL
	GET(v->h, (size_t)cap * v->hw * 4);
	GET(v->n, (size_t)cap * v->nw * 4);
	GET(v->f0, (size_t)cap * 4);
	GET(v->vowel, (size_t)cap * 4);
	GET(v->band, (size_t)cap * 4);
	GET(v->hiss, (size_t)cap * 4);
	GET(v->cap, (size_t)cap * 4);
	GET(v->pulse, s);
	GET(v->white, s);
	GET(v->wav, s);
	GET(v->har.out, s);
	GET(v->har.wsum, s);
	GET(v->noi.out, s);
	GET(v->noi.wsum, s);
	if (split) {
		GET(v->bnoise, s);
		GET(v->mix.out, s);
		GET(v->mix.wsum, s);
	}
	GET(v->g_level, cells * 4);
	GET(v->g_smooth, cells * 4);
	GET(v->g_total, cells * 4);
	GET(v->e_sum, cells * 8);
	GET(v->g_sum, cells * 8);
	GET(v->f_sum, cells * 8);
	GET(v->l_sum, cells * 8);
	GET(v->v_sum, cells * 8);
	GET(v->v_count, cells * sizeof(int));
#undef GET
	if (!ok) {
		free_frames(v);
		return 0;
	}
	v->cap_frames = cap;
	return 1;
}

static void ola_start(sk_ola *o, int count, int total) {
	o->next = o->final = 0;
	o->count = count;
	memset(o->out, 0, (size_t)total * 4);
	memset(o->wsum, 0, (size_t)total * 4);
}

void sk_vocoder_start(sk_vocoder *v, int first, int frames, int lead, int trail, const sk_params *p) {
	const sk_vocoder_cfg *c = &v->c;
	v->first = first;
	v->frames = frames;
	v->total = frames * c->hop;
	v->lead = lead;
	v->trail = trail;
	v->pitch = p->pitch < 0.25f ? 0.25f : p->pitch > 4.0f ? 4.0f : p->pitch;
	v->gain = p->gain;
	v->raw = p->raw;
	v->clear = c->clear_speech && p->least <= 0; /* single letters (the ones that are held) were understood better as they are */
	memset(v->tone_mem, 0, sizeof v->tone_mem);
	v->tone_in = v->tone_out = 0;
	v->made = v->capped = v->wav_done = v->read_pos = 0;
	v->cells = (v->total + CELL - 1) / CELL;
	v->c_energy = v->c_level = v->c_smooth = v->c_floor = v->c_total = 0;
	v->e_sum[0] = v->g_sum[0] = v->f_sum[0] = v->l_sum[0] = v->v_sum[0] = 0;
	v->v_count[0] = 0;
	v->cycle = 0;
	uint32_t seed = p->seed;
	rng_seed(&v->r_jitter, seed + 7919);
	rng_seed(&v->r_noise, seed + 17);
	rng_seed(&v->r_band, seed + 31337);
	if (v->stray) {
		rng_seed(&v->r_phase, seed + 104729);
		for (int i = 0; i < (c->hfft / 2 + 1) * STRAY; i++) v->stray[i] = rng_gauss(&v->r_phase);
		v->stray_at = 0;
	}
	memset(v->soft_mem, 0, sizeof v->soft_mem);
	v->soft_env = v->soft_cut = v->soft_target = 0;
	v->soft_n = 0;
	ola_start(&v->har, v->total / c->hhop + 2, v->total);
	ola_start(&v->noi, v->total / c->nhop + 2, v->total);
	if (c->split_band) ola_start(&v->mix, v->total / c->hhop + 1, v->total);
}

/* ---- stage 1: excitation, one frame at a time ---- */

static float pitch_at(const sk_vocoder *v, int f) {
	float x = v->f0[v->first + (f < v->frames ? f : v->frames - 1)] * v->pitch;
	float lo = v->c.f0_min, hi = v->c.f0_max;
	return x < lo ? lo : x > hi ? hi : x;
}

static int hiss_at(const sk_vocoder *v, int f) { return f >= 0 && f < v->frames && v->hiss[v->first + f] > 0.5f; }

static void make_excitation(sk_vocoder *v, int f) {
	const sk_vocoder_cfg *c = &v->c;
	int hop = c->hop;
	float *pulse = v->pulse + (size_t)f * hop, *white = v->white + (size_t)f * hop;
	float here = pitch_at(v, f), next = pitch_at(v, f + 1), amp = 1.0f, lim = c->limit * c->sr;
	if (c->jitter > 0) {
		here *= 1.0f + c->jitter * rng_gauss(&v->r_jitter);
		here = here < c->f0_min ? c->f0_min : here > c->f0_max ? c->f0_max : here;
	}
	if (c->shimmer > 0) {
		amp = 1.0f + c->shimmer * rng_gauss(&v->r_jitter);
		if (amp < 0.2f) amp = 0.2f;
	}
	double ratio = pow((double)next / here, 1.0 / hop), freq = here, within = 0, inv = 1.0 / c->sr, start = (double)v->cycle / PHASE_STEPS;
	int breath = c->breath_depth > 0;
	for (int s = 0; s < hop; s++) {
		within += freq * inv;
		double cyc = within + start;
		float frac = (float)(cyc - (int)cyc), harm = lim / (float)freq;
		if (harm < 1.0f) harm = 1.0f;
		int whole = (int)harm;
		float den = 2.0f * sin_cyc(0.5f * frac), core;
		if (den > -1e-5f && den < 1e-5f) core = (float)whole;
		else core = sin_cyc((whole + 0.5f) * frac) / den - 0.5f;
		float x = (core + (harm - whole) * cos_cyc((whole + 1.0f) * frac)) * sqrtf(2.0f / harm) * amp;
		pulse[s] = x;
		float n = rng_gauss(&v->r_noise);
		if (breath && c->breath_kappa > 0) {
			float gate = expf(c->breath_kappa * (cos_cyc(frac + 0.25f) - 1.0f)) * v->gate_norm;
			n *= 1.0f - c->breath_depth + c->breath_depth * gate;
		} else if (breath) {
			n *= 1.0f - 0.5f * c->breath_depth + 0.5f * c->breath_depth * (1.0f + tanhf(x));
		}
		white[s] = n;
		freq *= ratio;
	}
	double left = within - floor(within);
	v->cycle = (int)((v->cycle + (int64_t)floor(left * PHASE_STEPS + 0.5)) % PHASE_STEPS);
	if (!v->raw && !c->split_band && hiss_at(v, f - 1) && hiss_at(v, f) && hiss_at(v, f + 1)) { /* no voice inside s and ch: it sounds rough */
		float scale = sqrtf(0.5f / c->limit);
		for (int s = 0; s < hop; s++) pulse[s] = rng_gauss(&v->r_band) * scale;
	}
	if (c->split_band) {
		float scale = sqrtf(0.5f / c->limit), *b = v->bnoise + (size_t)f * hop;
		for (int s = 0; s < hop; s++) b[s] = rng_gauss(&v->r_band) * scale;
	}
}

/* ---- overlap-add helpers ---- */

static void window_in(const float *src, int total, int at, const float *win, int n, float *x) {
	int a = at < 0 ? -at : 0, b = at + n > total ? total - at : n;
	if (b < a) b = a;
	memset(x, 0, (size_t)a * 4);
	for (int i = a; i < b; i++) x[i] = src[at + i] * win[i];
	memset(x + b, 0, (size_t)(n - b) * 4);
}

static void window_out(sk_ola *o, int total, int at, const float *win, int n, int hop, const float *x) {
	int a = at < 0 ? -at : 0, b = at + n > total ? total - at : n;
	for (int i = a; i < b; i++) {
		o->out[at + i] += x[i] * win[i];
		o->wsum[at + i] += win[i] * win[i];
	}
	o->next++;
	int fin = o->next >= o->count ? total : at + hop;
	if (fin > total) fin = total;
	for (int i = o->final; i < fin; i++) o->out[i] = o->wsum[i] > 1e-8f ? o->out[i] / o->wsum[i] : 0.0f;
	if (fin > o->final) o->final = fin;
}

/* can the next sub-frame run when `have` source samples are final? */
static int ready(const sk_ola *o, int hop, int fft, int have, int total) {
	return o->next < o->count && (have >= total || o->next * hop + fft / 2 <= have);
}

/* ---- stage 2 (voices trained with it): pulses below a limit that follows the sound, noise above ---- */

static void mix_step(sk_vocoder *v) {
	const sk_vocoder_cfg *c = &v->c;
	int n = c->hfft, bins = n / 2 + 1, at = v->mix.next * c->hhop - n / 2;
	float *x = v->scratch, *pr = x + n, *pi = pr + bins, *br = pi + bins, *bi = br + bins;
	int fi = (int)((int64_t)v->mix.next * v->frames / v->mix.count);
	float lim = v->band[v->first + (fi < v->frames ? fi : v->frames - 1)];
	window_in(v->pulse, v->total, at, v->fh.win, n, x);
	fft_forward(&v->fh, x, pr, pi);
	window_in(v->bnoise, v->total, at, v->fh.win, n, x);
	fft_forward(&v->fh, x, br, bi);
	float width = lim > 2000.0f ? 1600.0f : 400.0f, lo = lim - 0.5f * width, step = (float)c->sr / n;
	for (int k = 0; k < bins; k++) {
		float keep = 0.0f, u = lim <= 10.0f ? 1.0f : (k * step - lo) / width;
		if (u <= 0.0f) keep = 1.0f;
		else if (u < 1.0f) keep = 0.5f * (1.0f + cosf((float)PI * u));
		float q = 1.0f - keep * keep, other = (q > 0.0f ? sqrtf(q) : 0.0f) * v->rumble[k];
		pr[k] = pr[k] * keep + br[k] * other;
		pi[k] = pi[k] * keep + bi[k] * other;
	}
	pi[0] = pi[bins - 1] = 0.0f;
	fft_inverse(&v->fh, pr, pi, x);
	window_out(&v->mix, v->total, at, v->fh.win, n, c->hhop, x);
}

/* ---- stage 3: the two filters ---- */

static float gain_at(const float *co, int stride, int split, int steps, int n, int i) {
	i = i < 0 ? 0 : i >= n ? n - 1 : i;
	return co[(size_t)(i / steps) * stride + split + i % steps];
}

static void filter_step(sk_vocoder *v, int harmonic) {
	const sk_vocoder_cfg *c = &v->c;
	const sk_fft *f = harmonic ? &v->fh : &v->fn;
	sk_ola *o = harmonic ? &v->har : &v->noi;
	int n = f->n, bins = n / 2 + 1, hop = harmonic ? c->hhop : c->nhop, steps = c->hop / hop, stride = harmonic ? v->hw : v->nw;
	int causal = harmonic ? c->causal : c->ncep, anti = harmonic ? c->anti : 0, split = causal + anti, sf = o->next, count = v->frames * steps;
	const float *co = (harmonic ? v->h + (size_t)v->first * v->hw : v->n + (size_t)v->first * v->nw);
	const float *src = !harmonic ? v->white : c->split_band ? v->mix.out : v->pulse;
	float *x = v->scratch, *re = x + n, *im = re + bins, *sr = im + bins, *si = sr + bins;
	int last = v->frames - 1;
	double pos = ((sf < count ? sf : count) + 0.5) * ((double)v->frames / (count + 1)) - 0.5;
	pos = pos < 0 ? 0 : pos > last ? last : pos;
	int i0 = (int)pos, i1 = i0 < last ? i0 + 1 : last;
	float w1 = (float)(pos - i0), w0 = 1.0f - w1;
	const float *a = co + (size_t)i0 * stride, *b = co + (size_t)i1 * stride;
#define G(k) gain_at(co, stride, split, steps, count, g + (k))
	int g = sf < count ? sf : count - 1;
	float gain = harmonic ? 0.25f * G(-1) + 0.5f * G(0) + 0.25f * G(1) : 0.125f * (G(-2) + G(2)) + 0.25f * (G(-1) + G(0) + G(1));
#undef G
	const float *lift = harmonic ? v->lift : v->nlift;
	for (int i = 0; i < causal; i++) x[i] = (w0 * a[i] + w1 * b[i]) * lift[i];
	memset(x + causal, 0, (size_t)(n - causal) * 4);
	x[0] += gain;
	if (harmonic && c->adaptive_lifter > 0) {
		/* fade the cepstrum out before one pitch period, so the filter never models single harmonics */
		float f0 = (w0 * v->f0[v->first + i0] + w1 * v->f0[v->first + i1]) * v->pitch;
		float t0 = c->sr / (f0 < c->f0_min ? c->f0_min : f0), from = c->adaptive_lifter * t0, span = t0 - from;
		int start = from >= (float)causal ? causal : from > 0.0f ? (int)from + 1 : 0;
		for (int i = start; i < causal; i++) {
			float u = (i - from) / (span < 1.0f ? 1.0f : span);
			x[i] *= u >= 1.0f ? 0.0f : 0.5f * (1.0f + cosf((float)PI * u));
		}
	}
	for (int i = 0; i < anti; i++) x[n - 1 - i] = (w0 * a[causal + i] + w1 * b[causal + i]) * v->anti[i];
	fft_forward(f, x, re, im);
	if (harmonic && v->stray) { /* pulses that are all alike buzz; higher up their phase strays a little from one to the next */
		const float *s[STRAY];
		for (int i = 0; i < STRAY; i++) s[i] = v->stray + (size_t)((v->stray_at + i) % STRAY) * bins;
		for (int k = 0; k < bins; k++)
			im[k] += v->stray_most[k] * (STRAY_SMOOTH[0] * (s[0][k] + s[4][k]) + STRAY_SMOOTH[1] * (s[1][k] + s[3][k]) + STRAY_SMOOTH[2] * s[2][k]);
		float *oldest = v->stray + (size_t)v->stray_at * bins;
		for (int k = 0; k < bins; k++) oldest[k] = rng_gauss(&v->r_phase);
		v->stray_at = (v->stray_at + 1) % STRAY;
	}
	sk_kern()->cexp_split(re, im, bins);
	int at = sf * hop - n / 2;
	window_in(src, v->total, at, f->win, n, x);
	fft_forward(f, x, sr, si);
	for (int k = 0; k < bins; k++) {
		float r = sr[k] * re[k] - si[k] * im[k];
		si[k] = sr[k] * im[k] + si[k] * re[k];
		sr[k] = r;
	}
	si[0] = si[bins - 1] = 0.0f;
	fft_inverse(f, sr, si, x);
	window_out(o, v->total, at, f->win, n, hop, x);
}

/* ---- stage 4: keep breath under the voice in vowels, add the two, fade the edges ---- */

static float fade(float x) { return 0.5f - 0.5f * cosf((float)PI * (x < 0 ? 0 : x > 1 ? 1 : x)); }

static void sum_up(sk_vocoder *v) {
	const sk_vocoder_cfg *c = &v->c;
	int hop = c->hop, have = v->har.final < v->noi.final ? v->har.final : v->noi.final;
	float cap = powf(10.0f, c->noise_cap_db / 10.0f);
	for (; v->capped < v->frames && (v->capped + 1) * hop <= have; v->capped++) {
		float g = 1.0f;
		if (v->vowel[v->first + v->capped] > 0.5f) {
			const float *h = v->har.out + (size_t)v->capped * hop, *n = v->noi.out + (size_t)v->capped * hop;
			float hp = 0, np = 0;
			for (int i = 0; i < hop; i++) {
				hp += h[i] * h[i];
				np += n[i] * n[i];
			}
			float r = hp * cap / fmaxf(np * c->noise_scale * c->noise_scale, 1e-20f * hop);
			g = r < 1.0f ? sqrtf(r) : 1.0f;
		}
		v->cap[v->capped] = g;
	}
	int upto = v->capped >= v->frames ? v->total : v->capped * hop - hop / 2, last = v->frames - 1;
	float ql = v->lead * hop / 4.0f, qt = v->trail * hop / 4.0f, fl = ql > 1 ? ql : 1, ft = qt > 1 ? qt : 1;
	for (int i = v->wav_done; i < upto; i++) {
		float pos = (i + 0.5f) / hop - 0.5f;
		pos = pos < 0 ? 0 : pos > last ? last : pos;
		int f = (int)pos;
		float u = pos - f, g = (1 - u) * v->cap[f] + u * v->cap[f < last ? f + 1 : last];
		float x = v->har.out[i] + v->noi.out[i] * c->noise_scale * g;
		if (i < 2 * ql) x *= fade((i - ql) / fl);
		if (qt > 0 && i > v->total - 2 * qt - 1) x *= fade((v->total - qt - i) / ft);
		v->wav[i] = x;
	}
	if (upto > v->wav_done) v->wav_done = upto;
}

/* ---- stage 5: even out the level (docs/tts.js _levelSpeech and _cleanFloor, on 1 ms cells) ---- */

static float window_mean(const double *sum, int k, int half, int cells) {
	int a = k > half ? k - half : 0, b = k + half < cells ? k + half : cells;
	return (float)((sum[b] - sum[a]) / (b - a));
}

/* gain for the sound around cell k, hisses left out: they are quiet by nature and are not speech to be turned up */
static float speech_gain(const sk_vocoder *v, int k) {
	int a = k > 70 ? k - 70 : 0, b = k + 70 < v->cells ? k + 70 : v->cells, count = v->v_count[b] - v->v_count[a];
	float db = count ? 10.0f * log10f((float)((v->v_sum[b] - v->v_sum[a]) / count) + 1e-14f) : -140.0f, g = 0;
	if (db > -44.0f && db < -19.0f) {
		g = (-19.0f - db) * 0.42f;
		g = (g > 5.5f ? 5.5f : g) * (db < -36.0f ? (db + 44.0f) / 8.0f : 1.0f);
	} else if (db > -13.5f) {
		g = -(db + 13.5f) * 0.45f;
	}
	return powf(10.0f, g / 20.0f);
}

static void level(sk_vocoder *v) {
	int end = v->wav_done >= v->total, N = v->cells;
	float pre = v->c.pre_gain;
	for (; v->c_energy < N && (end || (v->c_energy + 1) * CELL <= v->wav_done); v->c_energy++) {
		int a = v->c_energy * CELL, b = a + CELL < v->total ? a + CELL : v->total;
		double e = 0;
		for (int i = a; i < b; i++) e += (double)v->wav[i] * v->wav[i];
		v->e_sum[v->c_energy + 1] = v->e_sum[v->c_energy] + e * pre * pre / CELL;
		int quiet = hiss_at(v, a / v->c.hop);
		v->v_sum[v->c_energy + 1] = v->v_sum[v->c_energy] + (quiet ? 0 : e * pre * pre / CELL);
		v->v_count[v->c_energy + 1] = v->v_count[v->c_energy] + !quiet;
	}
	int have = v->c_energy;
#define REACH(k, half) ((k) < N && (have >= N || (k) + (half) <= have))
	while (REACH(v->c_level, 70)) {
		int k = v->c_level, e = k, hop = v->c.hop;
		while (e < N && hiss_at(v, e * CELL / hop)) e++;
		if (e == k) {
			v->g_sum[k + 1] = v->g_sum[k] + speech_gain(v, k);
			v->c_level++;
			continue;
		}
		/* a hiss takes the gain of the speech beside it, so the balance stays as the voice made it */
		if (e < N ? !REACH(e, 70) : have < N) break; /* a hiss that ends the sound has to be made before it can be levelled */
		float g = e < N ? speech_gain(v, e) : 1.0f;
		if (k > 0) {
			float before = (float)(v->g_sum[k] - v->g_sum[k - 1]);
			g = e >= N || before < g ? before : g;
		}
		for (; k < e; k++) v->g_sum[k + 1] = v->g_sum[k] + g;
		v->c_level = e;
	}
	have = v->c_level;
	for (; REACH(v->c_smooth, 30); v->c_smooth++) {
		int k = v->c_smooth;
		float g = v->g_smooth[k] = window_mean(v->g_sum, k, 30, N);
		v->l_sum[k + 1] = v->l_sum[k] + (v->e_sum[k + 1] - v->e_sum[k]) * g * g;
	}
	have = v->c_smooth;
	for (; REACH(v->c_floor, 10); v->c_floor++) {
		float db = 10.0f * log10f(window_mean(v->l_sum, v->c_floor, 10, N) + 1e-14f), cut = db < -52.0f ? -52.0f - db : 0.0f;
		v->f_sum[v->c_floor + 1] = v->f_sum[v->c_floor] + powf(10.0f, -(cut > 36.0f ? 36.0f : cut) / 20.0f);
	}
	have = v->c_floor;
	for (; REACH(v->c_total, 4); v->c_total++) v->g_total[v->c_total] = v->g_smooth[v->c_total] * window_mean(v->f_sum, v->c_total, 4, N);
#undef REACH
}

static float clearer(sk_vocoder *v, float x) {
	float y = x;
	if (!v->clear) return x;
	for (int i = 0; i < 2; i++) {
		const float *c = v->tone[i];
		float *z = v->tone_mem[i], in = y;
		y = c[0] * in + z[0];
		z[0] = c[1] * in - c[3] * y + z[1] + 1e-20f; /* no denormals in silence */
		z[1] = c[2] * in - c[4] * y;
	}
	v->tone_in += (x * x - v->tone_in) * 0.012f; /* over 3.5 ms */
	v->tone_out += (y * y - v->tone_out) * 0.012f;
	float loud = (v->tone_in + 1e-12f) / (v->tone_out + 1e-12f);
	return loud < 1.0f ? y * sqrtf(loud * sqrtf(loud)) : y;
}

/* docs/tts.js _deess: while s and sh are loud, what is above 5 kHz is turned down, and the very top a little always */
static void softer(sk_vocoder *v, float *buf, int n) {
	if (!v->stray) return;
	const float *sl = v->soft_low, *s0 = v->soft[0], *s1 = v->soft[1];
	float zl0 = v->soft_mem[2][0], zl1 = v->soft_mem[2][1];
	float z00 = v->soft_mem[0][0], z01 = v->soft_mem[0][1];
	float z10 = v->soft_mem[1][0], z11 = v->soft_mem[1][1];
	float env = v->soft_env, cut = v->soft_cut, target = v->soft_target;
	int rem = v->soft_n, i = 0;
	while (i < n) {
		if (rem == 0) {
			float db = 10.0f * log10f(env + 1e-12f);
			target = 0.45f / (1.0f + expf(-(db + 28.0f) / 4.0f));
			rem = CELL;
		}
		int take = n - i < rem ? n - i : rem;
		for (int j = 0; j < take; j++) {
			float x = buf[i + j];
			float low = sl[0] * x + zl0;
			zl0 = sl[1] * x - sl[3] * low + zl1 + 1e-20f;
			zl1 = sl[2] * x - sl[4] * low;
			float high = x - low, p = high * high;
			env += (p > env ? 0.0408105f : 0.00059506f) * (p - env) + 1e-20f; /* up in 1 ms, down in 70 */
			cut += 0.0309276f * (target - cut); /* 120 Hz */
			float y = low + high * (1.0f - cut);
			float y0 = s0[0] * y + z00;
			z00 = s0[1] * y - s0[3] * y0 + z01 + 1e-20f;
			z01 = s0[2] * y - s0[4] * y0;
			float y1 = s1[0] * y0 + z10;
			z10 = s1[1] * y0 - s1[3] * y1 + z11 + 1e-20f;
			z11 = s1[2] * y0 - s1[4] * y1;
			buf[i + j] = y1;
		}
		rem -= take;
		i += take;
	}
	v->soft_mem[2][0] = zl0;
	v->soft_mem[2][1] = zl1;
	v->soft_mem[0][0] = z00;
	v->soft_mem[0][1] = z01;
	v->soft_mem[1][0] = z10;
	v->soft_mem[1][1] = z11;
	v->soft_env = env;
	v->soft_cut = cut;
	v->soft_target = target;
	v->soft_n = rem;
}

static float limit(float x) {
	float a = fabsf(x);
	if (a <= 0.75f) return x;
	a = 0.75f + 0.23f * tanhf((a - 0.75f) / 0.23f);
	return x < 0 ? -a : a;
}

int sk_vocoder_read(sk_vocoder *v, int16_t *out, int max, volatile int *cancel) {
	const sk_vocoder_cfg *c = &v->c;
	int left = v->total - v->read_pos, want = max < left ? max : left;
	if (want <= 0) return 0;
	for (;;) {
		int done = v->raw ? v->wav_done : v->c_total >= v->cells ? v->total : (v->c_total - 1) * CELL;
		if (done >= v->read_pos + want) break;
		if (*cancel) return 0;
		if (v->made < v->frames) make_excitation(v, v->made++);
		int have = v->made * c->hop;
		if (c->split_band) {
			while (ready(&v->mix, c->hhop, c->hfft, have, v->total)) mix_step(v);
			while (ready(&v->har, c->hhop, c->hfft, v->mix.final, v->total)) filter_step(v, 1);
		} else {
			while (ready(&v->har, c->hhop, c->hfft, have, v->total)) filter_step(v, 1);
		}
		while (ready(&v->noi, c->nhop, c->nfft, have, v->total)) filter_step(v, 0);
		sum_up(v);
		if (!v->raw) level(v);
	}
	if (v->raw) {
		for (int i = 0; i < want; i++) {
			float x = v->wav[v->read_pos + i] * 32767.0f;
			out[i] = (int16_t)(x > 32767 ? 32767 : x < -32767 ? -32767 : x < 0 ? x - 0.5f : x + 0.5f);
		}
	} else {
		float tmp[256];
		for (int i = 0; i < want; i += 256) {
			int chunk = want - i < 256 ? want - i : 256;
			for (int j = 0; j < chunk; j++) {
				int p = v->read_pos + i + j;
				float u = (p + 0.5f) / CELL - 0.5f;
				u = u < 0 ? 0 : u;
				int k = (int)u, k2 = k + 1 < v->cells ? k + 1 : v->cells - 1;
				if (k >= v->cells) k = v->cells - 1;
				u -= k;
				tmp[j] = clearer(v, v->wav[p] * c->pre_gain * c->post_gain * ((1 - u) * v->g_total[k] + u * v->g_total[k2]));
			}
			softer(v, tmp, chunk);
			for (int j = 0; j < chunk; j++) {
				float x = limit(v->gain * tmp[j]) * 32767.0f;
				out[i + j] = (int16_t)(x > 32767 ? 32767 : x < -32767 ? -32767 : x < 0 ? x - 0.5f : x + 0.5f);
			}
		}
	}
	v->read_pos += want;
	return want;
}

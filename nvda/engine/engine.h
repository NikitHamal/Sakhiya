/* Copyright (C) 2026 Nikit Hamal. SPDX-License-Identifier: GPL-2.0-or-later */
/* Internal types shared by sakhiya.c and vocoder.c. */
#ifndef SK_ENGINE_H
#define SK_ENGINE_H

#include "kernels.h"
#include "sakhiya.h"

const sk_kernels *sk_kern(void);

/* ---- vocoder: spectrum frames -> samples, made on demand ---- */

typedef struct {
	int sr, hop, hfft, hhop, nfft, nhop, causal, anti, ncep, sharpen_from, sharpen_to, split_band, has_voiced_f, clear_speech;
	float limit, f0_min, f0_max, adaptive_lifter, noise_cap_db, sharpen, noise_scale, open_limit, consonant_limit, jitter, shimmer, breath_depth,
	    breath_kappa, pre_gain, post_gain, lifter_slope_k, phase_noise, phase_from, phase_full;
} sk_vocoder_cfg;

typedef struct {
	uint32_t s;
	int has;
	double spare;
} sk_rng;

typedef struct {
	int n;
	unsigned short *rev;
	float *cosm, *sinm, *cosn, *sinn, *win;
} sk_fft;

typedef struct {
	float *out, *wsum;
	int next, count, final; /* next sub-frame, how many there are, samples that will not change any more */
} sk_ola;

typedef struct {
	sk_vocoder_cfg c;
	int hw, nw; /* floats per frame in h and n */
	/* one utterance; arrays hold cap_frames frames and the utterance uses frames first..first+frames */
	int cap_frames, first, frames, total, lead, trail;
	float *h, *n, *f0, *vowel, *band, *hiss; /* hiss: 1 in the frames of s, sh, ch */
	float *pulse, *white, *bnoise, *wav;
	sk_ola mix, har, noi;
	float *cap;
	float *g_level, *g_smooth, *g_total;
	double *e_sum, *g_sum, *f_sum, *l_sum, *v_sum; /* v_sum: energy outside hisses */
	int *v_count;
	int made, capped, wav_done, read_pos;
	int cells, c_energy, c_level, c_smooth, c_floor, c_total;
	double phase;
	int cycle;
	sk_rng r_jitter, r_noise, r_band, r_phase;
	float pitch, gain, gate_norm;
	int raw;
	float tone[2][5], tone_mem[2][2], tone_in, tone_out; /* clearer consonants */
	int clear;
	float *stray, *stray_most; /* how far the phase strays, now and in the sub-frames around it, and by how much at each frequency */
	int stray_at;
	float soft_bp[5], soft_mem[2], soft_atk, soft_rel, soft_smooth, soft_env, soft_cut, soft_target; /* softer hisses */
	int soft_n;
	sk_fft fh, fn;
	float *lift, *anti, *nlift, *rumble, *scratch;
} sk_vocoder;

int sk_vocoder_init(sk_vocoder *v);
int sk_vocoder_reserve(sk_vocoder *v, int frames);
void sk_vocoder_start(sk_vocoder *v, int first, int frames, int lead, int trail, const sk_params *p);
int sk_vocoder_read(sk_vocoder *v, int16_t *out, int max, volatile int *cancel);
void sk_vocoder_free(sk_vocoder *v);

/* ---- network ---- */

#define SK_MAX_BLOCKS 8
#define ATTACK 5
#define GLIDE 5

/* the weights are floats (w), or as in the file 8-bit numbers (q) with a scale for each input or each output; either way packed in panels */
typedef struct {
	int in, out;
	float *w, *b;
	signed char *q;
	float *by_in, *by_out;
} linear;

typedef struct {
	float *w, *b;
} norm;

typedef struct {
	float *w, *b;
	int dil;
} dwconv;

typedef struct {
	int attention, gelu; /* gelu: the activation of a convolution block */
	float *gamma;        /* per channel scale of what the block adds, or NULL */
	norm n1, n2;
	linear qkv, out, up, down;
	dwconv dw;
} block;

typedef struct {
	int n, ch, has_norm;
	block b[SK_MAX_BLOCKS];
	norm norm;
} stack;

struct sk_voice {
	volatile int cancel;
	int ch, symbols, stresses, conv, dur_ch, dur_norm_first, comma_id, comma_min, chha_id, schwa_id;
	float final_chha;
	float *table, *tokens, *stress, *enc_voice, *dec_voice;
	float *attack, *glide; /* only in some voices: how much softer the first frames of a sound with pitch are, and the weights that smooth the pitch */
	stack enc, pros, aco;
	linear dur1, dur2, dur_out, frame_pos, pros_head, pros_proj, harm, noise;
	norm durn1, durn2;
	float *work;
	size_t work_cap;
	int *plan, plan_n;
	sk_vocoder voc;
};

#endif

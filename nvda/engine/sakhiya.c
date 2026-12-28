/* Copyright (C) 2026 Nikit Hamal. SPDX-License-Identifier: GPL-2.0-or-later */
/* The network (text symbols -> durations -> spectrum) and the public functions. The vocoder is in vocoder.c. */
#include "engine.h"
#include "team.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const sk_kernels *g_forced;

const sk_kernels *sk_kern(void) {
	static const sk_kernels *k;
	if (g_forced) return g_forced;
	if (!k) {
		__builtin_cpu_init();
		k = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? &sk_kernels_avx2 : &sk_kernels_sse2;
	}
	return k;
}

/* ---- voice file ---- */

typedef struct {
	char name[80];
	int dims[3], nd, size, type;
	const uint8_t *raw; /* in the file, until taken */
	float *data;
} tensor;

typedef struct {
	const uint8_t *p, *end;
} reader;

static int take(reader *r, void *dst, size_t n) {
	if ((size_t)(r->end - r->p) < n) return 0;
	memcpy(dst, r->p, n);
	r->p += n;
	return 1;
}

static float half_to_float(uint16_t h) {
	int e = (h >> 10) & 31, m = h & 1023;
	float v = e == 0 ? ldexpf((float)m, -24) : ldexpf((float)(m + 1024), e - 25);
	return h & 0x8000 ? -v : v;
}

static int read_tensor(reader *r, tensor *t) {
	uint16_t len;
	uint8_t type, nd;
	memset(t, 0, sizeof *t);
	if (!take(r, &len, 2) || !take(r, &type, 1) || !take(r, &nd, 1) || len >= sizeof t->name || nd < 1 || nd > 3) return 0;
	if (!take(r, t->name, len)) return 0;
	t->nd = nd;
	double total = 1;
	for (int i = 0; i < nd; i++) {
		uint32_t d;
		if (!take(r, &d, 4) || d < 1 || d > (1u << 20)) return 0;
		t->dims[i] = (int)d;
		total *= d;
	}
	if (total > (1 << 24)) return 0;
	t->size = (int)total;
	int rows = t->dims[0], cols = t->size / rows;
	size_t left = (size_t)(r->end - r->p), n = (size_t)t->size;
	size_t need = type == 0 ? n * 4 : type == 1 ? n + (size_t)rows * 8 : type == 2 ? n * 2 : type == 3 ? n + (size_t)cols * 4 : left + 1;
	if (left < need) return 0;
	t->type = type;
	t->raw = r->p;
	r->p += need;
	return 1;
}

/* the numbers of a tensor as floats, made when first asked for: most weights never are */
static float *floats(tensor *t) {
	if (t->data) return t->data;
	int rows = t->dims[0], cols = t->size / rows;
	size_t n = (size_t)t->size;
	if (!t->raw || !(t->data = malloc(n * 4))) return NULL;
	if (t->type == 0) {
		memcpy(t->data, t->raw, n * 4);
	} else if (t->type == 2) {
		for (size_t i = 0; i < n; i++) {
			uint16_t h;
			memcpy(&h, t->raw + i * 2, 2);
			t->data[i] = half_to_float(h);
		}
	} else if (t->type == 1) { /* one scale and zero point per row */
		const int8_t *q = (const int8_t *)t->raw + (size_t)rows * 8;
		for (int i = 0; i < rows; i++) {
			float s, z;
			memcpy(&s, t->raw + i * 4, 4);
			memcpy(&z, t->raw + ((size_t)rows + i) * 4, 4);
			for (int j = 0; j < cols; j++) t->data[(size_t)i * cols + j] = (q[(size_t)i * cols + j] - z) * s;
		}
	} else { /* one scale per column */
		const int8_t *q = (const int8_t *)t->raw + (size_t)cols * 4;
		for (int j = 0; j < cols; j++) {
			float s;
			memcpy(&s, t->raw + j * 4, 4);
			for (int i = 0; i < rows; i++) t->data[(size_t)i * cols + j] = q[(size_t)i * cols + j] * s;
		}
	}
	return t->data;
}

typedef struct {
	tensor *t;
	int n, missing;
} bag;

static tensor *find(bag *b, const char *prefix, const char *name) {
	char full[160];
	snprintf(full, sizeof full, "%s%s", prefix, name);
	for (int i = 0; i < b->n; i++)
		if (!strcmp(b->t[i].name, full)) return &b->t[i];
	return NULL;
}

static float *steal(bag *b, const char *prefix, const char *name, int size) {
	tensor *t = find(b, prefix, name);
	float *d = t && t->size == size ? floats(t) : NULL;
	if (!d) {
		b->missing++;
		return NULL;
	}
	t->data = NULL;
	t->raw = NULL;
	return d;
}

static float cfg(bag *b, const char *name) {
	tensor *t = find(b, "cfg.", name);
	return t && floats(t) ? t->data[0] : 0.0f;
}

/* voice files are data, not trusted code: every cfg number must be finite and in a sane range,
   or the whole voice is refused (GHSA-pw5w-pm5x-9qrf, reported by noob6t5) */
static int cfg_ok(float x, float lo, float hi) { return isfinite(x) && x >= lo && x <= hi; }

/* ---- layers ---- */

/* rows x cols weights (row = input) into panels of SK_PANEL columns */
static void pack_into(float *dst, const float *w, int in, int out) {
	for (int c = 0; c < out; c += SK_PANEL)
		for (int k = 0; k < in; k++)
			for (int j = 0; j < SK_PANEL; j++) *dst++ = c + j < out ? w[(size_t)k * out + c + j] : 0.0f;
}

static size_t packed_size(int in, int out) { return (size_t)in * ((out + SK_PANEL - 1) / SK_PANEL * SK_PANEL); }

/* keeps 8-bit weights as they are; 0 if these are not such */
static int load_small(bag *b, linear *l, const char *prefix, const char *name) {
	tensor *t = find(b, prefix, name);
	int in = l->in, out = l->out, wide = (out + SK_PANEL - 1) / SK_PANEL * SK_PANEL;
	if (!t || !t->raw || t->data || (t->type != 1 && t->type != 3) || t->nd != 2 || t->dims[0] != in || t->dims[1] != out || in > 4096) return 0;
	int scales = t->type == 1 ? in : out;
	const int8_t *q = (const int8_t *)t->raw + (size_t)scales * (t->type == 1 ? 8 : 4);
	if (t->type == 1)
		for (int i = 0; i < in; i++) {
			float z;
			memcpy(&z, t->raw + ((size_t)in + i) * 4, 4);
			if (z != 0.0f) return 0;
		}
	float *s = calloc((size_t)(t->type == 1 ? in : wide), 4);
	l->q = calloc((size_t)in * wide, 1);
	if (t->type == 1) l->by_in = s;
	else l->by_out = s;
	if (!s || !l->q) {
		b->missing++;
		return 1;
	}
	memcpy(s, t->raw, (size_t)scales * 4);
	signed char *d = l->q;
	for (int c = 0; c < out; c += SK_PANEL)
		for (int k = 0; k < in; k++, d += SK_PANEL) memcpy(d, q + (size_t)k * out + c, (size_t)(c + SK_PANEL <= out ? SK_PANEL : out - c));
	return 1;
}

static linear load_linear(bag *b, const char *prefix, const char *name, int in, int out) {
	char s[96];
	linear l = {.in = in, .out = out};
	snprintf(s, sizeof s, "%s.weight", name);
	if (load_small(b, &l, prefix, s)) {
		snprintf(s, sizeof s, "%s.bias", name);
		l.b = steal(b, prefix, s, out);
		return l;
	}
	float *w = steal(b, prefix, s, in * out);
	snprintf(s, sizeof s, "%s.bias", name);
	l.b = steal(b, prefix, s, out);
	l.w = malloc(packed_size(in, out) * 4);
	if (w && l.w) pack_into(l.w, w, in, out);
	else b->missing++;
	free(w);
	return l;
}

/* a kernel-3 convolution is a matrix product over three neighbouring rows; ONNX order is [out][in][3] */
static linear load_conv3(bag *b, const char *prefix, const char *name, int in, int out) {
	char s[96];
	linear l = {.in = in * 3, .out = out};
	snprintf(s, sizeof s, "%s.weight", name);
	float *w = steal(b, prefix, s, in * out * 3);
	snprintf(s, sizeof s, "%s.bias", name);
	l.b = steal(b, prefix, s, out);
	l.w = malloc(packed_size(in * 3, out) * 4);
	float *t = malloc((size_t)in * out * 3 * 4);
	if (w && t && l.w) {
		for (int o = 0; o < out; o++)
			for (int i = 0; i < in; i++)
				for (int k = 0; k < 3; k++) t[(size_t)(k * in + i) * out + o] = w[((size_t)o * in + i) * 3 + k];
		pack_into(l.w, t, in * 3, out);
	} else {
		b->missing++;
	}
	free(w);
	free(t);
	return l;
}

static norm load_norm(bag *b, const char *prefix, const char *name, int n) {
	char s[96];
	norm l;
	snprintf(s, sizeof s, "%s.weight", name);
	l.w = steal(b, prefix, s, n);
	snprintf(s, sizeof s, "%s.bias", name);
	l.b = steal(b, prefix, s, n);
	return l;
}

static dwconv load_dw(bag *b, const char *prefix, const char *name, int ch) {
	char s[96];
	dwconv l = {NULL, NULL, 1};
	snprintf(s, sizeof s, "%s.weight", name);
	float *w = steal(b, prefix, s, ch * 7);
	snprintf(s, sizeof s, "%s.bias", name);
	l.b = steal(b, prefix, s, ch);
	snprintf(s, sizeof s, "%s.dilation", name);
	tensor *d = find(b, prefix, s);
	if (d && floats(d)) l.dil = (int)d->data[0];
	l.w = malloc((size_t)ch * 7 * 4);
	if (w && l.w) {
		for (int c = 0; c < ch; c++)
			for (int k = 0; k < 7; k++) l.w[k * ch + c] = w[c * 7 + k];
	} else {
		b->missing++;
	}
	free(w);
	return l;
}

static void load_stack(bag *b, stack *s, const char *part, const char *name, int ch) {
	char p[64], probe[80];
	s->ch = ch;
	for (s->n = 0; s->n < SK_MAX_BLOCKS; s->n++) {
		block *k = &s->b[s->n];
		snprintf(p, sizeof p, "%s%s.%s%d.", part, name, name[0] && strstr(name, "_blocks") ? "" : "blocks.", s->n);
		snprintf(probe, sizeof probe, "%s", p);
		tensor *t = find(b, probe, "attention.qkv.weight");
		if (t) {
			tensor *e = find(b, p, "expand.weight");
			int ff = e ? e->dims[1] : 0;
			k->attention = 1;
			k->n1 = load_norm(b, p, "norm1", ch);
			k->qkv = load_linear(b, p, "attention.qkv", ch, ch * 3);
			k->out = load_linear(b, p, "attention.out", ch, ch);
			k->n2 = load_norm(b, p, "norm2", ch);
			k->dw = load_dw(b, p, "depthwise", ch);
			k->up = load_linear(b, p, "expand", ch, ff);
			k->down = load_linear(b, p, "project", ff, ch);
		} else if ((t = find(b, probe, "pw1.weight"))) {
			int ff = t->dims[1];
			k->attention = 0;
			k->dw = load_dw(b, p, "dw", ch);
			k->n2 = load_norm(b, p, "norm", ch);
			k->up = load_linear(b, p, "pw1", ch, ff);
			k->down = load_linear(b, p, "pw2", ff, ch);
		} else {
			break;
		}
		/* the newer small voices scale what each block adds, channel by channel */
		if (find(b, p, "gamma")) k->gamma = steal(b, p, "gamma", ch);
		k->gelu = cfg(b, "convnext_gelu") > 0.5f;
	}
	if (!s->n) b->missing++;
	s->has_norm = 0;
	snprintf(p, sizeof p, "%s%s.", part, name);
	if (find(b, p, "norm.weight")) {
		s->has_norm = 1;
		s->norm = load_norm(b, p, "norm", ch);
	}
}

sk_voice *sk_load(const void *data, size_t size) {
	reader r = {data, (const uint8_t *)data + size};
	char magic[4];
	uint32_t count;
	if (!data || !take(&r, magic, 4) || memcmp(magic, "SKV1", 4) || !take(&r, &count, 4) || count > 4096) return NULL;
	bag b = {calloc(count, sizeof(tensor)), 0, 0};
	sk_voice *v = calloc(1, sizeof *v);
	if (v) sk_team_open();
	if (!b.t || !v) goto fail;
	for (; b.n < (int)count; b.n++)
		if (!read_tensor(&r, &b.t[b.n])) {
			free(b.t[b.n].data);
			goto fail;
		}
	tensor *tok = find(&b, "enc.", "tokens.weight"), *st = find(&b, "enc.", "stress.weight"), *tab = find(&b, "cfg.", "table");
	if (!tok || !st || !tab || tok->nd != 2 || tab->size != tok->dims[0] * 4) goto fail;
	int ch = v->ch = tok->dims[1];
	if (ch % 8 || ch > 1024 || st->dims[1] != ch) goto fail;
	v->symbols = tok->dims[0];
	v->stresses = st->dims[0];
	v->table = steal(&b, "cfg.", "table", tab->size);
	v->tokens = steal(&b, "enc.", "tokens.weight", tok->size);
	v->stress = steal(&b, "enc.", "stress.weight", st->size);
	{
		float comma_id = cfg(&b, "comma_id"), comma_min = cfg(&b, "comma_min_frames");
		float chha_id = find(&b, "cfg.", "chha_id") ? cfg(&b, "chha_id") : -1.0f;
		float schwa_id = find(&b, "cfg.", "schwa_id") ? cfg(&b, "schwa_id") : -1.0f;
		if (!cfg_ok(comma_id, -1, 4096) || !cfg_ok(comma_min, 0, 200) || !cfg_ok(chha_id, -1, 4096) || !cfg_ok(schwa_id, -1, 4096)) goto fail;
		v->comma_id = (int)comma_id;
		v->comma_min = (int)comma_min;
		v->chha_id = (int)chha_id;
		v->schwa_id = (int)schwa_id;
	}
	if (v->comma_min < 14) v->comma_min = 14;
	v->final_chha = find(&b, "cfg.", "final_chha") ? cfg(&b, "final_chha") : 0.86f;
	if (!cfg_ok(v->final_chha, 0.01f, 4.0f)) v->final_chha = 0.86f;
	v->dur_norm_first = cfg(&b, "dur_norm_first") > 0.5f;
	sk_vocoder_cfg *c = &v->voc.c;
	if (!cfg_ok(cfg(&b, "sample_rate"), 0, 192000) || !cfg_ok(cfg(&b, "hop"), 0, 8192) || !cfg_ok(cfg(&b, "synth_fft"), 0, 8192) ||
	    !cfg_ok(cfg(&b, "synth_hop"), 0, 8192) || !cfg_ok(cfg(&b, "noise_fft"), 0, 8192) || !cfg_ok(cfg(&b, "noise_hop"), 0, 8192) ||
	    !cfg_ok(cfg(&b, "cep_causal"), 0, 4096) || !cfg_ok(cfg(&b, "cep_anti"), 0, 4096) || !cfg_ok(cfg(&b, "noise_cep"), 0, 4096) ||
	    !cfg_ok(cfg(&b, "sharpen_from"), 0, 4096) || !cfg_ok(cfg(&b, "sharpen_to"), 0, 4096))
		goto fail;
	c->sr = (int)cfg(&b, "sample_rate");
	c->hop = (int)cfg(&b, "hop");
	c->hfft = (int)cfg(&b, "synth_fft");
	c->hhop = (int)cfg(&b, "synth_hop");
	c->nfft = (int)cfg(&b, "noise_fft");
	c->nhop = (int)cfg(&b, "noise_hop");
	c->causal = (int)cfg(&b, "cep_causal");
	c->anti = (int)cfg(&b, "cep_anti");
	c->ncep = (int)cfg(&b, "noise_cep");
	c->limit = cfg(&b, "harmonic_limit");
	c->f0_min = cfg(&b, "f0_min");
	c->f0_max = cfg(&b, "f0_max");
	c->adaptive_lifter = cfg(&b, "adaptive_lifter");
	c->noise_cap_db = cfg(&b, "noise_cap_db");
	c->sharpen = cfg(&b, "sharpen");
	c->sharpen_from = (int)cfg(&b, "sharpen_from");
	c->sharpen_to = (int)cfg(&b, "sharpen_to");
	c->noise_scale = cfg(&b, "noise_scale");
	c->split_band = cfg(&b, "split_band") > 0.5f;
	c->open_limit = cfg(&b, "open_limit");
	c->consonant_limit = cfg(&b, "consonant_limit");
	c->jitter = cfg(&b, "jitter");
	c->shimmer = cfg(&b, "shimmer");
	c->breath_depth = cfg(&b, "breath_depth");
	c->breath_kappa = cfg(&b, "breath_kappa");
	c->pre_gain = cfg(&b, "pre_gain");
	c->post_gain = cfg(&b, "post_gain");
	/* only in the files of newer voices */
	if (find(&b, "cfg.", "attack")) v->attack = steal(&b, "cfg.", "attack", ATTACK);
	if (find(&b, "cfg.", "glide")) v->glide = steal(&b, "cfg.", "glide", GLIDE);
	c->lifter_slope_k = cfg(&b, "lifter_slope_k");
	c->clear_speech = !find(&b, "cfg.", "clear_speech") || cfg(&b, "clear_speech") > 0.5f;
	c->has_voiced_f = cfg(&b, "has_voiced_f") > 0.5f;
	c->phase_noise = cfg(&b, "phase_noise");
	c->phase_from = cfg(&b, "phase_noise_start");
	c->phase_full = cfg(&b, "phase_noise_full");
	if (c->sr != 24000 || c->hop != 256 || c->hfft != 512 || c->hhop != 128 || c->nfft != 256 || c->nhop != 64 || c->causal < 1 || c->anti < 0 ||
	    c->ncep < 17 || c->causal + c->anti > c->hfft / 2 || c->ncep > c->nfft / 2 || c->sharpen_from < 0 || c->sharpen_from > c->sharpen_to ||
	    c->sharpen_to > c->causal)
		goto fail;
	/* float cfg ranges: generous around every shipped voice, tight enough that no value can
	   drive an index, a loop bound, or a gain out of the buffers (GHSA-pw5w-pm5x-9qrf) */
	if (!cfg_ok(c->limit, 0.01f, 1.0f) || !cfg_ok(c->f0_min, 20.0f, 500.0f) || !cfg_ok(c->f0_max, c->f0_min, 2000.0f) ||
	    !cfg_ok(c->adaptive_lifter, 0.0f, 1.0f) || !cfg_ok(c->noise_cap_db, -80.0f, 0.0f) || !cfg_ok(c->sharpen, 0.0f, 4.0f) ||
	    !cfg_ok(c->noise_scale, 0.0f, 4.0f) || !cfg_ok(c->open_limit, 0.0f, 12000.0f) || !cfg_ok(c->consonant_limit, 0.0f, 12000.0f) ||
	    !cfg_ok(c->jitter, 0.0f, 0.5f) || !cfg_ok(c->shimmer, 0.0f, 0.5f) || !cfg_ok(c->breath_depth, 0.0f, 1.0f) ||
	    !cfg_ok(c->breath_kappa, 0.0f, 10.0f) || !cfg_ok(c->pre_gain, 0.0f, 16.0f) || !cfg_ok(c->post_gain, 0.0f, 16.0f) ||
	    !cfg_ok(c->lifter_slope_k, 0.0f, 64.0f) || !cfg_ok(c->phase_noise, 0.0f, 4.0f) || !cfg_ok(c->phase_from, 0.0f, 12000.0f) ||
	    !cfg_ok(c->phase_full, 0.0f, 12000.0f))
		goto fail;
	int H = c->causal + c->anti + c->hop / c->hhop, N = c->ncep + c->hop / c->nhop;
	int conv = find(&b, "enc.", "enc_blocks.0.pw1.weight") != NULL;
	load_stack(&b, &v->enc, "enc.", conv ? "enc_blocks" : "encoder", ch);
	load_stack(&b, &v->pros, "dec.", conv ? "pros_blocks" : "prosody_stack", ch);
	load_stack(&b, &v->aco, "dec.", conv ? "aco_blocks" : "acoustic_stack", ch);
	if (conv) {
		int d = v->dur_ch = find(&b, "enc.", "duration.dur_c1.weight") ? find(&b, "enc.", "duration.dur_c1.weight")->dims[0] : 8;
		v->dur1 = load_conv3(&b, "enc.", "duration.dur_c1", ch, d);
		v->durn1 = load_norm(&b, "enc.", "duration.dur_norm", d);
		v->dur2 = load_conv3(&b, "enc.", "duration.dur_c2", d, d);
		v->dur_out = load_linear(&b, "enc.", "duration.dur_out", d, 2);
	} else {
		int d = v->dur_ch = find(&b, "enc.", "duration.conv1.weight") ? find(&b, "enc.", "duration.conv1.weight")->dims[0] : 8;
		v->dur1 = load_conv3(&b, "enc.", "duration.conv1", ch, d);
		v->durn1 = load_norm(&b, "enc.", "duration.norm1", d);
		v->dur2 = load_conv3(&b, "enc.", "duration.conv2", d, d);
		v->durn2 = load_norm(&b, "enc.", "duration.norm2", d);
		v->dur_out = load_linear(&b, "enc.", "duration.out", d, 2);
		v->enc_voice = steal(&b, "enc.", "voices.weight", ch);
		v->dec_voice = steal(&b, "dec.", "voices.weight", ch);
	}
	v->conv = conv;
	v->frame_pos = load_linear(&b, "dec.", "frame_position", 3, ch);
	v->pros_head = load_linear(&b, "dec.", "prosody_head", ch, 3);
	v->pros_proj = load_linear(&b, "dec.", "prosody_projection", 3, ch);
	if (cfg(&b, "fold") > 0.5f) {
		/* minimum-phase voices add the anti-causal outputs to the causal ones; the same sum on the weights costs nothing later */
		tensor *w[2] = {find(&b, "dec.", "harmonic.weight"), find(&b, "dec.", "harmonic.bias")};
		for (int k = 0; k < 2; k++)
			for (int i = 0; w[k] && w[k]->size % H == 0 && floats(w[k]) && i < w[k]->size; i += H)
				for (int j = 0; j < c->anti; j++) {
					w[k]->data[i + 1 + j] += w[k]->data[i + c->causal + j];
					w[k]->data[i + c->causal + j] = 0.0f;
				}
	}
	v->harm = load_linear(&b, "dec.", "harmonic", ch, H);
	v->noise = load_linear(&b, "dec.", "noise", ch, N);
	if (b.missing || !sk_vocoder_init(&v->voc)) goto fail;
	for (int i = 0; i < b.n; i++) free(b.t[i].data);
	free(b.t);
	return v;
fail:
	if (b.t)
		for (int i = 0; i < b.n; i++) free(b.t[i].data);
	free(b.t);
	sk_free(v);
	return NULL;
}

static void free_linear(linear *l) {
	free(l->q);
	free(l->by_in);
	free(l->by_out);
	free(l->w);
	free(l->b);
}

static void free_norm(norm *l) {
	free(l->w);
	free(l->b);
}

static void free_stack(stack *s) {
	for (int i = 0; i < SK_MAX_BLOCKS; i++) {
		block *k = &s->b[i];
		free_norm(&k->n1);
		free_norm(&k->n2);
		free_linear(&k->qkv);
		free_linear(&k->out);
		free_linear(&k->up);
		free_linear(&k->down);
		free(k->dw.w);
		free(k->dw.b);
		free(k->gamma);
	}
	free_norm(&s->norm);
}

void sk_free(sk_voice *v) {
	if (!v) return;
	free_stack(&v->enc);
	free_stack(&v->pros);
	free_stack(&v->aco);
	free_linear(&v->dur1);
	free_linear(&v->dur2);
	free_linear(&v->dur_out);
	free_linear(&v->frame_pos);
	free_linear(&v->pros_head);
	free_linear(&v->pros_proj);
	free_linear(&v->harm);
	free_linear(&v->noise);
	free_norm(&v->durn1);
	free_norm(&v->durn2);
	free(v->tokens);
	free(v->stress);
	free(v->table);
	free(v->enc_voice);
	free(v->dec_voice);
	free(v->attack);
	free(v->glide);
	free(v->work);
	free(v->plan);
	sk_vocoder_free(&v->voc);
	free(v);
	sk_team_close();
}

/* ---- running the network ---- */

static void apply(const linear *l, const float *x, float *y, int rows) {
	const sk_kernels *K = sk_kern();
	if (!l->q) {
		K->gemm(x, l->in, l->w, l->b, l->in, l->out, y, l->out, rows);
		return;
	}
	/* one panel at a time becomes floats, in the processor's cache; as floats all of them would take four times the memory */
	float panel[(size_t)l->in * SK_PANEL];
	for (int c = 0; c < l->out; c += SK_PANEL) {
		K->expand(l->q + (size_t)c * l->in, l->by_in, l->by_out ? l->by_out + c : NULL, l->in, panel);
		K->gemm(x, l->in, panel, l->b + c, l->in, l->out - c < SK_PANEL ? l->out - c : SK_PANEL, y + c, l->out, rows);
	}
}

/* Work is split by rows (time). TILE rows go through a whole group of layers before the next ones, so they stay in cache. */
#define TILE 24
#define SHARE 48 /* threads get multiples of this many rows: whole tiles and whole panels */

typedef struct {
	sk_voice *v;
	const stack *s;
	float *x, *w;
	int T, stop;
} stack_job;

typedef struct {
	size_t cos, sin, a, qkv, k, val, own, own_size, total;
} stack_plan;

/* where things live in the work buffer, in floats */
static stack_plan plan_stack(const stack *s, int T) {
	stack_plan p = {0};
	size_t ch = s->ch, d = ch / 4, ff = 0, n = 0;
	for (int i = 0; i < s->n; i++) ff = (size_t)s->b[i].up.out > ff ? (size_t)s->b[i].up.out : ff;
	p.a = n, n += T * ch;
	if (s->b[0].attention) {
		p.cos = n, n += T * d / 2;
		p.sin = n, n += T * d / 2;
		p.qkv = n, n += T * ch * 3;
		p.k = n, n += packed_size((int)d, T) * 4;
		p.val = n, n += packed_size(T, (int)d) * 4;
	}
	p.own = n;
	p.own_size = TILE * (ch * 2 + d + ff + T) + 64;
	p.total = n + p.own_size * SK_MAX_TEAM;
	return p;
}

static size_t stack_work(const stack *s, int T) { return plan_stack(s, T).total; }

static void feed_forward(const block *k, float *in, float *tmp, float *out, float *x, int rows, int ch) {
	const sk_kernels *K = sk_kern();
	apply(&k->up, in, tmp, rows);
	(k->attention || k->gelu ? K->gelu : K->silu)(tmp, rows * k->up.out);
	apply(&k->down, tmp, out, rows);
	if (k->gamma)
		for (int r = 0; r < rows; r++)
			for (int c = 0; c < ch; c++) out[r * ch + c] *= k->gamma[c];
	for (int i = 0; i < rows * ch; i++) x[i] += out[i];
}

static void stack_part(void *arg, sk_team *team, int me, int members) {
	stack_job *j = arg;
	const sk_kernels *K = sk_kern();
	const stack *s = j->s;
	int T = j->T, ch = s->ch, d = ch / 4, shares = (T + SHARE - 1) / SHARE;
	int from = shares * me / members * SHARE, to = shares * (me + 1) / members * SHARE;
	from = from < T ? from : T;
	to = to < T ? to : T;
	stack_plan p = plan_stack(s, T);
	float *x = j->x, *a = j->w + p.a, *cs = j->w + p.cos, *sn = j->w + p.sin, *qkv = j->w + p.qkv;
	float *t1 = j->w + p.own + p.own_size * me, *t2 = t1 + TILE * ch, *q = t2 + TILE * ch, *ff = q + TILE * d, *score = ff + (p.own_size - 64 - TILE * (ch * 2 + d + T));
	size_t kp = packed_size(d, T), vp = packed_size(T, d);
	float scale = 1.0f / sqrtf((float)d);
	if (s->b[0].attention) {
		for (int i = 0; i < d / 2; i++) {
			double inv = 1.0 / pow(10000.0, 2.0 * i / d);
			for (int t = from; t < to; t++) {
				cs[(size_t)t * (d / 2) + i] = (float)cos(t * inv);
				sn[(size_t)t * (d / 2) + i] = (float)sin(t * inv);
			}
		}
	}
#define ROWS for (int t = from, rows = to - from < TILE ? to - from : TILE; t < to; t += TILE, rows = to - t < TILE ? to - t : TILE)
#define AT(p, t) ((p) + (size_t)(t) * ch)
	for (int l = 0; l < s->n; l++) {
		const block *k = &s->b[l];
		if (me == 0) j->stop = j->v->cancel;
		if (!k->attention) {
			sk_team_meet(team); /* x is final everywhere */
			if (j->stop) return;
			ROWS K->depthwise(x, k->dw.w, k->dw.b, T, ch, 7, k->dw.dil, t, t + rows, AT(a, t));
			sk_team_meet(team); /* nobody reads the old x any more */
			ROWS {
				for (int r = 0; r < rows; r++) K->layernorm(AT(a, t + r), k->n2.w, k->n2.b, ch, AT(t1, r));
				feed_forward(k, t1, ff, t2, AT(x, t), rows, ch);
			}
			continue;
		}
		ROWS {
			for (int r = 0; r < rows; r++) K->layernorm(AT(x, t + r), k->n1.w, k->n1.b, ch, AT(t1, r));
			apply(&k->qkv, t1, AT(qkv, t * 3), rows);
			for (int r = t; r < t + rows; r++) {
				const float *c = cs + (size_t)r * (d / 2), *si = sn + (size_t)r * (d / 2);
				for (int h = 0; h < 4; h++) { /* turned by position and packed as weights: k transposed, values as they are */
					const float *ks = AT(qkv, r * 3) + ch + h * d, *vs = ks + ch;
					float *kd = j->w + p.k + kp * h + (size_t)(r / SK_PANEL) * SK_PANEL * d + r % SK_PANEL, *vd = j->w + p.val + vp * h;
					for (int i = 0; i < d; i += 2) {
						kd[(size_t)i * SK_PANEL] = ks[i] * c[i / 2] - ks[i + 1] * si[i / 2];
						kd[(size_t)(i + 1) * SK_PANEL] = ks[i] * si[i / 2] + ks[i + 1] * c[i / 2];
					}
					for (int i = 0; i < d; i += SK_PANEL) memcpy(vd + (size_t)i * T + (size_t)r * SK_PANEL, vs + i, SK_PANEL * 4);
				}
			}
		}
		sk_team_meet(team); /* keys and values of all rows are in place */
		if (j->stop) return;
		ROWS {
			for (int h = 0; h < 4; h++) {
				for (int r = 0; r < rows; r++) {
					const float *qs = AT(qkv, (t + r) * 3) + h * d, *c = cs + (size_t)(t + r) * (d / 2), *si = sn + (size_t)(t + r) * (d / 2);
					for (int i = 0; i < d; i += 2) {
						q[r * d + i] = (qs[i] * c[i / 2] - qs[i + 1] * si[i / 2]) * scale;
						q[r * d + i + 1] = (qs[i] * si[i / 2] + qs[i + 1] * c[i / 2]) * scale;
					}
				}
				K->gemm(q, d, j->w + p.k + kp * h, NULL, d, T, score, T, rows);
				for (int r = 0; r < rows; r++) K->softmax(score + (size_t)r * T, T);
				K->gemm(score, T, j->w + p.val + vp * h, NULL, T, d, t1 + h * d, ch, rows);
			}
			apply(&k->out, t1, t2, rows);
			float *xt = AT(x, t);
			for (int i = 0; i < rows * ch; i++) xt[i] += t2[i];
			for (int r = 0; r < rows; r++) K->layernorm(AT(xt, r), k->n2.w, k->n2.b, ch, AT(a, t + r));
		}
		sk_team_meet(team); /* the convolution looks at neighbouring rows */
		ROWS {
			K->depthwise(a, k->dw.w, k->dw.b, T, ch, 7, k->dw.dil, t, t + rows, t1);
			feed_forward(k, t1, ff, t2, AT(x, t), rows, ch);
		}
	}
	if (s->has_norm)
		for (int t = from; t < to; t++) K->layernorm(AT(x, t), s->norm.w, s->norm.b, ch, AT(x, t));
#undef ROWS
#undef AT
}

/* x is updated in place; returns 0 when cancelled */
static int run_stack(sk_voice *v, const stack *s, float *x, int T, float *w) {
	stack_job j = {v, s, x, w, T, 0};
	int light = s->b[0].attention ? 1 : 4; /* the small voice needs longer text before help pays off */
	sk_team_run(stack_part, &j, T / (SHARE * light));
	return !j.stop && !v->cancel;
}

static void conv3(const linear *l, const float *x, float *y, int T, float *tmp) {
	int ch = l->in / 3;
	for (int t = 0; t < T; t++)
		for (int k = 0; k < 3; k++) {
			float *d = tmp + (size_t)t * l->in + k * ch;
			int s = t + k - 1;
			if (s < 0 || s >= T) memset(d, 0, (size_t)ch * 4);
			else memcpy(d, x + (size_t)s * ch, (size_t)ch * 4);
		}
	apply(l, tmp, y, T);
}

static void norm_rows(const norm *l, float *x, int T, int n) {
	for (int t = 0; t < T; t++) sk_kern()->layernorm(x + (size_t)t * n, l->w, l->b, n, x + (size_t)t * n);
}

static float *reserve(float **buf, size_t *cap, size_t need) {
	if (need > *cap) {
		free(*buf);
		*cap = 0;
		need += need / 4;
		*buf = malloc(need * 4);
		if (*buf) *cap = need;
	}
	return *buf;
}

static float clampf(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }

static void move_frame(sk_vocoder *v, int to, int a, int b, float u) {
	for (int i = 0; i < v->hw; i++) v->h[(size_t)to * v->hw + i] = (1 - u) * v->h[(size_t)a * v->hw + i] + u * v->h[(size_t)b * v->hw + i];
	for (int i = 0; i < v->nw; i++) v->n[(size_t)to * v->nw + i] = (1 - u) * v->n[(size_t)a * v->nw + i] + u * v->n[(size_t)b * v->nw + i];
	v->f0[to] = (1 - u) * v->f0[a] + u * v->f0[b];
	int near = u < 0.5f ? a : b;
	v->vowel[to] = v->vowel[near];
	v->band[to] = v->band[near];
	v->hiss[to] = v->hiss[near];
}

/* Makes the heard part `more` frames longer by stretching its vowels; it is moved to the front to have the room. */
static void hold_vowels(sk_vocoder *v, int *first, int frames, int more, int vowels) {
	if (*first)
		for (int t = 0; t < frames; t++) move_frame(v, t, t + *first, t + *first, 0);
	*first = 0;
	float step = (float)vowels / (vowels + more); /* this much of a frame goes by in one new frame */
	int j = frames + more - 1;
	for (int t = frames - 1; t >= 0;) { /* from the end, so that nothing is overwritten before it is read */
		if (!(v->vowel[t] > 0.5f)) {
			move_frame(v, j--, t, t, 0);
			t--;
			continue;
		}
		int a = t;
		while (a > 0 && v->vowel[a - 1] > 0.5f) a--;
		int old = t - a + 1, before = 0;
		for (int i = 0; i < a; i++) before += v->vowel[i] > 0.5f;
		int start = a + (int)(before / step + 0.5f) - before, len = j - start + 1;
		for (int k = len - 1; k >= 0; k--) {
			float at = (k + 0.5f) * old / len - 0.5f;
			at = at < 0 ? 0 : at > old - 1 ? old - 1 : at;
			int x = (int)at, y = x + 1 < old ? x + 1 : x;
			move_frame(v, start + k, a + x, a + y, at - x);
		}
		j = start - 1;
		t = a - 1;
	}
}

int sk_start(sk_voice *v, const int32_t *ids, const int32_t *stress, int n, const sk_params *p, int32_t *ends) {
	const sk_kernels *K = sk_kern();
	if (!v || !ids || !p || n < 1 || n > 4096) return -1;
	v->cancel = 0;
	v->voc.total = 0;
	int ch = v->ch, D = v->dur_ch;
	float speed = clampf(p->speed, 0.25f, 8.0f), squeeze = 1.0f;
	if (p->squeeze_from > 0 && speed > p->squeeze_from) {
		squeeze = speed / p->squeeze_from;
		speed = p->squeeze_from;
	}
	size_t dur_work = (size_t)n * (3 * (ch > D ? ch : D) + 2 * D + 2);
	size_t enc_work = stack_work(&v->enc, n);
	float *hid = reserve(&v->work, &v->work_cap, (size_t)n * ch + (enc_work > dur_work ? enc_work : dur_work));
	if (!hid) return -2;
	float *w = hid + (size_t)n * ch;
	for (int i = 0; i < n; i++) {
		int id = ids[i] >= 0 && ids[i] < v->symbols ? ids[i] : 0, s = stress && stress[i] >= 0 && stress[i] < v->stresses ? stress[i] : 0;
		const float *a = v->tokens + (size_t)id * ch, *b = v->stress + (size_t)s * ch;
		for (int c = 0; c < ch; c++) hid[(size_t)i * ch + c] = a[c] + b[c] + (v->enc_voice ? v->enc_voice[c] : 0.0f);
	}
	if (!run_stack(v, &v->enc, hid, n, w)) return 0;

	/* durations */
	float *d1 = w, *d2 = d1 + (size_t)n * D, *out = d2 + (size_t)n * D, *tmp = out + (size_t)n * 2;
	conv3(&v->dur1, hid, d1, n, tmp);
	if (v->conv) {
		K->silu(d1, n * D);
		norm_rows(&v->durn1, d1, n, D);
		conv3(&v->dur2, d1, d2, n, tmp);
		K->silu(d2, n * D);
	} else {
		if (v->dur_norm_first) norm_rows(&v->durn1, d1, n, D);
		K->gelu(d1, n * D);
		if (!v->dur_norm_first) norm_rows(&v->durn1, d1, n, D);
		conv3(&v->dur2, d1, d2, n, tmp);
		if (v->dur_norm_first) norm_rows(&v->durn2, d2, n, D);
		K->gelu(d2, n * D);
		if (!v->dur_norm_first) norm_rows(&v->durn2, d2, n, D);
	}
	apply(&v->dur_out, d2, out, n);
	int *dur = realloc(v->plan, (size_t)n * sizeof *dur);
	if (!dur) return -2;
	v->plan = dur;
	v->plan_n = n;
	int T = 0, vowels = 0;
	float maxlog = log1pf(400.0f), gentle = speed;
	if (p->onset > 1.0f && speed > 1.0f) gentle = speed > p->onset ? speed / p->onset : 1.0f;
	for (int i = 0; i < n; i++) {
		int id = ids[i] >= 0 && ids[i] < v->symbols ? ids[i] : 0;
		const float *tab = v->table + id * 4;
		int sound = tab[0] > 0.5f, edge = tab[1] > 0.5f;
		float frames = expm1f(clampf(out[i * 2], 0.0f, maxlog)) / (sound && vowels < p->opening ? gentle : speed);
		vowels += sound && tab[2] > 0.5f;
		if (!sound && !edge) frames *= p->pause;
		int fr = (int)floorf(frames + 0.5f);
		fr = fr < 1 ? 1 : fr;
		if (!sound && !edge && !(out[i * 2 + 1] > 0.0f)) fr = 0;
		if ((id == v->comma_id || (p->hidden > 0 && i == p->hidden && !sound && !edge)) && i > 0 && i < n - 2) {
			int least = (int)floorf(v->comma_min * p->pause / (speed > 1.0f ? speed : 1.0f) + 0.5f);
			if (fr < least) fr = least;
		}
		dur[i] = fr;
		T += fr;
	}
	if (p->hidden <= 0 && p->hidden_end <= 0 && v->chha_id >= 0 && v->chha_id < v->symbols && v->schwa_id >= 0 && v->schwa_id < v->symbols) {
		/* a word-ending छ was recorded about 14% longer than other word endings, and it is in most Nepali sentences */
		for (int i = 0; i + 1 < n; i++) {
			if (ids[i] != v->chha_id || ids[i + 1] != v->schwa_id) continue;
			if (i + 2 < n && ids[i + 2] >= 0 && ids[i + 2] < v->symbols && v->table[ids[i + 2] * 4] > 0.5f) continue;
			for (int k = i; k <= i + 1; k++) {
				int d = (int)floorf(dur[k] * v->final_chha + 0.5f);
				if (d < 1) d = 1;
				T += d - dur[k];
				dur[k] = d;
			}
		}
	}
	if (T < 1 || T > 60000) return T < 1 ? 0 : -3;

	/* decoder */
	size_t pw = stack_work(&v->pros, T), aw = stack_work(&v->aco, T);
	size_t need = (size_t)n * ch + (size_t)T * (ch * 2 + 3 + 3) + (pw > aw ? pw : aw);
	if (need > v->work_cap) {
		float *bigger = malloc((need + need / 4) * 4);
		if (!bigger) return -2;
		memcpy(bigger, hid, (size_t)n * ch * 4);
		free(v->work);
		v->work = hid = bigger;
		v->work_cap = need + need / 4;
	}
	float *x = hid + (size_t)n * ch, *pos = x + (size_t)T * ch, *pr = pos + (size_t)T * ch, *feat = pr + (size_t)T * 3;
	w = feat + (size_t)T * 3;
	sk_vocoder *voc = &v->voc;
	if (!sk_vocoder_reserve(voc, T + (p->least > 0 ? 2 * p->least : 0))) return -2;
	int f = 0;
	for (int i = 0; i < n; i++) {
		int id = ids[i] >= 0 && ids[i] < v->symbols ? ids[i] : 0;
		const float *tab = v->table + id * 4;
		int kind = (int)tab[3];
		for (int o = 0; o < dur[i]; o++, f++) {
			float rel = (o + 0.5f) / dur[i];
			memcpy(x + (size_t)f * ch, hid + (size_t)i * ch, (size_t)ch * 4);
			feat[f * 3] = rel;
			feat[f * 3 + 1] = 1.0f - rel;
			feat[f * 3 + 2] = log1pf((float)dur[i]) / 4.0f;
			voc->vowel[f] = tab[2];
			voc->band[f] = kind == 1 ? voc->c.open_limit : kind == 2 || kind == 4 ? voc->c.consonant_limit : 0.0f;
			voc->hiss[f] = kind == 5;
		}
		if (kind == 1 && tab[2] > 0.5f && !(i + 1 < n && ids[i + 1] >= 0 && ids[i + 1] < v->symbols && v->table[ids[i + 1] * 4] > 0.5f)) {
			/* a vowel that ends a word turns breathy, so its buzz closes over the last frames */
			float top = voc->c.open_limit < 7800.0f ? voc->c.open_limit : 7800.0f;
			for (int left = dur[i] < 8 ? dur[i] : 8; left >= 1; left--) {
				float band = top + (2000.0f - top) * (1.0f - (left - 1) / 8.0f);
				if (voc->band[f - left] > band) voc->band[f - left] = band;
			}
		}
	}
	apply(&v->frame_pos, feat, pos, T);
	for (int t = 0; t < T; t++)
		for (int c = 0; c < ch; c++) x[(size_t)t * ch + c] += pos[(size_t)t * ch + c] + (v->dec_voice ? v->dec_voice[c] : 0.0f);
	if (!run_stack(v, &v->pros, x, T, w)) return 0;
	apply(&v->pros_head, x, pr, T);
	double sum = 0;
	int voiced = 0;
	float *soft = feat; /* what is taken off the level of a frame, in voices that ask for it */
	for (int t = 0; t < T; t++) {
		int vowel = voc->vowel[t] > 0.5f;
		float sure = pr[t * 3 + 1];
		pr[t * 3 + 1] = (vowel && (!v->attack || pr[t * 3 + 2] > 0.0f)) || sure > 0.0f ? 1.0f : 0.0f; /* voiced or not */
		soft[t] = v->attack && vowel && pr[t * 3 + 1] < 0.5f ? -clampf(-sure, 0.0f, 3.0f) : 0.0f;
		if (pr[t * 3 + 1] > 0.5f) {
			sum += pr[t * 3];
			voiced++;
		} else if (voc->c.has_voiced_f) {
			voc->band[t] = 0.0f;
		}
	}
	float mean = (float)(sum / (voiced ? voiced : 1));
	if (v->attack)
		for (int t = 0; t < T; t++) {
			if (voc->vowel[t] < 0.5f || pr[t * 3 + 1] < 0.5f || (t > 0 && pr[t * 3 - 2] > 0.5f) || (t > 1 && pr[t * 3 - 5] > 0.5f)) continue;
			for (int i = 0; i < ATTACK && t + i < T; i++) soft[t + i] += v->attack[i];
		}
	if (v->glide) {
		float near[GLIDE]; /* the pitch of the frames around t, before they were smoothed */
#define PITCH(t) (mean + clampf(pr[((t) < T ? (t) : T - 1) * 3] - mean, -0.6931472f, 0.6931472f))
		for (int i = 0; i < GLIDE; i++) near[i] = PITCH(i < GLIDE / 2 ? 0 : i - GLIDE / 2);
		for (int t = 0; t < T; t++) {
			float smooth = 0;
			for (int i = 0; i < GLIDE; i++) smooth += near[i] * v->glide[i];
			memmove(near, near + 1, sizeof near - sizeof *near);
			near[GLIDE - 1] = PITCH(t + 1 + GLIDE / 2);
			pr[t * 3] = smooth;
		}
#undef PITCH
	}
	for (int t = 0; t < T; t++) {
		pr[t * 3] = clampf(mean + (pr[t * 3] - mean) * p->expression, -2.0f, 1.8f);
		pr[t * 3 + 2] = clampf(pr[t * 3 + 2], -4.5f, 3.0f);
		voc->f0[t] = clampf(expf(pr[t * 3]) * 200.0f, 50.0f, 1100.0f);
	}
	/* tame exaggerated pre-comma continuation pitch spikes (+4..+8 st -> gentle +0.6..+1.6 st lift) */
	if (v->comma_id >= 0 && T > 0) {
		const float f0_lo = voc->c.f0_min > 1.0f ? voc->c.f0_min : 1.0f;
		const float f0_hi = voc->c.f0_max;
		const float max_up = 0.085f;
		const float max_dn = 0.12f;
		int ci_start = dur[0];
		for (int ci = 1; ci < n - 1; ci++) {
			if (ids[ci] == v->comma_id) {
				int vi = ci - 1, steps = 0;
				while (vi > 0 && steps < 5) {
					int vid = ids[vi] >= 0 && ids[vi] < v->symbols ? ids[vi] : 0;
					if (v->table[vid * 4 + 2] > 0.5f) break;
					if (!(v->table[vid * 4] > 0.5f)) {
						vi = -1;
						break;
					}
					vi--;
					steps++;
				}
				if (vi > 0) {
					int vid = ids[vi] >= 0 && ids[vi] < v->symbols ? ids[vi] : 0;
					if (v->table[vid * 4 + 2] > 0.5f) {
						int syl_start = ci_start;
						for (int k = vi; k < ci; k++) syl_start -= dur[k];
						int syl_end = ci_start;
						int comma_end = ci_start + dur[ci];
						if (comma_end > T) comma_end = T;
						if (syl_start < syl_end && syl_start < T) {
							float f0_ref = voc->f0[syl_start] > f0_lo ? voc->f0[syl_start] : f0_lo;
							float ref = logf(f0_ref);
							for (int t = syl_start; t < comma_end; t++) {
								float wt = (t >= syl_end && comma_end > syl_end)
								               ? 1.0f - (float)(t - syl_end) / (float)(comma_end - syl_end)
								               : 1.0f;
								float f0_cur = voc->f0[t] > f0_lo ? voc->f0[t] : f0_lo;
								float d_lf = logf(f0_cur) - ref;
								float d_new = 0.0f;
								if (d_lf > 0.0f) d_new = max_up * tanhf(d_lf / (max_up * 2.2f));
								else if (d_lf < 0.0f) d_new = -max_dn * tanhf((-d_lf) / (max_dn * 2.0f));
								float val = expf(ref + (1.0f - wt) * d_lf + wt * d_new);
								if (val < f0_lo) val = f0_lo;
								if (f0_hi > 0.0f && val > f0_hi) val = f0_hi;
								voc->f0[t] = val;
							}
						}
					}
				}
			}
			ci_start += dur[ci];
		}
	}
	apply(&v->pros_proj, pr, pos, T);
	for (size_t i = 0; i < (size_t)T * ch; i++) x[i] += pos[i];
	if (!run_stack(v, &v->aco, x, T, w)) return 0;
	apply(&v->harm, x, voc->h, T);
	if (v->attack)
		for (int t = 0; t < T; t++) voc->h[(size_t)t * voc->hw] += soft[t];
	apply(&v->noise, x, voc->n, T);

	/* drop the silence nobody wants to wait for */
#define SOUNDS(i) (v->table[(ids[i] >= 0 && ids[i] < v->symbols ? ids[i] : 0) * 4] > 0.5f)
	int lead = 0, trail = 0, from = 0, to = n - 1, hidden = 0, hidden_end = 0;
	if (p->hidden > 0)
		for (; from <= p->hidden && from < n; from++) hidden += dur[from];
	for (; from < n && !SOUNDS(from); from++) lead += dur[from];
	for (int i = from - 1; i > 0 && i <= p->hidden && !SOUNDS(i); i--) hidden -= dur[i], lead += dur[i]; /* a pause that ends the lead-in */
	if (p->hidden_end > 0)
		for (; to >= n - 1 - p->hidden_end && to > from; to--) hidden_end += dur[to];
	for (; to > from && !SOUNDS(to); to--) {
		if (to < n - 1 && p->hidden_end <= 0) break;
		trail += dur[to];
	}
	for (int i = to + 1; i < n - 1 && i >= n - 1 - p->hidden_end && !SOUNDS(i); i++) hidden_end -= dur[i], trail += dur[i];
	int cut0 = hidden + (p->max_lead >= 0 && lead > p->max_lead ? lead - p->max_lead : 0);
	int cut1 = hidden_end + (p->max_trail >= 0 && trail > p->max_trail ? trail - p->max_trail : 0);
	if (cut0 + cut1 >= T) return 0;
	int first = cut0, frames = T - cut0 - cut1;
	lead -= cut0 - hidden;
	trail -= cut1 - hidden_end;
	int more = 0;
	if (p->least > 0) {
		int sounding = 0, vowels_in = 0;
		for (int t = first + lead; t < first + frames - trail; t++) sounding++, vowels_in += voc->vowel[t] > 0.5f;
		more = (int)(p->least * squeeze) - sounding;
		if (more > vowels_in * 2) more = vowels_in * 2;
		if (more > voc->cap_frames - frames) more = voc->cap_frames - frames;
		if (more > 0) hold_vowels(voc, &first, frames, more, vowels_in);
		if (more > 0) frames += more;
	}
	if (p->hidden > 0 && lead < 1) lead = 1; /* cut out of running speech: fade, do not click */
	if (p->hidden_end > 0 && trail < 2) trail = 2;
	if (squeeze > 1.0f) {
		int less = (int)(frames / squeeze + 0.5f);
		less = less < 1 ? 1 : less;
		squeeze = (float)frames / less;
		for (int j = 0; j < less; j++) { /* read ahead, write behind: safe in place */
			float at = (j + 0.5f) * squeeze - 0.5f;
			int a = (int)at, b = a + 1 < frames ? a + 1 : a;
			move_frame(voc, j, a + first, b + first, at - a);
		}
		first = 0;
		frames = less;
		lead = (int)(lead / squeeze);
		trail = (int)(trail / squeeze);
	}
	sk_vocoder_start(voc, first, frames, lead, trail, p);
	if (ends) {
		int at = -cut0;
		for (int i = 0; i < n; i++) {
			at += dur[i];
			if (more > 0 && i == to) at += more;
			int e = at < 0 ? 0 : (int)(at / squeeze);
			e = e > voc->frames ? voc->frames : e;
			ends[i] = e * voc->c.hop;
		}
	}
	return v->cancel ? 0 : voc->total;
}

int sk_read(sk_voice *v, int16_t *out, int max) { return v && out && !v->cancel ? sk_vocoder_read(&v->voc, out, max, &v->cancel) : 0; }

void sk_cancel(sk_voice *v) {
	if (v) v->cancel = 1;
}

int sk_version(void) { return SK_VERSION; }
const char *sk_cpu(void) { return sk_kern()->name; }
int sk_sample_rate(const sk_voice *v) { return v->voc.c.sr; }
int sk_symbols(const sk_voice *v) { return v->symbols; }

void sk_threads(int most) { sk_team_limit(most); }

void sk_force_cpu(const char *name) { g_forced = name && !strcmp(name, "sse2") ? &sk_kernels_sse2 : NULL; }

int sk_debug(const sk_voice *v, const char *what, float *out, int max) {
	const sk_vocoder *c = &v->voc;
	const float *src = NULL;
	int n = 0;
	if (!strcmp(what, "dur")) {
		for (; n < v->plan_n && n < max; n++) out[n] = (float)v->plan[n];
		return n;
	}
	if (!strcmp(what, "f0")) src = c->f0 + c->first, n = c->frames;
	if (!strcmp(what, "h")) src = c->h + (size_t)c->first * c->hw, n = c->frames * c->hw;
	if (!strcmp(what, "n")) src = c->n + (size_t)c->first * c->nw, n = c->frames * c->nw;
	n = n < max ? n : max;
	if (src) memcpy(out, src, (size_t)n * 4);
	return n;
}

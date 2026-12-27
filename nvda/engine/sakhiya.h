/* Copyright (C) 2026 Nikit Hamal. SPDX-License-Identifier: GPL-2.0-or-later */
/* Sakhiya speech engine: Nepali and English text-to-speech in one small library with no dependencies.
 *
 *   sk_voice *v = sk_load(file_bytes, size);
 *   sk_start(v, token_ids, stress, count, &params, token_ends);   // plans the utterance
 *   while ((n = sk_read(v, buffer, 1024)) > 0) play(buffer, n);   // 24 kHz mono 16-bit, made on demand
 *   sk_free(v);
 *
 * One voice is used by one thread at a time; only sk_cancel may be called from another thread. */
#ifndef SAKHIYA_H
#define SAKHIYA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#define SK_API __declspec(dllexport)
#else
#define SK_API __attribute__((visibility("default")))
#endif

#define SK_VERSION 1

typedef struct sk_voice sk_voice;

typedef struct {
	float speed;       /* 1 = normal, 2 = twice as fast (0.25 to 8) */
	float squeeze_from; /* speeds above this are reached by shortening the finished frames instead of asking the network to hurry */
	float pitch;       /* multiplies the voice's pitch, 1 = unchanged */
	float expression;  /* how much the pitch moves, 1 = as trained, 0 = flat */
	float gain;        /* output level, 1 = normal */
	float pause;       /* length of the pauses at punctuation, 1 = as trained */
	float onset;       /* the opening is said this much slower than the rest, but no slower than normal: 0 or 1 = not at all */
	int32_t opening;   /* how many vowels the opening has */
	int32_t max_lead;  /* keep at most this many 10.7 ms frames of silence, or of punctuation, before the first sound (-1 = all) */
	int32_t max_trail; /* the same after the last sound; punctuation there is a pause and stays */
	int32_t hidden;    /* this many tokens after the first one are not heard: a lead-in, which makes a lone word or letter sound as it does in a sentence */
	int32_t hidden_end; /* the same before the last one */
	int32_t least;     /* the sounds heard last at least this many frames: vowels are held until they do */
	uint32_t seed;     /* breath noise */
	int32_t raw;       /* 1 = no levelling or limiting, for tests */
} sk_params;

SK_API int sk_version(void);
SK_API const char *sk_cpu(void); /* "avx2" or "sse2" */
SK_API sk_voice *sk_load(const void *data, size_t size); /* NULL if the file is not a voice; data can be freed after */
SK_API void sk_free(sk_voice *v);
SK_API int sk_sample_rate(const sk_voice *v);
SK_API int sk_symbols(const sk_voice *v);
/* Returns the number of samples the utterance will have, 0 if cancelled, or a negative number on bad input or no memory.
 * ends[i] (may be NULL) is the sample position where token i ends. */
SK_API int sk_start(sk_voice *v, const int32_t *ids, const int32_t *stress, int n, const sk_params *p, int32_t *ends);
/* Makes the next samples. Returns how many were written, 0 at the end or after sk_cancel. */
SK_API int sk_read(sk_voice *v, int16_t *out, int max);
SK_API void sk_cancel(sk_voice *v);

/* Most processor cores to use for long text; 0 = decide here (up to 4, leaving one free). */
SK_API void sk_threads(int most);

/* for the tests: what the network predicted, and forcing one instruction set ("sse2") */
SK_API int sk_debug(const sk_voice *v, const char *what, float *out, int max);
SK_API void sk_force_cpu(const char *name);

#ifdef __cplusplus
}
#endif

#endif

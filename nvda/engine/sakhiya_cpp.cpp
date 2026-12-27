/* Copyright (C) 2026 Nikit Hamal. SPDX-License-Identifier: GPL-2.0-or-later */
/* C++17 adapter exposing the stable sakhiya.h C ABI over the shared GGUF v3 engine
 * (sakhiya_laya.hpp + laya_post.hpp), with runtime AVX2/FMA vs SSE2 dispatch.
 *
 * Compiled three times into one shared library / DLL:
 *   1. -DSK_BACKEND_SSE2 -DSAKHIYA_LAYA_NS=sakhiya_laya_sse2             (SSE2 kernels)
 *   2. -DSK_BACKEND_AVX2 -DSAKHIYA_LAYA_NS=sakhiya_laya_avx2 -mavx2 -mfma (AVX2/FMA kernels)
 *   3. -DSK_ABI_DISPATCH                                                 (C ABI + runtime CPU dispatch)
 */

#include "sakhiya.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

struct sk_backend {
    const char* name;
    void* (*load)(const void* data, size_t size);
    void (*free_voice)(void* impl);
    int (*sample_rate)(const void* impl);
    int (*symbols)(const void* impl);
    int (*start)(void* impl, const int32_t* ids, const int32_t* stress, int n,
                 const sk_params* p, int32_t* ends, int n_threads);
    int (*read)(void* impl, int16_t* out, int max);
    void (*cancel)(void* impl);
    int (*debug)(const void* impl, const char* what, float* out, int max);
};

extern const sk_backend sk_backend_sse2;
extern const sk_backend sk_backend_avx2;

#if defined(SK_BACKEND_SSE2) || defined(SK_BACKEND_AVX2)

#include "sakhiya_laya.hpp"

namespace {

using namespace SAKHIYA_LAYA_NS;

inline float clampf_local(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline bool is_mask_at(const std::vector<uint8_t>& m, int id) {
    return id >= 0 && id < (int)m.size() && m[id] != 0;
}

struct VoiceImpl {
    SakhiyaLayaEngine model;
    StreamingVocoder voc;
    std::atomic<bool> cancel{false};

    std::vector<int32_t> ids_buf;
    std::vector<int32_t> stress_buf;
    std::vector<float> hid;
    std::vector<float> dur_log;
    std::vector<float> pause_logit;
    std::vector<int32_t> dur;
    int plan_n = 0;

    std::vector<float> exp_h;
    std::vector<float> ff;
    std::vector<float> vm;
    std::vector<uint8_t> hiss;
    std::vector<uint8_t> frame_kind;

    std::vector<float> h_c;
    std::vector<float> n_c;
    std::vector<float> f0;
    std::vector<float> vf;
    std::vector<float> mvf;

    int first = 0;
    int frames = 0;

    void move_frame(int to, int a, int b, float u) {
        const int hw = model.cfg.hw;
        const int nw = model.cfg.nw;
        const float w0 = 1.0f - u;
        float* h_dst = h_c.data() + (size_t)to * hw;
        const float* ha = h_c.data() + (size_t)a * hw;
        const float* hb = h_c.data() + (size_t)b * hw;
        for (int i = 0; i < hw; ++i) h_dst[i] = w0 * ha[i] + u * hb[i];

        float* n_dst = n_c.data() + (size_t)to * nw;
        const float* na = n_c.data() + (size_t)a * nw;
        const float* nb = n_c.data() + (size_t)b * nw;
        for (int i = 0; i < nw; ++i) n_dst[i] = w0 * na[i] + u * nb[i];

        f0[to] = w0 * f0[a] + u * f0[b];
        const int near = (u < 0.5f) ? a : b;
        vm[to] = vm[near];
        if (!mvf.empty()) mvf[to] = mvf[near];
        hiss[to] = hiss[near];
    }

    void hold_vowels(int& first_idx, int n_frames, int more, int vowels) {
        if (first_idx) {
            for (int t = 0; t < n_frames; ++t) move_frame(t, t + first_idx, t + first_idx, 0.0f);
        }
        first_idx = 0;
        const float step = (float)vowels / (float)(vowels + more);
        int j = n_frames + more - 1;
        for (int t = n_frames - 1; t >= 0;) {
            if (!(vm[t] > 0.5f)) {
                move_frame(j--, t, t, 0.0f);
                --t;
                continue;
            }
            int a = t;
            while (a > 0 && vm[a - 1] > 0.5f) --a;
            const int old_len = t - a + 1;
            int before = 0;
            for (int i = 0; i < a; ++i) before += (vm[i] > 0.5f) ? 1 : 0;
            const int start = a + (int)(before / step + 0.5f) - before;
            const int len = j - start + 1;
            for (int k = len - 1; k >= 0; --k) {
                float at = (k + 0.5f) * (float)old_len / (float)len - 0.5f;
                at = clampf_local(at, 0.0f, (float)(old_len - 1));
                const int x = (int)at;
                const int y = (x + 1 < old_len) ? (x + 1) : x;
                move_frame(start + k, a + x, a + y, at - (float)x);
            }
            j = start - 1;
            t = a - 1;
        }
    }
};

void* impl_load(const void* data, size_t size) {
    if (!data || size == 0) return nullptr;
    auto* v = new (std::nothrow) VoiceImpl();
    if (!v) return nullptr;
    if (!v->model.load_from_buffer(static_cast<const uint8_t*>(data), size)) {
        delete v;
        return nullptr;
    }
    const auto& cfg = v->model.cfg;
    if (cfg.sample_rate <= 0 || cfg.vocab_size <= 0 || cfg.hop <= 0) {
        delete v;
        return nullptr;
    }
    v->voc.init(cfg);
    return v;
}

void impl_free(void* ptr) {
    delete static_cast<VoiceImpl*>(ptr);
}

int impl_sample_rate(const void* ptr) {
    const auto* v = static_cast<const VoiceImpl*>(ptr);
    return v ? v->model.cfg.sample_rate : 0;
}

int impl_symbols(const void* ptr) {
    const auto* v = static_cast<const VoiceImpl*>(ptr);
    return v ? v->model.cfg.vocab_size : 0;
}

int impl_start(void* ptr, const int32_t* ids, const int32_t* stress, int n,
               const sk_params* p, int32_t* ends, int n_threads) {
    auto* v = static_cast<VoiceImpl*>(ptr);
    if (!v || !ids || !p || n < 1 || n > 4096) return -1;

    v->cancel.store(false, std::memory_order_release);
    v->voc.start(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 1.0f, 1.0f, 0, true, false);
    v->first = 0;
    v->frames = 0;
    v->plan_n = 0;

    const auto& cfg = v->model.cfg;
    const int C = cfg.channels;
    const int vocab = cfg.vocab_size;

    float speed = clampf_local(p->speed, 0.25f, 8.0f);
    float squeeze = 1.0f;
    if (p->squeeze_from > 0.0f && speed > p->squeeze_from) {
        squeeze = speed / p->squeeze_from;
        speed = p->squeeze_from;
    }

    v->ids_buf.resize(n);
    v->stress_buf.resize(n);
    for (int i = 0; i < n; ++i) {
        v->ids_buf[i] = (ids[i] >= 0 && ids[i] < vocab) ? ids[i] : 0;
        v->stress_buf[i] = (stress && stress[i] >= 0) ? stress[i] : 0;
    }

    v->hid.resize((size_t)n * C);
    v->dur_log.resize(n);
    v->pause_logit.resize(n);
    if (!v->model.encode(v->ids_buf.data(), v->stress_buf.data(), n,
                         v->hid.data(), v->dur_log.data(), v->pause_logit.data(),
                         n_threads, &v->cancel)) {
        return v->cancel.load(std::memory_order_acquire) ? 0 : -1;
    }
    if (v->cancel.load(std::memory_order_acquire)) return 0;

    // Durations: match both NVDA speech controls and shared LayaModel::synthesize rules
    v->dur.assign(n, 0);
    v->plan_n = n;
    int T = 0;
    int vowels = 0;
    const float max_log = std::log1p(400.0f);
    float gentle = speed;
    if (p->onset > 1.0f && speed > 1.0f) {
        gentle = (speed > p->onset) ? (speed / p->onset) : 1.0f;
    }
    const int comma_base = std::max(cfg.comma_min_frames, 14);
    const float pause_scale = p->pause;

    for (int i = 0; i < n; ++i) {
        const int id = v->ids_buf[i];
        const bool sound = is_mask_at(cfg.phone_mask, id);
        const bool edge = is_mask_at(cfg.edge_mask, id);
        const bool is_v = is_mask_at(cfg.vowel_mask, id);
        const float rate = (sound && vowels < p->opening) ? gentle : speed;
        double frames_f = std::expm1((double)clampf_local(v->dur_log[i], 0.0f, max_log)) / (double)rate;
        if (sound && is_v) ++vowels;
        if (!sound && !edge) frames_f *= (double)pause_scale;
        int fr = std::max(1, (int)std::floor(frames_f + 0.5));
        if (!sound && !edge && !(v->pause_logit[i] > 0.0f)) fr = 0;
        if ((id == cfg.comma_id || (p->hidden > 0 && i == p->hidden && !sound && !edge)) &&
            i > 0 && i < n - 2) {
            const int least = (int)std::floor((double)comma_base * (double)pause_scale /
                                              (double)(speed > 1.0f ? speed : 1.0f) + 0.5);
            if (fr < least) fr = least;
        }
        v->dur[i] = fr;
        T += fr;
    }

    // Word-ending छ (tsʰ + ʌ) shortening, matching sakhiya_laya.hpp
    if (p->hidden <= 0 && p->hidden_end <= 0 && cfg.chha_id >= 0 && cfg.schwa_id >= 0) {
        for (int i = 0; i + 1 < n; ++i) {
            if (v->ids_buf[i] != cfg.chha_id || v->ids_buf[i + 1] != cfg.schwa_id) continue;
            if (i + 2 < n && is_mask_at(cfg.phone_mask, v->ids_buf[i + 2])) continue;
            for (int k = i; k <= i + 1; ++k) {
                const int nd = std::max(1, (int)std::floor((double)v->dur[k] * 0.86 + 0.5));
                T += nd - v->dur[k];
                v->dur[k] = nd;
            }
        }
    }

    if (T < 1) return 0;
    if (T > 60000) return -3;

    // Expand encoder hidden states to frame level
    const int cap_t = T + (p->least > 0 ? 2 * p->least : 0);
    v->exp_h.resize((size_t)T * C);
    v->ff.resize((size_t)T * 3);
    v->vm.assign(cap_t, 0.0f);
    v->hiss.assign(cap_t, 0);
    v->frame_kind.assign(cfg.split_band ? T : 0, 0);

    int pos = 0;
    for (int i = 0; i < n; ++i) {
        const int d = v->dur[i];
        if (d <= 0) continue;
        const int id = v->ids_buf[i];
        const float logd = std::log1p((float)d) / 4.0f;
        const float is_v = is_mask_at(cfg.vowel_mask, id) ? 1.0f : 0.0f;
        const uint8_t is_h = is_mask_at(cfg.hiss_mask, id) ? 1 : 0;
        const uint8_t kind = (cfg.split_band && id >= 0 && id < (int)cfg.sound_kinds.size())
                                 ? (uint8_t)cfg.sound_kinds[id]
                                 : 0;
        const float* src = v->hid.data() + (size_t)i * C;
        for (int o = 0; o < d; ++o, ++pos) {
            const float rel = ((float)o + 0.5f) / (float)d;
            std::memcpy(v->exp_h.data() + (size_t)pos * C, src, (size_t)C * sizeof(float));
            v->ff[pos * 3] = rel;
            v->ff[pos * 3 + 1] = 1.0f - rel;
            v->ff[pos * 3 + 2] = logd;
            v->vm[pos] = is_v;
            v->hiss[pos] = is_h;
            if (cfg.split_band) v->frame_kind[pos] = kind;
        }
    }

    // Decode prosody + acoustic stacks
    v->h_c.resize((size_t)cap_t * cfg.hw);
    v->n_c.resize((size_t)cap_t * cfg.nw);
    v->f0.resize(cap_t);
    v->vf.assign(cfg.split_band ? T : 0, 1.0f);
    if (!v->model.decode(v->exp_h.data(), v->ff.data(), v->vm.data(), T, p->expression,
                         v->h_c.data(), v->n_c.data(), v->f0.data(),
                         cfg.split_band ? v->vf.data() : nullptr,
                         n_threads, &v->cancel)) {
        return v->cancel.load(std::memory_order_acquire) ? 0 : -1;
    }
    if (v->cancel.load(std::memory_order_acquire)) return 0;

    // Pre-comma pitch spike tamer
    v->model.tame_pre_comma_f0(v->ids_buf.data(), v->dur.data(), n, v->f0.data(), T);

    // Split-band MVF + word-ending vowel buzz rolloff
    if (cfg.split_band) {
        v->mvf.assign(cap_t, 0.0f);
        for (int t = 0; t < T; ++t) {
            const uint8_t k = v->frame_kind[t];
            if (k == 0 || k == 3) {
                v->mvf[t] = 0.0f;
            } else if (k == 1 || k == 2 || k == 4) {
                const bool voiced = cfg.has_voiced_f ? (v->vf[t] > 0.5f) : true;
                v->mvf[t] = !voiced ? 0.0f : (k == 1 ? cfg.open_limit : cfg.consonant_limit);
            } else {
                v->mvf[t] = 12000.0f;
            }
        }
        const float top = std::min(cfg.open_limit, 7800.0f);
        const float closed = 2000.0f;
        const int ending = 8;
        for (int i = 0, end = 0; i < n; ++i) {
            end += v->dur[i];
            if (!is_mask_at(cfg.vowel_mask, v->ids_buf[i]) ||
                (i + 1 < n && is_mask_at(cfg.phone_mask, v->ids_buf[i + 1]))) {
                continue;
            }
            for (int left = std::min(ending, v->dur[i]); left >= 1; --left) {
                const float band = top + (closed - top) * (1.0f - (float)(left - 1) / (float)ending);
                if (v->mvf[end - left] > band) v->mvf[end - left] = band;
            }
        }
    } else {
        v->mvf.clear();
    }

    // NVDA lead / trail / hidden carrier trimming
    auto sounds = [&](int idx) -> bool {
        return is_mask_at(cfg.phone_mask, v->ids_buf[idx]);
    };
    int lead = 0, trail = 0, from = 0, to = n - 1, hidden = 0, hidden_end = 0;
    if (p->hidden > 0) {
        for (; from <= p->hidden && from < n; ++from) hidden += v->dur[from];
    }
    for (; from < n && !sounds(from); ++from) lead += v->dur[from];
    for (int i = from - 1; i > 0 && i <= p->hidden && !sounds(i); --i) {
        hidden -= v->dur[i];
        lead += v->dur[i];
    }
    if (p->hidden_end > 0) {
        for (; to >= n - 1 - p->hidden_end && to > from; --to) hidden_end += v->dur[to];
    }
    for (; to > from && !sounds(to); --to) {
        if (to < n - 1 && p->hidden_end <= 0) break;
        trail += v->dur[to];
    }
    for (int i = to + 1; i < n - 1 && i >= n - 1 - p->hidden_end && !sounds(i); ++i) {
        hidden_end -= v->dur[i];
        trail += v->dur[i];
    }

    const int cut0 = hidden + (p->max_lead >= 0 && lead > p->max_lead ? lead - p->max_lead : 0);
    const int cut1 = hidden_end + (p->max_trail >= 0 && trail > p->max_trail ? trail - p->max_trail : 0);
    if (cut0 + cut1 >= T) return 0;

    int first = cut0;
    int frames = T - cut0 - cut1;
    lead -= cut0 - hidden;
    trail -= cut1 - hidden_end;

    int more = 0;
    if (p->least > 0) {
        int sounding = 0, vowels_in = 0;
        for (int t = first + lead; t < first + frames - trail; ++t) {
            ++sounding;
            vowels_in += (v->vm[t] > 0.5f) ? 1 : 0;
        }
        more = (int)((float)p->least * squeeze) - sounding;
        if (more > vowels_in * 2) more = vowels_in * 2;
        if (more > cap_t - frames) more = cap_t - frames;
        if (more > 0) {
            v->hold_vowels(first, frames, more, vowels_in);
            frames += more;
        }
    }

    if (p->hidden > 0 && lead < 1) lead = 1;
    if (p->hidden_end > 0 && trail < 2) trail = 2;

    if (squeeze > 1.0f) {
        int less = (int)((float)frames / squeeze + 0.5f);
        if (less < 1) less = 1;
        squeeze = (float)frames / (float)less;
        for (int j = 0; j < less; ++j) {
            const float at = ((float)j + 0.5f) * squeeze - 0.5f;
            const int a = (int)at;
            const int b = (a + 1 < frames) ? (a + 1) : a;
            v->move_frame(j, a + first, b + first, at - (float)a);
        }
        first = 0;
        frames = less;
        lead = (int)((float)lead / squeeze);
        trail = (int)((float)trail / squeeze);
    }

    v->first = first;
    v->frames = frames;

    const int total = v->voc.start(
        v->h_c.data() + (size_t)first * cfg.hw,
        v->n_c.data() + (size_t)first * cfg.nw,
        v->f0.data() + first,
        v->vm.data() + first,
        cfg.split_band ? (v->mvf.data() + first) : nullptr,
        v->hiss.data() + first,
        frames, lead, trail,
        p->pitch, p->gain, p->seed,
        p->raw != 0,
        cfg.clear_speech != 0);

    if (ends) {
        int at = -cut0;
        for (int i = 0; i < n; ++i) {
            at += v->dur[i];
            if (more > 0 && i == to) at += more;
            int e = (at < 0) ? 0 : (int)((float)at / squeeze);
            if (e > frames) e = frames;
            ends[i] = e * cfg.hop;
        }
    }

    return v->cancel.load(std::memory_order_acquire) ? 0 : total;
}

int impl_read(void* ptr, int16_t* out, int max) {
    auto* v = static_cast<VoiceImpl*>(ptr);
    if (!v || !out || max <= 0 || v->cancel.load(std::memory_order_acquire)) return 0;
    return v->voc.read_pcm16(out, max, &v->cancel);
}

void impl_cancel(void* ptr) {
    auto* v = static_cast<VoiceImpl*>(ptr);
    if (v) v->cancel.store(true, std::memory_order_release);
}

int impl_debug(const void* ptr, const char* what, float* out, int max) {
    const auto* v = static_cast<const VoiceImpl*>(ptr);
    if (!v || !what || !out || max <= 0) return 0;
    if (!std::strcmp(what, "dur")) {
        const int n = std::min(v->plan_n, max);
        for (int i = 0; i < n; ++i) out[i] = (float)v->dur[i];
        return n;
    }
    const auto& cfg = v->model.cfg;
    const float* src = nullptr;
    int n = 0;
    if (!std::strcmp(what, "f0")) {
        src = v->f0.data() + v->first;
        n = v->frames;
    } else if (!std::strcmp(what, "h")) {
        src = v->h_c.data() + (size_t)v->first * cfg.hw;
        n = v->frames * cfg.hw;
    } else if (!std::strcmp(what, "n")) {
        src = v->n_c.data() + (size_t)v->first * cfg.nw;
        n = v->frames * cfg.nw;
    }
    if (!src || n <= 0) return 0;
    if (n > max) n = max;
    std::memcpy(out, src, (size_t)n * sizeof(float));
    return n;
}

}  // namespace

#if defined(SK_BACKEND_AVX2)
const sk_backend sk_backend_avx2 = {
    "avx2", impl_load, impl_free, impl_sample_rate, impl_symbols,
    impl_start, impl_read, impl_cancel, impl_debug,
};
#else
const sk_backend sk_backend_sse2 = {
    "sse2", impl_load, impl_free, impl_sample_rate, impl_symbols,
    impl_start, impl_read, impl_cancel, impl_debug,
};
#endif

#elif defined(SK_ABI_DISPATCH)

struct sk_voice {
    const sk_backend* backend;
    void* impl;
};

namespace {

std::atomic<const sk_backend*> g_forced{nullptr};
std::atomic<int> g_thread_limit{0};

const sk_backend* detect_backend() {
    static const sk_backend* detected = []() -> const sk_backend* {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            return &sk_backend_avx2;
        }
#endif
        return &sk_backend_sse2;
    }();
    const sk_backend* f = g_forced.load(std::memory_order_acquire);
    return f ? f : detected;
}

int resolve_threads() {
    const int limit = g_thread_limit.load(std::memory_order_acquire);
    if (limit > 0) return std::min(limit, 8);
    const unsigned hw = std::thread::hardware_concurrency();
    int n = (hw > 1) ? (int)hw - 1 : 1;
    if (n > 4) n = 4;
    if (n < 1) n = 1;
    return n;
}

}  // namespace

extern "C" {

SK_API int sk_version(void) { return SK_VERSION; }

SK_API const char* sk_cpu(void) { return detect_backend()->name; }

SK_API sk_voice* sk_load(const void* data, size_t size) {
    const sk_backend* b = detect_backend();
    void* impl = b->load(data, size);
    if (!impl) return nullptr;
    auto* v = new (std::nothrow) sk_voice{b, impl};
    if (!v) {
        b->free_voice(impl);
        return nullptr;
    }
    return v;
}

SK_API void sk_free(sk_voice* v) {
    if (!v) return;
    v->backend->free_voice(v->impl);
    delete v;
}

SK_API int sk_sample_rate(const sk_voice* v) {
    return v ? v->backend->sample_rate(v->impl) : 0;
}

SK_API int sk_symbols(const sk_voice* v) {
    return v ? v->backend->symbols(v->impl) : 0;
}

SK_API int sk_start(sk_voice* v, const int32_t* ids, const int32_t* stress, int n,
                    const sk_params* p, int32_t* ends) {
    if (!v) return -1;
    return v->backend->start(v->impl, ids, stress, n, p, ends, resolve_threads());
}

SK_API int sk_read(sk_voice* v, int16_t* out, int max) {
    return v ? v->backend->read(v->impl, out, max) : 0;
}

SK_API void sk_cancel(sk_voice* v) {
    if (v) v->backend->cancel(v->impl);
}

SK_API void sk_threads(int most) {
    g_thread_limit.store(most > 0 ? most : 0, std::memory_order_release);
}

SK_API int sk_debug(const sk_voice* v, const char* what, float* out, int max) {
    return v ? v->backend->debug(v->impl, what, out, max) : 0;
}

SK_API void sk_force_cpu(const char* name) {
    if (name && !std::strcmp(name, "sse2")) {
        g_forced.store(&sk_backend_sse2, std::memory_order_release);
    } else {
        g_forced.store(nullptr, std::memory_order_release);
    }
}

}  // extern "C"

#else
#error "Compile with -DSK_BACKEND_SSE2, -DSK_BACKEND_AVX2, or -DSK_ABI_DISPATCH"
#endif

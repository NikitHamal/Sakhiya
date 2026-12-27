#pragma once
/*
 * Sakhiya-Laya GGUF v3 inference + LayaSF source-filter vocoder engine.
 * C++17, zero external dependencies.
 *
 * Supports ALL Sakhiya Laya architectures from a single self-describing GGUF v3 file:
 *   - Transformer + DWConv + RoPE (sakhiya-laya, sakhiya-laya-en, bilingual/pro)
 *   - Dilated ConvNeXt (sakhiya-2-lite / micro-am2, sakhiya-2-nano, sakhiya-2-femto)
 *
 * Weight memory: quantized INT8 linear weights stay 1 byte/weight in RAM (panel-packed)
 * and expand on-the-fly in L1 cache via SIMD (AVX2+FMA, WASM SIMD128, ARM64 NEON).
 * Activations stay exact FP32 (zero activation quantization drift).
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "laya_post.hpp"

#if defined(__AVX2__) && defined(__FMA__)
#define SL_AVX2 1
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#define SL_WASM_SIMD 1
#include <wasm_simd128.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define SL_NEON 1
#include <arm_neon.h>
#elif defined(__SSE2__)
#define SL_SSE2 1
#include <emmintrin.h>
#endif

#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
#define SL_THREADS 1
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#else
#define SL_THREADS 0
#include <functional>
#endif

#ifndef SAKHIYA_LAYA_NS
#define SAKHIYA_LAYA_NS sakhiya_laya
#endif

namespace SAKHIYA_LAYA_NS {

constexpr uint32_t GGUF_MAGIC = 0x46554747u;  // "GGUF"
constexpr uint32_t GGUF_ALIGNMENT_DEFAULT = 32u;

constexpr uint32_t GGUF_TYPE_UINT32 = 4u;
constexpr uint32_t GGUF_TYPE_INT32 = 5u;
constexpr uint32_t GGUF_TYPE_FLOAT32 = 6u;
constexpr uint32_t GGUF_TYPE_STRING = 8u;

constexpr uint32_t GGML_TYPE_F32 = 0u;
constexpr uint32_t GGML_TYPE_F16 = 1u;
constexpr uint32_t GGML_TYPE_Q8_0 = 8u;
constexpr uint32_t GGML_TYPE_I8 = 24u;

constexpr double SL_PI = 3.14159265358979323846;

#if defined(SL_AVX2)
constexpr int SL_PANEL = 16;
#else
constexpr int SL_PANEL = 8;
#endif

// ---------------------------------------------------------------------------
// Deterministic fixed thread pool (no-op single-threaded on Emscripten)
// ---------------------------------------------------------------------------
class ThreadPool {
public:
    explicit ThreadPool(int threads = 1) : n_(std::max(1, threads)) {
#if SL_THREADS
        for (int i = 1; i < n_; ++i) workers_.emplace_back([this, i] { worker_loop(i); });
#else
        n_ = 1;
#endif
    }
    ~ThreadPool() {
#if SL_THREADS
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++gen_;
            }
            cv_.notify_all();
            for (auto& t : workers_) t.join();
        }
#endif
    }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return n_; }

    template <typename Fn>
    void run(int count, Fn&& fn) {
        if (count <= 0) return;
#if SL_THREADS
        if (n_ <= 1 || count <= 1) {
            for (int i = 0; i < count; ++i) fn(i, 0);
            return;
        }
        std::function<void(int, int)> task = [&](int idx, int tid) { fn(idx, tid); };
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &task;
            cur_count_ = count;
            next_idx_.store(0, std::memory_order_relaxed);
            pending_ = n_ - 1;
            ++gen_;
        }
        cv_.notify_all();
        drain(0);
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&] { return pending_ == 0; });
        cur_fn_ = nullptr;
#else
        for (int i = 0; i < count; ++i) fn(i, 0);
#endif
    }

private:
    int n_ = 1;
#if SL_THREADS
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    std::function<void(int, int)>* cur_fn_ = nullptr;
    int cur_count_ = 0;
    int pending_ = 0;
    std::atomic<int> next_idx_{0};

    void drain(int tid) {
        for (;;) {
            int idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= cur_count_) break;
            (*cur_fn_)(idx, tid);
        }
    }
    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
            lk.unlock();
            drain(tid);
            lk.lock();
            if (--pending_ == 0) done_cv_.notify_one();
        }
    }
#endif
};

// 64-byte aligned float scratch. Grows, never shrinks; contents are not preserved on growth.
struct AlignedBuf {
    std::vector<float> v;
    float* p = nullptr;
    size_t cap = 0;
    float* ensure(size_t n) {
        if (n > cap) {
            size_t want = n + n / 4;
            v = std::vector<float>();
            v.resize(want + 16);
            uintptr_t a = reinterpret_cast<uintptr_t>(v.data());
            p = v.data() + ((64 - (a & 63)) & 63) / sizeof(float);
            cap = want;
        }
        return p;
    }
    AlignedBuf() = default;
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
};

// ---------------------------------------------------------------------------
// Utility: IEEE fp16 -> fp32, safe CSV parsers
// ---------------------------------------------------------------------------
static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == ',')) ++i;
        if (i >= n) break;
        bool neg = false;
        if (s[i] == '-') { neg = true; ++i; }
        int val = 0;
        bool any = false;
        while (i < n && s[i] >= '0' && s[i] <= '9') {
            val = val * 10 + (s[i] - '0');
            ++i;
            any = true;
        }
        if (any) out.push_back(neg ? -val : val);
        while (i < n && s[i] != ',') ++i;
    }
    return out;
}

static inline std::vector<uint8_t> parse_bitmask(const std::string& s) {
    std::vector<uint8_t> out(s.size(), 0);
    for (size_t i = 0; i < s.size(); ++i) out[i] = (s[i] == '1') ? 1 : 0;
    return out;
}

// ---------------------------------------------------------------------------
// SIMD Kernels: panel-packed INT8/FP32 GEMM, LN, GELU, SiLU, Softmax, DW, CFFT
// ---------------------------------------------------------------------------
namespace kernels {

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float fast_exp_scalar(float x) {
    x = clampf(x, -87.0f, 88.0f);
    return std::exp(x);
}

static inline float erf_approx_scalar(float x) {
    // Abramowitz & Stegun 7.1.26, max err < 1.5e-7
    float a = std::fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * std::exp(-a * a);
    return x < 0.0f ? -y : y;
}

static inline float gelu_scalar(float x) {
    return 0.5f * x * (1.0f + erf_approx_scalar(x * 0.70710678118654752f));
}

static inline float silu_scalar(float x) {
    return x / (1.0f + std::exp(-clampf(x, -87.0f, 88.0f)));
}

// ---------------------------------------------------------------------------
// One vector type `vf` (8 lanes on AVX2, 4 on WASM SIMD128 / NEON, 1 otherwise).
// Every kernel below is written once against it.
//   vf_madd(a,b,c) = a*b + c     vf_nmadd(a,b,c) = c - a*b
// are fused on AVX2, NEON and relaxed-SIMD WASM, and two roundings on plain WASM.
// ---------------------------------------------------------------------------
#if defined(SL_AVX2)
using vf = __m256;
using vi = __m256i;
constexpr int VW = 8;
static inline vf vf_load(const float* p) { return _mm256_loadu_ps(p); }
static inline void vf_store(float* p, vf a) { _mm256_storeu_ps(p, a); }
static inline vf vf_set1(float x) { return _mm256_set1_ps(x); }
static inline vf vf_add(vf a, vf b) { return _mm256_add_ps(a, b); }
static inline vf vf_sub(vf a, vf b) { return _mm256_sub_ps(a, b); }
static inline vf vf_mul(vf a, vf b) { return _mm256_mul_ps(a, b); }
static inline vf vf_div(vf a, vf b) { return _mm256_div_ps(a, b); }
static inline vf vf_madd(vf a, vf b, vf c) { return _mm256_fmadd_ps(a, b, c); }
static inline vf vf_nmadd(vf a, vf b, vf c) { return _mm256_fnmadd_ps(a, b, c); }
static inline vf vf_max(vf a, vf b) { return _mm256_max_ps(a, b); }
static inline vf vf_min(vf a, vf b) { return _mm256_min_ps(a, b); }
static inline vf vf_sqrt(vf a) { return _mm256_sqrt_ps(a); }
static inline vf vf_abs(vf a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a); }
static inline vf vf_lt(vf a, vf b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
static inline vf vf_sel(vf mask, vf a, vf b) { return _mm256_blendv_ps(b, a, mask); }
static inline vi vf_round_i(vf a) { return _mm256_cvtps_epi32(a); }
static inline vi vf_trunc_i(vf a) { return _mm256_cvttps_epi32(a); }
static inline vf vi_to_f(vi a) { return _mm256_cvtepi32_ps(a); }
static inline vf vf_pow2i(vi k) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23)); }
static inline vf vi_bit_mask(vi a, int bit) {
    __m256i b = _mm256_set1_epi32(bit);
    return _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(a, b), b));
}
static inline vf vf_xor_sign(vf x, vf mask) { return _mm256_xor_ps(x, _mm256_and_ps(mask, _mm256_set1_ps(-0.0f))); }
static inline float vf_hsum(vf v) {
    alignas(32) float t[8];
    _mm256_store_ps(t, v);
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}
#elif defined(SL_WASM_SIMD)
using vf = v128_t;
using vi = v128_t;
constexpr int VW = 4;
static inline vf vf_load(const float* p) { return wasm_v128_load(p); }
static inline void vf_store(float* p, vf a) { wasm_v128_store(p, a); }
static inline vf vf_set1(float x) { return wasm_f32x4_splat(x); }
static inline vf vf_add(vf a, vf b) { return wasm_f32x4_add(a, b); }
static inline vf vf_sub(vf a, vf b) { return wasm_f32x4_sub(a, b); }
static inline vf vf_mul(vf a, vf b) { return wasm_f32x4_mul(a, b); }
static inline vf vf_div(vf a, vf b) { return wasm_f32x4_div(a, b); }
#if defined(__wasm_relaxed_simd__)
static inline vf vf_madd(vf a, vf b, vf c) { return wasm_f32x4_relaxed_madd(a, b, c); }
static inline vf vf_nmadd(vf a, vf b, vf c) { return wasm_f32x4_relaxed_nmadd(a, b, c); }
#else
static inline vf vf_madd(vf a, vf b, vf c) { return wasm_f32x4_add(c, wasm_f32x4_mul(a, b)); }
static inline vf vf_nmadd(vf a, vf b, vf c) { return wasm_f32x4_sub(c, wasm_f32x4_mul(a, b)); }
#endif
static inline vf vf_max(vf a, vf b) { return wasm_f32x4_max(a, b); }
static inline vf vf_min(vf a, vf b) { return wasm_f32x4_min(a, b); }
static inline vf vf_sqrt(vf a) { return wasm_f32x4_sqrt(a); }
static inline vf vf_abs(vf a) { return wasm_f32x4_abs(a); }
static inline vf vf_lt(vf a, vf b) { return wasm_f32x4_lt(a, b); }
static inline vf vf_sel(vf mask, vf a, vf b) { return wasm_v128_bitselect(a, b, mask); }
static inline vi vf_trunc_i(vf a) { return wasm_i32x4_trunc_sat_f32x4(a); }
static inline vi vf_round_i(vf a) {
    vf half = wasm_v128_or(wasm_v128_and(a, wasm_f32x4_splat(-0.0f)), wasm_f32x4_splat(0.5f));
    return wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_add(a, half));
}
static inline vf vi_to_f(vi a) { return wasm_f32x4_convert_i32x4(a); }
static inline vf vf_pow2i(vi k) { return wasm_i32x4_shl(wasm_i32x4_add(k, wasm_i32x4_splat(127)), 23); }
static inline vf vi_bit_mask(vi a, int bit) {
    v128_t b = wasm_i32x4_splat(bit);
    return wasm_i32x4_eq(wasm_v128_and(a, b), b);
}
static inline vf vf_xor_sign(vf x, vf mask) { return wasm_v128_xor(x, wasm_v128_and(mask, wasm_f32x4_splat(-0.0f))); }
static inline float vf_hsum(vf v) {
    v128_t s = wasm_f32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
    s = wasm_f32x4_add(s, wasm_i32x4_shuffle(s, s, 1, 0, 3, 2));
    return wasm_f32x4_extract_lane(s, 0);
}
#elif defined(SL_NEON)
using vf = float32x4_t;
using vi = int32x4_t;
constexpr int VW = 4;
static inline vf vf_load(const float* p) { return vld1q_f32(p); }
static inline void vf_store(float* p, vf a) { vst1q_f32(p, a); }
static inline vf vf_set1(float x) { return vdupq_n_f32(x); }
static inline vf vf_add(vf a, vf b) { return vaddq_f32(a, b); }
static inline vf vf_sub(vf a, vf b) { return vsubq_f32(a, b); }
static inline vf vf_mul(vf a, vf b) { return vmulq_f32(a, b); }
static inline vf vf_div(vf a, vf b) { return vdivq_f32(a, b); }
static inline vf vf_madd(vf a, vf b, vf c) { return vfmaq_f32(c, a, b); }
static inline vf vf_nmadd(vf a, vf b, vf c) { return vfmsq_f32(c, a, b); }
static inline vf vf_max(vf a, vf b) { return vmaxq_f32(a, b); }
static inline vf vf_min(vf a, vf b) { return vminq_f32(a, b); }
static inline vf vf_sqrt(vf a) { return vsqrtq_f32(a); }
static inline vf vf_abs(vf a) { return vabsq_f32(a); }
static inline vf vf_lt(vf a, vf b) { return vreinterpretq_f32_u32(vcltq_f32(a, b)); }
static inline vf vf_sel(vf mask, vf a, vf b) { return vbslq_f32(vreinterpretq_u32_f32(mask), a, b); }
static inline vi vf_round_i(vf a) { return vcvtnq_s32_f32(a); }
static inline vi vf_trunc_i(vf a) { return vcvtq_s32_f32(a); }
static inline vf vi_to_f(vi a) { return vcvtq_f32_s32(a); }
static inline vf vf_pow2i(vi k) { return vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23)); }
static inline vf vi_bit_mask(vi a, int bit) { return vreinterpretq_f32_u32(vtstq_s32(a, vdupq_n_s32(bit))); }
static inline vf vf_xor_sign(vf x, vf mask) {
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(x), vandq_u32(vreinterpretq_u32_f32(mask), vdupq_n_u32(0x80000000u))));
}
static inline float vf_hsum(vf v) { return vaddvq_f32(v); }
#elif defined(SL_SSE2)
using vf = __m128;
using vi = __m128i;
constexpr int VW = 4;
static inline vf vf_load(const float* p) { return _mm_loadu_ps(p); }
static inline void vf_store(float* p, vf a) { _mm_storeu_ps(p, a); }
static inline vf vf_set1(float x) { return _mm_set1_ps(x); }
static inline vf vf_add(vf a, vf b) { return _mm_add_ps(a, b); }
static inline vf vf_sub(vf a, vf b) { return _mm_sub_ps(a, b); }
static inline vf vf_mul(vf a, vf b) { return _mm_mul_ps(a, b); }
static inline vf vf_div(vf a, vf b) { return _mm_div_ps(a, b); }
static inline vf vf_madd(vf a, vf b, vf c) { return _mm_add_ps(c, _mm_mul_ps(a, b)); }
static inline vf vf_nmadd(vf a, vf b, vf c) { return _mm_sub_ps(c, _mm_mul_ps(a, b)); }
static inline vf vf_max(vf a, vf b) { return _mm_max_ps(a, b); }
static inline vf vf_min(vf a, vf b) { return _mm_min_ps(a, b); }
static inline vf vf_sqrt(vf a) { return _mm_sqrt_ps(a); }
static inline vf vf_abs(vf a) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), a); }
static inline vf vf_lt(vf a, vf b) { return _mm_cmplt_ps(a, b); }
static inline vf vf_sel(vf mask, vf a, vf b) { return _mm_or_ps(_mm_and_ps(mask, a), _mm_andnot_ps(mask, b)); }
static inline vi vf_round_i(vf a) { return _mm_cvtps_epi32(a); }
static inline vi vf_trunc_i(vf a) { return _mm_cvttps_epi32(a); }
static inline vf vi_to_f(vi a) { return _mm_cvtepi32_ps(a); }
static inline vf vf_pow2i(vi k) { return _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(k, _mm_set1_epi32(127)), 23)); }
static inline vf vi_bit_mask(vi a, int bit) {
    __m128i b = _mm_set1_epi32(bit);
    return _mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(a, b), b));
}
static inline vf vf_xor_sign(vf x, vf mask) { return _mm_xor_ps(x, _mm_and_ps(mask, _mm_set1_ps(-0.0f))); }
static inline float vf_hsum(vf v) {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}
#else
using vf = float;
using vi = int32_t;
constexpr int VW = 1;
static inline vf vf_load(const float* p) { return *p; }
static inline void vf_store(float* p, vf a) { *p = a; }
static inline vf vf_set1(float x) { return x; }
static inline vf vf_add(vf a, vf b) { return a + b; }
static inline vf vf_sub(vf a, vf b) { return a - b; }
static inline vf vf_mul(vf a, vf b) { return a * b; }
static inline vf vf_div(vf a, vf b) { return a / b; }
static inline vf vf_madd(vf a, vf b, vf c) { return c + a * b; }
static inline vf vf_nmadd(vf a, vf b, vf c) { return c - a * b; }
static inline vf vf_max(vf a, vf b) { return a > b ? a : b; }
static inline vf vf_min(vf a, vf b) { return a < b ? a : b; }
static inline vf vf_sqrt(vf a) { return std::sqrt(a); }
static inline vf vf_abs(vf a) { return std::fabs(a); }
static inline vf vf_lt(vf a, vf b) { return a < b ? 1.0f : 0.0f; }
static inline vf vf_sel(vf mask, vf a, vf b) { return mask != 0.0f ? a : b; }
static inline vi vf_trunc_i(vf a) { return a > -2.0e9f && a < 2.0e9f ? (int32_t)a : 0; }
static inline vi vf_round_i(vf a) { return vf_trunc_i(a + (a < 0.0f ? -0.5f : 0.5f)); }
static inline vf vi_to_f(vi a) { return (float)a; }
static inline vf vf_pow2i(vi k) { return std::ldexp(1.0f, k); }
static inline vf vi_bit_mask(vi a, int bit) { return (a & bit) ? 1.0f : 0.0f; }
static inline vf vf_xor_sign(vf x, vf mask) { return mask != 0.0f ? -x : x; }
static inline float vf_hsum(vf v) { return v; }
#endif

static inline vf vf_exp(vf x) {
    x = vf_max(vf_min(x, vf_set1(88.0f)), vf_set1(-87.0f));
    vi k = vf_round_i(vf_mul(x, vf_set1(1.44269504088896341f)));
    vf kf = vi_to_f(k);
    x = vf_nmadd(kf, vf_set1(0.693359375f), x);
    x = vf_madd(kf, vf_set1(2.12194440e-4f), x);
    vf p = vf_set1(1.9875691500e-4f);
    p = vf_madd(p, x, vf_set1(1.3981999507e-3f));
    p = vf_madd(p, x, vf_set1(8.3334519073e-3f));
    p = vf_madd(p, x, vf_set1(4.1665795894e-2f));
    p = vf_madd(p, x, vf_set1(1.6666665459e-1f));
    p = vf_madd(p, x, vf_set1(5.0000001201e-1f));
    p = vf_madd(vf_mul(p, x), x, vf_add(x, vf_set1(1.0f)));
    return vf_mul(p, vf_pow2i(k));
}

// sin and cos of 2*pi*cyc. Exact quadrant reduction, then the usual minimax pair on [-pi/4, pi/4].
static inline void vf_sincos_cyc(vf cyc, vf& s, vf& c) {
    vi q = vf_round_i(vf_mul(cyc, vf_set1(4.0f)));
    vf r = vf_nmadd(vi_to_f(q), vf_set1(0.25f), cyc);
    vf x = vf_mul(r, vf_set1(6.283185307179586f));
    vf z = vf_mul(x, x);
    vf ps = vf_madd(vf_set1(-1.9515295891e-4f), z, vf_set1(8.3321608736e-3f));
    ps = vf_madd(ps, z, vf_set1(-1.6666654611e-1f));
    ps = vf_madd(vf_mul(ps, z), x, x);
    vf pc = vf_madd(vf_set1(2.443315711809948e-5f), z, vf_set1(-1.388731625493765e-3f));
    pc = vf_madd(pc, z, vf_set1(4.166664568298827e-2f));
    pc = vf_madd(vf_mul(pc, z), z, vf_nmadd(vf_set1(0.5f), z, vf_set1(1.0f)));
    vf odd = vi_bit_mask(q, 1), two = vi_bit_mask(q, 2);
    vf s0 = vf_sel(odd, pc, ps), c0 = vf_sel(odd, ps, pc);
    s = vf_xor_sign(s0, two);
    c = vf_xor_sign(vf_xor_sign(c0, two), odd);
}

// ---------------------------------------------------------------------------
// int8 panel expansion + fp32 GEMM micro-kernels
// ---------------------------------------------------------------------------
#if defined(SL_AVX2)
static inline void expand_panel_i8(const int8_t* q, const float* by_row, const float* by_col, int in, float* dst) {
    __m256 s0 = by_row ? _mm256_setzero_ps() : _mm256_loadu_ps(by_col);
    __m256 s1 = by_row ? _mm256_setzero_ps() : _mm256_loadu_ps(by_col + 8);
    for (int k = 0; k < in; ++k, q += 16, dst += 16) {
        if (by_row) s0 = s1 = _mm256_set1_ps(by_row[k]);
        __m256 a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)q)));
        __m256 b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + 8))));
        _mm256_storeu_ps(dst, _mm256_mul_ps(a, s0));
        _mm256_storeu_ps(dst + 8, _mm256_mul_ps(b, s1));
    }
}
#elif defined(SL_WASM_SIMD)
static inline void expand_panel_i8(const int8_t* q, const float* by_row, const float* by_col, int in, float* dst) {
    v128_t s0 = by_row ? wasm_f32x4_splat(0.0f) : wasm_v128_load(by_col);
    v128_t s1 = by_row ? s0 : wasm_v128_load(by_col + 4);
    for (int k = 0; k < in; ++k, q += 8, dst += 8) {
        if (by_row) s0 = s1 = wasm_f32x4_splat(by_row[k]);
        v128_t i16 = wasm_i16x8_load8x8(q);
        wasm_v128_store(dst, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(i16)), s0));
        wasm_v128_store(dst + 4, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(i16)), s1));
    }
}
#elif defined(SL_NEON)
static inline void expand_panel_i8(const int8_t* q, const float* by_row, const float* by_col, int in, float* dst) {
    float32x4_t s0 = by_row ? vdupq_n_f32(0.0f) : vld1q_f32(by_col);
    float32x4_t s1 = by_row ? s0 : vld1q_f32(by_col + 4);
    for (int k = 0; k < in; ++k, q += 8, dst += 8) {
        if (by_row) s0 = s1 = vdupq_n_f32(by_row[k]);
        int16x8_t i16 = vmovl_s8(vld1_s8(q));
        vst1q_f32(dst, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(i16))), s0));
        vst1q_f32(dst + 4, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(i16)), s1));
    }
}
#elif defined(SL_SSE2)
static inline void expand_panel_i8(const int8_t* q, const float* by_row, const float* by_col, int in, float* dst) {
    __m128 s0 = by_row ? _mm_setzero_ps() : _mm_loadu_ps(by_col);
    __m128 s1 = by_row ? s0 : _mm_loadu_ps(by_col + 4);
    for (int k = 0; k < in; ++k, q += 8, dst += 8) {
        if (by_row) s0 = s1 = _mm_set1_ps(by_row[k]);
        __m128i bytes = _mm_loadl_epi64((const __m128i*)q);
        __m128i i16 = _mm_srai_epi16(_mm_unpacklo_epi8(bytes, bytes), 8);
        __m128i lo32 = _mm_srai_epi32(_mm_unpacklo_epi16(i16, i16), 16);
        __m128i hi32 = _mm_srai_epi32(_mm_unpackhi_epi16(i16, i16), 16);
        _mm_storeu_ps(dst, _mm_mul_ps(_mm_cvtepi32_ps(lo32), s0));
        _mm_storeu_ps(dst + 4, _mm_mul_ps(_mm_cvtepi32_ps(hi32), s1));
    }
}
#else
static inline void expand_panel_i8(const int8_t* q, const float* by_row, const float* by_col, int in, float* dst) {
    for (int k = 0; k < in; ++k, q += SL_PANEL, dst += SL_PANEL)
        for (int j = 0; j < SL_PANEL; ++j) dst[j] = (float)q[j] * (by_row ? by_row[k] : by_col[j]);
}
#endif

// Depth of one GEMM block: SL_KC expanded weights x one panel stay inside L1. Splitting the depth keeps the
// running sums in `part`, so every element still sees the same additions in the same order.
constexpr int SL_KC = 256;
constexpr int SL_MAX_TILE = 48;

// R rows x one panel. The panel is always a whole number of vectors wide.
// `part` (R x SL_PANEL) carries running sums between depth blocks; `y` is only written on the last one.
template <int R>
static inline void gemm_micro(const float* x, int ldx, const float* w, int in, float* part, bool first, bool last,
                              const float* bias, float* y, int ldy, int cols) {
    constexpr int NV = SL_PANEL / VW;
    vf acc[R][NV];
    for (int r = 0; r < R; ++r)
        for (int v = 0; v < NV; ++v) acc[r][v] = first ? vf_set1(0.0f) : vf_load(part + r * SL_PANEL + v * VW);
    int k = 0;
#if defined(SL_NEON)
    // Indexed fmla: one 4-float load of x feeds four k steps, no broadcasts.
    for (; k + 4 <= in; k += 4, w += 32) {
        float32x4_t xv[R];
        for (int r = 0; r < R; ++r) xv[r] = vld1q_f32(x + (size_t)r * ldx + k);
#define SL_STEP(L)                                                                   \
        {                                                                            \
            float32x4_t w0 = vld1q_f32(w + (L) * 8), w1 = vld1q_f32(w + (L) * 8 + 4); \
            for (int r = 0; r < R; ++r) {                                            \
                acc[r][0] = vfmaq_laneq_f32(acc[r][0], w0, xv[r], L);                \
                acc[r][1] = vfmaq_laneq_f32(acc[r][1], w1, xv[r], L);                \
            }                                                                        \
        }
        SL_STEP(0) SL_STEP(1) SL_STEP(2) SL_STEP(3)
#undef SL_STEP
    }
#endif
    for (; k < in; ++k, w += SL_PANEL) {
        vf wv[NV];
        for (int v = 0; v < NV; ++v) wv[v] = vf_load(w + v * VW);
        for (int r = 0; r < R; ++r) {
            vf a = vf_set1(x[(size_t)r * ldx + k]);
            for (int v = 0; v < NV; ++v) acc[r][v] = vf_madd(a, wv[v], acc[r][v]);
        }
    }
    if (!last) {
        for (int r = 0; r < R; ++r)
            for (int v = 0; v < NV; ++v) vf_store(part + r * SL_PANEL + v * VW, acc[r][v]);
        return;
    }
    for (int r = 0; r < R; ++r) {
        float* yr = y + (size_t)r * ldy;
        if (cols == SL_PANEL) {
            for (int v = 0; v < NV; ++v) vf_store(yr + v * VW, bias ? vf_add(acc[r][v], vf_load(bias + v * VW)) : acc[r][v]);
        } else {
            float tmp[SL_PANEL];
            for (int v = 0; v < NV; ++v) vf_store(tmp + v * VW, acc[r][v]);
            for (int c = 0; c < cols; ++c) yr[c] = tmp[c] + (bias ? bias[c] : 0.0f);
        }
    }
}

// One panel, one depth block, all rows. `part` holds rows x SL_PANEL floats when the depth is split.
static inline void gemm_panel(const float* x, int ldx, const float* panel, int in, float* part, bool first, bool last,
                              const float* bias, int cols, float* y, int ldy, int rows) {
    int r = 0;
#define SL_ROWS(N, FN) \
    for (; r + (N) <= rows; r += (N)) \
        FN<N>(x + (size_t)r * ldx, ldx, panel, in, part + r * SL_PANEL, first, last, bias, y + (size_t)r * ldy, ldy, cols)
#if defined(SL_NEON)
    SL_ROWS(8, gemm_micro);
#elif defined(SL_AVX2)
    SL_ROWS(6, gemm_micro);
#endif
    SL_ROWS(4, gemm_micro); SL_ROWS(2, gemm_micro); SL_ROWS(1, gemm_micro);
#undef SL_ROWS
}

static inline void gemm_packed_f32(const float* x, int ldx, const float* packed, const float* bias, int in, int out, float* y, int ldy, int rows) {
    alignas(64) float part[SL_MAX_TILE * SL_PANEL];
    for (int r0 = 0; r0 < rows; r0 += SL_MAX_TILE) {
        const int nr = std::min(SL_MAX_TILE, rows - r0);
        for (int c = 0; c < out; c += SL_PANEL) {
            const float* w = packed + (size_t)c * in;
            for (int k = 0; k < in; k += SL_KC) {
                const int kc = std::min(SL_KC, in - k);
                gemm_panel(x + (size_t)r0 * ldx + k, ldx, w + (size_t)k * SL_PANEL, kc, part, k == 0, k + kc == in,
                           bias ? bias + c : nullptr, std::min(SL_PANEL, out - c), y + (size_t)r0 * ldy + c, ldy, nr);
            }
        }
    }
}

static inline void layernorm_row(const float* x, const float* w, const float* b, int n, float eps, float* y) {
    int i = 0;
    vf vs = vf_set1(0.0f);
    for (; i + VW <= n; i += VW) vs = vf_add(vs, vf_load(x + i));
    float sum = vf_hsum(vs);
    for (; i < n; ++i) sum += x[i];
    float mean = sum / (float)n;
    vf vm = vf_set1(mean), vq = vf_set1(0.0f);
    for (i = 0; i + VW <= n; i += VW) {
        vf d = vf_sub(vf_load(x + i), vm);
        vq = vf_madd(d, d, vq);
    }
    float var = vf_hsum(vq);
    for (; i < n; ++i) { float d = x[i] - mean; var += d * d; }
    float inv = 1.0f / std::sqrt(var / (float)n + eps);
    vf vi_ = vf_set1(inv);
    for (i = 0; i + VW <= n; i += VW) {
        vf d = vf_mul(vf_sub(vf_load(x + i), vm), vi_);
        vf_store(y + i, vf_madd(d, vf_load(w + i), vf_load(b + i)));
    }
    for (; i < n; ++i) y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

static inline void gelu_inplace(float* x, int n) {
    int i = 0;
    const vf one = vf_set1(1.0f), half = vf_set1(0.5f), zero = vf_set1(0.0f);
    for (; i + VW <= n; i += VW) {
        vf v = vf_load(x + i);
        vf z = vf_mul(v, vf_set1(0.70710678118654752f));
        vf a = vf_abs(z);
        vf t = vf_div(one, vf_madd(vf_set1(0.3275911f), a, one));
        vf p = vf_madd(vf_set1(1.061405429f), t, vf_set1(-1.453152027f));
        p = vf_madd(p, t, vf_set1(1.421413741f));
        p = vf_madd(p, t, vf_set1(-0.284496736f));
        p = vf_madd(p, t, vf_set1(0.254829592f));
        vf tail = vf_mul(vf_mul(p, t), vf_exp(vf_mul(vf_sub(zero, a), a)));
        vf h = vf_mul(half, tail);
        vf_store(x + i, vf_mul(v, vf_sel(vf_lt(z, zero), h, vf_sub(one, h))));
    }
    for (; i < n; ++i) x[i] = gelu_scalar(x[i]);
}

static inline void silu_inplace(float* x, int n) {
    int i = 0;
    const vf one = vf_set1(1.0f), zero = vf_set1(0.0f);
    for (; i + VW <= n; i += VW) {
        vf v = vf_load(x + i);
        vf_store(x + i, vf_div(v, vf_add(one, vf_exp(vf_sub(zero, v)))));
    }
    for (; i < n; ++i) x[i] = silu_scalar(x[i]);
}

static inline void softmax_inplace(float* x, int n) {
    float m = x[0];
    int i = 0;
    if (n >= VW) {
        vf mv = vf_load(x);
        for (i = VW; i + VW <= n; i += VW) mv = vf_max(mv, vf_load(x + i));
        float t[VW];
        vf_store(t, mv);
        for (float v : t) if (v > m) m = v;
    }
    for (; i < n; ++i) if (x[i] > m) m = x[i];
    i = 0;
    vf vm = vf_set1(m), vs = vf_set1(0.0f);
    for (; i + VW <= n; i += VW) {
        vf e = vf_exp(vf_sub(vf_load(x + i), vm));
        vf_store(x + i, e);
        vs = vf_add(vs, e);
    }
    float sum = vf_hsum(vs);
    for (; i < n; ++i) { float e = fast_exp_scalar(x[i] - m); x[i] = e; sum += e; }
    float inv = 1.0f / sum;
    for (i = 0; i < n; ++i) x[i] *= inv;
}

static inline void depthwise_conv1d(const float* x, const float* w_kch, const float* bias, int T, int ch, int k, int dil, int t_from, int t_to, float* y_from) {
    const int pad = ((k - 1) / 2) * dil;
    for (int t = t_from; t < t_to; ++t) {
        float* yt = y_from + (size_t)(t - t_from) * ch;
        // Taps that fall inside [0, T)
        int j0 = 0, j1 = k;
        while (j0 < k && t - pad + j0 * dil < 0) ++j0;
        while (j1 > j0 && t - pad + (j1 - 1) * dil >= T) --j1;
        const float* xs = x + ((ptrdiff_t)t - pad) * ch;
        const ptrdiff_t xstep = (ptrdiff_t)dil * ch;
        int c = 0;
        for (; c + 2 * VW <= ch; c += 2 * VW) {
            vf a0 = vf_load(bias + c), a1 = vf_load(bias + c + VW);
            for (int j = j0; j < j1; ++j) {
                const float* xj = xs + j * xstep + c;
                const float* wj = w_kch + (size_t)j * ch + c;
                a0 = vf_madd(vf_load(xj), vf_load(wj), a0);
                a1 = vf_madd(vf_load(xj + VW), vf_load(wj + VW), a1);
            }
            vf_store(yt + c, a0);
            vf_store(yt + c + VW, a1);
        }
        for (; c < ch; ++c) {
            float a = bias[c];
            for (int j = j0; j < j1; ++j) a += xs[j * xstep + c] * w_kch[(size_t)j * ch + c];
            yt[c] = a;
        }
    }
}

// Real FFT over VW independent frames at once. Element k of lane l lives at [k * VW + l],
// so every butterfly is a plain vector op with a scalar twiddle and no shuffles.
struct RFFTPlan {
    int n = 0, m = 0, q = 0;
    std::vector<uint16_t> bitrev;
    std::vector<float> cosm, sinm, cosn, sinn, hann;

    void init(int fft_n) {
        if (n == fft_n) return;
        n = fft_n;
        m = n >> 1;
        q = m >> 1;
        int bits = 0;
        while ((1 << bits) < m) ++bits;
        bitrev.resize(m);
        for (int i = 0; i < m; ++i) {
            int x = i, r = 0;
            for (int b = 0; b < bits; ++b) { r = (r << 1) | (x & 1); x >>= 1; }
            bitrev[i] = (uint16_t)r;
        }
        cosm.assign(m, 0.0f);
        sinm.assign(m, 0.0f);
        for (int hs = 1; hs < m; hs <<= 1) {
            for (int k = 0; k < hs; ++k) {
                double ang = -SL_PI * k / hs;
                cosm[hs + k] = (float)std::cos(ang);
                sinm[hs + k] = (float)std::sin(ang);
            }
        }
        cosn.resize(q + 1);
        sinn.resize(q + 1);
        for (int k = 0; k <= q; ++k) {
            double ang = -2.0 * SL_PI * k / n;
            cosn[k] = (float)std::cos(ang);
            sinn[k] = (float)std::sin(ang);
        }
        hann.resize(n);
        for (int i = 0; i < n; ++i) hann[i] = (float)(0.5 * (1.0 - std::cos(2.0 * SL_PI * i / n)));
    }

    struct Tw { vf r, i; };
    static inline void bfly(float* ra, float* ia, float* rb, float* ib, Tw w) {
        vf r = vf_load(rb), p = vf_load(ib), a = vf_load(ra), b = vf_load(ia);
        vf tr = vf_nmadd(w.i, p, vf_mul(w.r, r));
        vf ti = vf_madd(w.i, r, vf_mul(w.r, p));
        vf_store(rb, vf_sub(a, tr)); vf_store(ib, vf_sub(b, ti));
        vf_store(ra, vf_add(a, tr)); vf_store(ia, vf_add(b, ti));
    }

    // In-place complex FFT of size m; input already in bit-reversed order.
    template <bool INV>
    void cfft(float* re, float* im) const {
        const size_t S = (size_t)VW;
        for (int i = 0; i < m; i += 4) {
            float* r = re + i * S; float* p = im + i * S;
            vf r0 = vf_load(r), r1 = vf_load(r + S), r2 = vf_load(r + 2 * S), r3 = vf_load(r + 3 * S);
            vf i0 = vf_load(p), i1 = vf_load(p + S), i2 = vf_load(p + 2 * S), i3 = vf_load(p + 3 * S);
            vf ar = vf_add(r0, r1), ai = vf_add(i0, i1), br = vf_sub(r0, r1), bi = vf_sub(i0, i1);
            vf cr = vf_add(r2, r3), ci = vf_add(i2, i3);
            vf dr = INV ? vf_sub(i3, i2) : vf_sub(i2, i3);
            vf di = INV ? vf_sub(r2, r3) : vf_sub(r3, r2);
            vf_store(r, vf_add(ar, cr)); vf_store(p, vf_add(ai, ci));
            vf_store(r + 2 * S, vf_sub(ar, cr)); vf_store(p + 2 * S, vf_sub(ai, ci));
            vf_store(r + S, vf_add(br, dr)); vf_store(p + S, vf_add(bi, di));
            vf_store(r + 3 * S, vf_sub(br, dr)); vf_store(p + 3 * S, vf_sub(bi, di));
        }
        const float sg = INV ? -1.0f : 1.0f;
        int hs = 4;
        // Two radix-2 stages per pass: same arithmetic, half the memory traffic.
        for (; 4 * hs <= m; hs <<= 2) {
            const float *c1 = cosm.data() + hs, *s1 = sinm.data() + hs;
            const float *c2 = cosm.data() + 2 * hs, *s2 = sinm.data() + 2 * hs;
            for (int k = 0; k < hs; ++k) {
                const vf w1r = vf_set1(c1[k]), w1i = vf_set1(s1[k] * sg);
                const vf w2r = vf_set1(c2[k]), w2i = vf_set1(s2[k] * sg);
                const vf w3r = vf_set1(c2[k + hs]), w3i = vf_set1(s2[k + hs] * sg);
                for (int i = k; i < m; i += 4 * hs) {
                    float *r0 = re + i * S, *r1 = r0 + hs * S, *r2 = r1 + hs * S, *r3 = r2 + hs * S;
                    float *i0 = im + i * S, *i1 = i0 + hs * S, *i2 = i1 + hs * S, *i3 = i2 + hs * S;
                    vf br = vf_load(r1), bi = vf_load(i1), dr = vf_load(r3), di = vf_load(i3);
                    vf tr = vf_nmadd(w1i, bi, vf_mul(w1r, br)), ti = vf_madd(w1i, br, vf_mul(w1r, bi));
                    vf ur = vf_nmadd(w1i, di, vf_mul(w1r, dr)), ui = vf_madd(w1i, dr, vf_mul(w1r, di));
                    vf ar = vf_load(r0), ai = vf_load(i0), cr = vf_load(r2), ci = vf_load(i2);
                    vf a0r = vf_add(ar, tr), a0i = vf_add(ai, ti), a1r = vf_sub(ar, tr), a1i = vf_sub(ai, ti);
                    vf b0r = vf_add(cr, ur), b0i = vf_add(ci, ui), b1r = vf_sub(cr, ur), b1i = vf_sub(ci, ui);
                    tr = vf_nmadd(w2i, b0i, vf_mul(w2r, b0r)); ti = vf_madd(w2i, b0r, vf_mul(w2r, b0i));
                    ur = vf_nmadd(w3i, b1i, vf_mul(w3r, b1r)); ui = vf_madd(w3i, b1r, vf_mul(w3r, b1i));
                    vf_store(r0, vf_add(a0r, tr)); vf_store(i0, vf_add(a0i, ti));
                    vf_store(r2, vf_sub(a0r, tr)); vf_store(i2, vf_sub(a0i, ti));
                    vf_store(r1, vf_add(a1r, ur)); vf_store(i1, vf_add(a1i, ui));
                    vf_store(r3, vf_sub(a1r, ur)); vf_store(i3, vf_sub(a1i, ui));
                }
            }
        }
        for (; 2 * hs <= m; hs <<= 1) {
            for (int k = 0; k < hs; ++k) {
                Tw w{vf_set1(cosm[hs + k]), vf_set1(sinm[hs + k] * sg)};
                for (int i = k; i < m; i += 2 * hs)
                    bfly(re + i * S, im + i * S, re + (i + hs) * S, im + (i + hs) * S, w);
            }
        }
    }

    // x[n * VW] interleaved lanes -> re/im[(m + 1) * VW]
    void forward_real(const float* x, float* re, float* im) const {
        const size_t S = (size_t)VW;
        for (int i = 0; i < m; ++i) {
            size_t j = (size_t)bitrev[i] * S;
            vf_store(re + i * S, vf_load(x + 2 * j));
            vf_store(im + i * S, vf_load(x + 2 * j + S));
        }
        cfft<false>(re, im);
        const vf half = vf_set1(0.5f), zero = vf_set1(0.0f);
        vf r0 = vf_load(re), i0 = vf_load(im);
        vf_store(re, vf_add(r0, i0)); vf_store(im, zero);
        vf_store(re + m * S, vf_sub(r0, i0)); vf_store(im + m * S, zero);
        for (int k = 1; k <= q; ++k) {
            const size_t a = k * S, b = (m - k) * S;
            vf r1 = vf_load(re + a), i1 = vf_load(im + a), r2 = vf_load(re + b), i2 = vf_load(im + b);
            vf xr = vf_mul(half, vf_add(r1, r2)), xi = vf_mul(half, vf_sub(i1, i2));
            vf yr = vf_mul(half, vf_add(i1, i2)), yi = vf_mul(half, vf_sub(r2, r1));
            vf wr = vf_set1(cosn[k]), wi = vf_set1(sinn[k]);
            vf tr = vf_nmadd(wi, yi, vf_mul(wr, yr)), ti = vf_madd(wi, yr, vf_mul(wr, yi));
            if (a != b) { vf_store(re + b, vf_sub(xr, tr)); vf_store(im + b, vf_sub(ti, xi)); }
            vf_store(re + a, vf_add(xr, tr)); vf_store(im + a, vf_add(xi, ti));
        }
    }

    // re/im[(m + 1) * VW] (destroyed) -> out[n * VW] interleaved lanes; tmp is [2 * m * VW]
    void inverse_real(float* re, float* im, float* out, float* tmp) const {
        const size_t S = (size_t)VW;
        const vf half = vf_set1(0.5f);
        float* tr_ = tmp; float* ti_ = tmp + (size_t)m * S;
        vf r0 = vf_load(re), rm = vf_load(re + m * S);
        vf_store(tr_, vf_mul(half, vf_add(r0, rm)));
        vf_store(ti_, vf_mul(half, vf_sub(r0, rm)));
        for (int k = 1; k <= q; ++k) {
            const size_t a = k * S, b = (m - k) * S;
            vf ar = vf_load(re + a), ai = vf_load(im + a), br = vf_load(re + b), bi = vf_load(im + b);
            vf xr = vf_mul(half, vf_add(ar, br)), xi = vf_mul(half, vf_sub(ai, bi));
            vf dr = vf_mul(half, vf_sub(ar, br)), di = vf_mul(half, vf_add(ai, bi));
            vf wr = vf_set1(cosn[k]), wi = vf_set1(-sinn[k]);
            vf yr = vf_nmadd(wi, di, vf_mul(wr, dr)), yi = vf_madd(wi, dr, vf_mul(wr, di));
            const size_t ja = (size_t)bitrev[k] * S, jb = (size_t)bitrev[m - k] * S;
            if (a != b) { vf_store(tr_ + jb, vf_add(xr, yi)); vf_store(ti_ + jb, vf_sub(yr, xi)); }
            vf_store(tr_ + ja, vf_sub(xr, yi)); vf_store(ti_ + ja, vf_add(xi, yr));
        }
        cfft<true>(tr_, ti_);
        const vf inv = vf_set1(1.0f / (float)m);
        for (int i = 0; i < m; ++i) {
            vf_store(out + 2 * i * S, vf_mul(vf_load(tr_ + i * S), inv));
            vf_store(out + (2 * i + 1) * S, vf_mul(vf_load(ti_ + i * S), inv));
        }
    }
};

#if defined(SL_WASM_SIMD)
static inline void vf_transpose4(vf& a, vf& b, vf& c, vf& d) {
    v128_t t0 = wasm_i32x4_shuffle(a, b, 0, 4, 1, 5), t1 = wasm_i32x4_shuffle(a, b, 2, 6, 3, 7);
    v128_t t2 = wasm_i32x4_shuffle(c, d, 0, 4, 1, 5), t3 = wasm_i32x4_shuffle(c, d, 2, 6, 3, 7);
    a = wasm_i64x2_shuffle(t0, t2, 0, 2); b = wasm_i64x2_shuffle(t0, t2, 1, 3);
    c = wasm_i64x2_shuffle(t1, t3, 0, 2); d = wasm_i64x2_shuffle(t1, t3, 1, 3);
}
#elif defined(SL_NEON)
static inline void vf_transpose4(vf& a, vf& b, vf& c, vf& d) {
    float32x4x2_t p = vtrnq_f32(a, b), r = vtrnq_f32(c, d);
    a = vcombine_f32(vget_low_f32(p.val[0]), vget_low_f32(r.val[0]));
    b = vcombine_f32(vget_low_f32(p.val[1]), vget_low_f32(r.val[1]));
    c = vcombine_f32(vget_high_f32(p.val[0]), vget_high_f32(r.val[0]));
    d = vcombine_f32(vget_high_f32(p.val[1]), vget_high_f32(r.val[1]));
}
#elif defined(SL_SSE2)
static inline void vf_transpose4(vf& a, vf& b, vf& c, vf& d) {
    _MM_TRANSPOSE4_PS(a, b, c, d);
}
#endif

// Transpose VW rows of `n` floats (row l starts at src[l]) into interleaved dst[n * VW], times win[]. n % VW == 0.
static inline void lanes_in(const float* const* src, const float* win, int n, float* dst) {
#if defined(SL_AVX2)
    for (int t = 0; t < n; t += 8, dst += 64) {
        __m256 r[8], u[8], v[8];
        for (int l = 0; l < 8; ++l) r[l] = _mm256_loadu_ps(src[l] + t);
        for (int l = 0; l < 8; l += 2) { u[l] = _mm256_unpacklo_ps(r[l], r[l + 1]); u[l + 1] = _mm256_unpackhi_ps(r[l], r[l + 1]); }
        for (int l = 0; l < 8; l += 4) {
            v[l] = _mm256_shuffle_ps(u[l], u[l + 2], 0x44); v[l + 1] = _mm256_shuffle_ps(u[l], u[l + 2], 0xEE);
            v[l + 2] = _mm256_shuffle_ps(u[l + 1], u[l + 3], 0x44); v[l + 3] = _mm256_shuffle_ps(u[l + 1], u[l + 3], 0xEE);
        }
        for (int l = 0; l < 4; ++l) {
            _mm256_storeu_ps(dst + l * 8, _mm256_mul_ps(_mm256_permute2f128_ps(v[l], v[l + 4], 0x20), _mm256_set1_ps(win[t + l])));
            _mm256_storeu_ps(dst + (l + 4) * 8, _mm256_mul_ps(_mm256_permute2f128_ps(v[l], v[l + 4], 0x31), _mm256_set1_ps(win[t + l + 4])));
        }
    }
#elif defined(SL_WASM_SIMD) || defined(SL_NEON) || defined(SL_SSE2)
    for (int t = 0; t < n; t += 4, dst += 16) {
        vf r0 = vf_load(src[0] + t), r1 = vf_load(src[1] + t), r2 = vf_load(src[2] + t), r3 = vf_load(src[3] + t);
        vf_transpose4(r0, r1, r2, r3);
        vf_store(dst, vf_mul(r0, vf_set1(win[t])));
        vf_store(dst + 4, vf_mul(r1, vf_set1(win[t + 1])));
        vf_store(dst + 8, vf_mul(r2, vf_set1(win[t + 2])));
        vf_store(dst + 12, vf_mul(r3, vf_set1(win[t + 3])));
    }
#else
    for (int l = 0; l < VW; ++l)
        for (int t = 0; t < n; ++t) dst[(size_t)t * VW + l] = src[l][t] * win[t];
#endif
}

// Inverse of lanes_in without the window: interleaved src[n * VW] -> rows dst + l * n.
static inline void lanes_out(const float* src, int n, float* dst) {
#if defined(SL_AVX2)
    for (int t = 0; t < n; t += 8, src += 64) {
        __m256 r[8], u[8], v[8];
        for (int l = 0; l < 8; ++l) r[l] = _mm256_loadu_ps(src + l * 8);
        for (int l = 0; l < 8; l += 2) { u[l] = _mm256_unpacklo_ps(r[l], r[l + 1]); u[l + 1] = _mm256_unpackhi_ps(r[l], r[l + 1]); }
        for (int l = 0; l < 8; l += 4) {
            v[l] = _mm256_shuffle_ps(u[l], u[l + 2], 0x44); v[l + 1] = _mm256_shuffle_ps(u[l], u[l + 2], 0xEE);
            v[l + 2] = _mm256_shuffle_ps(u[l + 1], u[l + 3], 0x44); v[l + 3] = _mm256_shuffle_ps(u[l + 1], u[l + 3], 0xEE);
        }
        for (int l = 0; l < 4; ++l) {
            _mm256_storeu_ps(dst + (size_t)l * n + t, _mm256_permute2f128_ps(v[l], v[l + 4], 0x20));
            _mm256_storeu_ps(dst + (size_t)(l + 4) * n + t, _mm256_permute2f128_ps(v[l], v[l + 4], 0x31));
        }
    }
#elif defined(SL_WASM_SIMD) || defined(SL_NEON) || defined(SL_SSE2)
    for (int t = 0; t < n; t += 4, src += 16) {
        vf r0 = vf_load(src), r1 = vf_load(src + 4), r2 = vf_load(src + 8), r3 = vf_load(src + 12);
        vf_transpose4(r0, r1, r2, r3);
        vf_store(dst + t, r0);
        vf_store(dst + (size_t)n + t, r1);
        vf_store(dst + (size_t)2 * n + t, r2);
        vf_store(dst + (size_t)3 * n + t, r3);
    }
#else
    for (int l = 0; l < VW; ++l)
        for (int t = 0; t < n; ++t) dst[(size_t)l * n + t] = src[(size_t)t * VW + l];
#endif
}

} // namespace kernels

// ---------------------------------------------------------------------------
// Config & Layer Structs
// ---------------------------------------------------------------------------
struct LayaConfig {
    std::string arch_type = "transformer";  // "transformer" | "convnext"
    std::string lang = "ne";
    std::string name;
    int channels = 192;
    int n_heads = 4;
    int ff_dim = 640;
    int n_enc = 4, n_pros = 2, n_aco = 5;
    int dur_ch = 128, dur_layers = 2, dur_norm_first = 0;
    int convnext_gelu = 0, dur_gelu = 1;
    int kernel_size = 7;
    std::vector<int> enc_dils, pros_dils, aco_dils;
    int vocab_size = 61, n_stress = 8;
    int has_enc_voice = 0, has_dec_voice = 0;
    float ln_eps = 1e-5f;

    // Decoder post-prosody flags
    int pitch_octave_clamp = 0;
    int pitch_smooth_tri = 0;
    float pitch_clamp_lo = -2.0f;
    float pitch_clamp_hi = 1.8f;
    int f0_uses_clamped_pitch = 0;
    int min_phase_folded = 0;
    int has_voiced_f = 0;

    // Vocoder LayaSF params
    int sample_rate = 24000;
    int hop = 256;
    int synth_fft = 512, synth_hop = 128;
    int noise_fft = 256, noise_hop = 64;
    int cep_causal = 80, cep_anti = 16, noise_cep = 32;
    int comma_id = -1, comma_min_frames = 12;
    int chha_id = -1, schwa_id = -1;  // tsʰ and ʌ, for the word-ending छ
    int phase_noise_smooth = 2;
    int sharpen_from = 8, sharpen_to = 44;
    float harmonic_limit = 0.47f;
    float phase_noise = 0.0f, phase_noise_start = 500.0f, phase_noise_full = 2000.0f;
    float pitch_reference_hz = 200.0f, f0_min = 50.0f, f0_max = 1100.0f;
    float adaptive_lifter = 0.0f, noise_cap_db = -16.0f;
    float sharpen = 1.0f, noise_scale = 1.0f;
    float open_limit = 7800.0f, consonant_limit = 2600.0f;
    float jitter = 0.0f, shimmer = 0.0f;
    float breath_depth = 0.0f, breath_kappa = 0.0f;
    int noise_sib_taper = 1, gain_smooth = 1, has_noise_cap_db = 1, split_band = 0, dual_limit = 0, clear_speech = 1;

    std::vector<uint8_t> phone_mask, edge_mask, vowel_mask, hiss_mask;
    std::vector<int> sound_kinds;
    int hw = 98, nw = 36;
};

struct LinearLayer {
    int in = 0, out = 0, wide = 0;
    bool is_i8 = false;
    std::vector<int8_t> q;       // panel-packed [ceil(out/SL_PANEL), in, SL_PANEL]
    std::vector<float> by_row;   // length `in` (axis=0)
    std::vector<float> by_col;   // length `wide` (axis=1)
    std::vector<float> w_packed; // fallback fp32 packed (when not i8)
    std::vector<float> b;        // length `wide` (zero-padded)
};

struct NormLayer {
    std::vector<float> w, b;
};

struct DWConvLayer {
    int ch = 0, k = 7, dil = 1;
    std::vector<float> w_kch;  // [k, ch]
    std::vector<float> b;      // [ch]
};

struct BlockLayer {
    bool is_transformer = false;
    NormLayer norm1, norm2;
    LinearLayer qkv, out, up, down;
    DWConvLayer dw;
};

struct StackLayer {
    int ch = 0;
    bool has_norm = false;
    std::vector<BlockLayer> blocks;
    NormLayer norm;
};

struct ChunkResult {
    std::vector<float> wav;
    std::vector<int32_t> durations;
    std::vector<uint8_t> hiss;
    int sample_rate = 24000;
    int total_frames = 0;
};

// ---------------------------------------------------------------------------
// Mulberry32 + Box-Muller RNG (bit-identical to docs/laya_sf.js)
// ---------------------------------------------------------------------------
struct JSGaussianRNG {
    uint32_t s = 1;
    double spare = 0.0;
    bool has_spare = false;

    void seed(uint32_t sd) {
        s = sd ? sd : 1u;
        has_spare = false;
    }
    double uni() {
        s += 0x6D2B79F5u;
        uint32_t t = (s ^ (s >> 15)) * (1u | s);
        t = (t + ((t ^ (t >> 7)) * (61u | t))) ^ t;
        return (double)(t ^ (t >> 14)) / 4294967296.0;
    }
    float next() {
        if (has_spare) { has_spare = false; return (float)spare; }
        double u, v, r2;
        do {
            u = 2.0 * uni() - 1.0;
            v = 2.0 * uni() - 1.0;
            r2 = u * u + v * v;
        } while (r2 >= 1.0 || r2 == 0.0);
        double mul = std::sqrt(-2.0 * std::log(r2) / r2);
        spare = v * mul;
        has_spare = true;
        return (float)(u * mul);
    }
};

// ---------------------------------------------------------------------------
// Main Engine
// ---------------------------------------------------------------------------
class SakhiyaLayaEngine {
public:
    LayaConfig cfg;

    static constexpr int MAX_FRAMES = 32768;  // ~350 s at 256/24000

    SakhiyaLayaEngine() = default;

    bool load_from_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        std::streamsize sz = f.tellg();
        if (sz <= 24) return false;
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf((size_t)sz);
        if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
        return load_from_buffer(buf.data(), buf.size());
    }

    bool load_from_buffer(const uint8_t* data, size_t size) {
        loaded_ = false;
        enc_stack_ = pros_stack_ = aco_stack_ = StackLayer{};
        dur1_ = dur2_ = dur_out_ = frame_pos_ = pros_head_ = pros_proj_ = harm_ = noise_ = LinearLayer{};
        durn1_ = durn2_ = NormLayer{};
        has_durn2_ = false;
        post_.clear();
        if (!data || size < 24) return false;

        struct Reader {
            const uint8_t* p;
            size_t len, pos;
            bool read(void* dst, size_t n) {
                if (n > len || pos > len - n) return false;
                std::memcpy(dst, p + pos, n);
                pos += n;
                return true;
            }
            bool u32(uint32_t& out) { return read(&out, 4); }
            bool i32(int32_t& out) { return read(&out, 4); }
            bool u64(uint64_t& out) { return read(&out, 8); }
            bool f32(float& out) { return read(&out, 4); }
            bool str(std::string& out) {
                uint64_t n = 0;
                if (!u64(n) || n > (1u << 24) || n > len - pos) return false;
                out.assign(reinterpret_cast<const char*>(p + pos), (size_t)n);
                pos += (size_t)n;
                return true;
            }
        } r{data, size, 0};

        uint32_t magic = 0, version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!r.u32(magic) || magic != GGUF_MAGIC) return false;
        if (!r.u32(version) || (version != 2 && version != 3)) return false;
        if (!r.u64(n_tensors) || !r.u64(n_kv)) return false;
        if (n_tensors > 4096 || n_kv > 4096) return false;

        std::unordered_map<std::string, uint32_t> kv_u32;
        std::unordered_map<std::string, int32_t> kv_i32;
        std::unordered_map<std::string, float> kv_f32;
        std::unordered_map<std::string, std::string> kv_str;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k; uint32_t vt = 0;
            if (!r.str(k) || !r.u32(vt)) return false;
            if (vt == GGUF_TYPE_UINT32) { uint32_t v; if (!r.u32(v)) return false; kv_u32[k] = v; }
            else if (vt == GGUF_TYPE_INT32) { int32_t v; if (!r.i32(v)) return false; kv_i32[k] = v; }
            else if (vt == GGUF_TYPE_FLOAT32) { float v; if (!r.f32(v)) return false; kv_f32[k] = v; }
            else if (vt == GGUF_TYPE_STRING) { std::string v; if (!r.str(v)) return false; kv_str[k] = v; }
            else return false;
        }

        auto arch_it = kv_str.find("general.architecture");
        if (arch_it == kv_str.end()) return false;
        // "sakhiya-laya-2": may carry its own output processing (laya.post) and laya.dual_limit. The separate name keeps
        // engines from before these away from it, so they fall back to ONNX instead of leaving them out.
        if (arch_it->second != "sakhiya-laya" && arch_it->second != "sakhiya-laya-2") return false;

        struct TensorInfo {
            std::string name;
            uint32_t nd = 0;
            uint64_t ne[4] = {1, 1, 1, 1};
            uint32_t type = 0;
            uint64_t offset = 0;
            size_t numel = 1;
            const uint8_t* ptr = nullptr;
        };
        std::unordered_map<std::string, TensorInfo> tmap;
        std::vector<TensorInfo> tlist;
        tlist.reserve((size_t)n_tensors);

        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            if (!r.str(ti.name) || !r.u32(ti.nd) || ti.nd < 1 || ti.nd > 4) return false;
            uint64_t num = 1;
            for (uint32_t d = 0; d < ti.nd; ++d) {
                if (!r.u64(ti.ne[d]) || ti.ne[d] == 0 || ti.ne[d] > (1u << 22)) return false;
                if (num > (1ull << 26) / ti.ne[d]) return false;
                num *= ti.ne[d];
            }
            ti.numel = (size_t)num;
            if (!r.u32(ti.type) || !r.u64(ti.offset)) return false;
            tlist.push_back(ti);
        }

        uint32_t align = GGUF_ALIGNMENT_DEFAULT;
        if (kv_u32.count("general.alignment") && kv_u32["general.alignment"] > 0) align = kv_u32["general.alignment"];
        size_t data_base = ((r.pos + align - 1) / align) * align;
        if (data_base > size) return false;

        for (auto& ti : tlist) {
            size_t bsz = 0;
            if (ti.type == GGML_TYPE_F32) bsz = ti.numel * 4;
            else if (ti.type == GGML_TYPE_F16) bsz = ti.numel * 2;
            else if (ti.type == GGML_TYPE_I8) bsz = ti.numel;
            else if (ti.type == GGML_TYPE_Q8_0) {
                if (ti.numel % 32 != 0) return false;
                bsz = (ti.numel / 32) * 34;
            } else return false;
            if (ti.offset > size - data_base || bsz > size - data_base - ti.offset) return false;
            ti.ptr = data + data_base + (size_t)ti.offset;
            tmap[ti.name] = ti;
        }

        // Populate config
        auto get_u = [&](const char* k, int d) { auto it = kv_u32.find(k); return it != kv_u32.end() ? (int)it->second : d; };
        auto get_i = [&](const char* k, int d) { auto it = kv_i32.find(k); return it != kv_i32.end() ? (int)it->second : d; };
        auto get_f = [&](const char* k, float d) { auto it = kv_f32.find(k); return it != kv_f32.end() ? it->second : d; };
        auto get_s = [&](const char* k, const char* d) { auto it = kv_str.find(k); return it != kv_str.end() ? it->second : std::string(d); };

        cfg = LayaConfig{};
        cfg.arch_type = get_s("laya.arch_type", "transformer");
        cfg.lang = get_s("laya.lang", "ne");
        cfg.name = get_s("general.name", "sakhiya-laya");
        cfg.channels = get_u("laya.channels", 192);
        cfg.n_heads = get_u("laya.n_heads", cfg.arch_type == "transformer" ? 4 : 0);
        cfg.ff_dim = get_u("laya.ff_dim", 640);
        cfg.n_enc = get_u("laya.n_enc", 4);
        cfg.n_pros = get_u("laya.n_pros", 2);
        cfg.n_aco = get_u("laya.n_aco", 5);
        cfg.dur_ch = get_u("laya.dur_ch", 128);
        cfg.dur_layers = get_u("laya.dur_layers", 2);
        cfg.dur_norm_first = get_u("laya.dur_norm_first", 0);
        cfg.convnext_gelu = get_u("laya.convnext_gelu", 0);
        cfg.dur_gelu = get_u("laya.dur_gelu", cfg.arch_type == "convnext" ? 0 : 1);
        cfg.kernel_size = get_u("laya.kernel_size", 7);
        cfg.enc_dils = parse_csv_ints(get_s("laya.enc_dils", ""));
        cfg.pros_dils = parse_csv_ints(get_s("laya.pros_dils", ""));
        cfg.aco_dils = parse_csv_ints(get_s("laya.aco_dils", ""));
        cfg.vocab_size = get_u("laya.vocab_size", 61);
        cfg.n_stress = get_u("laya.n_stress", 8);
        cfg.has_enc_voice = get_u("laya.has_enc_voice", 0);
        cfg.has_dec_voice = get_u("laya.has_dec_voice", 0);
        cfg.ln_eps = get_f("laya.ln_eps", 1e-5f);
        cfg.pitch_octave_clamp = get_u("laya.pitch_octave_clamp", 0);
        cfg.pitch_smooth_tri = get_u("laya.pitch_smooth_tri", 0);
        cfg.pitch_clamp_lo = get_f("laya.pitch_clamp_lo", -2.0f);
        cfg.pitch_clamp_hi = get_f("laya.pitch_clamp_hi", 1.8f);
        cfg.f0_uses_clamped_pitch = get_u("laya.f0_uses_clamped_pitch", 0);
        cfg.min_phase_folded = get_u("laya.min_phase_folded", 0);
        cfg.has_voiced_f = get_u("laya.has_voiced_f", 0);

        cfg.sample_rate = get_i("laya.sample_rate", 24000);
        cfg.hop = get_i("laya.hop", 256);
        cfg.synth_fft = get_i("laya.synth_fft", 512);
        cfg.synth_hop = get_i("laya.synth_hop", 128);
        cfg.noise_fft = get_i("laya.noise_fft", 256);
        cfg.noise_hop = get_i("laya.noise_hop", 64);
        cfg.cep_causal = get_i("laya.cep_causal", 80);
        cfg.cep_anti = get_i("laya.cep_anti", 16);
        cfg.noise_cep = get_i("laya.noise_cep", 32);
        cfg.comma_id = get_i("laya.comma_id", -1);
        cfg.comma_min_frames = get_i("laya.comma_min_frames", 12);
        cfg.phase_noise_smooth = get_i("laya.phase_noise_smooth", 2);
        cfg.sharpen_from = get_i("laya.sharpen_from", 8);
        cfg.sharpen_to = get_i("laya.sharpen_to", 44);
        cfg.harmonic_limit = get_f("laya.harmonic_limit", 0.47f);
        cfg.phase_noise = get_f("laya.phase_noise", 0.0f);
        cfg.phase_noise_start = get_f("laya.phase_noise_start", 500.0f);
        cfg.phase_noise_full = get_f("laya.phase_noise_full", 2000.0f);
        cfg.pitch_reference_hz = get_f("laya.pitch_reference_hz", 200.0f);
        cfg.f0_min = get_f("laya.f0_min", 50.0f);
        cfg.f0_max = get_f("laya.f0_max", 1100.0f);
        cfg.adaptive_lifter = get_f("laya.adaptive_lifter", 0.0f);
        cfg.noise_cap_db = get_f("laya.noise_cap_db", -16.0f);
        cfg.sharpen = get_f("laya.sharpen", 1.0f);
        cfg.noise_scale = get_f("laya.noise_scale", 1.0f);
        cfg.open_limit = get_f("laya.open_limit", 7800.0f);
        cfg.consonant_limit = get_f("laya.consonant_limit", 2600.0f);
        cfg.jitter = get_f("laya.jitter", 0.0f);
        cfg.shimmer = get_f("laya.shimmer", 0.0f);
        cfg.breath_depth = get_f("laya.breath_depth", 0.0f);
        cfg.breath_kappa = get_f("laya.breath_kappa", 0.0f);
        cfg.noise_sib_taper = get_u("laya.noise_sib_taper", 1);
        cfg.gain_smooth = get_u("laya.gain_smooth", 1);
        cfg.has_noise_cap_db = get_u("laya.has_noise_cap_db", 1);
        cfg.split_band = get_u("laya.split_band", 0);
        cfg.dual_limit = get_u("laya.dual_limit", 0);
        const bool is_v2 = (arch_it->second == "sakhiya-laya-2");
        cfg.clear_speech = get_u("laya.clear_speech", (is_v2 || cfg.has_voiced_f) ? 0 : 1);

        cfg.phone_mask = parse_bitmask(get_s("laya.phone_mask", ""));
        cfg.edge_mask = parse_bitmask(get_s("laya.edge_mask", ""));
        cfg.vowel_mask = parse_bitmask(get_s("laya.vowel_mask", ""));
        cfg.hiss_mask = parse_bitmask(get_s("laya.hiss_mask", ""));
        cfg.sound_kinds = parse_csv_ints(get_s("laya.sound_kinds", ""));
        {   // the symbol list is a JSON array of strings: count them up to the two that matter here
            const std::string js = get_s("laya.symbols_json", "");
            int id = 0;
            for (size_t p = 0; p < js.size(); ++p) {
                if (js[p] != '"') continue;
                std::string s;
                for (++p; p < js.size() && js[p] != '"'; ++p) {
                    if (js[p] == '\\' && p + 1 < js.size()) ++p;
                    s += js[p];
                }
                if (s == "ts\xca\xb0") cfg.chha_id = id;
                if (s == "\xca\x8c") cfg.schwa_id = id;
                ++id;
            }
        }

        // Everything below sizes a buffer or indexes one: a damaged file must fail here, not in the kernels.
        auto in_range = [](int v, int lo, int hi) { return v >= lo && v <= hi; };
        auto pow2 = [](int v) { return v > 0 && (v & (v - 1)) == 0; };
        if (cfg.arch_type != "transformer" && cfg.arch_type != "convnext") return false;
        if (!in_range(cfg.channels, 8, 1024) || cfg.channels % 8 != 0) return false;
        if (!in_range(cfg.dur_ch, 1, 4096) || !in_range(cfg.dur_layers, 1, 2)) return false;
        if (cfg.arch_type == "transformer" && cfg.dur_layers != 2) return false;
        if (!in_range(cfg.n_enc, 1, 64) || !in_range(cfg.n_pros, 0, 64) || !in_range(cfg.n_aco, 0, 64)) return false;
        if (!in_range(cfg.kernel_size, 1, 127) || cfg.kernel_size % 2 == 0) return false;
        for (const auto* ds : {&cfg.enc_dils, &cfg.pros_dils, &cfg.aco_dils})
            for (int d : *ds) if (!in_range(d, 1, 4096)) return false;
        if (!in_range(cfg.vocab_size, 1, 1 << 16) || !in_range(cfg.n_stress, 1, 1 << 12)) return false;
        if (!in_range(cfg.sample_rate, 8000, 192000) || !in_range(cfg.hop, 16, 4096)) return false;
        if (cfg.synth_hop <= 0 || cfg.noise_hop <= 0) return false;
        if (!pow2(cfg.synth_fft) || !in_range(cfg.synth_fft, 32, 8192) || cfg.synth_hop > cfg.synth_fft) return false;
        if (!pow2(cfg.noise_fft) || !in_range(cfg.noise_fft, 32, 8192) || cfg.noise_hop > cfg.noise_fft) return false;
        if (cfg.cep_causal < 1 || cfg.cep_anti < 0 || cfg.cep_causal > cfg.synth_fft / 2 || cfg.cep_anti > cfg.synth_fft / 2 - 8) return false;
        if (cfg.min_phase_folded && cfg.cep_anti >= cfg.cep_causal) return false;
        if (!in_range(cfg.noise_cep, 1, cfg.noise_fft / 2)) return false;
        if (!in_range(cfg.comma_min_frames, 0, 4096) || !in_range(cfg.phase_noise_smooth, 0, 64)) return false;
        for (const auto& it : kv_f32) if (!std::isfinite(it.second)) return false;
        if (!(cfg.harmonic_limit > 0.0f && cfg.harmonic_limit <= 0.5f) || !(cfg.f0_min >= 1.0f && cfg.f0_max > cfg.f0_min)) return false;
        if (cfg.hop % cfg.synth_hop != 0 || cfg.hop % cfg.noise_hop != 0) return false;
        cfg.hw = cfg.cep_causal + cfg.cep_anti + cfg.hop / cfg.synth_hop;
        cfg.nw = cfg.noise_cep + cfg.hop / cfg.noise_hop;
        if (cfg.arch_type == "transformer" && (cfg.n_heads <= 0 || cfg.channels % (2 * cfg.n_heads) != 0)) return false;

        // Helper: decode any tensor to fp32 vector
        auto decode_vec_f32 = [&](const TensorInfo& ti, std::vector<float>& out) -> bool {
            out.resize(ti.numel);
            if (ti.type == GGML_TYPE_F32) {
                std::memcpy(out.data(), ti.ptr, ti.numel * 4);
                return true;
            }
            if (ti.type == GGML_TYPE_F16) {
                const uint16_t* h = reinterpret_cast<const uint16_t*>(ti.ptr);
                for (size_t i = 0; i < ti.numel; ++i) out[i] = fp16_to_f32(h[i]);
                return true;
            }
            if (ti.type == GGML_TYPE_Q8_0) {
                size_t nb = ti.numel / 32;
                const uint8_t* p = ti.ptr;
                for (size_t b = 0; b < nb; ++b) {
                    uint16_t d16; std::memcpy(&d16, p, 2);
                    float d = fp16_to_f32(d16);
                    const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
                    for (int j = 0; j < 32; ++j) out[b * 32 + j] = (float)q[j] * d;
                    p += 34;
                }
                return true;
            }
            return false;
        };

        auto decode_weight_f32 = [&](const std::string& base, std::vector<float>& out) -> bool {
            auto it = tmap.find(base + ".weight");
            if (it == tmap.end()) return false;
            const auto& ti = it->second;
            if (ti.type != GGML_TYPE_I8) return decode_vec_f32(ti, out);
            out.resize(ti.numel);
            const int8_t* q = reinterpret_cast<const int8_t*>(ti.ptr);
            auto sr = tmap.find(base + ".scale_row");
            auto sc = tmap.find(base + ".scale_col");
            if (sr != tmap.end()) {
                std::vector<float> s;
                if (!decode_vec_f32(sr->second, s)) return false;
                size_t rows = s.size();
                if (rows == 0 || ti.numel % rows != 0) return false;
                size_t cols = ti.numel / rows;
                for (size_t r0 = 0; r0 < rows; ++r0) {
                    float sv = s[r0];
                    for (size_t c0 = 0; c0 < cols; ++c0) out[r0 * cols + c0] = (float)q[r0 * cols + c0] * sv;
                }
                return true;
            }
            if (sc != tmap.end()) {
                std::vector<float> s;
                if (!decode_vec_f32(sc->second, s)) return false;
                size_t cols = s.size();
                if (cols == 0 || ti.numel % cols != 0) return false;
                size_t rows = ti.numel / cols;
                for (size_t r0 = 0; r0 < rows; ++r0) {
                    for (size_t c0 = 0; c0 < cols; ++c0) out[r0 * cols + c0] = (float)q[r0 * cols + c0] * s[c0];
                }
                return true;
            }
            return false;
        };

        auto pack_f32 = [](const float* w, int in, int out, std::vector<float>& dst) {
            int wide = ((out + SL_PANEL - 1) / SL_PANEL) * SL_PANEL;
            dst.assign((size_t)in * wide, 0.0f);
            float* d = dst.data();
            for (int c = 0; c < out; c += SL_PANEL) {
                int cols = std::min(SL_PANEL, out - c);
                for (int k = 0; k < in; ++k, d += SL_PANEL) {
                    std::memcpy(d, w + (size_t)k * out + c, (size_t)cols * sizeof(float));
                }
            }
        };

        auto load_bias = [&](const std::string& name, int expected, std::vector<float>& out) -> bool {
            auto it = tmap.find(name);
            if (it == tmap.end()) return false;
            std::vector<float> tmp;
            if (!decode_vec_f32(it->second, tmp) || (int)tmp.size() != expected) return false;
            out = std::move(tmp);
            return true;
        };

        auto load_norm = [&](const std::string& prefix, int n, NormLayer& nl) -> bool {
            return load_bias(prefix + ".weight", n, nl.w) && load_bias(prefix + ".bias", n, nl.b);
        };

        auto load_linear = [&](const std::string& prefix, LinearLayer& l, bool require_dims = false, int exp_in = 0, int exp_out = 0) -> bool {
            auto it = tmap.find(prefix + ".weight");
            if (it == tmap.end() || it->second.nd != 2) return false;
            const auto& ti = it->second;
            int out = (int)ti.ne[0], in = (int)ti.ne[1];
            if (in > 16384 || out > 16384) return false;
            if (require_dims && (in != exp_in || out != exp_out)) return false;
            l.in = in; l.out = out;
            l.wide = ((out + SL_PANEL - 1) / SL_PANEL) * SL_PANEL;
            std::vector<float> raw_b;
            if (!load_bias(prefix + ".bias", out, raw_b)) return false;
            l.b.assign(l.wide, 0.0f);
            std::memcpy(l.b.data(), raw_b.data(), (size_t)out * sizeof(float));

            if (ti.type == GGML_TYPE_I8 && !tmap.count(prefix + ".zp")) {
                auto sr = tmap.find(prefix + ".scale_row");
                auto sc = tmap.find(prefix + ".scale_col");
                if (sr != tmap.end()) {
                    if (!decode_vec_f32(sr->second, l.by_row) || (int)l.by_row.size() != in) return false;
                    l.is_i8 = true;
                } else if (sc != tmap.end()) {
                    std::vector<float> tmp_s;
                    if (!decode_vec_f32(sc->second, tmp_s) || (int)tmp_s.size() != out) return false;
                    l.by_col.assign(l.wide, 0.0f);
                    std::memcpy(l.by_col.data(), tmp_s.data(), (size_t)out * sizeof(float));
                    l.is_i8 = true;
                }
                if (l.is_i8) {
                    l.q.assign((size_t)in * l.wide, 0);
                    const int8_t* src = reinterpret_cast<const int8_t*>(ti.ptr);
                    int8_t* d = l.q.data();
                    for (int c = 0; c < out; c += SL_PANEL) {
                        int cols = std::min(SL_PANEL, out - c);
                        for (int k = 0; k < in; ++k, d += SL_PANEL) {
                            std::memcpy(d, src + (size_t)k * out + c, (size_t)cols);
                        }
                    }
                    return true;
                }
            }
            std::vector<float> w;
            if (!decode_weight_f32(prefix, w) || (int)w.size() != in * out) return false;
            l.is_i8 = false;
            pack_f32(w.data(), in, out, l.w_packed);
            return true;
        };

        auto load_conv3 = [&](const std::string& prefix, LinearLayer& l, int in, int out) -> bool {
            std::vector<float> w;
            if (!decode_weight_f32(prefix, w) || (int)w.size() != out * in * 3) return false;
            std::vector<float> raw_b;
            if (!load_bias(prefix + ".bias", out, raw_b)) return false;
            l.in = in * 3; l.out = out;
            l.wide = ((out + SL_PANEL - 1) / SL_PANEL) * SL_PANEL;
            l.b.assign(l.wide, 0.0f);
            std::memcpy(l.b.data(), raw_b.data(), (size_t)out * sizeof(float));
            // ONNX conv [out, in, 3] -> GEMM [3*in, out]
            std::vector<float> t((size_t)l.in * out);
            for (int o = 0; o < out; ++o)
                for (int i = 0; i < in; ++i)
                    for (int k = 0; k < 3; ++k)
                        t[(size_t)(k * in + i) * out + o] = w[((size_t)o * in + i) * 3 + k];
            l.is_i8 = false;
            pack_f32(t.data(), l.in, out, l.w_packed);
            return true;
        };

        auto load_dw = [&](const std::string& prefix, int ch, int k, int dil, DWConvLayer& dw) -> bool {
            std::vector<float> w;
            if (!decode_weight_f32(prefix, w) || (int)w.size() != ch * k) return false;
            if (!load_bias(prefix + ".bias", ch, dw.b)) return false;
            dw.ch = ch; dw.k = k; dw.dil = dil;
            dw.w_kch.resize((size_t)k * ch);
            for (int c = 0; c < ch; ++c)
                for (int j = 0; j < k; ++j)
                    dw.w_kch[(size_t)j * ch + c] = w[(size_t)c * k + j];
            return true;
        };

        auto load_stack = [&](const std::string& name, int n_blocks, const std::vector<int>& dils, StackLayer& st) -> bool {
            st.ch = cfg.channels;
            st.blocks.resize(n_blocks);
            for (int i = 0; i < n_blocks; ++i) {
                BlockLayer& b = st.blocks[i];
                std::string p = name + ".blk." + std::to_string(i);
                int dil = (i < (int)dils.size()) ? dils[i] : 1;
                if (cfg.arch_type == "transformer") {
                    b.is_transformer = true;
                    if (!load_norm(p + ".norm1", cfg.channels, b.norm1)) return false;
                    if (!load_linear(p + ".attn_qkv", b.qkv, true, cfg.channels, cfg.channels * 3)) return false;
                    if (!load_linear(p + ".attn_out", b.out, true, cfg.channels, cfg.channels)) return false;
                    if (!load_norm(p + ".norm2", cfg.channels, b.norm2)) return false;
                    if (!load_dw(p + ".dw", cfg.channels, cfg.kernel_size, dil, b.dw)) return false;
                    if (!load_linear(p + ".expand", b.up) || b.up.in != cfg.channels) return false;
                    if (!load_linear(p + ".project", b.down, true, b.up.out, cfg.channels)) return false;
                } else {
                    b.is_transformer = false;
                    if (!load_dw(p + ".dw", cfg.channels, cfg.kernel_size, dil, b.dw)) return false;
                    if (!load_norm(p + ".norm", cfg.channels, b.norm2)) return false;
                    if (!load_linear(p + ".pw1", b.up) || b.up.in != cfg.channels) return false;
                    if (!load_linear(p + ".pw2", b.down, true, b.up.out, cfg.channels)) return false;
                }
            }
            if (tmap.count(name + ".norm.weight")) {
                st.has_norm = true;
                if (!load_norm(name + ".norm", cfg.channels, st.norm)) return false;
            }
            return true;
        };

        // Load embeddings
        if (!decode_weight_f32("enc.tokens", tokens_) || (int)tokens_.size() != cfg.vocab_size * cfg.channels) return false;
        if (!decode_weight_f32("enc.stress", stress_) || (int)stress_.size() != cfg.n_stress * cfg.channels) return false;
        if (tmap.count("enc.voice")) { if (!decode_vec_f32(tmap["enc.voice"], enc_voice_) || (int)enc_voice_.size() != cfg.channels) return false; }
        else enc_voice_.clear();
        if (tmap.count("dec.voice")) { if (!decode_vec_f32(tmap["dec.voice"], dec_voice_) || (int)dec_voice_.size() != cfg.channels) return false; }
        else dec_voice_.clear();

        // Load stacks
        if (!load_stack("enc", cfg.n_enc, cfg.enc_dils, enc_stack_)) return false;
        if (!load_stack("pros", cfg.n_pros, cfg.pros_dils, pros_stack_)) return false;
        if (!load_stack("aco", cfg.n_aco, cfg.aco_dils, aco_stack_)) return false;

        // Load duration predictor
        if (!load_conv3("dur.c1", dur1_, cfg.channels, cfg.dur_ch)) return false;
        if (!load_norm("dur.n1", cfg.dur_ch, durn1_)) return false;
        if (cfg.dur_layers == 2) {
            if (!load_conv3("dur.c2", dur2_, cfg.dur_ch, cfg.dur_ch)) return false;
            if (tmap.count("dur.n2.weight")) {
                has_durn2_ = true;
                if (!load_norm("dur.n2", cfg.dur_ch, durn2_)) return false;
            }
        }
        if (!load_linear("dur.out", dur_out_, true, cfg.dur_ch, 2)) return false;

        // Load decoder heads
        if (!load_linear("dec.frame_pos", frame_pos_, true, 3, cfg.channels)) return false;
        if (!load_linear("dec.pros_head", pros_head_, true, cfg.channels, 3)) return false;
        if (!load_linear("dec.pros_proj", pros_proj_, true, 3, cfg.channels)) return false;
        if (!load_linear("dec.harm", harm_, true, cfg.channels, cfg.hw)) return false;
        if (!load_linear("dec.noise", noise_, true, cfg.channels, cfg.nw)) return false;

        if (kv_str.count("laya.post")) {
            if (!post_.parse(kv_str["laya.post"]) || !post_.dry_run(cfg.hw, cfg.nw)) return false;
            cfg.has_voiced_f = post_.has_voiced();
            if (!kv_u32.count("laya.clear_speech") && cfg.has_voiced_f) cfg.clear_speech = 0;
        }

        init_vocoder_tables();
        loaded_ = true;
        return true;
    }

    bool is_loaded() const { return loaded_; }

    // Run encoder: tokens[n], stress[n] -> hidden[n*C], dur_log[n], pause_logit[n]
    bool encode(const int32_t* tokens, const int32_t* stress, int n,
                float* out_hidden, float* out_dur_log, float* out_pause_logit,
                int n_threads = 1, const std::atomic<bool>* cancel = nullptr) {
        if (!loaded_ || !tokens || n <= 0 || n > 4096) return false;
        const int C = cfg.channels, D = cfg.dur_ch;
        const bool has_ev = !enc_voice_.empty();

        for (int i = 0; i < n; ++i) {
            int tid = (tokens[i] >= 0 && tokens[i] < cfg.vocab_size) ? tokens[i] : 0;
            int sid = (stress && stress[i] >= 0 && stress[i] < cfg.n_stress) ? stress[i] : 0;
            const float* te = tokens_.data() + (size_t)tid * C;
            const float* se = stress_.data() + (size_t)sid * C;
            float* dst = out_hidden + (size_t)i * C;
            for (int c = 0; c < C; ++c) dst[c] = te[c] + se[c] + (has_ev ? enc_voice_[c] : 0.0f);
        }

        if (!run_stack(enc_stack_, out_hidden, n, n_threads, cancel)) return false;

        // Duration predictor
        size_t need = (size_t)n * (3 * (size_t)std::max(C, D) + 2 * D + 2);
        ensure_panel_buf();
        float* d1 = work_.ensure(need);
        float* d2 = d1 + (size_t)n * D;
        float* dout = d2 + (size_t)n * D;
        float* tmp = dout + (size_t)n * 2;

        run_conv3(dur1_, out_hidden, n, tmp, d1);
        if (!cfg.dur_gelu) {
            kernels::silu_inplace(d1, n * D);
            for (int t = 0; t < n; ++t) kernels::layernorm_row(d1 + (size_t)t * D, durn1_.w.data(), durn1_.b.data(), D, cfg.ln_eps, d1 + (size_t)t * D);
            if (cfg.dur_layers == 2) {
                run_conv3(dur2_, d1, n, tmp, d2);
                kernels::silu_inplace(d2, n * D);
                apply_linear(dur_out_, d2, n, dout, panel_buf_.p);
            } else {
                apply_linear(dur_out_, d1, n, dout, panel_buf_.p);
            }
        } else {
            if (cfg.dur_norm_first)
                for (int t = 0; t < n; ++t) kernels::layernorm_row(d1 + (size_t)t * D, durn1_.w.data(), durn1_.b.data(), D, cfg.ln_eps, d1 + (size_t)t * D);
            kernels::gelu_inplace(d1, n * D);
            if (!cfg.dur_norm_first)
                for (int t = 0; t < n; ++t) kernels::layernorm_row(d1 + (size_t)t * D, durn1_.w.data(), durn1_.b.data(), D, cfg.ln_eps, d1 + (size_t)t * D);
            run_conv3(dur2_, d1, n, tmp, d2);
            if (cfg.dur_norm_first && has_durn2_)
                for (int t = 0; t < n; ++t) kernels::layernorm_row(d2 + (size_t)t * D, durn2_.w.data(), durn2_.b.data(), D, cfg.ln_eps, d2 + (size_t)t * D);
            kernels::gelu_inplace(d2, n * D);
            if (!cfg.dur_norm_first && has_durn2_)
                for (int t = 0; t < n; ++t) kernels::layernorm_row(d2 + (size_t)t * D, durn2_.w.data(), durn2_.b.data(), D, cfg.ln_eps, d2 + (size_t)t * D);
            apply_linear(dur_out_, d2, n, dout, panel_buf_.p);
        }

        for (int i = 0; i < n; ++i) {
            out_dur_log[i] = dout[i * 2];
            out_pause_logit[i] = dout[i * 2 + 1];
        }
        return true;
    }

    // Run decoder: exp_hidden[T*C], frame_feat[T*3], vowel_mask[T], pitch_range
    // -> h_coeffs[T*hw], n_coeffs[T*nw], f0_hz[T], optional voiced_f[T]
    bool decode(const float* exp_hidden, const float* frame_feat, const float* vowel_mask,
                int T, float pitch_range,
                float* out_h, float* out_n, float* out_f0, float* out_voiced_f = nullptr,
                int n_threads = 1, const std::atomic<bool>* cancel = nullptr) {
        if (!loaded_ || !exp_hidden || !frame_feat || !vowel_mask || T <= 0 || T > MAX_FRAMES) return false;
        const int C = cfg.channels;
        const bool has_dv = !dec_voice_.empty();

        dec_x_.resize((size_t)T * C);
        dec_pos_.resize((size_t)T * C);
        dec_pr_.resize((size_t)T * 3);

        ensure_panel_buf();
        apply_linear(frame_pos_, frame_feat, T, dec_pos_.data(), panel_buf_.p);
        for (int t = 0; t < T; ++t) {
            float* xd = dec_x_.data() + (size_t)t * C;
            const float* eh = exp_hidden + (size_t)t * C;
            const float* fp = dec_pos_.data() + (size_t)t * C;
            if (has_dv) {
                for (int c = 0; c < C; ++c) xd[c] = eh[c] + fp[c] + dec_voice_[c];
            } else {
                for (int c = 0; c < C; ++c) xd[c] = eh[c] + fp[c];
            }
        }

        if (!run_stack(pros_stack_, dec_x_.data(), T, n_threads, cancel)) return false;
        apply_linear(pros_head_, dec_x_.data(), T, dec_pr_.data(), panel_buf_.p);

        if (post_.active()) {
            if (!post_.run_cond(dec_pr_.data(), vowel_mask, frame_feat, pitch_range, T, dec_pr_.data())) return false;
        } else if (!builtin_prosody(vowel_mask, T, pitch_range, out_f0, out_voiced_f)) return false;

        apply_linear(pros_proj_, dec_pr_.data(), T, dec_pos_.data(), panel_buf_.p);
        for (size_t i = 0; i < (size_t)T * C; ++i) dec_x_[i] += dec_pos_[i];

        if (!run_stack(aco_stack_, dec_x_.data(), T, n_threads, cancel)) return false;

        apply_linear(harm_, dec_x_.data(), T, out_h, panel_buf_.p);
        apply_linear(noise_, dec_x_.data(), T, out_n, panel_buf_.p);

        if (post_.active()) {
            if (out_voiced_f && !post_.has_voiced()) std::fill(out_voiced_f, out_voiced_f + T, 1.0f);
            if (!post_.run_out(out_h, out_n, cfg.hw, cfg.nw, T, out_f0, out_voiced_f)) return false;
            for (int t = 0; t < T; ++t) if (!std::isfinite(out_f0[t])) return false;
            return true;
        }

        // Exact lossless min-phase fold (matching sakhiya-laya-en ONNX graph)
        if (cfg.min_phase_folded && cfg.cep_anti > 0) {
            const int cc = cfg.cep_causal, ca = cfg.cep_anti, hw = cfg.hw;
            for (int t = 0; t < T; ++t) {
                float* row = out_h + (size_t)t * hw;
                for (int a = 0; a < ca; ++a) {
                    row[1 + a] += row[cc + a];
                    row[cc + a] = 0.0f;
                }
            }
        }
        return true;
    }

    // SIMD port of docs/laya_sf.js LayaSF.synthesize()
    void vocode(const float* h_coeffs, const float* n_coeffs, const float* f0_hz,
                int frames, int lead_frames, int trail_frames, uint32_t seed,
                const float* vowel_mask, const float* mvf_hz, const uint8_t* hiss_mask,
                std::vector<float>& out_wav, int n_threads = 1) {
        const int sr = cfg.sample_rate;
        const int hop = cfg.hop;
        const int synth_fft = cfg.synth_fft, synth_hop = cfg.synth_hop;
        const int noise_fft = cfg.noise_fft, noise_hop = cfg.noise_hop;
        const float limit = cfg.harmonic_limit;
        const float pn_depth = cfg.phase_noise;
        const int samples = frames * hop;

        out_wav.assign(samples, 0.0f);
        if (frames <= 0 || samples <= 0) return;

        const bool use_split = (mvf_hz != nullptr && cfg.split_band != 0);
        const bool need_theta = (cfg.breath_depth > 0.0f && cfg.breath_kappa > 0.0f);
        const bool need_js = (cfg.jitter > 0.0f || cfg.shimmer > 0.0f);

        JSGaussianRNG js_rng, nz_rng, band_rng, pn_rng;
        if (need_js) js_rng.seed(seed + 7919u);
        nz_rng.seed(seed + 17u);

        using namespace kernels;
        voc_pulses_.resize((size_t)samples + VW);
        voc_cyc_.resize(need_theta ? samples : 0);
        voc_noise_.resize(samples);

        // Pulse train (exact match to docs/laya_sf.js pulseTrain)
        {
            constexpr int PHASE_STEPS = 1 << 24;
            int cycle_int = 0;
            const double inv_sr = 1.0 / (double)sr;
            const double inv_hop = 1.0 / (double)hop;
            const float max_lim_sr = limit * (float)sr;
            auto clamp_f0 = [&](float v) {
                if (v < cfg.f0_min) v = cfg.f0_min;
                if (cfg.f0_max > 0.0f && v > cfg.f0_max) v = cfg.f0_max;
                return v < 1.0f ? 1.0f : v;
            };
            voc_frac_.resize((size_t)hop + VW, 0.0f);
            voc_freq_.resize((size_t)hop + VW, 1.0f);
            // Without split band a voice may stop its harmonics lower in consonants than in vowels.
            const bool dual = cfg.dual_limit && !use_split && vowel_mask;
            const float open_lim = std::min(max_lim_sr, cfg.open_limit), cons_lim = std::min(max_lim_sr, cfg.consonant_limit);
            auto limit_at = [&](int f) { return cons_lim + (open_lim - cons_lim) * clampf(vowel_mask[f], 0.0f, 1.0f); };
            voc_lim_.assign((size_t)hop + VW, max_lim_sr);
            float* fr = voc_frac_.data();
            float* fq = voc_freq_.data();
            for (int f = 0; f < frames; ++f) {
                float f0_here = clamp_f0(f0_hz[f]);
                float f0_next = clamp_f0(f + 1 < frames ? f0_hz[f + 1] : f0_hz[f]);
                if (cfg.jitter > 0.0f) f0_here = clamp_f0(f0_here * (1.0f + cfg.jitter * js_rng.next()));
                float amp = (cfg.shimmer > 0.0f) ? std::max(0.2f, 1.0f + cfg.shimmer * js_rng.next()) : 1.0f;
                double ratio = std::pow((double)f0_next / (double)f0_here, inv_hop);
                double freq = (double)f0_here;
                double within = 0.0;
                const int base = f * hop;
                const double start_frac = (double)cycle_int / (double)PHASE_STEPS;
                for (int s = 0; s < hop; ++s) {
                    within += freq * inv_sr;
                    double cyc = within + start_frac;
                    fr[s] = (float)(cyc - std::floor(cyc));
                    fq[s] = (float)freq;
                    freq *= ratio;
                }
                if (dual) {
                    const float here = limit_at(f), step = (limit_at(f + 1 < frames ? f + 1 : f) - here) * (float)inv_hop;
                    for (int s = 0; s < hop; ++s) voc_lim_[s] = here + step * (float)s;
                }
                if (need_theta) std::memcpy(voc_cyc_.data() + base, fr, (size_t)hop * sizeof(float));
                // Band-limited pulse: Dirichlet kernel of `whole` harmonics plus the fractional top one.
                for (int s = 0; s < hop; s += VW) {
                    vf fc = vf_load(fr + s), unused, sn, cn, denom;
                    vf harm = vf_max(vf_set1(1.0f), vf_div(vf_load(voc_lim_.data() + s), vf_load(fq + s)));
                    vf whole = vi_to_f(vf_trunc_i(harm));
                    vf_sincos_cyc(vf_mul(vf_set1(0.5f), fc), denom, unused);
                    denom = vf_add(denom, denom);
                    vf_sincos_cyc(vf_mul(vf_add(whole, vf_set1(0.5f)), fc), sn, unused);
                    vf_sincos_cyc(vf_mul(vf_add(whole, vf_set1(1.0f)), fc), unused, cn);
                    vf core = vf_sel(vf_lt(vf_abs(denom), vf_set1(1e-5f)), whole, vf_sub(vf_div(sn, denom), vf_set1(0.5f)));
                    vf val = vf_madd(vf_sub(harm, whole), cn, core);
                    vf_store(voc_pulses_.data() + base + s, vf_mul(vf_mul(val, vf_sqrt(vf_div(vf_set1(2.0f), harm))), vf_set1(amp)));
                }
                double frac = within - std::floor(within);
                cycle_int = (cycle_int + (int)std::llround(frac * (double)PHASE_STEPS)) % PHASE_STEPS;
            }
        }

        // Hiss replacement for non-split-band voices (exact match to docs/laya_sf.js lines 654-661)
        if (hiss_mask && !use_split) {
            JSGaussianRNG h_rng;
            h_rng.seed(seed + 31337u);
            float h_scale = std::sqrt(0.5f / limit);
            for (int hf = 1; hf + 1 < frames; ++hf) {
                if (hiss_mask[hf - 1] && hiss_mask[hf] && hiss_mask[hf + 1]) {
                    int hs = hf * hop, he = hs + hop;
                    for (int i = hs; i < he; ++i) voc_pulses_[i] = h_rng.next() * h_scale;
                }
            }
        }

        // Noise excitation + utterance-level breath gate (exact match to docs/laya_sf.js lines 662-687)
        for (int i = 0; i < samples; ++i) voc_noise_[i] = nz_rng.next();
        if (cfg.breath_depth > 0.0f) {
            if (need_theta) {
                voc_gate_.resize(samples);
                double g_sq = 0.0;
                int gi = 0;
                for (; gi + VW <= samples; gi += VW) {
                    // exp(kappa * (cos(theta + pi/2) - 1)), cos(theta + pi/2) = -sin(theta)
                    vf sn, cn;
                    vf_sincos_cyc(vf_load(voc_cyc_.data() + gi), sn, cn);
                    vf_store(voc_gate_.data() + gi, vf_exp(vf_mul(vf_set1(-cfg.breath_kappa), vf_add(sn, vf_set1(1.0f)))));
                }
                for (; gi < samples; ++gi) voc_gate_[gi] = std::exp(-cfg.breath_kappa * ((float)std::sin(2.0 * SL_PI * voc_cyc_[gi]) + 1.0f));
                for (int i = 0; i < samples; ++i) g_sq += (double)voc_gate_[i] * (double)voc_gate_[i];
                double g_rms = std::sqrt(g_sq / (double)std::max(1, samples));
                if (g_rms < 1e-6) g_rms = 1e-6;
                float inv_g = (float)(1.0 / g_rms);
                float b_keep = 1.0f - cfg.breath_depth;
                for (int i = 0; i < samples; ++i) {
                    voc_noise_[i] *= b_keep + cfg.breath_depth * (voc_gate_[i] * inv_g);
                }
            } else {
                float b_mod = 1.0f - 0.5f * cfg.breath_depth;
                for (int i = 0; i < samples; ++i) {
                    voc_noise_[i] *= b_mod + 0.5f * cfg.breath_depth * (1.0f + std::tanh(voc_pulses_[i]));
                }
            }
        }

        // The harmonic and noise branches share nothing but the finished excitation, so they can run side by side.
        auto harmonic_branch = [&] {
        const float* mixed_src = voc_pulses_.data();
        if (use_split) {
            band_rng.seed(seed + 31337u);
            float b_scale = std::sqrt(0.5f / limit);
            voc_bnoise_.resize(samples);
            for (int i = 0; i < samples; ++i) voc_bnoise_[i] = band_rng.next() * b_scale;
            mix_split_band(voc_pulses_.data(), voc_bnoise_.data(), mvf_hz, frames, samples, synth_fft, synth_hop, sr, voc_mixed_, scratch_h_);
            mixed_src = voc_mixed_.data();
        }

        if (pn_depth > 0.0f) pn_rng.seed(seed + 104729u);

        filter_branch(mixed_src, samples, frames, (hop / synth_hop) * frames + 3, rfft_h_, synth_fft, synth_hop, true, h_coeffs, f0_hz, pn_depth, pn_depth > 0.0f ? &pn_rng : nullptr, voc_hout_, scratch_h_);
        };
        auto noise_branch = [&] {
            filter_branch(voc_noise_.data(), samples, frames, (hop / noise_hop) * frames + 3, rfft_n_, noise_fft, noise_hop, false, n_coeffs, f0_hz, 0.0f, nullptr, voc_nout_, scratch_n_);
        };
        // Reuse whatever pool the decoder already has; never spin one up just for this.
        ThreadPool& pool = (n_threads > 1 && frames >= 48 && pool_) ? *pool_ : serial_;
        pool.run(2, [&](int i, int) { if (i == 0) harmonic_branch(); else noise_branch(); });

        if (cfg.noise_scale != 1.0f) {
            for (int i = 0; i < samples; ++i) voc_nout_[i] *= cfg.noise_scale;
        }

        if (vowel_mask && cfg.has_noise_cap_db && frames > 0) {
            float cap_lin = std::pow(10.0f, cfg.noise_cap_db / 10.0f);
            voc_cap_.resize(frames);
            for (int f = 0; f < frames; ++f) {
                if (vowel_mask[f] > 0.5f) {
                    double hp = 0.0, np = 0.0;
                    int b0 = f * hop;
                    for (int s = 0; s < hop; ++s) {
                        double hv = voc_hout_[b0 + s], nv = voc_nout_[b0 + s];
                        hp += hv * hv; np += nv * nv;
                    }
                    double ratio = (hp * (double)cap_lin) / std::max(np, 1e-20 * (double)hop);
                    voc_cap_[f] = (ratio < 1.0) ? (float)std::sqrt(ratio) : 1.0f;
                } else {
                    voc_cap_[f] = 1.0f;
                }
            }
            float inv_hop = 1.0f / (float)hop;
            int last_f = frames - 1;
            for (int si = 0; si < samples; ++si) {
                float pos = ((float)si + 0.5f) * inv_hop - 0.5f;
                pos = kernels::clampf(pos, 0.0f, (float)last_f);
                int fi0 = (int)pos;
                int fi1 = fi0 < last_f ? fi0 + 1 : last_f;
                float fr = pos - (float)fi0;
                voc_nout_[si] *= (1.0f - fr) * voc_cap_[fi0] + fr * voc_cap_[fi1];
            }
        }

        for (int i = 0; i < samples; ++i) out_wav[i] = voc_hout_[i] + voc_nout_[i];

        // Edge fade (exact match to docs/laya_sf.js applyEdgeFade)
        {
            double q_lead = (double)lead_frames * hop / 4.0;
            double q_trail = (double)trail_frames * hop / 4.0;
            double end = (double)frames * hop;
            int lead_end = q_lead > 0.0 ? std::min(samples, (int)std::ceil(q_lead + std::max(1.0, q_lead))) : 0;
            int trail_start = q_trail > 0.0 ? std::max(0, (int)std::floor(end - q_trail - std::max(1.0, q_trail))) : std::max(0, (int)std::floor(end));
            for (int i = 0; i < lead_end; ++i) {
                double up = std::max(0.0, std::min(1.0, (i - q_lead) / std::max(1.0, q_lead)));
                double dn = q_trail > 0.0 ? std::max(0.0, std::min(1.0, (end - q_trail - i) / std::max(1.0, q_trail))) : (end - i > 0.0 ? 1.0 : 0.0);
                out_wav[i] *= (float)((0.5 - 0.5 * std::cos(SL_PI * up)) * (0.5 - 0.5 * std::cos(SL_PI * dn)));
            }
            for (int j = std::max(lead_end, trail_start); j < samples; ++j) {
                double dn2 = q_trail > 0.0 ? std::max(0.0, std::min(1.0, (end - q_trail - j) / std::max(1.0, q_trail))) : (end - j > 0.0 ? 1.0 : 0.0);
                out_wav[j] *= (float)(0.5 - 0.5 * std::cos(SL_PI * dn2));
            }
        }

        // Peak clamp at 0.90 (exact match to docs/laya_sf.js lines 742-747)
        float pk = 1e-6f;
        for (int i = 0; i < samples; ++i) { float a = std::fabs(out_wav[i]); if (a > pk) pk = a; }
        if (pk > 0.90f) {
            float sc = 0.90f / pk;
            for (int i = 0; i < samples; ++i) out_wav[i] *= sc;
        }
    }

    // In-place nonlinear tanh pre-comma pitch-spike tamer (+4..+8 st -> gentle +0.6..+1.6 st lift)
    void tame_pre_comma_f0(const int32_t* tokens, const int32_t* durations, int n_tokens, float* f0, int T) const {
        if (cfg.comma_id < 0 || !tokens || !durations || !f0 || n_tokens <= 2 || T <= 0) return;
        auto is_mask = [](const std::vector<uint8_t>& m, int id) { return id >= 0 && id < (int)m.size() && m[id] != 0; };
        std::vector<int> tok_start((size_t)n_tokens + 1, 0);
        for (int i = 0; i < n_tokens; ++i) tok_start[i + 1] = tok_start[i] + durations[i];
        const float f0_lo = std::max(1.0f, cfg.f0_min);
        const float max_up = 0.085f;
        const float max_dn = 0.12f;
        for (int ci = 1; ci < n_tokens - 1; ++ci) {
            if (tokens[ci] != cfg.comma_id) continue;
            int vi = ci - 1, steps = 0;
            while (vi > 0 && steps < 5 && !is_mask(cfg.vowel_mask, tokens[vi])) {
                if (!is_mask(cfg.phone_mask, tokens[vi])) { vi = -1; break; }
                --vi;
                ++steps;
            }
            if (vi <= 0 || !is_mask(cfg.vowel_mask, tokens[vi])) continue;
            const int syl_start = tok_start[vi];
            const int syl_end = tok_start[ci];
            const int comma_end = std::min(T, tok_start[ci + 1]);
            if (syl_start >= syl_end || syl_start >= T) continue;
            const float ref = std::log(std::max(f0_lo, f0[syl_start]));
            for (int t = syl_start; t < comma_end; ++t) {
                const float w = (t >= syl_end && comma_end > syl_end)
                    ? 1.0f - (float)(t - syl_end) / (float)(comma_end - syl_end)
                    : 1.0f;
                const float d_lf = std::log(std::max(f0_lo, f0[t])) - ref;
                float d_new = 0.0f;
                if (d_lf > 0.0f) d_new = max_up * std::tanh(d_lf / (max_up * 2.2f));
                else if (d_lf < 0.0f) d_new = -max_dn * std::tanh((-d_lf) / (max_dn * 2.0f));
                float val = std::exp(ref + (1.0f - w) * d_lf + w * d_new);
                if (val < f0_lo) val = f0_lo;
                if (cfg.f0_max > 0.0f && val > cfg.f0_max) val = cfg.f0_max;
                f0[t] = val;
            }
        }
    }

    // Full end-to-end chunk synthesis (exact match to docs/tts.js _sayLaya chunk loop)
    bool synthesize_chunk(const int32_t* tokens, const int32_t* stress, int n_tokens,
                          float speed, float pause_scale, float pitch_range, uint32_t seed,
                          int hid_from, int hid_to, int hid_least,
                          ChunkResult& res, int n_threads = 1) {
        if (!loaded_ || !tokens || n_tokens <= 0 || n_tokens > 4096) return false;
        if (!std::isfinite(speed) || !std::isfinite(pause_scale) || !std::isfinite(pitch_range)) return false;
        speed = kernels::clampf(speed, 0.25f, 4.0f);
        pause_scale = kernels::clampf(pause_scale, 0.1f, 100.0f);
        const int C = cfg.channels;

        std::vector<float> hid((size_t)n_tokens * C), dur_log(n_tokens), pause_logit(n_tokens);
        if (!encode(tokens, stress, n_tokens, hid.data(), dur_log.data(), pause_logit.data(), n_threads)) return false;

        res.durations.assign(n_tokens, 0);
        const float max_log = std::log1p(400.0f);
        const int comma_base = std::max(cfg.comma_min_frames, 14);
        const int comma_min = std::max(1, (int)std::floor((double)comma_base * pause_scale + 0.5));
        int T = 0;
        auto is_mask = [](const std::vector<uint8_t>& m, int id) { return id >= 0 && id < (int)m.size() && m[id] != 0; };

        for (int i = 0; i < n_tokens; ++i) {
            int id = tokens[i];
            float cl = kernels::clampf(dur_log[i], 0.0f, max_log);
            int fr = std::max(1, (int)std::floor(std::expm1((double)cl) / (double)speed + 0.5));
            bool present = is_mask(cfg.phone_mask, id) || is_mask(cfg.edge_mask, id) || (pause_logit[i] > 0.0f);
            if (!present) fr = 0;
            if (cfg.comma_id >= 0 && id == cfg.comma_id && i > 0 && i < n_tokens - 2) {
                if (fr < comma_min) fr = comma_min;
            }
            res.durations[i] = fr;
            T += fr;
        }

        // A word-ending छ was recorded about 14% longer than other word endings, and it is in most Nepali sentences
        if (hid_from < 0 && cfg.chha_id >= 0 && cfg.schwa_id >= 0) {
            for (int i = 0; i + 1 < n_tokens; ++i) {
                if (tokens[i] != cfg.chha_id || tokens[i + 1] != cfg.schwa_id) continue;
                if (i + 2 < n_tokens && is_mask(cfg.phone_mask, tokens[i + 2])) continue;
                for (int k = i; k <= i + 1; ++k) {
                    const int nd = std::max(1, (int)std::floor((double)res.durations[k] * 0.86 + 0.5));
                    T += nd - res.durations[k];
                    res.durations[k] = nd;
                }
            }
        }

        // Hidden-carrier vowel hold for single letters / short words (caller supplies target minimum frame count)
        if (hid_least > 0 && hid_from >= 0 && hid_to > hid_from && hid_to <= n_tokens) {
            int least = std::min(std::max(14, hid_least), 1 << 20);
            int all = 0, vowels = 0;
            for (int i = hid_from; i < hid_to; ++i) {
                all += res.durations[i];
                if (is_mask(cfg.vowel_mask, tokens[i])) vowels += res.durations[i];
            }
            double by = vowels > 0 ? std::min(3.0, (double)(vowels + std::max(0, least - all)) / (double)vowels) : 1.0;
            for (int i = hid_from; i < hid_to; ++i) {
                if (is_mask(cfg.vowel_mask, tokens[i])) {
                    int nd = (int)std::floor((double)res.durations[i] * by + 0.5);
                    T += nd - res.durations[i];
                    res.durations[i] = nd;
                }
            }
        }

        res.sample_rate = cfg.sample_rate;
        res.total_frames = T;
        if (T <= 0) {
            res.wav.clear();
            res.hiss.clear();
            return true;
        }

        if (T > MAX_FRAMES) return false;  // before allocating T-sized buffers

        std::vector<float> exp_h((size_t)T * C), ff((size_t)T * 3), vm(T, 0.0f);
        std::vector<uint8_t> frame_kind(cfg.split_band ? T : 0, 0);
        res.hiss.assign(T, 0);

        int pos = 0;
        for (int i = 0; i < n_tokens; ++i) {
            int d = res.durations[i];
            if (d <= 0) continue;
            int id = tokens[i];
            float logd = std::log1p((float)d) / 4.0f;
            float is_v = is_mask(cfg.vowel_mask, id) ? 1.0f : 0.0f;
            uint8_t is_h = is_mask(cfg.hiss_mask, id) ? 1 : 0;
            uint8_t kind = (cfg.split_band && id >= 0 && id < (int)cfg.sound_kinds.size()) ? (uint8_t)cfg.sound_kinds[id] : 0;
            const float* src = hid.data() + (size_t)i * C;
            for (int o = 0; o < d; ++o, ++pos) {
                float rel = ((float)o + 0.5f) / (float)d;
                std::memcpy(exp_h.data() + (size_t)pos * C, src, (size_t)C * sizeof(float));
                ff[pos * 3] = rel;
                ff[pos * 3 + 1] = 1.0f - rel;
                ff[pos * 3 + 2] = logd;
                vm[pos] = is_v;
                res.hiss[pos] = is_h;
                if (cfg.split_band) frame_kind[pos] = kind;
            }
        }

        std::vector<float> h_c((size_t)T * cfg.hw), n_c((size_t)T * cfg.nw), f0(T), vf(cfg.split_band ? T : 0, 1.0f);
        if (!decode(exp_h.data(), ff.data(), vm.data(), T, pitch_range, h_c.data(), n_c.data(), f0.data(), cfg.split_band ? vf.data() : nullptr, n_threads))
            return false;

        return vocode_from_tensors(tokens, n_tokens, res.durations.data(),
                                   h_c.data(), n_c.data(), f0.data(),
                                   cfg.split_band ? vf.data() : nullptr,
                                   seed, res.wav, &res.hiss, n_threads);
    }

    // Run post-decode pitch taming, split-band MVF, and native vocoder on externally supplied decoder tensors
    bool vocode_from_tensors(const int32_t* tokens, int n_tokens,
                             const int32_t* durations,
                             const float* h_c, const float* n_c,
                             const float* f0_in, const float* vf_in,
                             uint32_t seed, std::vector<float>& out_wav,
                             std::vector<uint8_t>* out_hiss = nullptr,
                             int n_threads = 1) {
        if (!loaded_ || !tokens || !durations || n_tokens <= 0 || n_tokens > 4096) return false;
        auto is_mask = [](const std::vector<uint8_t>& m, int id) { return id >= 0 && id < (int)m.size() && m[id] != 0; };
        int T = 0;
        for (int i = 0; i < n_tokens; ++i) {
            if (durations[i] < 0) return false;
            T += durations[i];
        }
        if (T <= 0) {
            out_wav.clear();
            if (out_hiss) out_hiss->clear();
            return true;
        }
        if (T > MAX_FRAMES || !h_c || !n_c || !f0_in) return false;

        std::vector<float> vm(T, 0.0f);
        std::vector<uint8_t> hiss(T, 0);
        std::vector<uint8_t> frame_kind(cfg.split_band ? T : 0, 0);
        int pos = 0;
        for (int i = 0; i < n_tokens; ++i) {
            int d = durations[i];
            if (d <= 0) continue;
            int id = tokens[i];
            float is_v = is_mask(cfg.vowel_mask, id) ? 1.0f : 0.0f;
            uint8_t is_h = is_mask(cfg.hiss_mask, id) ? 1 : 0;
            uint8_t kind = (cfg.split_band && id >= 0 && id < (int)cfg.sound_kinds.size()) ? (uint8_t)cfg.sound_kinds[id] : 0;
            for (int o = 0; o < d; ++o, ++pos) {
                vm[pos] = is_v;
                hiss[pos] = is_h;
                if (cfg.split_band) frame_kind[pos] = kind;
            }
        }

        std::vector<float> f0(f0_in, f0_in + T);
        tame_pre_comma_f0(tokens, durations, n_tokens, f0.data(), T);

        std::vector<float> mvf;
        if (cfg.split_band) {
            mvf.resize(T);
            for (int t = 0; t < T; ++t) {
                uint8_t k = frame_kind[t];
                if (k == 0 || k == 3) mvf[t] = 0.0f;
                else if (k == 1 || k == 2 || k == 4) {
                    const bool voiced = (cfg.has_voiced_f && vf_in != nullptr) ? vf_in[t] > 0.5f : true;
                    mvf[t] = !voiced ? 0.0f : k == 1 ? cfg.open_limit : cfg.consonant_limit;
                }
                else mvf[t] = 12000.0f;
            }
            // A vowel that ends a word turns breathy in real speech, so its buzz closes over the last frames
            const float top = std::min(cfg.open_limit, 7800.0f), closed = 2000.0f;
            const int ending = 8;
            for (int i = 0, end = 0; i < n_tokens; ++i) {
                end += durations[i];
                if (!is_mask(cfg.vowel_mask, tokens[i]) || (i + 1 < n_tokens && is_mask(cfg.phone_mask, tokens[i + 1]))) continue;
                for (int left = std::min(ending, durations[i]); left >= 1; --left) {
                    const float band = top + (closed - top) * (1.0f - (float)(left - 1) / (float)ending);
                    mvf[end - left] = std::min(mvf[end - left], band);
                }
            }
        }

        int lead = is_mask(cfg.edge_mask, tokens[0]) ? durations[0] : 0;
        int trail = is_mask(cfg.edge_mask, tokens[n_tokens - 1]) ? durations[n_tokens - 1] : 0;

        if (out_hiss) *out_hiss = hiss;
        vocode(h_c, n_c, f0.data(), T, lead, trail, seed, vm.data(),
               cfg.split_band ? mvf.data() : nullptr, hiss.data(), out_wav, n_threads);
        return true;
    }

private:
    // Prosody rules of the first Laya exports: dec_pr_ (pitch, voicing, energy) -> conditioning, f0, voiced
    bool builtin_prosody(const float* vowel_mask, int T, float pitch_range, float* out_f0, float* out_voiced_f) {
        // Exact post-prosody matching ONNX graph
        dec_pitch_tmp_.resize(T);
        dec_pitch_sm_.resize(T);
        double v_sum = 0.0, v_cnt = 0.0;
        for (int t = 0; t < T; ++t) {
            float p = dec_pr_[t * 3];
            float v = dec_pr_[t * 3 + 1];
            if (vowel_mask[t] > 0.5f && v < 2.0f) v = 2.0f;
            float vf = (v > 0.0f) ? 1.0f : 0.0f;
            dec_pr_[t * 3 + 1] = vf;
            if (out_voiced_f) out_voiced_f[t] = vf;
            v_sum += (double)p * (double)vf;
            v_cnt += (double)vf;
            dec_pitch_tmp_[t] = p;
        }
        float v_mean = (float)(v_sum / std::max(1.0, v_cnt));

        if (cfg.pitch_octave_clamp) {
            const float lim = std::log(2.0f);
            for (int t = 0; t < T; ++t) {
                float d = kernels::clampf(dec_pitch_tmp_[t] - v_mean, -lim, lim);
                dec_pitch_tmp_[t] = v_mean + d;
            }
        }

        if (cfg.pitch_smooth_tri) {
            for (int t = 0; t < T; ++t) {
                auto at = [&](int i) { return dec_pitch_tmp_[i < 0 ? 0 : (i >= T ? T - 1 : i)]; };
                dec_pitch_sm_[t] = (at(t - 2) + 2.0f * at(t - 1) + 3.0f * at(t) + 2.0f * at(t + 1) + at(t + 2)) / 9.0f;
            }
        } else {
            std::memcpy(dec_pitch_sm_.data(), dec_pitch_tmp_.data(), (size_t)T * sizeof(float));
        }

        for (int t = 0; t < T; ++t) {
            float p_scaled = v_mean + (dec_pitch_sm_[t] - v_mean) * pitch_range;
            float p_clamped = kernels::clampf(p_scaled, cfg.pitch_clamp_lo, cfg.pitch_clamp_hi);
            dec_pr_[t * 3] = p_clamped;
            dec_pr_[t * 3 + 2] = kernels::clampf(dec_pr_[t * 3 + 2], -4.5f, 3.0f);
            float p_for_f0 = cfg.f0_uses_clamped_pitch ? p_clamped : p_scaled;
            out_f0[t] = kernels::clampf(std::exp(p_for_f0) * cfg.pitch_reference_hz, cfg.f0_min, cfg.f0_max);
            if (!std::isfinite(out_f0[t])) return false;  // non-finite weights or pitch_range
        }
        return true;
    }

    bool loaded_ = false;
    std::vector<float> tokens_, stress_, enc_voice_, dec_voice_;
    StackLayer enc_stack_, pros_stack_, aco_stack_;
    LinearLayer dur1_, dur2_, dur_out_;
    NormLayer durn1_, durn2_;
    bool has_durn2_ = false;
    LinearLayer frame_pos_, pros_head_, pros_proj_, harm_, noise_;
    LayaPost post_;

    ThreadPool serial_{1};
    std::unique_ptr<ThreadPool> pool_;

    // Reusable scratch buffers
    AlignedBuf work_, panel_buf_;
    std::vector<float> dec_x_, dec_pos_, dec_pr_, dec_pitch_tmp_, dec_pitch_sm_;
    std::vector<float> rope_cos_, rope_sin_;

    // Vocoder tables & reusable buffers
    struct FilterScratch { AlignedBuf buf, src, out; };
    FilterScratch scratch_h_, scratch_n_;
    std::vector<float> lift_h_, anti_h_, lift_n_;
    kernels::RFFTPlan rfft_h_, rfft_n_;
    std::vector<float> voc_pulses_, voc_cyc_, voc_frac_, voc_lim_, voc_freq_, voc_noise_, voc_gate_, voc_bnoise_, voc_mixed_;
    std::vector<float> voc_hout_, voc_nout_, voc_cap_;

    // Workers persist between calls; the pool is rebuilt only when the thread count changes.
    ThreadPool& pool_for(int threads) {
        if (threads <= 1) return serial_;
        if (!pool_ || pool_->size() != threads) pool_.reset(new ThreadPool(threads));
        return *pool_;
    }

    void ensure_panel_buf() {
        panel_buf_.ensure((size_t)kernels::SL_KC * SL_PANEL);
    }

    static inline void apply_linear(const LinearLayer& l, const float* x, int rows, float* y, float* panel_scratch) {
        if (!l.is_i8) {
            kernels::gemm_packed_f32(x, l.in, l.w_packed.data(), l.b.data(), l.in, l.out, y, l.out, rows);
            return;
        }
        const int8_t* qp = l.q.data();
        const float* by_row = l.by_row.empty() ? nullptr : l.by_row.data();
        const float* by_col = l.by_col.empty() ? nullptr : l.by_col.data();
        using namespace kernels;
        alignas(64) float part[SL_MAX_TILE * SL_PANEL];
        for (int r0 = 0; r0 < rows; r0 += SL_MAX_TILE) {
            const int nr = std::min(SL_MAX_TILE, rows - r0);
            for (int c = 0; c < l.out; c += SL_PANEL) {
                for (int k = 0; k < l.in; k += SL_KC) {
                    const int kc = std::min(SL_KC, l.in - k);
                    expand_panel_i8(qp + (size_t)c * l.in + (size_t)k * SL_PANEL, by_row ? by_row + k : nullptr, by_col ? by_col + c : nullptr, kc, panel_scratch);
                    gemm_panel(x + (size_t)r0 * l.in + k, l.in, panel_scratch, kc, part, k == 0, k + kc == l.in,
                               l.b.data() + c, std::min(SL_PANEL, l.out - c), y + (size_t)r0 * l.out + c, l.out, nr);
                }
            }
        }
    }

    static inline void run_conv3(const LinearLayer& l, const float* x, int T, float* tmp, float* y) {
        int ch = l.in / 3;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 3; ++k) {
                float* d = tmp + (size_t)t * l.in + k * ch;
                int s = t + k - 1;
                if (s < 0 || s >= T) std::memset(d, 0, (size_t)ch * sizeof(float));
                else std::memcpy(d, x + (size_t)s * ch, (size_t)ch * sizeof(float));
            }
        }
        kernels::gemm_packed_f32(tmp, l.in, l.w_packed.data(), l.b.data(), l.in, l.out, y, l.out, T);
    }

    static inline size_t packed_size(int in, int out) {
        return (size_t)in * (((out + SL_PANEL - 1) / SL_PANEL) * SL_PANEL);
    }

    bool run_stack(const StackLayer& s, float* x, int T, int n_threads, const std::atomic<bool>* cancel = nullptr) {
        if (cancel && cancel->load(std::memory_order_relaxed)) return false;
        const int ch = s.ch;
        const bool is_tr = !s.blocks.empty() && s.blocks[0].is_transformer;
        int max_ff = 0;
        for (const auto& b : s.blocks) max_ff = std::max(max_ff, b.up.out);

        // Waking a worker costs about as much as 2M MACs: small models run faster on one thread.
        double block_mac = 0.0;
        for (const auto& b : s.blocks) block_mac = std::max(block_mac, (double)T * ch * (2.0 * b.up.out + (is_tr ? 4.0 * ch + 2.0 * T : 0.0)));
        int threads = 1;
        if (SL_THREADS && n_threads > 1 && T >= 48)
            threads = std::min({n_threads, (T + 23) / 24, 1 + (int)(block_mac / 2.5e6)});
        ensure_panel_buf();

        // Thread-local panel + tile scratch
        // Bigger tiles amortize weight expansion; small ones keep threads balanced on short inputs.
        const size_t tile = T >= 48 * 2 * threads ? 48 : 24;
        const int hd = is_tr ? (ch / cfg.n_heads) : 0;
        const size_t per_t_panel = (size_t)kernels::SL_KC * SL_PANEL;
        auto up16 = [](size_t v) { return (v + 15) & ~(size_t)15; };
        const size_t off_pbuf = up16(tile * (ch * 2 + hd + max_ff + (is_tr ? T : 0)));
        const size_t per_t_work = off_pbuf + up16(per_t_panel);

        const size_t kp = is_tr ? packed_size(hd, T) : 0;
        const size_t vp = is_tr ? packed_size(T, hd) : 0;
        size_t off_qkv = 0, off_k = 0, off_v = 0, off_own = 0;
        size_t cur = up16((size_t)T * ch);
        if (is_tr) {
            off_qkv = cur; cur += up16((size_t)T * ch * 3);
            off_k = cur; cur += up16(kp * cfg.n_heads);
            off_v = cur; cur += up16(vp * cfg.n_heads);
        }
        off_own = cur;
        cur += per_t_work * (size_t)threads;
        float* a = work_.ensure(cur);
        float* qkv = work_.p + off_qkv;
        float* k_buf = work_.p + off_k;
        float* v_buf = work_.p + off_v;

        // Precompute RoPE tables once per T
        if (is_tr) {
            int half = hd / 2;
            rope_cos_.resize((size_t)T * half);
            rope_sin_.resize((size_t)T * half);
            for (int i = 0; i < half; ++i) {
                double inv = 1.0 / std::pow(10000.0, 2.0 * i / hd);
                for (int t = 0; t < T; ++t) {
                    rope_cos_[(size_t)t * half + i] = (float)std::cos(t * inv);
                    rope_sin_[(size_t)t * half + i] = (float)std::sin(t * inv);
                }
            }
        }

        const float attn_scale = is_tr ? (1.0f / std::sqrt((float)hd)) : 0.0f;
        const int n_chunks = std::max(1, (T + (int)tile - 1) / (int)tile);
        ThreadPool& pool = pool_for(threads);

        for (const auto& blk : s.blocks) {
            if (cancel && cancel->load(std::memory_order_relaxed)) return false;
            if (!blk.is_transformer) {
                // ConvNeXt block: dw(x) -> LN -> pw1 -> SiLU -> pw2 -> +x
                pool.run(n_chunks, [&](int ci, int) {
                    int t0 = ci * (int)tile, t1 = std::min(T, t0 + (int)tile);
                    kernels::depthwise_conv1d(x, blk.dw.w_kch.data(), blk.dw.b.data(), T, ch, blk.dw.k, blk.dw.dil, t0, t1, a + (size_t)t0 * ch);
                });
                if (cancel && cancel->load(std::memory_order_relaxed)) return false;
                pool.run(n_chunks, [&](int ci, int tid) {
                    int t0 = ci * (int)tile, rows = std::min((int)tile, T - t0);
                    float* own = work_.p + off_own + (size_t)tid * per_t_work;
                    float* t1 = own;
                    float* t2 = t1 + tile * ch;
                    float* ff = t2 + tile * ch;
                    float* pbuf = own + off_pbuf;
                    for (int r = 0; r < rows; ++r)
                        kernels::layernorm_row(a + (size_t)(t0 + r) * ch, blk.norm2.w.data(), blk.norm2.b.data(), ch, cfg.ln_eps, t1 + (size_t)r * ch);
                    apply_linear(blk.up, t1, rows, ff, pbuf);
                    if (cfg.convnext_gelu) kernels::gelu_inplace(ff, rows * blk.up.out);
                    else kernels::silu_inplace(ff, rows * blk.up.out);
                    apply_linear(blk.down, ff, rows, t2, pbuf);
                    float* xr = x + (size_t)t0 * ch;
                    for (int i = 0; i < rows * ch; ++i) xr[i] += t2[i];
                });
            } else {
                // Transformer block: LN1 -> QKV + RoPE -> MHA -> out -> +x -> LN2 -> DW -> expand -> GELU -> project -> +x
                const int nh = cfg.n_heads, half = hd / 2;
                pool.run(n_chunks, [&](int ci, int tid) {
                    int t0 = ci * (int)tile, rows = std::min((int)tile, T - t0);
                    float* own = work_.p + off_own + (size_t)tid * per_t_work;
                    float* t1 = own;
                    float* pbuf = own + off_pbuf;
                    for (int r = 0; r < rows; ++r)
                        kernels::layernorm_row(x + (size_t)(t0 + r) * ch, blk.norm1.w.data(), blk.norm1.b.data(), ch, cfg.ln_eps, t1 + (size_t)r * ch);
                    apply_linear(blk.qkv, t1, rows, qkv + (size_t)t0 * ch * 3, pbuf);
                    for (int r = t0; r < t0 + rows; ++r) {
                        const float* cs = rope_cos_.data() + (size_t)r * half;
                        const float* sn = rope_sin_.data() + (size_t)r * half;
                        const float* qkv_r = qkv + (size_t)r * ch * 3;
                        for (int h = 0; h < nh; ++h) {
                            const float* ks = qkv_r + ch + h * hd;
                            const float* vs = ks + ch;
                            float* kd = k_buf + kp * h + (size_t)(r / SL_PANEL) * SL_PANEL * hd + (r % SL_PANEL);
                            float* vd = v_buf + vp * h;
                            for (int i = 0; i < hd; i += 2) {
                                kd[(size_t)i * SL_PANEL] = ks[i] * cs[i / 2] - ks[i + 1] * sn[i / 2];
                                kd[(size_t)(i + 1) * SL_PANEL] = ks[i] * sn[i / 2] + ks[i + 1] * cs[i / 2];
                            }
                            for (int i = 0; i < hd; i += SL_PANEL) {
                                int cols = std::min(SL_PANEL, hd - i);
                                std::memcpy(vd + (size_t)i * T + (size_t)r * SL_PANEL, vs + i, (size_t)cols * sizeof(float));
                            }
                        }
                    }
                });
                if (cancel && cancel->load(std::memory_order_relaxed)) return false;

                pool.run(n_chunks, [&](int ci, int tid) {
                    int t0 = ci * (int)tile, rows = std::min((int)tile, T - t0);
                    float* own = work_.p + off_own + (size_t)tid * per_t_work;
                    float* t1 = own;
                    float* t2 = t1 + tile * ch;
                    float* q = t2 + tile * ch;
                    float* score = q + tile * hd;
                    float* pbuf = own + off_pbuf;
                    for (int h = 0; h < nh; ++h) {
                        for (int r = 0; r < rows; ++r) {
                            const float* qs = qkv + (size_t)(t0 + r) * ch * 3 + h * hd;
                            const float* cs = rope_cos_.data() + (size_t)(t0 + r) * half;
                            const float* sn = rope_sin_.data() + (size_t)(t0 + r) * half;
                            for (int i = 0; i < hd; i += 2) {
                                q[r * hd + i] = (qs[i] * cs[i / 2] - qs[i + 1] * sn[i / 2]) * attn_scale;
                                q[r * hd + i + 1] = (qs[i] * sn[i / 2] + qs[i + 1] * cs[i / 2]) * attn_scale;
                            }
                        }
                        kernels::gemm_packed_f32(q, hd, k_buf + kp * h, nullptr, hd, T, score, T, rows);
                        for (int r = 0; r < rows; ++r) kernels::softmax_inplace(score + (size_t)r * T, T);
                        kernels::gemm_packed_f32(score, T, v_buf + vp * h, nullptr, T, hd, t1 + h * hd, ch, rows);
                    }
                    apply_linear(blk.out, t1, rows, t2, pbuf);
                    float* xr = x + (size_t)t0 * ch;
                    for (int i = 0; i < rows * ch; ++i) xr[i] += t2[i];
                    for (int r = 0; r < rows; ++r)
                        kernels::layernorm_row(xr + (size_t)r * ch, blk.norm2.w.data(), blk.norm2.b.data(), ch, cfg.ln_eps, a + (size_t)(t0 + r) * ch);
                });
                if (cancel && cancel->load(std::memory_order_relaxed)) return false;

                pool.run(n_chunks, [&](int ci, int tid) {
                    int t0 = ci * (int)tile, rows = std::min((int)tile, T - t0);
                    float* own = work_.p + off_own + (size_t)tid * per_t_work;
                    float* t1 = own;
                    float* t2 = t1 + tile * ch;
                    float* ff = t2 + tile * ch;
                    float* pbuf = own + off_pbuf;
                    kernels::depthwise_conv1d(a, blk.dw.w_kch.data(), blk.dw.b.data(), T, ch, blk.dw.k, blk.dw.dil, t0, t0 + rows, t1);
                    apply_linear(blk.up, t1, rows, ff, pbuf);
                    kernels::gelu_inplace(ff, rows * blk.up.out);
                    apply_linear(blk.down, ff, rows, t2, pbuf);
                    float* xr = x + (size_t)t0 * ch;
                    for (int i = 0; i < rows * ch; ++i) xr[i] += t2[i];
                });
            }
        }

        if (s.has_norm) {
            pool.run(n_chunks, [&](int ci, int) {
                int t0 = ci * (int)tile, t1 = std::min(T, t0 + (int)tile);
                for (int t = t0; t < t1; ++t)
                    kernels::layernorm_row(x + (size_t)t * ch, s.norm.w.data(), s.norm.b.data(), ch, cfg.ln_eps, x + (size_t)t * ch);
            });
        }
        return true;
    }

    void init_vocoder_tables() {
        rfft_h_.init(cfg.synth_fft);
        rfft_n_.init(cfg.noise_fft);

        lift_h_.resize(cfg.cep_causal);
        for (int i = 0; i < cfg.cep_causal; ++i) lift_h_[i] = (i == 0) ? 2.0f : (1.0f / (1.0f + (float)i / 4.0f));
        anti_h_.resize(cfg.cep_anti);
        for (int i = 0; i < cfg.cep_anti; ++i) anti_h_[i] = 1.0f / (1.0f + (float)(1 + i) / 4.0f);
        lift_n_.resize(cfg.noise_cep);
        float denom = std::max((float)cfg.noise_cep - 16.0f, 1.0f);
        for (int i = 0; i < cfg.noise_cep; ++i) {
            float base = (i == 0) ? 2.0f : (1.0f / (1.0f + (float)i / 4.0f));
            if (cfg.noise_sib_taper && i > 0) {
                float t = kernels::clampf(((float)i - 16.0f) / denom, 0.0f, 1.0f);
                base *= 0.25f + 0.75f * 0.5f * (1.0f + (float)std::cos(SL_PI * t));
            }
            lift_n_[i] = base;
        }
    }

    void extract_smoothed_gains(const float* coeffs, int frames, int steps, int split, int stride, bool is_harm, std::vector<float>& out) const {
        int n = frames * steps;
        std::vector<float> raw(n);
        for (int f = 0; f < frames; ++f) {
            int base = f * stride + split;
            for (int s = 0; s < steps; ++s) raw[f * steps + s] = coeffs[base + s];
        }
        out.resize(n);
        if (n <= 1) { if (n == 1) out[0] = raw[0]; return; }
        if (is_harm) {
            for (int i = 0; i < n; ++i) {
                float xm1 = i > 0 ? raw[i - 1] : raw[0];
                float xp1 = i + 1 < n ? raw[i + 1] : raw[n - 1];
                out[i] = 0.25f * xm1 + 0.50f * raw[i] + 0.25f * xp1;
            }
        } else {
            for (int j = 0; j < n; ++j) {
                float m2 = j >= 2 ? raw[j - 2] : raw[0];
                float m1 = j >= 1 ? raw[j - 1] : raw[0];
                float p1 = j + 1 < n ? raw[j + 1] : raw[n - 1];
                float p2 = j + 2 < n ? raw[j + 2] : raw[n - 1];
                out[j] = 0.125f * m2 + 0.25f * m1 + 0.25f * raw[j] + 0.25f * p1 + 0.125f * p2;
            }
        }
    }

    // Source samples with silence on both sides, so frames that overhang the edges need no bounds checks.
    static const float* pad_source(const float* src, int samples, int pad, size_t total, AlignedBuf& buf) {
        float* p = buf.ensure(total);
        std::memset(p, 0, (size_t)pad * sizeof(float));
        std::memcpy(p + pad, src, (size_t)samples * sizeof(float));
        std::memset(p + pad + samples, 0, (total - pad - samples) * sizeof(float));
        return p;
    }

    // Weighted overlap-add of one synthesized frame. acc/wsum already include the left pad.
    static void overlap_add(const float* frame, const float* win, int n, float* acc, float* wsum) {
        for (int t = 0; t < n; ++t) {
            acc[t] += frame[t] * win[t];
            wsum[t] += win[t] * win[t];
        }
    }

    static void normalize_ola(const float* acc, const float* wsum, int samples, std::vector<float>& out) {
        using namespace kernels;
        out.resize(samples);
        int i = 0;
        const vf eps = vf_set1(1e-8f), zero = vf_set1(0.0f);
        for (; i + VW <= samples; i += VW) {
            vf w = vf_load(wsum + i);
            vf_store(out.data() + i, vf_sel(vf_lt(eps, w), vf_div(vf_load(acc + i), w), zero));
        }
        for (; i < samples; ++i) out[i] = wsum[i] > 1e-8f ? acc[i] / wsum[i] : 0.0f;
    }

    void mix_split_band(const float* pulses, const float* bnoise, const float* mvf_hz, int frames, int samples,
                        int fft_size, int hop_size, int sr, std::vector<float>& out, FilterScratch& fs) const {
        using namespace kernels;
        const auto& rfft = rfft_h_;
        const int half = fft_size >> 1, bins = half + 1, pad = half;
        const int t_spec = samples / hop_size + 1;
        const size_t S = (size_t)VW, spec = (size_t)bins * S;
        const size_t total = (size_t)pad + (size_t)t_spec * hop_size + fft_size + samples % hop_size;
        const float freq_step = (float)sr / (float)fft_size;
        std::vector<float> rumble(bins);
        for (int b = 0; b < bins; ++b) rumble[b] = 1.0f / (1.0f + std::exp(-((float)b * freq_step - 90.0f) / 12.0f));

        // Crossover gains for one voicing limit; an utterance only ever uses a handful of limits.
        struct Xover { float lim; std::vector<float> keep, other; };
        std::vector<Xover> xovers;
        auto xover_for = [&](float lim) -> size_t {
            for (size_t i = 0; i < xovers.size(); ++i) if (xovers[i].lim == lim) return i;
            Xover x{lim, std::vector<float>(bins), std::vector<float>(bins)};
            const float width = lim > 2000.0f ? 1600.0f : 400.0f;
            const float edge_lo = lim - 0.5f * width, inv_w = 1.0f / width;
            for (int k = 0; k < bins; ++k) {
                float keep = 0.0f;
                if (lim > 10.0f) {
                    float u = ((float)k * freq_step - edge_lo) * inv_w;
                    keep = u <= 0.0f ? 1.0f : (u >= 1.0f ? 0.0f : 0.5f * (1.0f + (float)std::cos(SL_PI * u)));
                }
                float osq = 1.0f - keep * keep;
                x.keep[k] = keep;
                x.other[k] = (osq > 0.0f ? std::sqrt(osq) : 0.0f) * rumble[k];
            }
            xovers.push_back(std::move(x));
            return xovers.size() - 1;
        };

        float* xt = fs.buf.ensure((size_t)fft_size * S * 3 + spec * 6 + 64);
        float* rows = xt + (size_t)fft_size * S;
        float* tmp = rows + (size_t)fft_size * S;
        float* p_re = tmp + (size_t)fft_size * S;
        float *p_im = p_re + spec, *b_re = p_im + spec, *b_im = b_re + spec, *keep = b_im + spec, *other = keep + spec;
        const float* pp = pad_source(pulses, samples, pad, total, fs.src);
        AlignedBuf bn_buf;
        const float* bp = pad_source(bnoise, samples, pad, total, bn_buf);
        float* acc = fs.out.ensure(total * 2);
        float* wsum = acc + total;
        std::memset(acc, 0, total * 2 * sizeof(float));
        const float* win = rfft.hann.data();

        for (int sf = 0; sf < t_spec; sf += VW) {
            const int nb = std::min(VW, t_spec - sf);
            const float *ps[VW], *bs[VW];
            for (int l = 0; l < VW; ++l) {
                const int f = sf + std::min(l, nb - 1);  // unused lanes repeat the last frame and are dropped below
                ps[l] = pp + (size_t)f * hop_size;
                bs[l] = bp + (size_t)f * hop_size;
                const Xover& x = xovers[xover_for(mvf_hz[std::min(frames - 1, (int)((int64_t)f * frames / t_spec))])];
                for (int k = 0; k < bins; ++k) { keep[k * S + l] = x.keep[k]; other[k * S + l] = x.other[k]; }
            }
            lanes_in(bs, win, fft_size, xt);
            rfft.forward_real(xt, b_re, b_im);
            lanes_in(ps, win, fft_size, xt);
            rfft.forward_real(xt, p_re, p_im);
            for (size_t k = 0; k < spec; k += S) {
                vf kv = vf_load(keep + k), ov = vf_load(other + k);
                vf_store(p_re + k, vf_madd(vf_load(b_re + k), ov, vf_mul(vf_load(p_re + k), kv)));
                vf_store(p_im + k, vf_madd(vf_load(b_im + k), ov, vf_mul(vf_load(p_im + k), kv)));
            }
            rfft.inverse_real(p_re, p_im, xt, tmp);
            lanes_out(xt, fft_size, rows);
            for (int l = 0; l < nb; ++l)
                overlap_add(rows + (size_t)l * fft_size, win, fft_size, acc + (size_t)(sf + l) * hop_size, wsum + (size_t)(sf + l) * hop_size);
        }
        normalize_ola(acc + pad, wsum + pad, samples, out);
    }

    // Time-varying cepstral filter: exp(FFT(cepstrum)) applied per sub-frame, VW sub-frames at a time.
    void filter_branch(const float* src, int samples, int frames, int n_sub, const kernels::RFFTPlan& rfft,
                       int fft_size, int hop_size, bool is_harm, const float* coeffs, const float* f0_hz,
                       float phase_depth, JSGaussianRNG* rng, std::vector<float>& out, FilterScratch& fs) const {
        using namespace kernels;
        const int half = fft_size >> 1, bins = half + 1, pad = half;
        const int steps = cfg.hop / hop_size;
        const int cep_c = is_harm ? cfg.cep_causal : cfg.noise_cep;
        const int cep_a = is_harm ? cfg.cep_anti : 0;
        const int split = cep_c + cep_a;
        const int stride = split + steps;
        const float* c_lift = is_harm ? lift_h_.data() : lift_n_.data();
        const float* a_lift = cep_a > 0 ? anti_h_.data() : nullptr;
        const float adaptive = is_harm ? cfg.adaptive_lifter : 0.0f;
        const float sharpen = is_harm ? cfg.sharpen : 1.0f;
        const int sharp_from = std::max(1, cfg.sharpen_from), sharp_to = std::min(cep_c, cfg.sharpen_to);
        const vf inv_2pi = vf_set1((float)(0.5 / SL_PI));
        const float* win = rfft.hann.data();

        std::vector<float> gains;
        if (cfg.gain_smooth) extract_smoothed_gains(coeffs, frames, steps, split, stride, is_harm, gains);

        std::vector<float> p_kernel, p_ramp;
        std::vector<std::vector<float>> p_ring;
        int ring_head = 0;
        if (is_harm && phase_depth > 0.0f && rng && cfg.phase_noise_smooth > 0) {
            int sm = cfg.phase_noise_smooth, kw = 2 * sm + 1;
            p_kernel.resize(kw);
            double sum_sq = 0.0;
            for (int i = 0; i < kw; ++i) {
                double v = 0.5 * (1.0 - std::cos(2.0 * SL_PI * (i + 1) / (kw + 1)));
                p_kernel[i] = (float)v; sum_sq += v * v;
            }
            float nrm = (float)std::sqrt(sum_sq);
            for (float& v : p_kernel) v /= nrm;
            p_ramp.resize(bins);
            for (int b = 0; b < bins; ++b) {
                float hz = (float)b * ((float)cfg.sample_rate / (float)fft_size);
                float t = clampf((hz - cfg.phase_noise_start) / (cfg.phase_noise_full - cfg.phase_noise_start), 0.0f, 1.0f);
                p_ramp[b] = t * phase_depth;
            }
            p_ring.assign(kw, std::vector<float>(bins));
            for (int qi = 0; qi < kw; ++qi)
                for (int qb = 0; qb < bins; ++qb)
                    p_ring[qi][qb] = rng->next();
        }

        const size_t S = (size_t)VW, spec = (size_t)bins * S, frame = (size_t)fft_size * S;
        const size_t total = (size_t)pad + (size_t)n_sub * hop_size + fft_size;  // n_sub * hop_size > samples
        const int cw = (cep_c + 7) & ~7, aw = (cep_a + 7) & ~7;  // cepstrum widths rounded to whole vectors

        float* cep_t = fs.buf.ensure(frame * 4 + spec * 4);
        float* xt = cep_t + frame;
        float* rows = xt + frame;
        float* tmp = rows + frame;
        float* s_re = tmp + frame;
        float *s_im = s_re + spec, *r_re = s_im + spec, *r_im = r_re + spec;
        std::memset(cep_t, 0, frame * sizeof(float));  // only the two cepstral ends are ever rewritten
        std::vector<float> ones(fft_size, 1.0f), idx(cw), noise_cyc(p_kernel.empty() ? 0 : spec);
        for (int i = 0; i < cw; ++i) idx[i] = (float)i;
        std::vector<float> cep_rows((size_t)(cw + aw) * S, 0.0f);

        const float* sp = pad_source(src, samples, pad, total, fs.src);
        float* acc = fs.out.ensure(total * 2);
        float* wsum = acc + total;
        std::memset(acc, 0, total * 2 * sizeof(float));

        const int last = std::max(0, frames - 1);
        const int sub_total = frames * steps + 1;
        const float scale_pos = (float)frames / (float)sub_total;

        for (int sf0 = 0; sf0 < n_sub; sf0 += VW) {
            const int nb = std::min(VW, n_sub - sf0);
            const float *src_l[VW], *cep_l[VW], *anti_l[VW];
            for (int l = 0; l < VW; ++l) {
                float* c = cep_rows.data() + (size_t)l * (cw + aw);
                float* av = c + cw;
                cep_l[l] = c;
                anti_l[l] = av;
                const int sf = sf0 + std::min(l, nb - 1);  // unused lanes repeat the last frame and are dropped below
                src_l[l] = sp + (size_t)sf * hop_size;
                if (l >= nb) { std::memcpy(c, cep_l[nb - 1], (size_t)(cw + aw) * sizeof(float)); continue; }

                const int sfc = std::min(sf, sub_total - 1);
                const float src_pos = clampf(((float)sfc + 0.5f) * scale_pos - 0.5f, 0.0f, (float)last);
                const int i0 = (int)src_pos, i1 = i0 < last ? i0 + 1 : last;
                const float frac = src_pos - (float)i0, w0 = 1.0f - frac;
                const float *c0 = coeffs + (size_t)i0 * stride, *c1 = coeffs + (size_t)i1 * stride;
                const int g_idx = std::min(sf, frames * steps - 1);
                const float gain_val = cfg.gain_smooth ? gains[g_idx] : coeffs[(size_t)std::min(g_idx / steps, last) * stride + split + (g_idx % steps)];

                for (int i = 0; i < cep_c; ++i) c[i] = (w0 * c0[i] + frac * c1[i]) * c_lift[i];
                if (adaptive > 0.0f) {
                    // Pitch-adaptive lifter: raised-cosine fade of quefrencies between adaptive*T0 and T0.
                    const float t0 = (float)cfg.sample_rate / std::max(cfg.f0_min, w0 * f0_hz[i0] + frac * f0_hz[i1]);
                    const float a_start = adaptive * t0;
                    const float a_span = std::max(1.0f, (1.0f - adaptive) * t0);
                    const vf st = vf_set1(a_start), inv = vf_set1(0.5f / a_span), h = vf_set1(0.5f), zero = vf_set1(0.0f);
                    int i = std::min(cw, std::max(0, (int)a_start)) / VW * VW;
                    for (; i < cw; i += VW) {
                        // Half a turn of phase covers the whole fade; clamping it at both ends gives gain 1 and 0.
                        vf ph = vf_min(vf_max(vf_mul(vf_sub(vf_load(idx.data() + i), st), inv), zero), h);
                        vf sn, cs;
                        vf_sincos_cyc(ph, sn, cs);
                        vf_store(c + i, vf_mul(vf_load(c + i), vf_madd(h, cs, h)));
                    }
                }
                if (sharpen != 1.0f) for (int i = sharp_from; i < sharp_to; ++i) c[i] *= sharpen;
                c[0] = (w0 * c0[0] + frac * c1[0]) * c_lift[0] + gain_val;
                for (int a = 0; a < cep_a; ++a) av[aw - 1 - a] = (w0 * c0[cep_c + a] + frac * c1[cep_c + a]) * a_lift[a];
            }
            lanes_in(cep_l, ones.data(), cw, cep_t);
            if (aw) lanes_in(anti_l, ones.data(), aw, cep_t + (size_t)(fft_size - aw) * S);
            rfft.forward_real(cep_t, s_re, s_im);

            if (!p_kernel.empty()) {
                const int kw = (int)p_kernel.size();
                for (int l = 0; l < nb; ++l) {
                    for (int b = 0; b < bins; ++b) {
                        float sm = 0.0f;
                        for (int ki = 0; ki < kw; ++ki) sm += p_kernel[ki] * p_ring[(ring_head + ki) % kw][b];
                        noise_cyc[b * S + l] = sm * p_ramp[b];
                    }
                    for (int b = 0; b < bins; ++b) p_ring[ring_head][b] = rng->next();
                    ring_head = (ring_head + 1) % kw;
                }
                for (size_t k = 0; k < spec; k += S) vf_store(s_im + k, vf_add(vf_load(s_im + k), vf_load(noise_cyc.data() + k)));
            }
            for (size_t k = 0; k < spec; k += S) {
                vf mag = vf_exp(vf_max(vf_min(vf_load(s_re + k), vf_set1(6.0f)), vf_set1(-14.0f)));
                vf sn, cs;
                vf_sincos_cyc(vf_mul(vf_load(s_im + k), inv_2pi), sn, cs);
                vf_store(r_re + k, vf_mul(mag, cs));
                vf_store(r_im + k, vf_mul(mag, sn));
            }

            lanes_in(src_l, win, fft_size, xt);
            rfft.forward_real(xt, s_re, s_im);
            for (size_t k = 0; k < spec; k += S) {
                vf xr = vf_load(s_re + k), xi = vf_load(s_im + k), rr = vf_load(r_re + k), ri = vf_load(r_im + k);
                vf_store(s_re + k, vf_nmadd(xi, ri, vf_mul(xr, rr)));
                vf_store(s_im + k, vf_madd(xi, rr, vf_mul(xr, ri)));
            }
            rfft.inverse_real(s_re, s_im, xt, tmp);
            lanes_out(xt, fft_size, rows);
            for (int l = 0; l < nb; ++l)
                overlap_add(rows + (size_t)l * fft_size, win, fft_size, acc + (size_t)(sf0 + l) * hop_size, wsum + (size_t)(sf0 + l) * hop_size);
        }
        normalize_ola(acc + pad, wsum + pad, samples, out);
    }
};

// ---------------------------------------------------------------------------
// Incremental SIMD streaming vocoder (frame-by-frame on demand, bit-invariant
// to read block size, with cross-thread cancellation and NVDA mastering).
// ---------------------------------------------------------------------------
class StreamingVocoder {
public:
    void init(const LayaConfig& cfg) {
        cfg_ = cfg;
        rfft_h_.init(cfg_.synth_fft);
        rfft_n_.init(cfg_.noise_fft);

        lift_h_.resize(cfg_.cep_causal);
        for (int i = 0; i < cfg_.cep_causal; ++i) lift_h_[i] = (i == 0) ? 2.0f : (1.0f / (1.0f + (float)i / 4.0f));
        anti_h_.resize(cfg_.cep_anti);
        for (int i = 0; i < cfg_.cep_anti; ++i) anti_h_[i] = 1.0f / (1.0f + (float)(1 + i) / 4.0f);
        lift_n_.resize(cfg_.noise_cep);
        float denom = std::max((float)cfg_.noise_cep - 16.0f, 1.0f);
        for (int i = 0; i < cfg_.noise_cep; ++i) {
            float base = (i == 0) ? 2.0f : (1.0f / (1.0f + (float)i / 4.0f));
            if (cfg_.noise_sib_taper && i > 0) {
                float t = kernels::clampf(((float)i - 16.0f) / denom, 0.0f, 1.0f);
                base *= 0.25f + 0.75f * 0.5f * (1.0f + (float)std::cos(SL_PI * t));
            }
            lift_n_[i] = base;
        }

        const int hbins = cfg_.synth_fft / 2 + 1;
        rumble_.resize(hbins);
        const float freq_step = (float)cfg_.sample_rate / (float)cfg_.synth_fft;
        for (int b = 0; b < hbins; ++b) rumble_[b] = 1.0f / (1.0f + std::exp(-((float)b * freq_step - 90.0f) / 12.0f));

        // Analytical breath-gate RMS over a pitch period: exp(-2k) * I0(2k)
        double k = 2.0 * (double)cfg_.breath_kappa, term = 1.0, sum = 1.0;
        for (int i = 1; i < 40; ++i) {
            term *= (k / (2.0 * i)) * (k / (2.0 * i));
            sum += term;
        }
        gate_norm_ = (float)(1.0 / std::sqrt(std::exp(-k) * sum));

        make_shelf(1900.0, 6.0, tone_[0]);
        make_shelf(8500.0, -5.0, tone_[1]);

        p_kernel_.clear();
        p_ramp_.clear();
        has_deess_ = false;
        if (cfg_.phase_noise > 0.0f) {
            has_deess_ = true;
            if (cfg_.phase_noise_smooth > 0) {
                int sm = cfg_.phase_noise_smooth, kw = 2 * sm + 1;
                p_kernel_.resize(kw);
                double sum_sq = 0.0;
                for (int i = 0; i < kw; ++i) {
                    double v = 0.5 * (1.0 - std::cos(2.0 * SL_PI * (i + 1) / (kw + 1)));
                    p_kernel_[i] = (float)v;
                    sum_sq += v * v;
                }
                float nrm = (float)std::sqrt(sum_sq);
                for (float& v : p_kernel_) v /= nrm;
                p_ramp_.resize(hbins);
                float pn_span = std::max(1.0f, cfg_.phase_noise_full - cfg_.phase_noise_start);
                for (int b = 0; b < hbins; ++b) {
                    float hz = (float)b * freq_step;
                    float t = kernels::clampf((hz - cfg_.phase_noise_start) / pn_span, 0.0f, 1.0f);
                    p_ramp_[b] = t * cfg_.phase_noise;
                }
            }
            const double w = 2.0 * SL_PI * 5000.0 / (double)cfg_.sample_rate;
            const double cw = std::cos(w);
            const double alpha = std::sin(w) / (2.0 * 0.70710678118654752440);
            const double a0 = 1.0 + alpha;
            soft_low_[0] = soft_low_[2] = (float)((1.0 - cw) * 0.5 / a0);
            soft_low_[1] = (float)((1.0 - cw) / a0);
            soft_low_[3] = (float)(-2.0 * cw / a0);
            soft_low_[4] = (float)((1.0 - alpha) / a0);
            make_shelf(7000.0, -2.5, soft_[0]);
            make_shelf(10500.0, -3.5, soft_[1]);
            deess_atk_ = (float)(1.0 - std::exp(-1.0 / (0.001 * (double)cfg_.sample_rate)));
            deess_rel_ = (float)(1.0 - std::exp(-1.0 / (0.070 * (double)cfg_.sample_rate)));
            deess_smooth_ = (float)(1.0 - std::exp(-2.0 * SL_PI * 120.0 / (double)cfg_.sample_rate));
        }

        ones_h_.assign(cfg_.synth_fft, 1.0f);
        ones_n_.assign(cfg_.noise_fft, 1.0f);
        int cw_h = (cfg_.cep_causal + 7) & ~7;
        idx_h_.resize(cw_h);
        for (int i = 0; i < cw_h; ++i) idx_h_[i] = (float)i;
        cell_ = std::max(1, (int)std::lround((double)cfg_.sample_rate * 0.001));
        xovers_.clear();
    }

    int start(const float* h, const float* n, const float* f0, const float* vowel,
              const float* mvf, const uint8_t* hiss,
              int frames, int lead, int trail,
              float pitch, float gain, uint32_t seed, bool raw, bool clear_speech) {
        h_ = h; n_ = n; f0_ = f0; vowel_ = vowel; mvf_ = mvf; hiss_ = hiss;
        frames_ = frames;
        total_ = frames * cfg_.hop;
        lead_ = lead;
        trail_ = trail;
        pitch_ = kernels::clampf(pitch, 0.25f, 4.0f);
        gain_ = gain;
        raw_ = raw;
        clear_ = clear_speech;
        use_split_ = (mvf_ != nullptr && cfg_.split_band != 0);

        if (frames_ <= 0 || total_ <= 0) {
            total_ = 0;
            return 0;
        }

        const int hpad = cfg_.synth_fft >> 1;
        const int npad = cfg_.noise_fft >> 1;
        const int hsteps = cfg_.hop / cfg_.synth_hop;
        const int nsteps = cfg_.hop / cfg_.noise_hop;
        const int mix_count = total_ / cfg_.synth_hop + 1;
        const int har_count = hsteps * frames_ + 3;
        const int noi_count = nsteps * frames_ + 3;
        const size_t h_len = (size_t)hpad + (size_t)std::max(total_, har_count * cfg_.synth_hop) + (size_t)cfg_.synth_fft + kernels::VW;
        const size_t n_len = (size_t)npad + (size_t)std::max(total_, noi_count * cfg_.noise_hop) + (size_t)cfg_.noise_fft + kernels::VW;

        pulse_.assign(h_len, 0.0f);
        white_.assign(n_len, 0.0f);
        if (use_split_) bnoise_.assign(h_len, 0.0f);
        wav_.assign(total_, 0.0f);
        cap_.assign(frames_, 1.0f);

        ola_reset(har_, har_count, h_len);
        ola_reset(noi_, noi_count, n_len);
        if (use_split_) ola_reset(mix_, mix_count, h_len);

        cells_ = (total_ + cell_ - 1) / cell_;
        c_energy_ = c_level_ = c_smooth_ = c_floor_ = c_total_ = 0;
        if (!raw_) {
            g_smooth_.assign(cells_, 1.0f);
            g_total_.assign(cells_, 1.0f);
            e_sum_.assign((size_t)cells_ + 1, 0.0);
            g_sum_.assign((size_t)cells_ + 1, 0.0);
            f_sum_.assign((size_t)cells_ + 1, 0.0);
            l_sum_.assign((size_t)cells_ + 1, 0.0);
            v_sum_.assign((size_t)cells_ + 1, 0.0);
            v_count_.assign((size_t)cells_ + 1, 0);
        }

        made_ = capped_ = wav_done_ = read_pos_ = 0;
        cycle_int_ = 0;
        js_rng_.seed(seed + 7919u);
        nz_rng_.seed(seed + 17u);
        band_rng_.seed(seed + 31337u);
        if (!p_kernel_.empty()) {
            pn_rng_.seed(seed + 104729u);
            const int kw = (int)p_kernel_.size(), hbins = cfg_.synth_fft / 2 + 1;
            p_ring_.assign(kw, std::vector<float>(hbins));
            for (int qi = 0; qi < kw; ++qi)
                for (int qb = 0; qb < hbins; ++qb)
                    p_ring_[qi][qb] = pn_rng_.next();
            ring_head_ = 0;
        }

        std::memset(tone_mem_, 0, sizeof(tone_mem_));
        tone_in_ = tone_out_ = 0.0f;
        std::memset(soft_mem_, 0, sizeof(soft_mem_));
        soft_env_ = soft_cut_ = 0.0f;

        frac_.assign((size_t)cfg_.hop + kernels::VW, 0.0f);
        freq_.assign((size_t)cfg_.hop + kernels::VW, 1.0f);
        lim_.assign((size_t)cfg_.hop + kernels::VW, cfg_.harmonic_limit * (float)cfg_.sample_rate);

        return total_;
    }

    int total_samples() const { return total_; }

    int read_pcm16(int16_t* out, int max, const std::atomic<bool>* cancel = nullptr) {
        if (!out || max <= 0 || total_ <= 0) return 0;
        if (cancel && cancel->load(std::memory_order_relaxed)) return 0;
        const int left = total_ - read_pos_;
        const int want = max < left ? max : left;
        if (want <= 0) return 0;

        for (;;) {
            const int done = raw_ ? wav_done_ : (c_total_ >= cells_ ? total_ : (c_total_ - 1) * cell_);
            if (done >= read_pos_ + want) break;
            if (cancel && cancel->load(std::memory_order_relaxed)) return 0;
            if (made_ < frames_) make_excitation(made_++);
            const int have = made_ * cfg_.hop;
            if (use_split_) {
                while (batch_ready(mix_, cfg_.synth_hop, cfg_.synth_fft, have)) mix_batch();
                while (batch_ready(har_, cfg_.synth_hop, cfg_.synth_fft, mix_.final)) filter_batch(true);
            } else {
                while (batch_ready(har_, cfg_.synth_hop, cfg_.synth_fft, have)) filter_batch(true);
            }
            while (batch_ready(noi_, cfg_.noise_hop, cfg_.noise_fft, have)) filter_batch(false);
            sum_up();
            if (!raw_) level();
        }

        for (int i = 0; i < want; ++i) {
            const int p = read_pos_ + i;
            float x = wav_[p];
            if (!raw_) {
                float u = ((float)p + 0.5f) / (float)cell_ - 0.5f;
                if (u < 0.0f) u = 0.0f;
                int k = (int)u;
                int j = k + 1 < cells_ ? k + 1 : cells_ - 1;
                if (k >= cells_) k = cells_ - 1;
                u -= (float)k;
                x = limit(gain_ * softer(clearer(x * ((1.0f - u) * g_total_[k] + u * g_total_[j]))));
            }
            x *= 32767.0f;
            int iv = x > 32767.0f ? 32767 : (x < -32767.0f ? -32767 : (int)(x < 0.0f ? x - 0.5f : x + 0.5f));
            out[i] = (int16_t)iv;
        }
        read_pos_ += want;
        return want;
    }

private:
    struct OLA {
        std::vector<float> out, wsum;
        int next = 0, count = 0, final = 0;
    };
    struct Xover {
        float lim;
        std::vector<float> keep, other;
    };

    LayaConfig cfg_;
    kernels::RFFTPlan rfft_h_, rfft_n_;
    std::vector<float> lift_h_, anti_h_, lift_n_, rumble_, ones_h_, ones_n_, idx_h_;
    std::vector<float> p_kernel_, p_ramp_;
    std::vector<std::vector<float>> p_ring_;
    int ring_head_ = 0;
    std::vector<Xover> xovers_;

    float gate_norm_ = 1.0f;
    float tone_[2][5] = {}, tone_mem_[2][2] = {}, tone_in_ = 0.0f, tone_out_ = 0.0f;
    float soft_low_[5] = {}, soft_[2][5] = {}, soft_mem_[3][2] = {}, soft_env_ = 0.0f, soft_cut_ = 0.0f;
    float deess_atk_ = 0.0f, deess_rel_ = 0.0f, deess_smooth_ = 0.0f;
    bool has_deess_ = false;

    const float *h_ = nullptr, *n_ = nullptr, *f0_ = nullptr, *vowel_ = nullptr, *mvf_ = nullptr;
    const uint8_t* hiss_ = nullptr;
    int frames_ = 0, total_ = 0, lead_ = 0, trail_ = 0;
    float pitch_ = 1.0f, gain_ = 1.0f;
    bool raw_ = false, clear_ = false, use_split_ = false;
    int cell_ = 24, cells_ = 0;
    int made_ = 0, capped_ = 0, wav_done_ = 0, read_pos_ = 0;
    int c_energy_ = 0, c_level_ = 0, c_smooth_ = 0, c_floor_ = 0, c_total_ = 0;
    int cycle_int_ = 0;

    JSGaussianRNG js_rng_, nz_rng_, band_rng_, pn_rng_;
    std::vector<float> pulse_, white_, bnoise_, wav_, cap_;
    std::vector<float> frac_, freq_, lim_;
    OLA mix_, har_, noi_;
    std::vector<float> g_smooth_, g_total_;
    std::vector<double> e_sum_, g_sum_, f_sum_, l_sum_, v_sum_;
    std::vector<int> v_count_;
    AlignedBuf scratch_;
    std::vector<float> cep_rows_, noise_cyc_;

    void make_shelf(double hz, double db, float out_c[5]) const {
        const double A = std::pow(10.0, db / 40.0);
        const double w = 2.0 * SL_PI * hz / (double)cfg_.sample_rate;
        const double k = std::cos(w);
        const double q = std::sqrt(A) * std::sin(w) * std::sqrt((A + 1.0 / A) * (1.0 / 0.7 - 1.0) + 2.0);
        const double a0 = (A + 1.0) - (A - 1.0) * k + q;
        out_c[0] = (float)(A * ((A + 1.0) + (A - 1.0) * k + q) / a0);
        out_c[1] = (float)(-2.0 * A * ((A - 1.0) + (A + 1.0) * k) / a0);
        out_c[2] = (float)(A * ((A + 1.0) + (A - 1.0) * k - q) / a0);
        out_c[3] = (float)(2.0 * ((A - 1.0) - (A + 1.0) * k) / a0);
        out_c[4] = (float)(((A + 1.0) - (A - 1.0) * k - q) / a0);
    }

    static void ola_reset(OLA& o, int count, size_t len) {
        o.next = o.final = 0;
        o.count = count;
        o.out.assign(len, 0.0f);
        o.wsum.assign(len, 0.0f);
    }

    bool batch_ready(const OLA& o, int hop, int fft, int have) const {
        if (o.next >= o.count) return false;
        if (have >= total_) return true;
        const int nb = std::min(kernels::VW, o.count - o.next);
        return (o.next + nb - 1) * hop + (fft >> 1) <= have;
    }

    void ola_finalize(OLA& o, int hop, int fft) {
        const int pad = fft >> 1;
        int fin = o.next >= o.count ? total_ : o.next * hop - pad;
        if (fin > total_) fin = total_;
        if (fin > o.final) {
            float* out = o.out.data() + pad;
            const float* wsum = o.wsum.data() + pad;
            for (int i = o.final; i < fin; ++i) out[i] = wsum[i] > 1e-8f ? out[i] / wsum[i] : 0.0f;
            o.final = fin;
        }
    }

    float clamp_f0(float v) const {
        if (v < cfg_.f0_min) v = cfg_.f0_min;
        if (cfg_.f0_max > 0.0f && v > cfg_.f0_max) v = cfg_.f0_max;
        return v < 1.0f ? 1.0f : v;
    }

    bool hiss_at(int f) const {
        return hiss_ && f >= 0 && f < frames_ && hiss_[f] != 0;
    }

    void make_excitation(int f) {
        using namespace kernels;
        constexpr int PHASE_STEPS = 1 << 24;
        const int hop = cfg_.hop, sr = cfg_.sample_rate;
        const int hpad = cfg_.synth_fft >> 1, npad = cfg_.noise_fft >> 1;
        float* pulse = pulse_.data() + hpad + (size_t)f * hop;
        float* white = white_.data() + npad + (size_t)f * hop;

        float f0_here = clamp_f0(f0_[f] * pitch_);
        float f0_next = clamp_f0(f0_[f + 1 < frames_ ? f + 1 : f] * pitch_);
        if (cfg_.jitter > 0.0f) f0_here = clamp_f0(f0_here * (1.0f + cfg_.jitter * js_rng_.next()));
        float amp = (cfg_.shimmer > 0.0f) ? std::max(0.2f, 1.0f + cfg_.shimmer * js_rng_.next()) : 1.0f;

        const double inv_sr = 1.0 / (double)sr;
        const double inv_hop = 1.0 / (double)hop;
        const double ratio = std::pow((double)f0_next / (double)f0_here, inv_hop);
        double freq = (double)f0_here, within = 0.0;
        const double start_frac = (double)cycle_int_ / (double)PHASE_STEPS;
        float* fr = frac_.data();
        float* fq = freq_.data();
        for (int s = 0; s < hop; ++s) {
            within += freq * inv_sr;
            double cyc = within + start_frac;
            fr[s] = (float)(cyc - std::floor(cyc));
            fq[s] = (float)freq;
            freq *= ratio;
        }

        const float max_lim_sr = cfg_.harmonic_limit * (float)sr;
        if (cfg_.dual_limit && !use_split_ && vowel_) {
            const float open_lim = std::min(max_lim_sr, cfg_.open_limit);
            const float cons_lim = std::min(max_lim_sr, cfg_.consonant_limit);
            auto lim_at = [&](int i) { return cons_lim + (open_lim - cons_lim) * clampf(vowel_[i], 0.0f, 1.0f); };
            const float here = lim_at(f), step = (lim_at(f + 1 < frames_ ? f + 1 : f) - here) * (float)inv_hop;
            for (int s = 0; s < hop; ++s) lim_[s] = here + step * (float)s;
        }

        for (int s = 0; s < hop; s += VW) {
            vf fc = vf_load(fr + s), unused, sn, cn, denom;
            vf harm = vf_max(vf_set1(1.0f), vf_div(vf_load(lim_.data() + s), vf_load(fq + s)));
            vf whole = vi_to_f(vf_trunc_i(harm));
            vf_sincos_cyc(vf_mul(vf_set1(0.5f), fc), denom, unused);
            denom = vf_add(denom, denom);
            vf_sincos_cyc(vf_mul(vf_add(whole, vf_set1(0.5f)), fc), sn, unused);
            vf_sincos_cyc(vf_mul(vf_add(whole, vf_set1(1.0f)), fc), unused, cn);
            vf core = vf_sel(vf_lt(vf_abs(denom), vf_set1(1e-5f)), whole, vf_sub(vf_div(sn, denom), vf_set1(0.5f)));
            vf val = vf_madd(vf_sub(harm, whole), cn, core);
            vf_store(pulse + s, vf_mul(vf_mul(val, vf_sqrt(vf_div(vf_set1(2.0f), harm))), vf_set1(amp)));
        }
        double frac = within - std::floor(within);
        cycle_int_ = (cycle_int_ + (int)std::llround(frac * (double)PHASE_STEPS)) % PHASE_STEPS;

        if (!use_split_ && hiss_ && hiss_at(f - 1) && hiss_at(f) && hiss_at(f + 1)) {
            const float h_scale = std::sqrt(0.5f / cfg_.harmonic_limit);
            for (int s = 0; s < hop; ++s) pulse[s] = band_rng_.next() * h_scale;
        }

        for (int s = 0; s < hop; ++s) white[s] = nz_rng_.next();
        if (cfg_.breath_depth > 0.0f) {
            if (cfg_.breath_kappa > 0.0f) {
                const float b_keep = 1.0f - cfg_.breath_depth;
                const vf vk = vf_set1(-cfg_.breath_kappa), vone = vf_set1(1.0f), vgn = vf_set1(gate_norm_);
                const vf vkeep = vf_set1(b_keep), vbd = vf_set1(cfg_.breath_depth);
                for (int s = 0; s < hop; s += VW) {
                    vf sn, cn;
                    vf_sincos_cyc(vf_load(fr + s), sn, cn);
                    vf g = vf_mul(vf_exp(vf_mul(vk, vf_add(sn, vone))), vgn);
                    vf_store(white + s, vf_mul(vf_load(white + s), vf_madd(vbd, g, vkeep)));
                }
            } else {
                const float b_mod = 1.0f - 0.5f * cfg_.breath_depth;
                for (int s = 0; s < hop; ++s) white[s] *= b_mod + 0.5f * cfg_.breath_depth * (1.0f + std::tanh(pulse[s]));
            }
        }

        if (use_split_) {
            const float b_scale = std::sqrt(0.5f / cfg_.harmonic_limit);
            float* bn = bnoise_.data() + hpad + (size_t)f * hop;
            for (int s = 0; s < hop; ++s) bn[s] = band_rng_.next() * b_scale;
        }
    }

    size_t xover_for(float lim) {
        for (size_t i = 0; i < xovers_.size(); ++i) if (xovers_[i].lim == lim) return i;
        const int bins = cfg_.synth_fft / 2 + 1;
        const float freq_step = (float)cfg_.sample_rate / (float)cfg_.synth_fft;
        Xover x{lim, std::vector<float>(bins), std::vector<float>(bins)};
        const float width = lim > 2000.0f ? 1600.0f : 400.0f;
        const float edge_lo = lim - 0.5f * width, inv_w = 1.0f / width;
        for (int k = 0; k < bins; ++k) {
            float keep = 0.0f;
            if (lim > 10.0f) {
                float u = ((float)k * freq_step - edge_lo) * inv_w;
                keep = u <= 0.0f ? 1.0f : (u >= 1.0f ? 0.0f : 0.5f * (1.0f + (float)std::cos(SL_PI * u)));
            }
            float osq = 1.0f - keep * keep;
            x.keep[k] = keep;
            x.other[k] = (osq > 0.0f ? std::sqrt(osq) : 0.0f) * rumble_[k];
        }
        xovers_.push_back(std::move(x));
        return xovers_.size() - 1;
    }

    void mix_batch() {
        using namespace kernels;
        const int fft_size = cfg_.synth_fft, hop_size = cfg_.synth_hop, bins = (fft_size >> 1) + 1;
        const size_t S = (size_t)VW, spec = (size_t)bins * S;
        const int sf0 = mix_.next, nb = std::min(VW, mix_.count - sf0);

        float* xt = scratch_.ensure((size_t)fft_size * S * 3 + spec * 6 + 64);
        float* rows = xt + (size_t)fft_size * S;
        float* tmp = rows + (size_t)fft_size * S;
        float* p_re = tmp + (size_t)fft_size * S;
        float *p_im = p_re + spec, *b_re = p_im + spec, *b_im = b_re + spec, *keep = b_im + spec, *other = keep + spec;

        const float *ps[VW], *bs[VW];
        for (int l = 0; l < VW; ++l) {
            const int f = sf0 + std::min(l, nb - 1);
            ps[l] = pulse_.data() + (size_t)f * hop_size;
            bs[l] = bnoise_.data() + (size_t)f * hop_size;
            const Xover& x = xovers_[xover_for(mvf_[std::min(frames_ - 1, (int)((int64_t)f * frames_ / mix_.count))])];
            for (int k = 0; k < bins; ++k) { keep[k * S + l] = x.keep[k]; other[k * S + l] = x.other[k]; }
        }
        const float* win = rfft_h_.hann.data();
        lanes_in(bs, win, fft_size, xt);
        rfft_h_.forward_real(xt, b_re, b_im);
        lanes_in(ps, win, fft_size, xt);
        rfft_h_.forward_real(xt, p_re, p_im);
        for (size_t k = 0; k < spec; k += S) {
            vf kv = vf_load(keep + k), ov = vf_load(other + k);
            vf_store(p_re + k, vf_madd(vf_load(b_re + k), ov, vf_mul(vf_load(p_re + k), kv)));
            vf_store(p_im + k, vf_madd(vf_load(b_im + k), ov, vf_mul(vf_load(p_im + k), kv)));
        }
        rfft_h_.inverse_real(p_re, p_im, xt, tmp);
        lanes_out(xt, fft_size, rows);
        for (int l = 0; l < nb; ++l) {
            const size_t off = (size_t)(sf0 + l) * hop_size;
            const float* fr = rows + (size_t)l * fft_size;
            float* acc = mix_.out.data() + off;
            float* wsum = mix_.wsum.data() + off;
            for (int t = 0; t < fft_size; ++t) {
                acc[t] += fr[t] * win[t];
                wsum[t] += win[t] * win[t];
            }
        }
        mix_.next += nb;
        ola_finalize(mix_, hop_size, fft_size);
    }

    static float gain_at(const float* co, int stride, int split, int steps, int n, int i) {
        i = i < 0 ? 0 : (i >= n ? n - 1 : i);
        return co[(size_t)(i / steps) * stride + split + (i % steps)];
    }

    void filter_batch(bool is_harm) {
        using namespace kernels;
        const RFFTPlan& rfft = is_harm ? rfft_h_ : rfft_n_;
        OLA& o = is_harm ? har_ : noi_;
        const int fft_size = is_harm ? cfg_.synth_fft : cfg_.noise_fft;
        const int hop_size = is_harm ? cfg_.synth_hop : cfg_.noise_hop;
        const int bins = (fft_size >> 1) + 1;
        const int steps = cfg_.hop / hop_size;
        const int cep_c = is_harm ? cfg_.cep_causal : cfg_.noise_cep;
        const int cep_a = is_harm ? cfg_.cep_anti : 0;
        const int split = cep_c + cep_a;
        const int stride = split + steps;
        const float* coeffs = is_harm ? h_ : n_;
        const float* sp = is_harm ? (use_split_ ? mix_.out.data() : pulse_.data()) : white_.data();
        const float* c_lift = is_harm ? lift_h_.data() : lift_n_.data();
        const float* a_lift = cep_a > 0 ? anti_h_.data() : nullptr;
        const float* ones = is_harm ? ones_h_.data() : ones_n_.data();
        const float* win = rfft.hann.data();
        const float adaptive = is_harm ? cfg_.adaptive_lifter : 0.0f;
        const float sharpen = is_harm ? cfg_.sharpen : 1.0f;
        const int sharp_from = std::max(1, cfg_.sharpen_from), sharp_to = std::min(cep_c, cfg_.sharpen_to);
        const vf inv_2pi = vf_set1((float)(0.5 / SL_PI));

        const size_t S = (size_t)VW, spec = (size_t)bins * S, frame = (size_t)fft_size * S;
        const int cw = (cep_c + 7) & ~7, aw = (cep_a + 7) & ~7;
        float* cep_t = scratch_.ensure(frame * 4 + spec * 4);
        float* xt = cep_t + frame;
        float* rows = xt + frame;
        float* tmp = rows + frame;
        float* s_re = tmp + frame;
        float *s_im = s_re + spec, *r_re = s_im + spec, *r_im = r_re + spec;
        std::memset(cep_t, 0, frame * sizeof(float));
        cep_rows_.assign((size_t)(cw + aw) * S, 0.0f);

        const int sf0 = o.next, nb = std::min(VW, o.count - sf0);
        const int last = std::max(0, frames_ - 1);
        const int count = frames_ * steps;
        const int sub_total = count + 1;
        const float scale_pos = (float)frames_ / (float)sub_total;

        const float *src_l[VW], *cep_l[VW], *anti_l[VW];
        for (int l = 0; l < VW; ++l) {
            float* c = cep_rows_.data() + (size_t)l * (cw + aw);
            float* av = c + cw;
            cep_l[l] = c;
            anti_l[l] = av;
            const int sf = sf0 + std::min(l, nb - 1);
            src_l[l] = sp + (size_t)sf * hop_size;
            if (l >= nb) { std::memcpy(c, cep_l[nb - 1], (size_t)(cw + aw) * sizeof(float)); continue; }

            const int sfc = std::min(sf, sub_total - 1);
            const float src_pos = clampf(((float)sfc + 0.5f) * scale_pos - 0.5f, 0.0f, (float)last);
            const int i0 = (int)src_pos, i1 = i0 < last ? i0 + 1 : last;
            const float frac = src_pos - (float)i0, w0 = 1.0f - frac;
            const float *c0 = coeffs + (size_t)i0 * stride, *c1 = coeffs + (size_t)i1 * stride;
            const int g = std::min(sf, count - 1);
            float gain_val;
            if (cfg_.gain_smooth) {
                if (is_harm) {
                    gain_val = 0.25f * gain_at(coeffs, stride, split, steps, count, g - 1)
                             + 0.50f * gain_at(coeffs, stride, split, steps, count, g)
                             + 0.25f * gain_at(coeffs, stride, split, steps, count, g + 1);
                } else {
                    gain_val = 0.125f * (gain_at(coeffs, stride, split, steps, count, g - 2) + gain_at(coeffs, stride, split, steps, count, g + 2))
                             + 0.25f * (gain_at(coeffs, stride, split, steps, count, g - 1) + gain_at(coeffs, stride, split, steps, count, g) + gain_at(coeffs, stride, split, steps, count, g + 1));
                }
            } else {
                gain_val = gain_at(coeffs, stride, split, steps, count, g);
            }

            for (int i = 0; i < cep_c; ++i) c[i] = (w0 * c0[i] + frac * c1[i]) * c_lift[i];
            if (adaptive > 0.0f) {
                const float f0_interp = (w0 * f0_[i0] + frac * f0_[i1]) * pitch_;
                const float t0 = (float)cfg_.sample_rate / std::max(cfg_.f0_min, f0_interp);
                const float a_start = adaptive * t0;
                const float a_span = std::max(1.0f, (1.0f - adaptive) * t0);
                const vf st = vf_set1(a_start), inv = vf_set1(0.5f / a_span), h = vf_set1(0.5f), zero = vf_set1(0.0f);
                int i = std::min(cw, std::max(0, (int)a_start)) / VW * VW;
                for (; i < cw; i += VW) {
                    vf ph = vf_min(vf_max(vf_mul(vf_sub(vf_load(idx_h_.data() + i), st), inv), zero), h);
                    vf sn, cs;
                    vf_sincos_cyc(ph, sn, cs);
                    vf_store(c + i, vf_mul(vf_load(c + i), vf_madd(h, cs, h)));
                }
            }
            if (sharpen != 1.0f) for (int i = sharp_from; i < sharp_to; ++i) c[i] *= sharpen;
            c[0] = (w0 * c0[0] + frac * c1[0]) * c_lift[0] + gain_val;
            for (int a = 0; a < cep_a; ++a) av[aw - 1 - a] = (w0 * c0[cep_c + a] + frac * c1[cep_c + a]) * a_lift[a];
        }
        lanes_in(cep_l, ones, cw, cep_t);
        if (aw) lanes_in(anti_l, ones, aw, cep_t + (size_t)(fft_size - aw) * S);
        rfft.forward_real(cep_t, s_re, s_im);

        if (is_harm && !p_kernel_.empty()) {
            noise_cyc_.resize(spec);
            const int kw = (int)p_kernel_.size();
            for (int l = 0; l < nb; ++l) {
                for (int b = 0; b < bins; ++b) {
                    float sm = 0.0f;
                    for (int ki = 0; ki < kw; ++ki) sm += p_kernel_[ki] * p_ring_[(ring_head_ + ki) % kw][b];
                    noise_cyc_[b * S + l] = sm * p_ramp_[b];
                }
                for (int b = 0; b < bins; ++b) p_ring_[ring_head_][b] = pn_rng_.next();
                ring_head_ = (ring_head_ + 1) % kw;
            }
            for (size_t k = 0; k < spec; k += S) vf_store(s_im + k, vf_add(vf_load(s_im + k), vf_load(noise_cyc_.data() + k)));
        }

        for (size_t k = 0; k < spec; k += S) {
            vf mag = vf_exp(vf_max(vf_min(vf_load(s_re + k), vf_set1(6.0f)), vf_set1(-14.0f)));
            vf sn, cs;
            vf_sincos_cyc(vf_mul(vf_load(s_im + k), inv_2pi), sn, cs);
            vf_store(r_re + k, vf_mul(mag, cs));
            vf_store(r_im + k, vf_mul(mag, sn));
        }

        lanes_in(src_l, win, fft_size, xt);
        rfft.forward_real(xt, s_re, s_im);
        for (size_t k = 0; k < spec; k += S) {
            vf xr = vf_load(s_re + k), xi = vf_load(s_im + k), rr = vf_load(r_re + k), ri = vf_load(r_im + k);
            vf_store(s_re + k, vf_nmadd(xi, ri, vf_mul(xr, rr)));
            vf_store(s_im + k, vf_madd(xi, rr, vf_mul(xr, ri)));
        }
        rfft.inverse_real(s_re, s_im, xt, tmp);
        lanes_out(xt, fft_size, rows);
        for (int l = 0; l < nb; ++l) {
            const size_t off = (size_t)(sf0 + l) * hop_size;
            const float* fr = rows + (size_t)l * fft_size;
            float* acc = o.out.data() + off;
            float* wsum = o.wsum.data() + off;
            for (int t = 0; t < fft_size; ++t) {
                acc[t] += fr[t] * win[t];
                wsum[t] += win[t] * win[t];
            }
        }
        o.next += nb;
        ola_finalize(o, hop_size, fft_size);
    }

    static float fade(float x) {
        x = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
        return 0.5f - 0.5f * std::cos((float)SL_PI * x);
    }

    void sum_up() {
        const int hop = cfg_.hop;
        const int have = std::min(har_.final, noi_.final);
        const float* hout = har_.out.data() + (cfg_.synth_fft >> 1);
        const float* nout = noi_.out.data() + (cfg_.noise_fft >> 1);
        const float cap_lin = std::pow(10.0f, cfg_.noise_cap_db / 10.0f);
        const float ns2 = cfg_.noise_scale * cfg_.noise_scale;

        for (; capped_ < frames_ && (capped_ + 1) * hop <= have; ++capped_) {
            float g = 1.0f;
            if (vowel_ && cfg_.has_noise_cap_db && vowel_[capped_] > 0.5f) {
                const float* h = hout + (size_t)capped_ * hop;
                const float* n = nout + (size_t)capped_ * hop;
                double hp = 0.0, np = 0.0;
                for (int i = 0; i < hop; ++i) {
                    hp += (double)h[i] * (double)h[i];
                    np += (double)n[i] * (double)n[i];
                }
                double r = (hp * (double)cap_lin) / std::max(np * (double)ns2, 1e-20 * (double)hop);
                g = r < 1.0 ? (float)std::sqrt(r) : 1.0f;
            }
            cap_[capped_] = g;
        }

        const int upto = capped_ >= frames_ ? total_ : capped_ * hop - (hop >> 1);
        const int last = frames_ - 1;
        const float ql = (float)lead_ * (float)hop / 4.0f;
        const float qt = (float)trail_ * (float)hop / 4.0f;
        const float fl = ql > 1.0f ? ql : 1.0f;
        const float ft = qt > 1.0f ? qt : 1.0f;
        for (int i = wav_done_; i < upto; ++i) {
            float pos = ((float)i + 0.5f) / (float)hop - 0.5f;
            pos = kernels::clampf(pos, 0.0f, (float)last);
            int f = (int)pos;
            float u = pos - (float)f;
            float g = (1.0f - u) * cap_[f] + u * cap_[f < last ? f + 1 : last];
            float x = hout[i] + nout[i] * cfg_.noise_scale * g;
            if (ql > 0.0f && (float)i < 2.0f * ql) x *= fade(((float)i - ql) / fl);
            if (qt > 0.0f && (float)i > (float)total_ - 2.0f * qt - 1.0f) x *= fade(((float)total_ - qt - (float)i) / ft);
            wav_[i] = x;
        }
        if (upto > wav_done_) wav_done_ = upto;
    }

    static float window_mean(const std::vector<double>& sum, int k, int half, int cells) {
        int a = k > half ? k - half : 0;
        int b = k + half < cells ? k + half : cells;
        return (float)((sum[b] - sum[a]) / (double)(b - a));
    }

    float speech_gain(int k) const {
        int a = k > 70 ? k - 70 : 0;
        int b = k + 70 < cells_ ? k + 70 : cells_;
        int count = v_count_[b] - v_count_[a];
        float db = count ? 10.0f * std::log10((float)((v_sum_[b] - v_sum_[a]) / (double)count) + 1e-14f) : -140.0f;
        float g = 0.0f;
        if (db > -44.0f && db < -19.0f) {
            g = (-19.0f - db) * 0.42f;
            g = (g > 5.5f ? 5.5f : g) * (db < -36.0f ? (db + 44.0f) / 8.0f : 1.0f);
        } else if (db > -13.5f) {
            g = -(db + 13.5f) * 0.45f;
        }
        return std::pow(10.0f, g / 20.0f);
    }

    void level() {
        const bool end = wav_done_ >= total_;
        const int N = cells_;
        for (; c_energy_ < N && (end || (c_energy_ + 1) * cell_ <= wav_done_); ++c_energy_) {
            int a = c_energy_ * cell_, b = std::min(total_, a + cell_);
            double e = 0.0;
            for (int i = a; i < b; ++i) e += (double)wav_[i] * (double)wav_[i];
            const double mean_e = e / (double)cell_;
            e_sum_[c_energy_ + 1] = e_sum_[c_energy_] + mean_e;
            bool quiet = hiss_at(a / cfg_.hop);
            v_sum_[c_energy_ + 1] = v_sum_[c_energy_] + (quiet ? 0.0 : mean_e);
            v_count_[c_energy_ + 1] = v_count_[c_energy_] + (quiet ? 0 : 1);
        }
        int have = c_energy_;
        auto reach = [&](int k, int half) { return k < N && (have >= N || k + half <= have); };
        while (reach(c_level_, 70)) {
            int k = c_level_, e = k;
            while (e < N && hiss_at(e * cell_ / cfg_.hop)) ++e;
            if (e == k) {
                g_sum_[k + 1] = g_sum_[k] + (double)speech_gain(k);
                ++c_level_;
                continue;
            }
            if (e < N ? !reach(e, 70) : have < N) break;
            float g = e < N ? speech_gain(e) : 1.0f;
            if (k > 0) {
                float before = (float)(g_sum_[k] - g_sum_[k - 1]);
                g = (e >= N || before < g) ? before : g;
            }
            for (; k < e; ++k) g_sum_[k + 1] = g_sum_[k] + (double)g;
            c_level_ = e;
        }
        have = c_level_;
        for (; reach(c_smooth_, 30); ++c_smooth_) {
            int k = c_smooth_;
            float g = g_smooth_[k] = window_mean(g_sum_, k, 30, N);
            l_sum_[k + 1] = l_sum_[k] + (e_sum_[k + 1] - e_sum_[k]) * (double)g * (double)g;
        }
        have = c_smooth_;
        for (; reach(c_floor_, 10); ++c_floor_) {
            float db = 10.0f * std::log10(window_mean(l_sum_, c_floor_, 10, N) + 1e-14f);
            float cut = db < -52.0f ? -52.0f - db : 0.0f;
            f_sum_[c_floor_ + 1] = f_sum_[c_floor_] + (double)std::pow(10.0f, -(cut > 36.0f ? 36.0f : cut) / 20.0f);
        }
        have = c_floor_;
        for (; reach(c_total_, 4); ++c_total_) {
            g_total_[c_total_] = g_smooth_[c_total_] * window_mean(f_sum_, c_total_, 4, N);
        }
    }

    static float biquad(const float c[5], float z[2], float x) {
        float y = c[0] * x + z[0];
        z[0] = c[1] * x - c[3] * y + z[1] + 1e-20f;
        z[1] = c[2] * x - c[4] * y;
        return y;
    }

    float clearer(float x) {
        if (!clear_) return x;
        float y = biquad(tone_[1], tone_mem_[1], biquad(tone_[0], tone_mem_[0], x));
        tone_in_ += (x * x - tone_in_) * 0.012f;
        tone_out_ += (y * y - tone_out_) * 0.012f;
        float loud = (tone_in_ + 1e-12f) / (tone_out_ + 1e-12f);
        return loud < 1.0f ? y * std::sqrt(loud * std::sqrt(loud)) : y;
    }

    float softer(float x) {
        if (!has_deess_) return x;
        float low = biquad(soft_low_, soft_mem_[2], x);
        float high = x - low, p = high * high;
        soft_env_ += (p > soft_env_ ? deess_atk_ : deess_rel_) * (p - soft_env_) + 1e-20f;
        float db = 10.0f * std::log10(soft_env_ + 1e-12f);
        float cut = 0.45f / (1.0f + std::exp(-(db + 28.0f) * 0.25f));
        soft_cut_ += deess_smooth_ * (cut - soft_cut_);
        float y = low + high * (1.0f - soft_cut_);
        return biquad(soft_[1], soft_mem_[1], biquad(soft_[0], soft_mem_[0], y));
    }

    static float limit(float x) {
        float a = std::fabs(x);
        if (a <= 0.75f) return x;
        a = 0.75f + 0.23f * std::tanh((a - 0.75f) / 0.23f);
        return x < 0.0f ? -a : a;
    }
};

// In-place cell-based mastering matching Sakhiya/docs/tts.js (_levelSpeech, _cleanFloor,
// _deess, _roomNoise, peak normalization) and clearSpeech using 1 ms cells (CELL = 24 at 24 kHz).
inline bool master_audio(
    float* wav,
    int n,
    int sample_rate,
    const int32_t* hiss_ranges,
    int n_hiss_ranges,
    bool do_level,
    bool do_clean_floor,
    bool do_room_tone,
    bool is_long,
    bool do_clear_speech,
    bool do_deess = false
) {
    if (n < 0 || sample_rate <= 0 || n_hiss_ranges < 0) return false;
    if (n == 0) return true;
    if (!wav) return false;
    if (n_hiss_ranges > 0 && !hiss_ranges) return false;

    const int cell = std::max(1, (int)std::lround((double)sample_rate * 0.001));
    const int n_cells = (n + cell - 1) / cell;

    // 1. Speech leveling + silence-floor expansion in 1 ms cell space, fused into one pass.
    if (do_level || do_clean_floor) {
        float pre = 1.0f;
        if (do_level) {
            float pk = 1e-6f;
            for (int i = 0; i < n; ++i) {
                float a = std::fabs(wav[i]);
                if (a > pk) pk = a;
            }
            pre = 0.90f / pk;
        }
        const double pre2 = (double)pre * (double)pre;

        std::vector<uint8_t> cell_hiss((size_t)n_cells, 0);
        if (do_level && n_hiss_ranges > 0) {
            for (int r = 0; r < n_hiss_ranges; ++r) {
                int a = std::max(0, std::min(n, (int)hiss_ranges[r * 2]));
                int b = std::max(0, std::min(n, (int)hiss_ranges[r * 2 + 1]));
                if (a >= b) continue;
                int c0 = a / cell;
                int c1 = std::min(n_cells, (b + cell - 1) / cell);
                for (int k = c0; k < c1; ++k) cell_hiss[(size_t)k] = 1;
            }
        }

        std::vector<double> e_cell((size_t)n_cells, 0.0);
        std::vector<double> v_sum((size_t)n_cells + 1, 0.0);
        std::vector<int32_t> v_cnt((size_t)n_cells + 1, 0);
        for (int k = 0; k < n_cells; ++k) {
            const int a = k * cell;
            const int b = std::min(n, a + cell);
            const int len = std::max(1, b - a);
            double e = 0.0;
            for (int i = a; i < b; ++i) {
                double s = (double)wav[i];
                e += s * s;
            }
            const double mean_e = (e * pre2) / (double)len;
            e_cell[(size_t)k] = mean_e;
            const bool q = cell_hiss[(size_t)k] != 0;
            v_sum[(size_t)k + 1] = v_sum[(size_t)k] + (q ? 0.0 : mean_e);
            v_cnt[(size_t)k + 1] = v_cnt[(size_t)k] + (q ? 0 : 1);
        }

        std::vector<float> g_smooth((size_t)n_cells, 1.0f);
        if (do_level) {
            const int half = std::max(1, (int)std::lround(0.070 * (double)sample_rate / (double)cell));
            std::vector<float> g_cell((size_t)n_cells, 1.0f);
            for (int k = 0; k < n_cells; ++k) {
                const int a = k > half ? k - half : 0;
                const int b = k + half < n_cells ? k + half : n_cells;
                const int cnt = std::max(1, v_cnt[(size_t)b] - v_cnt[(size_t)a]);
                const double rms = std::sqrt(std::max(0.0, (v_sum[(size_t)b] - v_sum[(size_t)a]) / (double)cnt));
                const float db = 20.0f * std::log10((float)rms + 1e-7f);
                float gain_db = 0.0f;
                if (db > -44.0f && db < -19.0f) {
                    const float fade = db < -36.0f ? (db + 44.0f) / 8.0f : 1.0f;
                    const float lift = std::min(5.5f, (-19.0f - db) * 0.42f);
                    gain_db = lift * fade;
                } else if (db > -13.5f) {
                    gain_db = -(db + 13.5f) * 0.45f;
                }
                g_cell[(size_t)k] = std::pow(10.0f, gain_db / 20.0f);
            }
            for (int a = 0; a < n_cells; ++a) {
                if (!cell_hiss[(size_t)a]) continue;
                int b = a;
                while (b < n_cells && cell_hiss[(size_t)b]) ++b;
                const bool has_before = a > 0;
                const bool has_after = b < n_cells;
                float g = 1.0f;
                if (has_before && has_after) g = std::min(g_cell[(size_t)(a - 1)], g_cell[(size_t)b]);
                else if (has_before) g = g_cell[(size_t)(a - 1)];
                else if (has_after) g = g_cell[(size_t)b];
                for (int k = a; k < b; ++k) g_cell[(size_t)k] = g;
                a = b - 1;
            }
            const int s_half = std::max(1, (int)std::lround(0.030 * (double)sample_rate / (double)cell));
            std::vector<double> g_pref((size_t)n_cells + 1, 0.0);
            for (int k = 0; k < n_cells; ++k) g_pref[(size_t)k + 1] = g_pref[(size_t)k] + (double)g_cell[(size_t)k];
            for (int k = 0; k < n_cells; ++k) {
                const int a = k > s_half ? k - s_half : 0;
                const int b = k + s_half < n_cells ? k + s_half : n_cells;
                g_smooth[(size_t)k] = (float)((g_pref[(size_t)b] - g_pref[(size_t)a]) / (double)std::max(1, b - a));
            }
        }

        std::vector<float> g_total((size_t)n_cells, pre);
        if (do_clean_floor) {
            std::vector<double> l_sum((size_t)n_cells + 1, 0.0);
            for (int k = 0; k < n_cells; ++k) {
                const double gs = (double)g_smooth[(size_t)k];
                l_sum[(size_t)k + 1] = l_sum[(size_t)k] + e_cell[(size_t)k] * gs * gs;
            }
            const int f_half = std::max(1, (int)std::lround(0.010 * (double)sample_rate / (double)cell));
            constexpr float thresh_db = -52.0f;
            constexpr float ratio = 2.0f;
            std::vector<double> f_pref((size_t)n_cells + 1, 0.0);
            for (int k = 0; k < n_cells; ++k) {
                const int a = k > f_half ? k - f_half : 0;
                const int b = k + f_half < n_cells ? k + f_half : n_cells;
                const double rms = std::sqrt(std::max(0.0, (l_sum[(size_t)b] - l_sum[(size_t)a]) / (double)std::max(1, b - a)));
                const float db = 20.0f * std::log10((float)rms + 1e-7f);
                float fg = 1.0f;
                if (db < thresh_db) {
                    const float atten_db = std::min(36.0f, (thresh_db - db) * (ratio - 1.0f));
                    fg = std::pow(10.0f, -atten_db / 20.0f);
                }
                f_pref[(size_t)k + 1] = f_pref[(size_t)k] + (double)fg;
            }
            const int fs_half = std::max(1, (int)std::lround(0.004 * (double)sample_rate / (double)cell));
            for (int k = 0; k < n_cells; ++k) {
                const int a = k > fs_half ? k - fs_half : 0;
                const int b = k + fs_half < n_cells ? k + fs_half : n_cells;
                const float fs = (float)((f_pref[(size_t)b] - f_pref[(size_t)a]) / (double)std::max(1, b - a));
                g_total[(size_t)k] = pre * g_smooth[(size_t)k] * fs;
            }
        } else {
            for (int k = 0; k < n_cells; ++k) g_total[(size_t)k] = pre * g_smooth[(size_t)k];
        }

        for (int k = 0; k < n_cells; ++k) {
            const float g = g_total[(size_t)k];
            const int a = k * cell;
            const int b = std::min(n, a + cell);
            for (int i = a; i < b; ++i) wav[i] *= g;
        }
    }

    auto make_shelf = [&](double hz, double db, float out_c[5]) {
        constexpr double pi = 3.14159265358979323846;
        const double A = std::pow(10.0, db / 40.0);
        const double w = 2.0 * pi * hz / (double)sample_rate;
        const double k = std::cos(w);
        const double q = std::sqrt(A) * std::sin(w) * std::sqrt((A + 1.0 / A) * (1.0 / 0.7 - 1.0) + 2.0);
        const double a0 = (A + 1.0) - (A - 1.0) * k + q;
        out_c[0] = (float)(A * ((A + 1.0) + (A - 1.0) * k + q) / a0);
        out_c[1] = (float)(-2.0 * A * ((A - 1.0) + (A + 1.0) * k) / a0);
        out_c[2] = (float)(A * ((A + 1.0) + (A - 1.0) * k - q) / a0);
        out_c[3] = (float)(2.0 * ((A - 1.0) - (A + 1.0) * k) / a0);
        out_c[4] = (float)(((A + 1.0) - (A - 1.0) * k - q) / a0);
    };

    // 1.5. Dynamic 5 kHz de-esser + dual high-frequency shelves matching Sakhiya/docs/tts.js (_deess).
    if (do_deess) {
        constexpr double pi = 3.14159265358979323846;
        constexpr float max_red = 0.45f;
        constexpr float thresh_db = -28.0f;
        constexpr double fc = 5000.0;
        const double w0 = 2.0 * pi * fc / (double)sample_rate;
        const double cw = std::cos(w0);
        const double alpha = std::sin(w0) / (2.0 * 0.70710678118654752440);
        const double a0 = 1.0 + alpha;
        const float b0 = (float)((1.0 - cw) * 0.5 / a0);
        const float b1 = (float)((1.0 - cw) / a0);
        const float b2 = b0;
        const float a1 = (float)(-2.0 * cw / a0);
        const float a2 = (float)((1.0 - alpha) / a0);

        float s0[5], s1[5];
        make_shelf(7000.0, -2.5, s0);
        make_shelf(10500.0, -3.5, s1);

        const float atk = (float)(1.0 - std::exp(-1.0 / (0.001 * (double)sample_rate)));
        const float rel = (float)(1.0 - std::exp(-1.0 / (0.070 * (double)sample_rate)));
        const float smooth = (float)(1.0 - std::exp(-2.0 * pi * 120.0 / (double)sample_rate));

        float x1 = 0.0f, x2 = 0.0f, y1 = 0.0f, y2 = 0.0f;
        float env = 0.0f, red = 0.0f;
        float ds0_0 = 0.0f, ds0_1 = 0.0f;
        float ds1_0 = 0.0f, ds1_1 = 0.0f;

        for (int i = 0; i < n; ++i) {
            const float x = wav[i];
            const float lp = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = lp + 1e-20f;
            const float hf = x - lp;
            const float p = hf * hf;
            env += (p > env ? atk : rel) * (p - env) + 1e-20f;
            const float env_db = 10.0f * std::log10(env + 1e-12f);
            const float target = max_red / (1.0f + std::exp(-(env_db - thresh_db) * 0.25f));
            red += smooth * (target - red);
            float y = lp + hf * (1.0f - red);

            // Shelf 0: -2.5 dB at 7000 Hz (with denormal protection)
            const float v0 = y;
            y = s0[0] * v0 + ds0_0;
            ds0_0 = s0[1] * v0 - s0[3] * y + ds0_1 + 1e-20f;
            ds0_1 = s0[2] * v0 - s0[4] * y;

            // Shelf 1: -3.5 dB at 10500 Hz (with denormal protection)
            const float v1 = y;
            y = s1[0] * v1 + ds1_0;
            ds1_0 = s1[1] * v1 - s1[3] * y + ds1_1 + 1e-20f;
            ds1_1 = s1[2] * v1 - s1[4] * y;

            wav[i] = y;
        }
    }

    // 2. Room tone injection (xorshift32 seed 11, lp = 0.06, -62 dB) + peak scan.
    float peak = 1e-6f;
    if (do_room_tone) {
        uint32_t s = 11u;
        float y = 0.0f;
        const float lp = 0.06f;
        const float ra = std::pow(10.0f, -62.0f / 20.0f);
        for (int i = 0; i < n; ++i) {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            const float x = (float)((double)s / 2147483648.0 - 1.0);
            y += lp * (x - y);
            const float v = wav[i] + y * ra;
            wav[i] = v;
            const float a = std::fabs(v);
            if (a > peak) peak = a;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const float a = std::fabs(wav[i]);
            if (a > peak) peak = a;
        }
    }

    // 3. Peak normalization (0.89 long-form, 0.90 short-form) + optional clearSpeech biquad limiter.
    const float target_pk = is_long ? 0.89f : 0.90f;
    const float sc = target_pk / peak;

    if (!do_clear_speech) {
        for (int i = 0; i < n; ++i) {
            float v = wav[i] * sc;
            if (v < -1.0f) v = -1.0f;
            else if (v > 1.0f) v = 1.0f;
            wav[i] = v;
        }
        return true;
    }

    float c0[5], c1[5];
    make_shelf(1900.0, 6.0, c0);
    make_shelf(8500.0, -5.0, c1);
    float z0_0 = 0.0f, z0_1 = 0.0f;
    float z1_0 = 0.0f, z1_1 = 0.0f;
    float was = 0.0f, now = 0.0f;

    for (int i = 0; i < n; ++i) {
        float x = wav[i] * sc;
        if (x < -1.0f) x = -1.0f;
        else if (x > 1.0f) x = 1.0f;

        // Biquad 0: +6 dB high shelf at 1900 Hz (with denormal protection)
        float y = c0[0] * x + z0_0;
        z0_0 = c0[1] * x - c0[3] * y + z0_1 + 1e-20f;
        z0_1 = c0[2] * x - c0[4] * y;

        // Biquad 1: -5 dB high shelf at 8500 Hz (with denormal protection)
        const float v1 = y;
        y = c1[0] * v1 + z1_0;
        z1_0 = c1[1] * v1 - c1[3] * y + z1_1 + 1e-20f;
        z1_1 = c1[2] * v1 - c1[4] * y;

        was += (x * x - was) * 0.012f;
        now += (y * y - now) * 0.012f;
        const float loud = (was + 1e-12f) / (now + 1e-12f);
        if (loud < 1.0f) y *= std::sqrt(loud * std::sqrt(loud));

        const float a = std::fabs(y);
        if (a > 0.75f) {
            const float lim = 0.75f + 0.15f * std::tanh((a - 0.75f) / 0.15f);
            y = y < 0.0f ? -lim : lim;
        }
        if (y < -1.0f) y = -1.0f;
        else if (y > 1.0f) y = 1.0f;
        wav[i] = y;
    }
    return true;
}

} // namespace SAKHIYA_LAYA_NS

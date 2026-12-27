// Runs the output processing a Laya export carries in its GGUF ("laya.post").
//
// The networks of a Laya voice are the same from one release to the next; what changes is the arithmetic around them
// (pitch smoothing, voicing rules, onset ramps, cepstrum folding ...). The converter writes that arithmetic, taken
// node by node from the ONNX graph, as a short list of tensor operations, and this file runs it. A new recipe then
// needs a new GGUF and nothing else: no new engine, no new WASM.
//
// Text format, one item per line, values numbered 0,1,2... in order of appearance:
//   in  <name>                         pros harm noise vowel_mask pitch_range frame_feat
//   cf  <nd> <dims...> <hex32...>      float32 constant, IEEE bits
//   ci  <nd> <dims...> <ints...>       int64 / bool constant
//   <op> <n_attr> <attrs...> <n_in> <value ids...>
//   out <name> <value id>              cond h n f0 voiced  (makes no value; "cond" ends the first half)
// Anything unknown or out of shape is refused at load, and the site then uses the ONNX files.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#ifndef SAKHIYA_LAYA_NS
#define SAKHIYA_LAYA_NS sakhiya_laya
#endif

namespace SAKHIYA_LAYA_NS {

class LayaPost {
public:
    static constexpr int MAX_ND = 6;
    static constexpr size_t MAX_ITEMS = 2048, MAX_NUMEL = (size_t)1 << 24, MAX_TEXT = (size_t)1 << 20;

    bool active() const { return !items_.empty(); }
    bool has_voiced() const { return out_[VOICED] >= 0; }
    void clear() { *this = LayaPost(); }

    bool parse(const std::string& text) {
        clear();
        if (text.empty() || text.size() > MAX_TEXT) return false;
        bool cond_done = false;
        for (size_t at = 0; at < text.size();) {
            const size_t nl = std::min(text.find('\n', at), text.size());
            Words s{text.data() + at, text.data() + nl};
            at = nl + 1;
            std::string op;
            if (!s.word(op)) continue;
            if (items_.size() >= MAX_ITEMS) return fail();
            const int n_vals = (int)items_.size();
            if (op == "out") {
                std::string name; int id = -1;
                if (!s.word(name) || !s.num(id) || id < 0 || id >= n_vals) return fail();
                int o = find(name, OUT_NAMES, N_OUT);
                if (o < 0 || out_[o] >= 0) return fail();
                out_[o] = id;
                if (o == COND) { cond_done = true; split_ = n_vals; }
                continue;
            }
            Item it;
            if (op == "in") {
                std::string name;
                if (!s.word(name)) return fail();
                it.input = find(name, IN_NAMES, N_IN);
                if (it.input < 0 || ((it.input == HARM || it.input == NOISE) && !cond_done)) return fail();
            } else if (op == "cf" || op == "ci") {
                it.is_const = true;
                it.k.is_int = op == "ci";
                if (!s.num(it.k.nd) || it.k.nd < 0 || it.k.nd > MAX_ND) return fail();
                size_t n = 1;
                for (int d = 0; d < it.k.nd; ++d) {
                    if (!s.num(it.k.d[d]) || it.k.d[d] < 0 || it.k.d[d] > (int64_t)MAX_TEXT) return fail();
                    n *= (size_t)it.k.d[d];
                    if (n > MAX_TEXT) return fail();
                }
                for (size_t i = 0; i < n; ++i) {
                    if (it.k.is_int) {
                        int64_t v;
                        if (!s.num(v)) return fail();
                        it.k.i.push_back(v);
                    } else {
                        uint32_t bits; float v;
                        if (!s.hex(bits)) return fail();
                        std::memcpy(&v, &bits, 4);
                        it.k.f.push_back(v);
                    }
                }
            } else {
                it.op = find(op, OP_NAMES, N_OPS);
                int na = 0, ni = 0;
                if (it.op < 0 || !s.num(na) || na < 0 || na > 64) return fail();
                for (int i = 0; i < na; ++i) { int64_t v; if (!s.num(v)) return fail(); it.attr.push_back(v); }
                if (!s.num(ni) || ni < 1 || ni > 64) return fail();
                for (int i = 0; i < ni; ++i) {
                    int v;
                    if (!s.num(v) || v < 0 || v >= n_vals) return fail();
                    it.src.push_back(v);
                    items_[v].last_use = n_vals;
                }
            }
            std::string rest;
            if (s.word(rest)) return fail();
            items_.push_back(std::move(it));
        }
        for (int o : {COND, H, N, F0}) if (out_[o] < 0) return fail();
        for (int o = 0; o < N_OUT; ++o) if (out_[o] >= 0) items_[out_[o]].last_use = 1 << 30;
        vals_.resize(items_.size());
        return true;
    }

    // Shape-check the whole program before the voice is accepted.
    bool dry_run(int hw, int nw) {
        for (int T : {1, 2, 7}) {
            std::vector<float> pros(T * 3, 0.1f), vm(T, 1.0f), ff(T * 3, 0.5f), h(T * hw, 0.1f), n(T * nw, 0.1f), c(T * 3), f0(T), v(T);
            if (!run_cond(pros.data(), vm.data(), ff.data(), 1.0f, T, c.data())) return false;
            if (!run_out(h.data(), n.data(), hw, nw, T, f0.data(), v.data())) return false;
        }
        return true;
    }

    // First half: prosody head -> what the acoustic network is conditioned on.
    bool run_cond(const float* pros, const float* vowel_mask, const float* frame_feat, float pitch_range, int T, float* cond) {
        for (size_t i = 0; i < vals_.size(); ++i) release((int)i);
        in_[PROS] = {pros, 3, {1, T, 3}};
        in_[VOWEL] = {vowel_mask, 2, {1, T, 0}};
        in_[RANGE] = {&(range_ = pitch_range), 0, {0, 0, 0}};
        in_[FEAT] = {frame_feat, 3, {1, T, 3}};
        return run(0, split_) && take(COND, cond, 3, T, 3);
    }

    // Second half: raw harmonic / noise heads (overwritten in place) -> what the vocoder gets.
    bool run_out(float* h, float* n, int hw, int nw, int T, float* f0, float* voiced) {
        in_[HARM] = {h, 3, {1, T, hw}};
        in_[NOISE] = {n, 3, {1, T, nw}};
        if (!run(split_, (int)items_.size())) return false;
        return take(H, h, 3, T, hw) && take(N, n, 3, T, nw) && take(F0, f0, 2, T, 0)
            && (!voiced || out_[VOICED] < 0 || take(VOICED, voiced, 2, T, 0));
    }

private:
    enum { PROS, HARM, NOISE, VOWEL, RANGE, FEAT, N_IN };
    enum { COND, H, N, F0, VOICED, N_OUT };
    enum Op {
        NEG, ABS, EXP, LOG, SQRT, SIGMOID, TANH, SIN, COS, FLOOR, CEIL, ROUND, NOT,
        ADD, SUB, MUL, DIV, MIN, MAX, POW, GT, GE, LT, LE, EQ, AND, OR,
        WHERE, CAST, SLICE, CONCAT, GATHER, RESHAPE, UNSQUEEZE, SQUEEZE, TRANSPOSE, SHAPE, FILL, EXPAND,
        SUM, MEAN, RMAX, RMIN, CUMSUM, CONV1D, PAD, N_OPS
    };
    static constexpr const char* IN_NAMES[N_IN] = {"pros", "harm", "noise", "vowel_mask", "pitch_range", "frame_feat"};
    static constexpr const char* OUT_NAMES[N_OUT] = {"cond", "h", "n", "f0", "voiced"};
    static constexpr const char* OP_NAMES[N_OPS] = {
        "neg", "abs", "exp", "log", "sqrt", "sigmoid", "tanh", "sin", "cos", "floor", "ceil", "round", "not",
        "add", "sub", "mul", "div", "min", "max", "pow", "gt", "ge", "lt", "le", "eq", "and", "or",
        "where", "cast", "slice", "concat", "gather", "reshape", "unsqueeze", "squeeze", "transpose", "shape", "fill", "expand",
        "sum", "mean", "rmax", "rmin", "cumsum", "conv1d", "pad"};

    // Space-separated words of one line. No iostreams: they would double the size of the WASM.
    struct Words {
        const char *p, *end;
        bool word(std::string& w) {
            while (p < end && *p == ' ') ++p;
            const char* b = p;
            while (p < end && *p != ' ') ++p;
            w.assign(b, p);
            return p > b;
        }
        template <class T>
        bool num(T& out) {
            std::string w;
            if (!word(w)) return false;
            const bool neg = w[0] == '-';
            if (w.size() == (size_t)neg || w.size() > 12) return false;
            int64_t v = 0;
            for (size_t i = neg; i < w.size(); ++i) { if (w[i] < '0' || w[i] > '9') return false; v = v * 10 + (w[i] - '0'); }
            out = (T)(neg ? -v : v);
            return (int64_t)out == (neg ? -v : v);
        }
        bool hex(uint32_t& out) {
            std::string w;
            if (!word(w) || w.size() != 8) return false;
            out = 0;
            for (char c : w) {
                const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
                if (d < 0) return false;
                out = out << 4 | (uint32_t)d;
            }
            return true;
        }
    };
    struct Val {
        bool is_int = false;
        int nd = 0;
        int64_t d[MAX_ND] = {};
        std::vector<float> f;
        std::vector<int64_t> i;
        size_t numel() const { size_t n = 1; for (int k = 0; k < nd; ++k) n *= (size_t)d[k]; return n; }
    };
    struct Item {
        int op = -1, input = -1, last_use = -1;
        bool is_const = false;
        std::vector<int64_t> attr;
        std::vector<int> src;
        Val k;
    };
    struct In { const float* p = nullptr; int nd = 0; int64_t d[3] = {}; };

    std::vector<Item> items_;
    std::vector<Val> vals_;
    std::vector<std::vector<float>> spare_;  // buffers of finished values, used again
    int out_[N_OUT] = {-1, -1, -1, -1, -1};
    int split_ = 0;
    In in_[N_IN];
    float range_ = 1.0f;

    static int find(const std::string& s, const char* const* names, int n) {
        for (int i = 0; i < n; ++i) if (s == names[i]) return i;
        return -1;
    }
    bool fail() { clear(); return false; }

    const Val& val(int id) const { return items_[id].is_const ? items_[id].k : vals_[id]; }

    void release(int id) {
        Val& v = vals_[id];
        if (v.f.capacity()) spare_.push_back(std::move(v.f));
        v.f = std::vector<float>();
        v.i = std::vector<int64_t>();
        v.nd = 0;
    }

    // Allocate a value from its shape; false when the shape is not one we can hold.
    bool make(Val& o, bool is_int) {
        if (o.nd < 0 || o.nd > MAX_ND) return false;
        size_t n = 1;
        for (int k = 0; k < o.nd; ++k) {
            if (o.d[k] < 0 || o.d[k] > (int64_t)MAX_NUMEL) return false;
            n *= (size_t)o.d[k];
            if (n > MAX_NUMEL) return false;
        }
        o.is_int = is_int;
        if (is_int) { o.i.assign(n, 0); return true; }
        if (!spare_.empty()) { o.f = std::move(spare_.back()); spare_.pop_back(); }
        o.f.resize(n);
        return true;
    }

    static bool broadcast(const Val& a, const Val& b, Val& o) {
        o.nd = std::max(a.nd, b.nd);
        for (int k = 0; k < o.nd; ++k) {
            int64_t x = k < o.nd - a.nd ? 1 : a.d[k - (o.nd - a.nd)], y = k < o.nd - b.nd ? 1 : b.d[k - (o.nd - b.nd)];
            if (x != y && x != 1 && y != 1) return false;
            o.d[k] = x == 1 ? y : x;
        }
        return true;
    }
    // Strides of `a` seen through the shape of `o` (0 along broadcast axes).
    static void strides(const Val& a, const Val& o, int64_t* st) {
        int64_t s = 1;
        for (int k = o.nd - 1; k >= 0; --k) {
            int j = k - (o.nd - a.nd);
            st[k] = (j < 0 || a.d[j] == 1) ? 0 : s;
            if (j >= 0) s *= a.d[j];
        }
    }
    // Visit `o` row by row: fn(out offset, row length, offset and step of each of the K inputs).
    template <int K, class F>
    static void rows(const Val& o, const Val* const (&in)[K], F fn) {
        int64_t st[K][MAX_ND] = {}, at[MAX_ND] = {}, off[K] = {}, step[K] = {};
        for (int j = 0; j < K; ++j) { strides(*in[j], o, st[j]); step[j] = o.nd ? st[j][o.nd - 1] : 0; }
        const size_t total = o.numel(), len = o.nd ? (size_t)o.d[o.nd - 1] : 1;
        for (size_t pos = 0; pos < total; pos += len) {
            fn(pos, len, off, step);
            for (int k = o.nd - 2; k >= 0; --k) {
                for (int j = 0; j < K; ++j) off[j] += st[j][k];
                if (++at[k] < o.d[k]) break;
                for (int j = 0; j < K; ++j) off[j] -= st[j][k] * o.d[k];
                at[k] = 0;
            }
        }
    }
    template <class A, class R, class F>
    static void zip(const Val& o, const Val& a, const Val& b, const A* pa, const A* pb, R* po, F fn) {
        const Val* const in[2] = {&a, &b};
        rows<2>(o, in, [&](size_t pos, size_t len, const int64_t* off, const int64_t* step) {
            const A *x = pa + off[0], *y = pb + off[1];
            R* z = po + pos;
            const int64_t sx = step[0], sy = step[1];
            if (sx == 1 && sy == 1) for (size_t i = 0; i < len; ++i) z[i] = fn(x[i], y[i]);
            else for (size_t i = 0; i < len; ++i) z[i] = fn(x[(int64_t)i * sx], y[(int64_t)i * sy]);
        });
    }

    template <class T>
    static T arith(int op, T a, T b) {
        switch (op) {
            case ADD: return a + b;
            case SUB: return a - b;
            case MUL: return a * b;
            case MIN: return b < a ? b : a;
            default: return a < b ? b : a;
        }
    }
    template <class T>
    static bool compare(int op, T a, T b) {
        switch (op) {
            case GT: return a > b;
            case GE: return a >= b;
            case LT: return a < b;
            case LE: return a <= b;
            default: return a == b;
        }
    }
    static int64_t wrap(int64_t a, int64_t b, int op) {  // integers wrap instead of overflowing
        uint64_t x = (uint64_t)a, y = (uint64_t)b;
        return (int64_t)(op == ADD ? x + y : op == SUB ? x - y : x * y);
    }

    bool take(int which, float* dst, int nd, int T, int w) const {
        const Val& v = val(out_[which]);
        if (v.nd != nd || v.d[0] != 1 || v.d[1] != T || (nd == 3 && v.d[2] != w)) return false;
        const size_t n = v.numel();
        if (v.is_int) for (size_t i = 0; i < n; ++i) dst[i] = (float)v.i[i];
        else std::memcpy(dst, v.f.data(), n * sizeof(float));
        return true;
    }

    bool run(int from, int to) {
        for (int id = from; id < to; ++id) {
            const Item& it = items_[id];
            if (it.is_const) continue;
            Val& o = vals_[id];
            if (it.input >= 0) {
                const In& s = in_[it.input];
                if (!s.p) return false;
                o.nd = s.nd;
                for (int k = 0; k < s.nd; ++k) o.d[k] = s.d[k];
                if (!make(o, false)) return false;
                std::copy(s.p, s.p + o.numel(), o.f.begin());
                continue;
            }
            if (!step(it, o)) return false;
            for (int s : it.src) if (items_[s].last_use == id && !items_[s].is_const) release(s);
        }
        return true;
    }

    static bool axis_of(int64_t a, int nd, int& out) {
        if (a < 0) a += nd;
        out = (int)a;
        return a >= 0 && a < nd;
    }

    bool step(const Item& it, Val& o) {
        const Val& a = val(it.src[0]);
        const size_t n_in = it.src.size(), n_attr = it.attr.size();
        const auto& at = it.attr;
        const int op = it.op;

        if (op == NOT) {
            if (n_in != 1 || !a.is_int) return false;
            copy_shape(a, o);
            if (!make(o, true)) return false;
            for (size_t i = 0; i < o.i.size(); ++i) o.i[i] = !a.i[i];
            return true;
        }
        if (op <= ROUND) {
            if (n_in != 1 || a.is_int) return false;
            copy_shape(a, o);
            if (!make(o, false)) return false;
            const size_t n = o.f.size();
            const float* x = a.f.data();
            float* z = o.f.data();
            switch (op) {
                case NEG: for (size_t i = 0; i < n; ++i) z[i] = -x[i]; break;
                case ABS: for (size_t i = 0; i < n; ++i) z[i] = std::fabs(x[i]); break;
                case EXP: for (size_t i = 0; i < n; ++i) z[i] = std::exp(x[i]); break;
                case LOG: for (size_t i = 0; i < n; ++i) z[i] = std::log(x[i]); break;
                case SQRT: for (size_t i = 0; i < n; ++i) z[i] = std::sqrt(x[i]); break;
                case SIGMOID: for (size_t i = 0; i < n; ++i) z[i] = 1.0f / (1.0f + std::exp(-x[i])); break;
                case TANH: for (size_t i = 0; i < n; ++i) z[i] = std::tanh(x[i]); break;
                case SIN: for (size_t i = 0; i < n; ++i) z[i] = std::sin(x[i]); break;
                case COS: for (size_t i = 0; i < n; ++i) z[i] = std::cos(x[i]); break;
                case FLOOR: for (size_t i = 0; i < n; ++i) z[i] = std::floor(x[i]); break;
                case CEIL: for (size_t i = 0; i < n; ++i) z[i] = std::ceil(x[i]); break;
                default: for (size_t i = 0; i < n; ++i) z[i] = std::nearbyint(x[i]); break;
            }
            return true;
        }
        if (op <= OR) {
            if (n_in != 2) return false;
            const Val& b = val(it.src[1]);
            if (a.is_int != b.is_int || !broadcast(a, b, o)) return false;
            const bool to_int = op >= GT || a.is_int;
            if (!make(o, to_int)) return false;
            const float *fa = a.f.data(), *fb = b.f.data();
            const int64_t *ia = a.i.data(), *ib = b.i.data();
            if (op == AND || op == OR) {
                if (!a.is_int) return false;
                zip(o, a, b, ia, ib, o.i.data(), [op](int64_t x, int64_t y) { return (int64_t)(op == AND ? (x && y) : (x || y)); });
            } else if (op >= GT) {
                if (a.is_int) zip(o, a, b, ia, ib, o.i.data(), [op](int64_t x, int64_t y) { return (int64_t)compare(op, x, y); });
                else zip(o, a, b, fa, fb, o.i.data(), [op](float x, float y) { return (int64_t)compare(op, x, y); });
            } else if (a.is_int) {
                if (op == DIV || op == POW) return false;
                zip(o, a, b, ia, ib, o.i.data(), [op](int64_t x, int64_t y) { return op <= MUL ? wrap(x, y, op) : arith(op, x, y); });
            } else if (op == ADD) zip(o, a, b, fa, fb, o.f.data(), [](float x, float y) { return x + y; });
            else if (op == MUL) zip(o, a, b, fa, fb, o.f.data(), [](float x, float y) { return x * y; });
            else if (op == DIV) zip(o, a, b, fa, fb, o.f.data(), [](float x, float y) { return x / y; });
            else if (op == POW) zip(o, a, b, fa, fb, o.f.data(), [](float x, float y) { return std::pow(x, y); });
            else zip(o, a, b, fa, fb, o.f.data(), [op](float x, float y) { return arith(op, x, y); });
            return true;
        }

        switch (op) {
        case WHERE: {
            if (n_in != 3) return false;
            const Val &x = val(it.src[1]), &y = val(it.src[2]);
            Val s;
            if (!a.is_int || x.is_int != y.is_int || !broadcast(x, y, s) || !broadcast(a, s, o) || !make(o, x.is_int)) return false;
            const Val* const in[3] = {&a, &x, &y};
            rows<3>(o, in, [&](size_t pos, size_t len, const int64_t* off, const int64_t* st) {
                for (size_t i = 0; i < len; ++i) {
                    const bool c = a.i[off[0] + (int64_t)i * st[0]] != 0;
                    const int64_t p = c ? off[1] + (int64_t)i * st[1] : off[2] + (int64_t)i * st[2];
                    if (x.is_int) o.i[pos + i] = c ? x.i[p] : y.i[p];
                    else o.f[pos + i] = c ? x.f[p] : y.f[p];
                }
            });
            return true;
        }
        case CAST: {  // attr: 0 float, 1 int, 2 bool
            if (n_in != 1 || n_attr != 1) return false;
            copy_shape(a, o);
            if (!make(o, at[0] != 0)) return false;
            const size_t n = a.numel();
            for (size_t i = 0; i < n; ++i) {
                if (at[0] == 0) o.f[i] = a.is_int ? (float)a.i[i] : a.f[i];
                else if (at[0] == 2) o.i[i] = a.is_int ? a.i[i] != 0 : a.f[i] != 0.0f;
                else if (a.is_int) o.i[i] = a.i[i];
                else o.i[i] = std::fabs(a.f[i]) < 9e18f ? (int64_t)a.f[i] : 0;
            }
            return true;
        }
        case SLICE: {  // attrs: axis, start, end, step (> 0)
            int ax;
            if (n_in != 1 || n_attr != 4 || !axis_of(at[0], a.nd, ax) || at[3] < 1) return false;
            const int64_t len = a.d[ax];
            auto clip = [len](int64_t v) { return std::min(std::max<int64_t>(v < 0 ? v + len : v, 0), len); };
            const int64_t s = clip(at[1]), e = clip(at[2]);
            copy_shape(a, o);
            o.d[ax] = e > s ? (e - s - 1) / at[3] + 1 : 0;
            return make(o, a.is_int) && pick(a, o, ax, [&](int64_t k) { return s + k * at[3]; });
        }
        case GATHER: {  // attrs: axis, keep axis?, indices...
            int ax;
            if (n_in != 1 || n_attr < 3 || !axis_of(at[0], a.nd, ax)) return false;
            const int64_t cnt = (int64_t)n_attr - 2;
            if (!at[1] && cnt != 1) return false;
            for (int64_t k = 0; k < cnt; ++k) if (at[k + 2] < -a.d[ax] || at[k + 2] >= a.d[ax]) return false;
            copy_shape(a, o);
            o.d[ax] = cnt;
            if (!make(o, a.is_int) || !pick(a, o, ax, [&](int64_t k) { return at[k + 2] < 0 ? at[k + 2] + a.d[ax] : at[k + 2]; })) return false;
            if (!at[1]) { for (int k = ax; k + 1 < o.nd; ++k) o.d[k] = o.d[k + 1]; --o.nd; }
            return true;
        }
        case PAD: {  // attrs: axis, before, after, mode (0 value, 1 edge, 2 reflect); value in input 2
            int ax;
            if (n_in != 2 || n_attr != 4 || a.is_int || !axis_of(at[0], a.nd, ax) || at[1] < 0 || at[2] < 0 || at[1] > 65536 || at[2] > 65536) return false;
            const Val& v = val(it.src[1]);
            const int64_t len = a.d[ax];
            if (v.is_int || v.numel() != 1 || (at[3] != 0 && len < 1)) return false;
            if (at[3] == 2 && (at[1] >= len || at[2] >= len)) return false;
            copy_shape(a, o);
            o.d[ax] = at[1] + len + at[2];
            const float fillv = v.f[0];
            return make(o, false) && pick(a, o, ax, [&](int64_t k) {
                const int64_t p = k - at[1];
                if (p >= 0 && p < len) return p;
                if (at[3] == 0) return (int64_t)-1;
                if (at[3] == 1) return p < 0 ? (int64_t)0 : len - 1;
                return p < 0 ? -p : 2 * (len - 1) - p;
            }, fillv);
        }
        case CONCAT: {
            int ax;
            if (n_attr != 1 || !axis_of(at[0], a.nd, ax)) return false;
            copy_shape(a, o);
            for (size_t j = 1; j < n_in; ++j) {
                const Val& b = val(it.src[j]);
                if (b.nd != a.nd || b.is_int != a.is_int) return false;
                for (int k = 0; k < a.nd; ++k) if (k != ax && b.d[k] != a.d[k]) return false;
                o.d[ax] += b.d[ax];
            }
            if (!make(o, a.is_int)) return false;
            size_t outer = 1, inner = 1, pos = 0;
            for (int k = 0; k < ax; ++k) outer *= (size_t)a.d[k];
            for (int k = ax + 1; k < a.nd; ++k) inner *= (size_t)a.d[k];
            for (size_t r = 0; r < outer; ++r)
                for (int s : it.src) {
                    const Val& b = val(s);
                    const size_t len = (size_t)b.d[ax] * inner;
                    if (a.is_int) std::copy_n(b.i.begin() + r * len, len, o.i.begin() + pos);
                    else std::copy_n(b.f.begin() + r * len, len, o.f.begin() + pos);
                    pos += len;
                }
            return true;
        }
        case RESHAPE: case UNSQUEEZE: case SQUEEZE: {
            if (n_in != 1 || n_attr > MAX_ND) return false;
            if (op == RESHAPE) {  // attrs: new shape, 0 = keep, -1 = the rest
                o.nd = (int)n_attr;
                int64_t known = 1; int rest = -1;
                for (int k = 0; k < o.nd; ++k) {
                    int64_t v = at[k];
                    if (v == 0) { if (k >= a.nd) return false; v = a.d[k]; }
                    if (v == -1) { if (rest >= 0) return false; rest = k; v = 1; }
                    if (v < 0 || v > (int64_t)MAX_NUMEL || known > (int64_t)MAX_NUMEL) return false;
                    o.d[k] = v; known *= v;
                }
                if (rest >= 0) { if (known == 0) return false; o.d[rest] = (int64_t)a.numel() / known; }
            } else {
                bool mark[MAX_ND] = {};
                const int nd = op == UNSQUEEZE ? a.nd + (int)n_attr : a.nd;
                if (nd > MAX_ND) return false;
                for (int64_t v : at) { int k; if (!axis_of(v, nd, k) || mark[k]) return false; mark[k] = true; }
                o.nd = 0;
                for (int k = 0, j = 0; k < nd; ++k) {
                    if (op == UNSQUEEZE) o.d[o.nd++] = mark[k] ? 1 : a.d[j++];
                    else if (!mark[k]) o.d[o.nd++] = a.d[k];
                    else if (a.d[k] != 1) return false;
                }
            }
            if (o.numel() != a.numel() || !make(o, a.is_int)) return false;
            if (a.is_int) o.i = a.i; else std::copy(a.f.begin(), a.f.begin() + a.numel(), o.f.begin());
            return true;
        }
        case TRANSPOSE: {
            if (n_in != 1 || (int)n_attr != a.nd) return false;
            int64_t src[MAX_ND] = {}, st[MAX_ND] = {}, idx[MAX_ND] = {}, s = 1;
            bool seen[MAX_ND] = {};
            for (int k = a.nd - 1; k >= 0; --k) { src[k] = s; s *= a.d[k]; }
            o.nd = a.nd;
            for (int k = 0; k < a.nd; ++k) {
                if (at[k] < 0 || at[k] >= a.nd || seen[at[k]]) return false;
                seen[at[k]] = true; o.d[k] = a.d[at[k]]; st[k] = src[at[k]];
            }
            if (!make(o, a.is_int)) return false;
            const size_t n = a.numel();
            int64_t p = 0;
            for (size_t i = 0; i < n; ++i) {
                if (a.is_int) o.i[i] = a.i[p]; else o.f[i] = a.f[p];
                for (int k = o.nd - 1; k >= 0; --k) {
                    p += st[k];
                    if (++idx[k] < o.d[k]) break;
                    p -= st[k] * o.d[k]; idx[k] = 0;
                }
            }
            return true;
        }
        case SHAPE: {
            if (n_in != 1 || n_attr) return false;
            o.nd = 1; o.d[0] = a.nd;
            if (!make(o, true)) return false;
            for (int k = 0; k < a.nd; ++k) o.i[k] = a.d[k];
            return true;
        }
        case FILL: case EXPAND: {  // fill: shape, value.  expand: value, shape
            if (n_in != 2) return false;
            const Val &sh = val(it.src[op == FILL ? 0 : 1]), &v = val(it.src[op == FILL ? 1 : 0]);
            if (!sh.is_int || sh.nd != 1 || sh.d[0] > MAX_ND || (op == FILL && v.numel() != 1)) return false;
            Val want;
            want.nd = (int)sh.d[0];
            for (int k = 0; k < want.nd; ++k) { want.d[k] = sh.i[k]; if (sh.i[k] < 0) return false; }
            if (op == FILL) copy_shape(want, o);
            else if (!broadcast(v, want, o)) return false;
            if (!make(o, v.is_int)) return false;
            if (op == FILL) {
                if (v.is_int) std::fill(o.i.begin(), o.i.end(), v.i[0]); else std::fill(o.f.begin(), o.f.end(), v.f[0]);
                return true;
            }
            const Val* const in[1] = {&v};
            rows<1>(o, in, [&](size_t pos, size_t len, const int64_t* off, const int64_t* st) {
                for (size_t i = 0; i < len; ++i) {
                    if (v.is_int) o.i[pos + i] = v.i[off[0] + (int64_t)i * st[0]];
                    else o.f[pos + i] = v.f[off[0] + (int64_t)i * st[0]];
                }
            });
            return true;
        }
        case SUM: case MEAN: case RMAX: case RMIN: case CUMSUM: {  // attrs: axis, keep dims (cumsum: axis, 1)
            int ax;
            if (n_in != 1 || n_attr != 2 || a.is_int || !axis_of(at[0], a.nd, ax)) return false;
            const int64_t len = a.d[ax];
            if (len < 1 && op != SUM && op != CUMSUM) return false;
            copy_shape(a, o);
            if (op != CUMSUM) o.d[ax] = 1;
            if (!make(o, false)) return false;
            size_t outer = 1, inner = 1;
            for (int k = 0; k < ax; ++k) outer *= (size_t)a.d[k];
            for (int k = ax + 1; k < a.nd; ++k) inner *= (size_t)a.d[k];
            for (size_t r = 0; r < outer; ++r)
                for (size_t c = 0; c < inner; ++c) {
                    const float* x = a.f.data() + r * (size_t)len * inner + c;
                    double acc = 0.0;
                    float best = len ? x[0] : 0.0f;
                    for (int64_t k = 0; k < len; ++k) {
                        const float v = x[(size_t)k * inner];
                        acc += v;
                        best = op == RMIN ? std::min(best, v) : std::max(best, v);
                        if (op == CUMSUM) o.f[(r * (size_t)len + (size_t)k) * inner + c] = (float)acc;
                    }
                    if (op != CUMSUM) o.f[r * inner + c] = op == SUM ? (float)acc : op == MEAN ? (float)(acc / (double)len) : best;
                }
            if (op != CUMSUM && !at[1]) { for (int k = ax; k + 1 < o.nd; ++k) o.d[k] = o.d[k + 1]; --o.nd; }
            return true;
        }
        case CONV1D: {  // x [1, C, L], w [O, C / groups, K]; attrs: pad left, pad right, stride, dilation, groups
            if (n_in != 2 || n_attr != 5 || a.is_int || a.nd != 3 || a.d[0] != 1) return false;
            const Val& w = val(it.src[1]);
            const int64_t pl = at[0], pr = at[1], sd = at[2], dl = at[3], g = at[4];
            if (w.is_int || w.nd != 3 || pl < 0 || pr < 0 || pl > 65536 || pr > 65536 || sd < 1 || dl < 1 || dl > 65536 || g < 1) return false;
            const int64_t O = w.d[0], ci = w.d[1], K = w.d[2], L = a.d[2];
            if (O < 1 || ci < 1 || K < 1 || O % g || ci * g != a.d[1]) return false;
            const int64_t room = L + pl + pr - dl * (K - 1) - 1;
            if (room < 0) return false;
            o.nd = 3; o.d[0] = 1; o.d[1] = O; o.d[2] = room / sd + 1;
            if (!make(o, false)) return false;
            for (int64_t c = 0; c < O; ++c)
                for (int64_t t = 0; t < o.d[2]; ++t) {
                    float acc = 0.0f;
                    for (int64_t i = 0; i < ci; ++i) {
                        const float* x = a.f.data() + ((c / (O / g)) * ci + i) * L;
                        const float* k = w.f.data() + (c * ci + i) * K;
                        for (int64_t j = 0; j < K; ++j) {
                            const int64_t p = t * sd - pl + j * dl;
                            if (p >= 0 && p < L) acc += x[p] * k[j];
                        }
                    }
                    o.f[(size_t)(c * o.d[2] + t)] = acc;
                }
            return true;
        }
        default: return false;
        }
    }

    static void copy_shape(const Val& a, Val& o) {
        o.nd = a.nd;
        for (int k = 0; k < MAX_ND; ++k) o.d[k] = a.d[k];
    }

    // o[..., k, ...] = a[..., at(k), ...] along axis ax; at(k) < 0 writes `fillv`.
    template <class F>
    static bool pick(const Val& a, Val& o, int ax, F at, float fillv = 0.0f) {
        size_t outer = 1, inner = 1;
        for (int k = 0; k < ax; ++k) outer *= (size_t)a.d[k];
        for (int k = ax + 1; k < a.nd; ++k) inner *= (size_t)a.d[k];
        const size_t la = (size_t)a.d[ax], lo = (size_t)o.d[ax];
        for (size_t r = 0; r < outer; ++r)
            for (size_t k = 0; k < lo; ++k) {
                const int64_t p = at((int64_t)k);
                const size_t dst = (r * lo + k) * inner, src = (r * la + (size_t)std::max<int64_t>(p, 0)) * inner;
                if (a.is_int) std::copy_n(a.i.begin() + src, inner, o.i.begin() + dst);
                else if (p < 0) std::fill_n(o.f.begin() + dst, inner, fillv);
                else std::copy_n(a.f.begin() + src, inner, o.f.begin() + dst);
            }
        return true;
    }
};

}  // namespace SAKHIYA_LAYA_NS

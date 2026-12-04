#!/usr/bin/env python3
"""Sakhiya Studio — shared audio pipeline for every episode / video / film.

  python3 studio/audio.py PROJECT_DIR            (reads PROJECT_DIR/script.json + build/sources.json, writes PROJECT_DIR/build/)

script.json: {"voice": {"model": "docs/models_sakhiya_new2b", "rate": 1.05}, "scenes": [{"id","kind","hue","pre","post","music","floor_db","items":[...]}]}
items: {"t":"line","id","ne","en","tts"}  narration (Sakhiya VocaRenderer prosody-planned, sentence-by-sentence, tail-guarded)
       {"t":"clip","key","label","gap"}    comparison clip from build/sources.json (every clip loudness-matched to -14 LUFS, raw otherwise)
       {"t":"sfx","name","dt"}  {"t":"pause","d"}
Outputs: timeline.json (scene/item times, sentence cuts), mix.wav (48 kHz stereo), voice.wav, subtitles.srt, program peaks for real waveform visuals.
House rules baked in:
  - Narration at -16 LUFS using VocaRenderer (per-token dur_mult, pitch_add, energy_add + de-esser + de-shutter + de-click + warm EQ).
  - Comparison clips at -14 LUFS raw (zero EQ/reverb modification).
  - STRICT SPEECH GATE: While TTS narration or any voice clip is speaking, BGM and SFX are 100% muted (gain = 0.0).
    BGM and SFX only play during non-speaking intervals (scene intros/outros, visual pauses, and act transitions)."""
import hashlib, json, os, re, sys
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt, resample_poly
ROOT = os.environ.get("TTS_ROOT", "e:/tts-1" if os.path.isdir("e:/tts-1") else os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
SR = 48000; PK_HZ = 480
NARR_LUFS, CLIP_LUFS = -16.0, -14.0
NO_FLOOR = -200.0   # room-tone / noise-floor bed disabled unless a scene sets floor_db > -90


def lufs(w, sr=SR):
    import pyloudnorm as pyln
    return pyln.Meter(sr).integrated_loudness(np.asarray(w, np.float64))


def to_sr(w, sr):
    if sr == SR: return np.asarray(w, np.float32)
    from math import gcd
    g = gcd(sr, SR); return resample_poly(w, SR // g, sr // g).astype(np.float32)


def mono(w): return w if w.ndim == 1 else w.mean(1)


def trim(w, thr=0.003, keep=0.04):
    idx = np.where(np.abs(w) > thr)[0]
    return w if not len(idx) else w[max(0, idx[0] - int(keep * SR)): min(len(w), idx[-1] + int(keep * SR))]


def fade(w, ms_in=10, ms_out=38, sr=SR):
    w = w.copy(); a, b = int(ms_in / 1000 * sr), int(ms_out / 1000 * sr)
    if len(w) > a + b:
        if a > 1: w[:a] *= (0.5 - 0.5 * np.cos(np.pi * np.arange(a, dtype=np.float32) / a))
        if b > 1: w[-b:] *= (0.5 + 0.5 * np.cos(np.pi * np.arange(b, dtype=np.float32) / b))
    return w


def set_lufs(w, target):
    lu = lufs(w); return (w * 10 ** ((target - lu) / 20)).astype(np.float32) if np.isfinite(lu) else w


def softlimit(x, knee=0.84):
    a = np.abs(x); over = a > knee
    x = x.copy(); x[over] = np.sign(x[over]) * (knee + (1 - knee) * np.tanh((a[over] - knee) / (1 - knee)))
    return x


def _peaking_sos(f0, gain_db, q, sr):
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * q)
    cw = np.cos(w0)
    b0, b1, b2 = 1.0 + alpha * A, -2.0 * cw, 1.0 - alpha * A
    a0, a1, a2 = 1.0 + alpha / A, -2.0 * cw, 1.0 - alpha / A
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def studio_warmth(w, sr=24000):
    """Gentle phase-clean broadcast EQ: DC/rumble high-pass, +1.4 dB warm body at 195 Hz, -1.6 dB anti-boxy cut at 1050 Hz, -2.2 dB glare tame at 3450 Hz."""
    w = np.asarray(w, np.float32) - float(np.mean(w))
    w = sosfiltfilt(butter(2, 55, "hp", fs=sr, output="sos"), w).astype(np.float32)
    eq_sos = np.vstack([
        _peaking_sos(195.0, +1.4, 0.85, sr),
        _peaking_sos(1050.0, -1.5, 1.25, sr),
        _peaking_sos(3450.0, -2.2, 1.15, sr),
    ])
    y = sosfiltfilt(eq_sos, w).astype(np.float32)
    return (0.88 * y + 0.12 * (np.tanh(y * 1.25) / 1.25)).astype(np.float32)


# ------------------------------------------------------------------ narration
_vr = None
_vr_key = None


def _get_renderer(model_dir):
    global _vr, _vr_key
    if _vr is not None and _vr_key == model_dir:
        return _vr
    from sakhiya.voca.render import VocaRenderer
    full_dir = model_dir if os.path.isabs(model_dir) else os.path.join(ROOT, model_dir)
    onnx_p = full_dir if full_dir.endswith(".onnx") else (
        os.path.join(full_dir, "model.fp16.onnx") if os.path.exists(os.path.join(full_dir, "model.fp16.onnx"))
        else os.path.join(full_dir, "model.int8.onnx")
    )
    _vr = VocaRenderer(onnx_p, threads=int(os.environ.get("TTS_THREADS", 4)))
    _vr_key = model_dir
    return _vr


def narrate(text, voice_cfg, sent_base=0, gap_sentence=0.46, cache=None):
    """Sakhiya prosody-planned narration for one script line, sentence by sentence. Returns (wave_48k, sentence_end_fractions)."""
    model = voice_cfg.get("model", "docs/models_sakhiya_new2b") if isinstance(voice_cfg, dict) else str(voice_cfg)
    rate = float(voice_cfg.get("rate", 1.05)) if isinstance(voice_cfg, dict) else 1.05
    prange = float(voice_cfg.get("pitch_range", 1.14)) if isinstance(voice_cfg, dict) else 1.14
    pshift = float(voice_cfg.get("pitch_shift", -0.015)) if isinstance(voice_cfg, dict) else -0.015
    gap_sentence = float(voice_cfg.get("gap_sentence", gap_sentence)) if isinstance(voice_cfg, dict) else gap_sentence
    use_breath = bool(voice_cfg.get("breath", True)) if isinstance(voice_cfg, dict) else True
    clean_mode = bool(voice_cfg.get("clean", "v23" in str(model))) if isinstance(voice_cfg, dict) else ("v23" in str(model))
    sig = f"{'v23_clean1' if clean_mode else 'v2b_warm1'}|{model}|{rate}|{prange}|{pshift}|{gap_sentence}|{text}" + ("" if use_breath else "|nobreath")
    h = hashlib.md5(sig.encode()).hexdigest()[:14]
    p = f"{cache}/{h}.npz" if cache else None
    if p and os.path.exists(p):
        z = np.load(p); return z["w"], z["cuts"].tolist()

    from sakhiya.voca.render import trim_silence, polish, breath
    from sakhiya.voca.prosody import sentence_shift, _h
    from sakhiya.onnx_tts import _declick_np
    from ampixa_render import deshutter

    vr = _get_renderer(model)
    sents = [s.strip() for s in re.split(r"(?<=[।॥?!])\s*", str(text).strip()) if s.strip()]
    parts, ends, cur = [], [], 0
    gain_prev = None

    for k, s in enumerate(sents):
        off, rmul = sentence_shift(k, len(sents), k == 0, k == len(sents) - 1)
        w, nwords = vr.run_sentence(s, voice=2, rate=rate * rmul, pitch_shift=pshift + off, pitch_range=prange, sent_index=sent_base + k, plan=True)
        sr = 24000
        w = trim_silence(w, sr=sr, keep_lead_ms=22.0, keep_tail_ms=92.0)
        if clean_mode:
            w = np.asarray(w, np.float32) - float(np.mean(w))
            w = sosfiltfilt(butter(2, 55, "hp", fs=sr, output="sos"), w).astype(np.float32)
        else:
            w = polish(w, sr=sr, deess=0.75, air_db=0.6)
            w, _ = deshutter(w, sr)
            w, _ = deshutter(w, sr)
            w = _declick_np(w)
            w = studio_warmth(w, sr=sr)
        rms = float(np.sqrt(np.mean(w ** 2))) + 1e-9
        g = float(np.clip(0.085 / rms, 0.65, 1.55))
        gain_prev = g if gain_prev is None else 0.45 * gain_prev + 0.55 * g
        w = fade(w * gain_prev, ms_in=8, ms_out=42, sr=sr)
        w48 = to_sr(w, sr)
        parts.append(w48); cur += len(w48)
        if k < len(sents) - 1:
            gap_n = int(gap_sentence * SR)
            seg = np.zeros(gap_n, np.float32)
            if use_breath and nwords >= 6:
                b_wav = to_sr(breath(sr, seed=31 + sent_base + k, level_db=-41.0 + 2.0 * _h("br", sent_base + k), dur=0.26), sr)
                if len(b_wav) + int(0.06 * SR) < gap_n:
                    seg[gap_n - len(b_wav) - int(0.06 * SR): gap_n - int(0.06 * SR)] += b_wav
            parts.append(seg); cur += gap_n
        ends.append(cur)

    tail_pad = np.zeros(int(0.05 * SR), np.float32)
    out = np.concatenate(parts + [tail_pad]) if parts else tail_pad
    cuts = [round(e / max(1, len(out)), 4) for e in ends]
    if p:
        os.makedirs(cache, exist_ok=True); np.savez(p, w=out, cuts=np.array(cuts))
    return out, cuts


# ------------------------------------------------------------------ sound design
def roomtone(n, db=-50, seed=5):
    rng = np.random.default_rng(seed); x = rng.standard_normal(n).astype(np.float32)
    x = sosfilt(butter(1, 800, "lp", fs=SR, output="sos"), x) + 0.35 * sosfilt(butter(1, 110, "lp", fs=SR, output="sos"), rng.standard_normal(n))
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 10 ** (db / 20)).astype(np.float32)


def sfx(name):
    t = lambda d: np.arange(int(d * SR)) / SR
    if name == "ping":
        x = t(0.45); return ((np.sin(2 * np.pi * 1318.5 * x) * np.exp(-x * 9.5) * (x < 0.13) + np.sin(2 * np.pi * 1760 * np.maximum(0, x - 0.11)) * np.exp(-np.maximum(0, x - 0.11) * 8.5) * (x >= 0.11)) * 0.34).astype(np.float32)
    if name == "tick":
        x = t(0.05); return (np.sin(2 * np.pi * 2400 * x) * np.exp(-x * 120) * 0.12).astype(np.float32)
    if name == "click":
        x = t(0.08); return ((np.random.default_rng(1).standard_normal(len(x)) * np.exp(-x * 90) * 0.28) + np.sin(2 * np.pi * 180 * x) * np.exp(-x * 60) * 0.28).astype(np.float32)
    if name == "boom":
        x = t(0.95); return (np.sin(2 * np.pi * (48 + 38 * np.exp(-x * 7.5)) * x) * np.exp(-x * 3.8) * 0.48).astype(np.float32)
    if name in ("whoosh", "riser"):
        d = 0.68 if name == "whoosh" else 1.8; x = t(d); rng = np.random.default_rng(3); n = rng.standard_normal(len(x)); u = np.linspace(0, 1, len(x))
        y = np.zeros(len(x)); fc = 280 + 3400 * u ** 2
        for s in range(0, len(x), 2048):
            f = float(fc[s]); y[s:s + 2048] = sosfilt(butter(2, [max(80, f * .6), min(SR / 2 - 100, f * 1.5)], "bp", fs=SR, output="sos"), n[s:s + 2048])
        e = np.sin(np.pi * u) ** 2 * u ** .6; return (y * e / (np.max(np.abs(y * e)) + 1e-9) * (0.18 if name == "whoosh" else 0.15)).astype(np.float32)
    raise KeyError(name)


def radio(w):
    """Broadcast-through-a-phone filter for the cold-open memory clip (band-limit + light saturation)."""
    y = sosfiltfilt(butter(2, [320, 3400], "bp", fs=SR, output="sos"), w); return np.tanh(y * 2.1) * 0.5


PENT = [440.0, 493.88, 554.37, 659.25, 739.99, 880.0, 987.77]
CH = [[110.0, 164.81, 220.0, 277.18], [87.31, 130.81, 196.0, 261.63], [98.0, 146.83, 196.0, 246.94], [110.0, 164.81, 207.65, 277.18]]
def score(total, curve):
    n = int(total * SR); rng = np.random.default_rng(11); t = np.arange(n) / SR; bar = 60 / 66 * 4
    pad = np.zeros(n, np.float32)
    for b in range(int(total / bar) + 2):
        a0, a1 = max(0, int((b * bar - .9) * SR)), min(n, int(((b + 1) * bar + .9) * SR))
        if a1 <= a0: continue
        tt = np.arange(a0, a1) / SR; seg = np.zeros(a1 - a0)
        for f in CH[b % 4]:
            for det in (-.004, 0, .0035):
                for hh, am in ((1, 1), (2, .3), (3, .12)): seg += am * np.sin(2 * np.pi * f * (1 + det) * hh * tt + rng.uniform(0, 6.28))
        x = np.linspace(0, 1, len(seg)); win = np.sin(np.minimum(1, np.minimum(x / .2, (1 - x) / .2)) * np.pi / 2) ** 2
        pad[a0:a1] += (seg * win / 12).astype(np.float32)
    pad = sosfilt(butter(2, 1300, "lp", fs=SR, output="sos"), pad).astype(np.float32)
    g = np.interp(t, curve[0], curve[1]).astype(np.float32); g = sosfiltfilt(butter(1, .5, "lp", fs=SR, output="sos"), g).astype(np.float32)
    pl = np.zeros((2, n), np.float32); beat = 60 / 66; k = 0
    for i in range(int(total / (beat / 2))):
        T = i * beat / 2; inten = float(np.interp(T, curve[0], curve[1]))
        if inten < .35 or rng.random() > .35 + .4 * inten or (i % 2 and rng.random() < .45): continue
        f = float(rng.choice(PENT[:5])); L = int(1.4 * SR); tt = np.arange(L) / SR
        nt = (np.sin(2 * np.pi * f * tt) + .3 * np.sin(2 * np.pi * f * 2.01 * tt) * np.exp(-tt * 5)) * np.exp(-tt * 3.2) * .22 * (.5 + .5 * inten)
        s = int(T * SR); e = min(L, n - s)
        if e > 0: pl[k % 2, s:s + e] += nt[:e].astype(np.float32)
        k += 1
    for ch in (0, 1):
        d = int(.375 * SR); y = pl[ch].copy()
        for r in range(1, 4):
            if d * r < n: y[d * r:] += pl[1 - ch][: n - d * r] * (.34 ** r)
        pl[ch] = y
    m = np.stack([pad * (.2 + .8 * g) * (g > .02) * .9 + pl[0] * (g > .3), pad * (.2 + .8 * g) * (g > .02) * .9 + pl[1] * (g > .3)]).astype(np.float32)
    m = m / (np.sqrt(np.mean(m ** 2)) + 1e-9) * 0.095
    f1 = int(1.8 * SR); m[:, :f1] *= np.linspace(0, 1, f1) ** 2
    f2 = int(3.2 * SR); m[:, -f2:] *= np.linspace(1, 0, f2) ** 2
    return m


def build_speech_mute_envelope(n, voice_spans, min_open_gap_s=0.72, fade_s=0.14):
    """Build a strict non-speaking gate in [0.0, 1.0]:
    - Exact 0.0 during EVERY sample of TTS narration or comparison clip speech `[s, e]`.
    - Gaps shorter than `min_open_gap_s` between consecutive lines remain 0.0 so BGM never pumps between phrases.
    - Outside speech blocks, ramps smoothly with raised-cosine fades that complete *before* speech starts and *after* speech ends."""
    if not voice_spans:
        return np.ones(n, np.float32)
    spans = sorted((max(0, s), min(n, s + len(w))) for s, w, _ in voice_spans)
    merged = [list(spans[0])]
    min_gap = int(min_open_gap_s * SR)
    for s, e in spans[1:]:
        if s - merged[-1][1] < min_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    gate = np.ones(n, np.float32)
    ramp_n = int(fade_s * SR)
    for s, e in merged:
        gate[s:e] = 0.0
        # Fade out BEFORE speech starts so gate is already 0.0 at sample s
        f0 = max(0, s - ramp_n)
        if s > f0:
            r = 0.5 + 0.5 * np.cos(np.pi * np.arange(s - f0, dtype=np.float32) / (s - f0))
            gate[f0:s] = np.minimum(gate[f0:s], r)
        # Fade in AFTER speech ends so gate stays 0.0 at sample e
        f1 = min(n, e + ramp_n)
        if f1 > e:
            r = 0.5 - 0.5 * np.cos(np.pi * np.arange(f1 - e, dtype=np.float32) / (f1 - e))
            gate[e:f1] = np.minimum(gate[e:f1], r)
    # Re-enforce exact 0.0 inside every raw voice span
    for s, w, _ in voice_spans:
        gate[max(0, s): min(n, s + len(w))] = 0.0
    return gate


# ------------------------------------------------------------------ compile
def load_clip(src, B):
    p = src["file"] if os.path.isabs(src["file"]) else os.path.join(B, src["file"])
    w, sr = sf.read(p, dtype="float32"); w = to_sr(mono(w), sr)
    if "a" in src or "b" in src: w = w[int(src.get("a", 0) * SR): int(src["b"] * SR) if "b" in src else None]
    if src.get("filter") == "radio": w = radio(w)
    return w


def fmt_srt_time(sec):
    ms = int(round(max(0.0, sec) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(tl, path, en_only=False):
    blocks = []
    idx = 1
    for sc in tl["scenes"]:
        if sc.get("nosub"): continue
        for it in sc["items"]:
            if it.get("t") != "line": continue
            if en_only and it.get("pg"):  # English caption pages, timed by clause weights (same split as the on-screen captions)
                tot = sum(float(w) for _, w in it["pg"]); acc = 0.0
                for txt_, w in it["pg"]:
                    a0 = it["t0"] + it["d"] * acc / tot; acc += float(w); a1 = it["t0"] + it["d"] * acc / tot
                    blocks.append(f"{idx}\n{fmt_srt_time(a0)} --> {fmt_srt_time(a1)}\n{txt_}\n"); idx += 1
                continue
            body = it["en"] if en_only else f"{it['ne']}\n{it['en']}"
            blocks.append(f"{idx}\n{fmt_srt_time(it['t0'])} --> {fmt_srt_time(it['t0'] + it['d'])}\n{body}\n")
            idx += 1
    open(path, "w", encoding="utf-8").write("\n".join(blocks))


def main(proj):
    S = json.load(open(proj + "/script.json", encoding="utf-8")); B = proj + "/build"; os.makedirs(B, exist_ok=True)
    srcs = json.load(open(B + "/sources.json")) if os.path.exists(B + "/sources.json") else {}
    voice_cfg = S.get("voice", {"model": "docs/models_sakhiya_new2b"})
    voice, sfxs, tl, cur, curve, floors = [], [], dict(scenes=[], **S.get("canvas", {})), 0.0, ([0.0], [0.0]), ([0.0], [NO_FLOOR])
    sent_counter = 0
    for sc in S["scenes"]:
        pre = sc.get("pre", 0.0)
        s_enter = cur
        cur += pre; s0 = cur
        curve[0].append(s_enter); curve[1].append(sc.get("music", 0.0))
        floors[0].append(s_enter); floors[1].append(sc.get("floor_db", NO_FLOOR))
        scn = dict(id=sc["id"], kind=sc["kind"], t0=round(s0, 3), items=[], **{k: v for k, v in sc.items() if k not in ("items", "id", "kind", "pre", "post")})
        # Place scene transition whoosh strictly inside the non-speaking `pre` gap before s0
        if sc.get("sfx", "whoosh") == "whoosh" and s0 > 0.8 and pre >= 0.75:
            w_sh = sfx("whoosh")
            sfxs.append((w_sh, max(0.0, s0 - len(w_sh) / SR - 0.08)))
        for it in sc["items"]:
            ty = it["t"]
            if ty == "pause": cur += it["d"]; continue
            if ty == "sfx":
                at = cur + it.get("dt", 0.0)
                sfxs.append((sfx(it["name"]), at))
                scn["items"].append(dict(it, t0=round(at, 3), d=0))
                continue
            if ty == "line":
                w, cuts = narrate(it.get("tts", it["ne"]), voice_cfg, sent_base=sent_counter, cache=B + "/lines")
                sent_counter += len(cuts)
                w = set_lufs(w, NARR_LUFS); extra = dict(cuts=cuts); gap = .34
            else:
                src = srcs[it["key"]]; w = load_clip(src, B); w = trim(w, .003, .05)
                w = fade(set_lufs(w, src.get("lufs", CLIP_LUFS)), 10, 25); extra = {}; gap = .7
            d = len(w) / SR; voice.append((int(cur * SR), w, ty)); scn["items"].append(dict(it, t0=round(cur, 3), d=round(d, 3), **extra)); cur += d + it.get("gap", gap)
        cur += sc.get("post", .5); scn["t1"] = round(cur, 3); tl["scenes"].append(scn)
    total = cur + float(S.get("outro", 2.8)); tl["total"] = round(total, 3); curve[0].append(total); curve[1].append(0.0); n = int(total * SR); v = np.zeros(n, np.float32)
    for s, w, _ in voice: v[s:s + len(w)] += w[: n - s]

    # Strict speech mute envelope: BGM and SFX are 0.0 whenever TTS or comparison clip is speaking
    speech_mute = build_speech_mute_envelope(n, voice, min_open_gap_s=0.72, fade_s=0.14)
    mus = score(total, (np.array(curve[0]), np.array(curve[1]))) * speech_mute[None, :]

    sfx_bus = np.zeros((2, n), np.float32)
    sfx_gate = build_speech_mute_envelope(n, voice, min_open_gap_s=0.05, fade_s=0.03)
    for w, at in sfxs:
        s = max(0, int(at * SR)); e_ = min(n, s + len(w))
        if e_ > s:
            seg = w[: e_ - s] * sfx_gate[s:e_] * 0.88
            sfx_bus[0, s:e_] += seg
            sfx_bus[1, s:e_] += seg

    fdb = np.interp(np.arange(n) / SR, floors[0] + [total], floors[1] + [floors[1][-1]])
    # Room tone is OPT-IN (script.json "roomtone": true AND floor_db > -90); every other script gets a clean bed.
    fl = (roomtone(n, 0) * (10 ** (fdb / 20)) * (fdb > -90)).astype(np.float32) if (S.get("roomtone", False) and (fdb > -90).any()) else np.zeros(n, np.float32)
    mx = np.stack([v, v]) + mus + sfx_bus + fl[None, :]
    mx = softlimit(mx); pk = np.abs(mx).max()
    if pk > .89: mx *= .89 / pk   # -1 dBFS ceiling: AAC encode never overshoots
    sf.write(B + "/mix.wav", mx.T, SR, subtype="PCM_24"); sf.write(B + "/voice.wav", v, SR, subtype="PCM_24")
    write_srt(tl, B + "/subtitles.srt", en_only=S.get("captions") == "en")
    hop = SR // PK_HZ; m = len(v) // hop; pkv = np.abs(v[: m * hop]).reshape(m, hop).max(1); pkv = pkv / (np.percentile(pkv, 99.5) + 1e-9)
    tl["peaks"] = [int(x) for x in np.clip(pkv * 255, 0, 255)]; tl["pk_hz"] = PK_HZ
    json.dump(tl, open(B + "/timeline.json", "w"), ensure_ascii=False)
    # Verify strict muting during speech
    leak = max((float(np.max(np.abs(mus[:, s:s + len(w)] + sfx_bus[:, s:s + len(w)]))) for s, w, _ in voice), default=0.0)
    print("total", round(total, 1), "s | mix LUFS", round(float(lufs(mx.T.mean(1))), 1), "| peak", round(float(np.abs(mx).max()), 3), "| scenes", len(tl["scenes"]), "| bgm_sfx_speech_leak:", round(leak, 6))


if __name__ == "__main__": main(os.path.abspath(sys.argv[1]))

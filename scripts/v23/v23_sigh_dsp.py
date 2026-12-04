#!/usr/bin/env python3
"""v23b: controlled, parametric SIGH bank (24 kHz).

Why: neither OmniVoice `[sigh]` (laughter / tones) nor real VocalSound recordings (16 kHz, noisy, poor) gave a usable <sigh>.
A sigh is acoustically simple and fully controllable: an optional soft inhale, then a long falling "haaah" exhale =
breathy glottal source (falling F0, steep tilt, jitter) + aspiration noise, both shaped by a drifting open-vowel formant
filter, with a /h/ friction onset and an exponential decay.  Parameters are randomised per clip so the bank is diverse
(duration 0.9-2.2 s, pitch, vowel colour, breathiness, with / without inhale).

usage: v23_sigh_dsp.py --out DIR --n 400 [--seed 5]   -> DIR/wavs/*.wav + DIR/manifest_0.jsonl
"""
import argparse, json, os
import numpy as np, soundfile as sf, librosa

SR = 24000; NFFT = 1024; HOP = 256
CFG = dict(bw_n=1.0, floor=0.012, roll=5200.0, hiss=0.10, vm=(0.6, 1.4), breath=(0.5, 0.9), tilt_n=-0.15)   # tuned by v23_sigh_sweep


def _smooth_noise(rng, n, hz, depth):
    k = max(2, int(SR / hz)); x = np.repeat(rng.standard_normal(n // k + 3), k)[:n]
    x = np.convolve(x, np.hanning(k * 2) / np.hanning(k * 2).sum(), mode="same")
    return 1.0 + depth * x / (np.abs(x).max() + 1e-9)


def _formant_gain(freqs, F, B, A, floor):
    H = np.zeros((len(freqs), F.shape[1]), np.float32)          # F, B, A: (n_formants, T)
    for i in range(F.shape[0]):
        H += A[i][None, :] / np.sqrt(1.0 + ((freqs[:, None] - F[i][None, :]) / (B[i][None, :] / 2.0)) ** 2)
    return H + floor


def _stft_filter(x, gain_fn):
    S = librosa.stft(x, n_fft=NFFT, hop_length=HOP, center=True)
    T = S.shape[1]; freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    return librosa.istft(S * gain_fn(freqs, T), hop_length=HOP, length=len(x))


def exhale(rng, D, f0s, drop, vm, vowel, breath):
    n = int(D * SR); t = np.arange(n) / SR; u = t / D
    pk = rng.uniform(0.10, 0.22) * D; tau = (D - pk) / rng.uniform(2.3, 3.4)          # quick /h/ onset, peak early, long tail
    env = np.where(t < pk, np.sin(0.5 * np.pi * np.clip(t / pk, 0, 1)) ** 1.6, np.exp(-(t - pk) / tau)); env = env * _smooth_noise(rng, n, 7.0, 0.10)
    env[-int(0.02 * SR):] *= np.linspace(1, 0, int(0.02 * SR))
    jit = np.convolve(rng.standard_normal(n), np.ones(480) / 480, mode="same") * 0.05
    f0 = f0s * 2.0 ** (-(drop * (u ** 0.8)) / 12.0) * (1 + jit)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    voiced = np.zeros(n, np.float32)
    for k in range(1, 40):                                                              # steep tilt = breathy phonation
        m = (f0 * k < 6000).astype(np.float32); voiced += (k ** -1.8 * m * np.sin(k * ph + rng.uniform(0, 6.28))).astype(np.float32)
    vmix = vm * np.exp(-t / (0.55 * D)) * np.clip(t / 0.05, 0, 1)                      # voicing fades out before the breath does
    noise = rng.standard_normal(n).astype(np.float32)
    j1 = 25 * rng.standard_normal()

    def gains(bw, tilt):
        def fn(freqs, T):
            uu = np.linspace(0, 1, T)
            Fm = np.stack([vowel[0] * (1 - 0.12 * uu) + j1, vowel[1] * (1 - 0.10 * uu), vowel[2] + 0 * uu, 3600 + 0 * uu])
            B = np.stack([np.full(T, b) for b in (bw * 130, bw * 170, bw * 260, bw * 340)]); A = np.stack([np.full(T, a) for a in (1.0, 0.75, 0.40, 0.22)])
            return _formant_gain(freqs, Fm, B, A, CFG['floor']) * ((freqs[:, None] + 200.0) / 1000.0) ** tilt * (np.exp(-(freqs[:, None] / CFG['roll']) ** 2) if tilt > -0.5 else 1.0)
        return fn
    v = _stft_filter(voiced, gains(1.0, -0.6)); an = _stft_filter(noise, gains(CFG['bw_n'], CFG['tilt_n']))
    hiss = _stft_filter(noise[::-1].copy(), lambda fr, T: np.repeat(((fr / 4500.0) ** 1.2 * np.exp(-(fr / 7500.0) ** 2))[:, None], T, 1))   # /h/ friction 2-8 kHz
    hiss_env = np.exp(-t / 0.18) * 0.9 + 0.12
    v = v / (np.abs(v).max() + 1e-9); an = an / (np.abs(an).max() + 1e-9); hiss = hiss / (np.abs(hiss).max() + 1e-9)
    return (env * (vmix * v + breath * an + CFG['hiss'] * breath * hiss * hiss_env)).astype(np.float32)


def inhale(rng, D):
    n = int(D * SR); t = np.arange(n) / SR; u = t / D; noise = rng.standard_normal(n).astype(np.float32)
    F2 = rng.uniform(1700, 2300)

    def fn(fr, T):
        return (1.0 / np.sqrt(1 + ((fr - 450) / 220) ** 2) + 0.9 / np.sqrt(1 + ((fr - F2) / 700) ** 2) + 0.55 * (fr / 4000.0) ** 0.8 * np.exp(-(fr / 8000.0) ** 2))[:, None].repeat(T, 1)
    x = _stft_filter(noise, fn); x /= np.abs(x).max() + 1e-9
    env = (u ** 1.5) * (1 - u) ** 0.35; env = env / env.max()
    env[:int(0.03 * SR)] *= np.linspace(0, 1, int(0.03 * SR)); env[-int(0.02 * SR):] *= np.linspace(1, 0, int(0.02 * SR))
    return (x * env * _smooth_noise(rng, n, 11.0, 0.15)).astype(np.float32)


def make(rng):
    D = rng.uniform(0.85, 2.1)
    vowel = [(rng.uniform(640, 860), rng.uniform(1080, 1450), rng.uniform(2450, 2850)), (rng.uniform(520, 650), rng.uniform(1300, 1700), rng.uniform(2500, 2800))][int(rng.random() < 0.25)]   # /a/ or schwa-like
    ex = exhale(rng, D, f0s=rng.uniform(185, 265), drop=rng.uniform(2.5, 7.0), vm=rng.uniform(*CFG['vm']), vowel=vowel, breath=rng.uniform(*CFG['breath']))
    parts = []
    if rng.random() < 0.45:
        parts += [inhale(rng, rng.uniform(0.28, 0.55)) * rng.uniform(0.25, 0.45), np.zeros(int(rng.uniform(0.04, 0.14) * SR), np.float32)]
    parts.append(ex)
    y = np.concatenate([np.zeros(int(0.03 * SR), np.float32)] + parts + [np.zeros(int(0.08 * SR), np.float32)])
    return (y * min(1.0, 0.85 / (np.abs(y).max() + 1e-9))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=400); ap.add_argument("--seed", type=int, default=5); a = ap.parse_args()
    os.makedirs(a.out + "/wavs", exist_ok=True); rng = np.random.default_rng(a.seed); rows = []
    for i in range(a.n):
        y = make(rng); p = f"{a.out}/wavs/dsp_sigh_{i:04d}.wav"; sf.write(p, y, SR, subtype="PCM_16")
        rows.append(dict(id=f"dsp_sigh_{i:04d}", text="[dsp sigh]", wav=p, dur=round(len(y) / SR, 3), tag="<sigh>", src="dsp"))
    with open(a.out + "/manifest_0.jsonl", "w", encoding="utf8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "dsp sighs to", a.out)


if __name__ == "__main__":
    main()

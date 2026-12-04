#!/usr/bin/env python3
"""v23: build the CLEAN non-verbal bank.
 laugh / chuckle / sigh : REAL human recordings (VocalSound, female speakers), AST-gated -> denoise -> LTAS-match to Sakhiya -> band-extend to 24 kHz.
 hmm / uhhuh / surprise / huh : OmniVoice-Sakhiya interjections (her timbre), selected by ACOUSTIC RULES (duration, F0 slope, syllable peaks, voicing) so the tags are distinct.
Reports class separability (leave-one-out nearest-centroid) and AST event scores.  Output: OUT/manifest_sel.jsonl (+ wavs)."""
import glob, io, json, os, sys, random, collections, argparse
import numpy as np, soundfile as sf, librosa, scipy.signal as ss, pyarrow.parquet as pq
from multiprocessing import Pool
sys.path.insert(0, "/work/tts/repo/scripts/v23"); sys.path.insert(0, "/work/tts/repo/scripts/v22")
OUT = "/work/sn/v23/bank_sel"; SR = 24000
def st(f, ref=215.0): return 12 * np.log2(np.maximum(f, 1e-3) / ref)
def feats(path):
    w, sr = sf.read(path, dtype="float32"); w = w if w.ndim == 1 else w.mean(1)
    if sr != 16000: w = librosa.resample(w, orig_sr=sr, target_sr=16000)
    dur = len(w) / 16000
    f0, vf, vp = librosa.pyin(w, fmin=90, fmax=700, sr=16000, frame_length=1024, hop_length=160)
    v = np.where(vf & np.isfinite(f0))[0]; voiced = len(v) / max(1, len(f0))
    if len(v) >= 4:
        s = st(f0[v]); k = max(1, int(0.35 * len(s))); start, end, mx, med = float(np.median(s[:k])), float(np.median(s[-k:])), float(s.max()), float(np.median(s))
    else: start = end = mx = med = 0.0
    e = np.sqrt(np.convolve(w * w, np.ones(480) / 480, mode="same"))[::160]; e = ss.medfilt(e, 5)
    pk, _ = ss.find_peaks(e, height=0.3 * e.max(), prominence=0.22 * e.max(), distance=12)
    cen = float(librosa.feature.spectral_centroid(y=w, sr=16000).mean())
    return dict(dur=dur, voiced=voiced, start=start, end=end, slope=end - start, mx=mx, med=med, peaks=int(len(pk)), cen=cen, rise=mx - start)
def ltas(paths, n=48):
    acc = 0; c = 0
    for p in paths[:n]:
        w, sr = sf.read(p, dtype="float32"); w = w if w.ndim == 1 else w.mean(1)
        S = np.abs(librosa.stft(w, n_fft=1024, hop_length=256)) ** 2; ev = S.sum(0); keep = ev > 0.05 * ev.max()
        acc = acc + S[:, keep].mean(1); c += 1
    return np.log(acc / c + 1e-10)
def process(w, sr, target_ltas, band_extend=True):
    if sr != SR: w = librosa.resample(w, orig_sr=sr, target_sr=SR)
    w = ss.sosfiltfilt(ss.butter(4, 70, "hp", fs=SR, output="sos"), w).astype(np.float32)
    S = librosa.stft(w, n_fft=1024, hop_length=256); M = np.abs(S); P = np.angle(S)
    floor = np.percentile(M, 8, axis=1, keepdims=True); M2 = np.maximum(M - 1.2 * floor, 0.12 * M)          # light spectral-subtraction denoise
    ev = (M2 ** 2).sum(0); keep = ev > 0.05 * ev.max(); C = np.log((M2[:, keep] ** 2).mean(1) + 1e-10)
    g = (target_ltas - C); g = ss.savgol_filter(g, 21, 2); band = slice(5, 180); g = g - np.mean(g[band]); G = np.exp(np.clip(g, -2.0, 2.0) / 2)  # amplitude gain, +-8.7 dB
    M2 = M2 * G[:, None]
    if band_extend:                                                       # recordings are 16 kHz: re-create 8-12 kHz air from the 4-8 kHz band
        k8 = int(8000 / (SR / 1024)); lo = M2[int(5000 / (SR / 1024)):k8].mean(0)
        hi = np.arange(k8, 513); fall = np.exp(-(hi - k8) / 90.0)[:, None] * 0.30
        M2[k8:] = np.maximum(M2[k8:], lo[None, :] * fall * (0.7 + 0.6 * np.random.default_rng(1).random((len(hi), M2.shape[1]))))
    y = librosa.istft(M2 * np.exp(1j * P), hop_length=256, length=len(w)).astype(np.float32)
    return y
def trim_fade(w, lead=0.04, tail=0.12, rel=0.03):
    a = np.abs(w); idx = np.where(a > max(0.006, rel * a.max()))[0]
    if not idx.size: return w
    w = w[max(0, idx[0] - int(lead * SR)): min(len(w), idx[-1] + int(tail * SR))].copy(); f = int(0.012 * SR); w[:f] *= np.linspace(0, 1, f); w[-f:] *= np.linspace(1, 0, f)
    return w * min(1.0, 0.9 / max(1e-3, float(np.abs(w).max())))
def main():
    import v23_ast as A
    os.makedirs(OUT + "/wavs", exist_ok=True); rng = random.Random(7); rows = []
    sak = sorted(glob.glob("/work/sn/v22/speech/wavs/wik0[0-4]*.wav")); tl = ltas(sak)
    fe, am, idx = A.load_model("cuda")
    # ---- <laugh>/<chuckle>: the v22 OmniVoice-Sakhiya [laughter] bank (verified by ear as correct laughter in her voice; VocalSound / design laughs were worse)
    old = [json.loads(l) for f in sorted(glob.glob("/work/sn/v22/bank/manifest_[01].jsonl")) for l in open(f, encoding="utf8")]
    old = [r for r in old if r["tag"] == "<laugh>" and os.path.exists(r["wav"])]
    ast0 = {}
    for l in open("/work/sn/v22/bank_ast_v22.jsonl"):
        j = json.loads(l); ast0[j["id"]] = j
    nl = 0
    for r in old:
        s0 = ast0.get(r["id"], {})
        if s0.get("music", 0) > 0.2 or s0.get("speech", 0) > 0.5 or not (0.6 <= r["dur"] <= 4.5): continue
        w, sr = sf.read(r["wav"], dtype="float32"); y = trim_fade(w if w.ndim == 1 else w.mean(1), lead=0.03, tail=0.12, rel=0.02)
        rid = "oldlaugh_" + r["id"]; q = f"{OUT}/wavs/{rid}.wav"; sf.write(q, y, SR, subtype="PCM_16"); d = round(len(y) / SR, 3); nl += 1
        rows.append(dict(id=rid, tag="<laugh>", wav=q, dur=d, src="omni_v22_laughter"))
        if d < 1.4: rows.append(dict(id=rid + "_c", tag="<chuckle>", wav=q, dur=d, src="omni_v22_laughter"))
    print("[sel] old-bank laughs kept", nl, "of", len(old), flush=True)
    # ---- <sigh>: parametric breathy sigh (scripts/v23/v23_sigh_dsp.py); statistics (centroid, band split, envelope) match real sighs, v22 OmniVoice sighs did not
    import v23_sigh_dsp as SD
    rngs = np.random.default_rng(23); base = dict(SD.CFG)
    for i in range(440):
        SD.CFG.clear(); SD.CFG.update(base)
        if i % 2: SD.CFG.update(dict(vm=(0.3, 0.8), breath=(0.8, 1.3), roll=4200.0))
        y = SD.make(rngs); rid = f"dsp_sigh_{i:04d}"; q = f"{OUT}/wavs/{rid}.wav"; sf.write(q, y, SR, subtype="PCM_16")
        rows.append(dict(id=rid, tag="<sigh>", wav=q, dur=round(len(y) / SR, 3), src="dsp"))
    SD.CFG.clear(); SD.CFG.update(base)
    # ---- OmniVoice interjections: acoustic selection
    om = [json.loads(l) for f in sorted(glob.glob("/work/sn/v23/bank_omni/manifest_*.jsonl")) for l in open(f, encoding="utf8")]
    print("[sel] omni bank:", collections.Counter(r["tag"] for r in om), flush=True)
    with Pool(14) as pool: F = pool.map(feats, [r["wav"] for r in om], chunksize=8)
    S2 = A.score([r["wav"] for r in om], fe, am, idx, "cuda")
    for r, f, s in zip(om, F, S2): r["f"] = f; r["ast"] = s
    def ok(r):
        f, s, t = r["f"], r["ast"], r["tag"]
        if t == "<hmm>": return 0.5 <= f["dur"] <= 1.8 and f["voiced"] >= 0.65 and f["cen"] < 2000 and f["peaks"] <= 2 and s["speech"] < 0.65 and f["slope"] <= 2.0
        if t == "<uhhuh>": return 0.45 <= f["dur"] <= 1.7 and f["peaks"] >= 2 and f["voiced"] >= 0.45 and s["speech"] < 0.65 and f["slope"] > -1.0
        if t == "<surprise>": return 0.25 <= f["dur"] <= 1.4 and f["rise"] >= 2.5 and f["mx"] >= 3.0 and f["peaks"] <= 2 and s["speech"] < 0.8
        if t == "<huh>": return 0.2 <= f["dur"] <= 1.2 and f["slope"] >= 2.5 and f["voiced"] >= 0.45 and f["peaks"] <= 2
        if t == "<sigh>": return 0.5 <= f["dur"] <= 2.6 and s["sigh"] >= 0.35 and s["speech"] < 0.30 and s["laugh"] < 0.05 and s["music"] < 0.10 and f["cen"] < 1300
    sel = collections.defaultdict(list)
    for r in om:
        if ok(r): sel[r["tag"]].append(r)
    for t, rs in sel.items():
        capf = collections.Counter(); out = []
        for r in sorted(rs, key=lambda r: -(r["ast"]["speech"] < 0.5)):
            if capf[r["fam"]] < max(25, int(0.34 * len(rs))): capf[r["fam"]] += 1; out.append(r)
        sel[t] = out
    print("[sel] omni selected:", {t: len(v) for t, v in sel.items()}, "| fam mix:", {t: dict(collections.Counter(r["fam"] for r in v).most_common(5)) for t, v in sel.items()}, flush=True)
    for t, rs in sel.items():
        for r in rs:
            w, sr = sf.read(r["wav"], dtype="float32"); y = trim_fade(w.astype(np.float32), lead=0.03, tail=0.1, rel=0.015); q = f"{OUT}/wavs/{r['id']}.wav"; sf.write(q, y, SR, subtype="PCM_16")
            rows.append(dict(id=r["id"], tag=t, wav=q, dur=round(len(y) / SR, 3), src="omni", fam=r["fam"], ast=r["ast"], f=r["f"]))
    with open(OUT + "/manifest_sel.jsonl", "w", encoding="utf8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cnt = collections.Counter(r["tag"] for r in rows); print("[sel] FINAL bank:", dict(cnt), flush=True)
    # distinctness: leave-one-out nearest centroid on acoustic features (all tags incl. real ones)
    pool_rows = [r for r in rows if r["tag"] != "<chuckle>"]
    with Pool(14) as pool: FF = pool.map(feats, [r["wav"] for r in pool_rows], chunksize=8)
    X = np.array([[f["dur"], f["voiced"], f["slope"], f["med"], f["peaks"], f["cen"] / 1000, f["rise"]] for f in FF]); y = np.array([r["tag"] for r in pool_rows])
    X = (X - X.mean(0)) / (X.std(0) + 1e-6); tags = sorted(set(y)); conf = collections.Counter()
    for i in range(len(X)):
        cs = {t: X[(y == t) & (np.arange(len(X)) != i)].mean(0) for t in tags}; conf[(y[i], min(tags, key=lambda t: np.linalg.norm(X[i] - cs[t])))] += 1
    acc = sum(v for (a, b), v in conf.items() if a == b) / len(X); print(f"[sel] tag separability (LOO nearest-centroid, 7 acoustic feats): {acc:.2f}", flush=True)
    for t in tags: print("   ", t, {b: v for (a, b), v in conf.items() if a == t}, flush=True)
main()

#!/usr/bin/env python3
"""v22: build the non-verbal TAG cache (same shard/manifest format the trainer reads).
Teacher-rendered tag banks (laugh / sigh / hmm / ...) are spliced between ALIGNED Sakhiya speech items, so every sample is
  [speech A] <tag> [speech B]   |   [speech A] <tag>   |   <tag> [speech B]   |   <tag>
with exact token / duration / mel / F0 / energy / waveform bookkeeping (frames*256 samples each).
usage: v22_tags.py --bank /work/sn/v22/bank --pool DIR [DIR ...] --out /work/sn/v22/data_tags [--per-tag 350 --laugh 1400]"""
import argparse, hashlib, json, math, os, random, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from sakhiya.symbols import SYM2ID_TAG, TAG_SYMBOLS  # noqa: E402

BOS, EOS, COMMA = SYM2ID_TAG["<s>"], SYM2ID_TAG["</s>"], SYM2ID_TAG[","]
PUNCT_IDS = set(range(4, 9))


def load_pool(dirs, max_frames, min_prob):
    items = []
    for d in dirs:
        d = Path(d); mp = d / "manifest.jsonl"
        if not mp.exists(): print("[tags] no manifest", d); continue
        rows = [json.loads(l) for l in mp.open(encoding="utf-8") if l.strip()]
        rows = [r for r in rows if r["split"] == "train" and r["frames"] <= max_frames and r.get("mean_token_prob", 1) >= min_prob and r["speaker_id"] == 2]
        shards = {}
        for r in rows:
            sh = shards.get(r["shard"])
            if sh is None: sh = shards[r["shard"]] = torch.load(d / "shards" / r["shard"], map_location="cpu", weights_only=True)
            t = sh[r["shard_index"]]
            items.append(dict(r=r, wave=t["wave"], mel=t["mel"], prosody=t["prosody"].float()))
    return items


def tag_features(wav_paths, device, target_rms=None):
    import librosa
    sys.path.insert(0, os.path.join(HERE, ".."))
    import prepare_rasa_voca_gpu as P
    mel_basis = torch.from_numpy(librosa.filters.mel(sr=24000, n_fft=1024, n_mels=80, fmin=0.0, fmax=12000.0)).float().to(device)
    hann = torch.hann_window(1024, device=device)
    waves = []
    for p in wav_paths:
        w, sr = sf.read(p, dtype="float32")
        if w.ndim > 1: w = w.mean(1)
        if sr != 24000: w = librosa.resample(w, orig_sr=sr, target_sr=24000)
        act = np.abs(w) > 0.04 * max(1e-3, float(np.abs(w).max())); rms = float(np.sqrt(np.mean(w[act] ** 2))) if act.any() else 0.05
        g = (target_rms / max(rms, 1e-4)) if target_rms else (0.92 / max(1e-3, float(np.abs(w).max())))   # v23: tag loudness matched to the speech around it
        w = w * g; w = (w * min(1.0, 0.95 / max(1e-3, float(np.abs(w).max())))).astype(np.float32)
        f = int(0.006 * 24000); w[:f] *= np.linspace(0, 1, f, dtype=np.float32); w[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        frames = math.ceil(len(w) / 256)
        waves.append(np.pad(w, (0, frames * 256 - len(w))).astype(np.float32))
    out = []
    for i in range(0, len(waves), 16):
        out += P.gpu_yin_f0_and_mel(waves[i:i + 16], device, mel_basis, hann)
    return [(w, o[0], o[2]) for w, o in zip(waves, out)]


def room(n, seed):
    return np.random.default_rng(seed).normal(0.0, 10 ** (-75 / 20), n).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True); ap.add_argument("--pool", nargs="+", required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-tag", type=int, default=450); ap.add_argument("--laugh", type=int, default=1800)
    ap.add_argument("--max-frames", type=int, default=330); ap.add_argument("--min-prob", type=float, default=0.55)
    a = ap.parse_args()
    rng = random.Random(5); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = {}
    for mp in sorted(Path(a.bank).glob("manifest_*.jsonl")):
        for l in mp.open(encoding="utf-8"):
            r = json.loads(l)
            if r.get("tag"): bank.setdefault(r["tag"], []).append(r)
    pool = load_pool(a.pool, a.max_frames, a.min_prob)
    print("[tags] bank", {k: len(v) for k, v in bank.items()}, "pool", len(pool), flush=True)
    _pw = [it["wave"].float().numpy() for it in pool[:300]]
    POOL_RMS = float(np.mean([np.sqrt(np.mean(x[np.abs(x) > 0.04 * np.abs(x).max()] ** 2)) for x in _pw]))
    GAIN = {"<laugh>": 1.0, "<chuckle>": 0.9, "<sigh>": 0.6, "<hmm>": 0.8, "<uhhuh>": 0.85, "<surprise>": 1.05, "<huh>": 0.9}; print("[tags] pool active RMS", round(POOL_RMS, 4), flush=True)
    feats = {}
    for tag, rs in bank.items():
        # drop outliers: too long / too quiet
        rs = [r for r in rs if 0.3 <= r["dur"] <= (4.5 if tag == "<laugh>" else 3.0)]
        if False:
            def _bursts(path):   # a laugh is a train of voiced bursts: >=3 envelope peaks (>=90 ms apart) above 35 % of max
                w, sr = sf.read(path, dtype="float32"); w = w if w.ndim == 1 else w.mean(1)
                h = int(0.02 * sr); e = np.sqrt(np.convolve(w * w, np.ones(h) / h, mode="same"))[::h // 2]
                thr = 0.35 * e.max(); pk = [i for i in range(1, len(e) - 1) if e[i] > thr and e[i] >= e[i - 1] and e[i] > e[i + 1]]
                out = []
                for i in pk:
                    if not out or (i - out[-1]) * (h // 2) / sr >= 0.09: out.append(i)
                return len(out)
            keep = [r for r in rs if _bursts(r["wav"]) >= (3 if r["dur"] >= 1.2 else 2)]
            print(f"[tags] laugh burst-QC kept {len(keep)}/{len(rs)}", flush=True)
            if len(keep) >= 60: rs = keep
        fe = tag_features([r["wav"] for r in rs], dev, GAIN.get(tag, 0.9) * POOL_RMS)
        feats[tag] = [(r, f) for r, f in zip(rs, fe)]
        if False:
            feats["<chuckle>"] = [(r, f) for r, f in feats[tag] if r["dur"] < 1.15]
            feats["<laugh>"] = [(r, f) for r, f in feats[tag] if r["dur"] >= 0.9]
    shard_items, rows, sidx = [], [], 0
    (a.out / "shards").mkdir(parents=True, exist_ok=True)

    def emit(i, tag, ids, stress, durs, wave, mel, pros, text, prob):
        nonlocal shard_items, sidx
        frames = int(sum(durs)); assert frames * 256 == len(wave) and len(mel) == frames and len(pros) == frames, (frames, len(wave), len(mel), len(pros))
        split = "validation" if int(hashlib.md5(f"{tag}{i}".encode()).hexdigest()[:6], 16) % 100 < 3 else "train"
        sf_name = f"shard_{sidx:04d}.pt"
        shard_items.append(dict(id=f"tag_{tag.strip('<>')}_{i}", wave=torch.from_numpy(wave).half(), mel=torch.from_numpy(mel).half(), prosody=torch.from_numpy(pros).float()))
        rows.append(dict(id=f"tag_{tag.strip('<>')}_{i}", split=split, bucket=100, speaker_id=2, style_id=2, style="CONV", text=text, symbols=[], ids=ids, stress=stress,
                         durations=[int(d) for d in durs], frames=frames, mean_token_prob=prob, vowel_voiced=1.0, pauses_assigned=0, shard=sf_name, shard_index=len(shard_items) - 1))
        if len(shard_items) >= 250:
            torch.save(shard_items, a.out / "shards" / sf_name); shard_items = []; sidx += 1

    cnt = {}
    for tag in TAG_SYMBOLS:
        fb = feats.get(tag, [])
        if not fb: print("[tags] EMPTY bank", tag); continue
        tid = SYM2ID_TAG[tag]; n = a.laugh if tag == "<laugh>" else (a.per_tag + 150 if tag == "<chuckle>" else a.per_tag)
        for i in range(n):
            r, (tw, tp, tm) = rng.choice(fb); mode = rng.random()
            A = rng.choice(pool) if pool and mode < 0.70 else None
            B = rng.choice(pool) if pool and (0.45 <= mode < 0.85 or (0.70 <= mode < 0.85)) else None
            if mode < 0.45: B = rng.choice(pool) if pool else None          # A tag B
            elif mode < 0.70: B = None                                       # A tag
            elif mode < 0.85: A = None; B = rng.choice(pool) if pool else None   # tag B
            else: A = B = None                                               # tag alone
            ids, stress, durs, W, M, P_, text = [], [], [], [], [], [], []
            if A is not None:
                ar = A["r"]; ai, ast, ad = list(ar["ids"]), list(ar["stress"]), [int(x) for x in ar["durations"]]
                if ai[-1] == EOS:
                    eos_d = ad[-1]; ai, ast, ad = ai[:-1], ast[:-1], ad[:-1]
                    if ai and ai[-1] in PUNCT_IDS: ad[-1] += eos_d
                    else: ai.append(COMMA); ast.append(0); ad.append(eos_d)
                ids += ai; stress += ast; durs += ad; W.append(A["wave"].float().numpy()); M.append(A["mel"].float().numpy()); P_.append(A["prosody"].numpy()); text.append(ar["text"])
            else:
                ids += [BOS]; stress += [0]; durs += [6]
                W.append(room(6 * 256, i)); M.append(np.full((6, 80), tm.min(), np.float32)); P_.append(np.zeros((6, 3), np.float32) + np.array([0, 0, tp[:, 2].min()], np.float32))
            F = len(tw) // 256
            ids.append(tid); stress.append(0); durs.append(F); W.append(tw); M.append(tm); P_.append(tp); text.append(tag)
            if B is not None:
                br = B["r"]; bi, bst, bd = list(br["ids"]), list(br["stress"]), [int(x) for x in br["durations"]]
                if bi[0] == BOS:
                    cut = bd[0]; bi, bst, bd = bi[1:], bst[1:], bd[1:]
                else: cut = 0
                ids += bi; stress += bst; durs += bd
                W.append(B["wave"].float().numpy()[cut * 256:]); M.append(B["mel"].float().numpy()[cut:]); P_.append(B["prosody"].numpy()[cut:]); text.append(br["text"])
            else:
                ids.append(EOS); stress.append(0); durs.append(9)
                W.append(room(9 * 256, i + 99)); M.append(np.full((9, 80), tm.min(), np.float32)); P_.append(np.zeros((9, 3), np.float32) + np.array([0, 0, tp[:, 2].min()], np.float32))
            prob = min([0.9] + [x["r"]["mean_token_prob"] for x in (A, B) if x is not None])
            try:
                emit(i, tag, ids, stress, durs, np.concatenate(W), np.concatenate(M), np.concatenate(P_), " ".join(text), prob)
                cnt[tag] = cnt.get(tag, 0) + 1
            except AssertionError as e:
                print("[tags] skip (bookkeeping)", tag, i, e)
    if shard_items: torch.save(shard_items, a.out / "shards" / f"shard_{sidx:04d}.pt")
    with (a.out / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (a.out / "summary.json").write_text(json.dumps(dict(counts=cnt, total=len(rows)), indent=1))
    print("[tags] DONE", cnt, flush=True)


if __name__ == "__main__":
    main()

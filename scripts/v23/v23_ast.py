#!/usr/bin/env python3
"""v23: AudioSet-AST event scorer for the non-verbal tag banks.  python v23_ast.py --manifests <glob> --out scores.jsonl
Each clip gets prob (sigmoid) for event groups: laugh / sigh / hum / gasp / speech / music / breath / cough ..."""
import argparse, glob, json, sys, os
import numpy as np, soundfile as sf, torch, librosa
GROUPS = {
 "laugh": ["Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle", "Baby laughter"],
 "sigh": ["Sigh"],
 "hum": ["Humming"],
 "gasp": ["Gasp", "Breathing", "Pant", "Sniff"],
 "groan": ["Groan", "Grunt", "Whimper", "Moan"],
 "music": ["Music", "Musical instrument", "Singing", "Synthesizer", "Siren", "Beep, bleep", "Whistling", "Whistle"],
 "speech": ["Speech", "Male speech, man speaking", "Female speech, woman speaking", "Narration, monologue", "Conversation"],
 "noise": ["Noise", "White noise", "Static", "Hiss", "Buzz", "Mechanical fan"],
 "cry": ["Crying, sobbing", "Whimper", "Wail, moan"],
 "cough": ["Cough", "Throat clearing", "Sneeze", "Sniff", "Burping, eructation", "Fart", "Hiccup", "Snort"],
 "scream": ["Screaming", "Shout", "Yell"],
}
def load_model(dev):
    from transformers import ASTFeatureExtractor, ASTForAudioClassification
    n = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = ASTFeatureExtractor.from_pretrained(n); m = ASTForAudioClassification.from_pretrained(n).to(dev).eval().half()
    lab = {v: int(k) for k, v in m.config.id2label.items()}
    idx = {g: [lab[x] for x in xs if x in lab] for g, xs in GROUPS.items()}
    return fe, m, idx
@torch.no_grad()
def score(paths, fe, m, idx, dev, bs=32):
    out = []
    for i in range(0, len(paths), bs):
        ws = []
        for p in paths[i:i + bs]:
            w, sr = sf.read(p, dtype="float32"); w = w if w.ndim == 1 else w.mean(1)
            if sr != 16000: w = librosa.resample(w, orig_sr=sr, target_sr=16000)
            ws.append(np.pad(w, (0, max(0, 8000 - len(w)))) if len(w) < 8000 else w)
        x = fe(ws, sampling_rate=16000, return_tensors="pt")["input_values"].to(dev).half()
        pr = torch.sigmoid(m(x).logits.float()).cpu().numpy()
        for r in pr: out.append({g: float(r[ix].max()) for g, ix in idx.items()})
    return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--manifests", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); dev = "cuda"
    rows = [json.loads(l) for g in a.manifests for f in sorted(glob.glob(g)) for l in open(f, encoding="utf8") if l.strip()]
    rows = [r for r in rows if r.get("tag")]
    if a.limit: rows = rows[:a.limit]
    fe, m, idx = load_model(dev); sc = score([r["wav"] for r in rows], fe, m, idx, dev)
    with open(a.out, "w") as f:
        for r, s in zip(rows, sc): f.write(json.dumps(dict(id=r["id"], tag=r["tag"], dur=r["dur"], wav=r["wav"], **s)) + "\n")
    import collections
    agg = collections.defaultdict(list)
    for r, s in zip(rows, sc): agg[r["tag"]].append(s)
    for t, ss in agg.items():
        print(t, len(ss), {g: round(float(np.mean([s[g] for s in ss])), 3) for g in GROUPS}, "| >0.3:", {g: round(float(np.mean([s[g] > 0.3 for s in ss])), 2) for g in ("laugh", "sigh", "hum", "music", "speech")})

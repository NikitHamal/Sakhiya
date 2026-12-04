#!/usr/bin/env python3
"""Render ear-test clips for every new training snapshot of a running job (runs on the MoLab box, low priority, 2 threads).

  PYTHONPATH=/work/tts_repo python3 scripts/v21_snapshot_render.py --run-dir /work/tts/s4/checkpoints/voca_en9m --tag en9m [--watch]

For each `inference_ema_step<N>.pt` (and `inference_ema.pt`) not rendered yet it writes /work/v21/<tag>/step<N>/{id}.mp3 + index.json
(English / Nepali / code-switch sentences, voices Sakhiya, Sagar, Rasa-F, raw model + the shipped v2b polish chain).
Never raises on a single failing clip; the live cards read index.json.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

REPO = os.environ.get("TTS_REPO", "/work/tts_repo")
sys.path.insert(0, REPO)

SETS = {
    "en": [
        "Good morning, welcome to the evening news.",
        "The weather in Kathmandu will stay clear through the weekend, but clouds are expected on Monday.",
        "A small model can still sound natural and clear, even when it runs entirely on your phone.",
    ],
    "ne": ["नमस्ते, म सखिया हुँ। म तपाईंको लागि नेपाली बोल्छु।"],
    "mix": ["कृपया यो QR code scan गरेर application download गर्नुहोस्।"],
}
VOICES = {2: "Sakhiya", 1: "Sagar", 0: "Rasa-F"}


def render_ckpt(path, out_dir, torch, n_threads=2):
    from sakhiya.voca import SakhiyaVoca, SakhiyaVocaConfig
    from sakhiya.voca.frontend import phonemize_bilingual
    from sakhiya.voca.render import SR, polish

    torch.set_num_threads(n_threads)
    st = torch.load(path, map_location="cpu", weights_only=False)
    m = SakhiyaVoca(SakhiyaVocaConfig.from_dict(st["config"]))
    m.load_state_dict(st.get("ema_model") or st["model"], strict=False)
    m = m.eval()
    os.makedirs(out_dir, exist_ok=True)
    clips = []
    for spk, vname in VOICES.items():
        for kind, texts in SETS.items():
            if kind != "en" and spk != 2:
                continue
            for i, t in enumerate(texts):
                cid = f"{vname}_{kind}{i}"
                try:
                    _, ids, sst, _ = phonemize_bilingual(t, lang="auto", v_mode="kathmandu", vocab="bi81")
                    with torch.no_grad():
                        w, _ = m.synthesize(torch.tensor([ids]), torch.tensor([sst]), speaker=spk, speed=1.0)
                    w = polish(w[0].float().numpy(), SR)
                    pk = float(np.max(np.abs(w)) + 1e-9)
                    w = (w / pk * 0.89).astype(np.float32)
                    wav = os.path.join(out_dir, cid + ".wav")
                    import soundfile as sf
                    sf.write(wav, w, SR)
                    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "64k", os.path.join(out_dir, cid + ".mp3")], check=True, timeout=60)
                    os.remove(wav)
                    clips.append({"id": cid, "voice": vname, "kind": kind, "text": t, "sec": round(len(w) / SR, 2)})
                except Exception as e:  # noqa: BLE001
                    print("clip failed", cid, type(e).__name__, str(e)[:120], flush=True)
    json.dump({"ckpt": os.path.basename(path), "step": st.get("step"), "time": time.strftime("%H:%M:%S"), "clips": clips},
              open(os.path.join(out_dir, "index.json"), "w"), ensure_ascii=False)
    return len(clips)


def todo(run_dir, tag):
    out = []
    for p in glob.glob(os.path.join(run_dir, "inference_ema*.pt")):
        mt = re.search(r"step(\d+)", os.path.basename(p))
        name = f"step{mt.group(1)}" if mt else "latest"
        d = f"/work/v21/{tag}/{name}"
        stamp = os.path.join(d, ".src")
        key = f"{os.path.getmtime(p):.0f}"
        if os.path.exists(stamp) and open(stamp).read() == key:
            continue
        out.append((p, d, stamp, key, int(mt.group(1)) if mt else 10 ** 9))
    return sorted(out, key=lambda x: x[4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    import torch
    while True:
        for p, d, stamp, key, _ in todo(a.run_dir, a.tag):
            time.sleep(5)  # let the trainer finish writing the file
            try:
                n = render_ckpt(p, d, torch, a.threads)
                open(stamp, "w").write(key)
                print(time.strftime("%H:%M:%S"), "rendered", p, n, flush=True)
            except Exception as e:  # noqa: BLE001
                print(time.strftime("%H:%M:%S"), "render failed", p, type(e).__name__, str(e)[:160], flush=True)
        if not a.watch:
            return
        time.sleep(120)


if __name__ == "__main__":
    main()

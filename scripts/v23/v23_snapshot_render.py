#!/usr/bin/env python3
"""Render ear-test clips (news with numbers, tech words, conversation, every tag) for each new snapshot of a v22 run.
  python3 scripts/v22/v22_snapshot_render.py --run-dir /work/tts/s4/checkpoints/voca_v22_t --tag teacher --watch
Writes /work/v23/<tag>/step<N>/{id}.mp3 + index.json (read by monitor/cards_v22.py)."""
import argparse, glob, json, os, re, subprocess, sys, time
import numpy as np
REPO = os.environ.get("TTS_REPO", "/work/tts/repo"); sys.path.insert(0, REPO)
SETS = {
    "news": ["नेपाल विद्युत प्राधिकरणले ४५० मेगावाट बिजुली निर्यात गर्ने सम्झौता गरेको छ।",
             "यस वर्ष निर्यात १७ प्रतिशतले बढेको छ तर आयात १४ प्रतिशतले घटेको छ।"],
    "tech": ["च्याट जीपीटी र जेमिनाई जस्ता एआई टुलले जटिल तर्क गर्न, लामो कोड लेख्न र धेरै चरण भएका कामहरू सजिलै गर्छन्।",
             "क्यूआर कोड स्क्यान गरेर डिजिटल वालेटबाट भुक्तानी गर्नुहोस्।"],
    "conv": ["हजुर आउनुभयो, स्वागत छ! आज त निकै रमाइलो दिन रहेछ।", "ए साँच्चै? मैले त थाहै पाएको थिइनँ!"],
    "tags": ["तिमीले त मलाई हँसाइहाल्यौ <laugh> ल अब काममा लागौं।", "<laugh> हा, यस्तो पनि हुन्छ र!", "ए साँच्चै? <laugh> मलाई त विश्वासै लागेन।",
             "आज त साह्रै थाकियो <sigh> अब आराम गर्नुपर्छ।", "<sigh> के गर्ने त, यस्तै हो।",
             "मैले त्यस्तो भनेको थिइनँ <hmm> तपाईंले गलत बुझ्नुभयो।", "<hmm> त्यो त सोच्नुपर्ने कुरा हो।",
             "के भन्नुभयो <huh> फेरि भन्नुहोस् त।", "<surprise> यति धेरै मान्छे!", "हजुर, बुझें <uhhuh> म अहिल्यै गर्छु।",
             "अनि त्यसपछि के भयो <chuckle> साह्रै अचम्म लाग्यो।", "<chuckle> त्यो त मजाक पो रहेछ।"],
}


def render_ckpt(path, out_dir, torch, n_threads=4):
    from sakhiya.voca import SakhiyaVoca, SakhiyaVocaConfig
    from sakhiya.voca.frontend import phonemize_with_tags
    from sakhiya.voca.render import SR, polish
    import soundfile as sf
    torch.set_num_threads(n_threads)
    st = torch.load(path, map_location="cpu", weights_only=False)
    m = SakhiyaVoca(SakhiyaVocaConfig.from_dict(st["config"])); m.load_state_dict(st.get("ema_model") or st["model"], strict=False); m = m.eval()
    has_tags = m.config.vocab_size >= 68
    os.makedirs(out_dir, exist_ok=True); clips = []
    for kind, texts in SETS.items():
        if kind == "tags" and not has_tags: continue
        for i, t in enumerate(texts):
            cid = f"{kind}{i}"
            try:
                _, ids, sst = phonemize_with_tags(t)
                with torch.no_grad():
                    w, _ = m.synthesize(torch.tensor([ids]), torch.tensor([sst]), speaker=2, speed=1.0)
                w = polish(w[0].float().numpy(), SR); w = (w / (float(np.max(np.abs(w))) + 1e-9) * 0.89).astype(np.float32)
                wav = os.path.join(out_dir, cid + ".wav"); sf.write(wav, w, SR)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "64k", os.path.join(out_dir, cid + ".mp3")], check=True, timeout=60)
                os.remove(wav); clips.append({"id": cid, "voice": "Sakhiya", "kind": kind, "text": t, "sec": round(len(w) / SR, 2)})
            except Exception as e:  # noqa: BLE001
                print("clip failed", cid, type(e).__name__, str(e)[:160], flush=True)
    json.dump({"ckpt": os.path.basename(path), "step": st.get("step"), "time": time.strftime("%H:%M:%S"), "clips": clips}, open(os.path.join(out_dir, "index.json"), "w"), ensure_ascii=False)
    return len(clips)


def todo(run_dir, tag):
    out = []
    for p in glob.glob(os.path.join(run_dir, "inference_ema*.pt")):
        mt = re.search(r"step(\d+)", os.path.basename(p)); name = f"step{mt.group(1)}" if mt else "latest"
        d = f"/work/v23/{tag}/{name}"; stamp = os.path.join(d, ".src"); key = f"{os.path.getmtime(p):.0f}"
        if os.path.exists(stamp) and open(stamp).read() == key: continue
        out.append((p, d, stamp, key, int(mt.group(1)) if mt else 10 ** 9))
    return sorted(out, key=lambda x: x[4])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--watch", action="store_true"); ap.add_argument("--threads", type=int, default=4); a = ap.parse_args()
    import torch
    while True:
        for p, d, stamp, key, _ in todo(a.run_dir, a.tag):
            time.sleep(5)
            try:
                n = render_ckpt(p, d, torch, a.threads); os.makedirs(d, exist_ok=True); open(stamp, "w").write(key); print(time.strftime("%H:%M:%S"), "rendered", p, n, flush=True)
            except Exception as e:  # noqa: BLE001
                print(time.strftime("%H:%M:%S"), "render failed", p, type(e).__name__, str(e)[:200], flush=True)
        if not a.watch: return
        time.sleep(90)


if __name__ == "__main__":
    main()

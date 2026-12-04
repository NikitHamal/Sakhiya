#!/usr/bin/env python3
"""v23: OmniVoice-Sakhiya interjection bank (her timbre).  Many prompt FAMILIES per tag (words + tags, EN + NE); selection by acoustic rules happens in v23_select.py.
usage: v23_bank_gen.py --out DIR --shard i --nshards n"""
import argparse, json, os, random, sys, time
import numpy as np, soundfile as sf, torch, librosa
sys.path.insert(0, "/work/tts/repo/scripts/v22"); sys.path.insert(0, "/work/tts/repo/scripts/sakhiya_pro"); sys.path.insert(0, "/work/tts/repo/scripts"); sys.path.insert(0, "/work/tts/repo")
from v22_render import trim
from omnivoice.models.omnivoice import OmniVoice, OmniVoiceGenerationConfig
FAM = {  # tag -> [(text, lang, weight)]
 "<hmm>": [("Hmm.", "en", 3), ("Hmmm...", "en", 3), ("Mmm.", "en", 2), ("[dissatisfaction-hnn]", "en", 3), ("हम्म...", "npi", 3), ("हुँ...", "npi", 2), ("Hmm, let me think.", "en", 1)],
 "<uhhuh>": [("Uh-huh.", "en", 3), ("Mm-hmm.", "en", 3), ("[confirmation-en]", "en", 3), ("अँ... हो।", "npi", 2), ("हुन्छ, अँ।", "npi", 1), ("Mhm.", "en", 2)],
 "<surprise>": [("Oh!", "en", 3), ("Ah!", "en", 3), ("Wow!", "en", 1), ("[surprise-oh]", "en", 3), ("[surprise-ah]", "en", 3), ("[surprise-wa]", "en", 1), ("ओहो!", "npi", 3), ("अरे!", "npi", 3), ("ए!", "npi", 2), ("ह!", "npi", 1)],
 "<huh>": [("Huh?", "en", 3), ("Eh?", "en", 3), ("What?", "en", 1), ("[question-en]", "en", 3), ("[question-ah]", "en", 2), ("हँ?", "npi", 3), ("के?", "npi", 2), ("अँ?", "npi", 3), ("हो र?", "npi", 1)],
 "<sigh>": [("[sigh]", "en", 4), ("[sigh]", "npi", 1), ("Haaah.", "en", 2), ("Hhhh.", "en", 1), ("आहा...", "npi", 1), ("उफ्...", "npi", 2), ("[sigh] ओहो।", "npi", 1)],
}
N = {"<hmm>": 520, "<uhhuh>": 520, "<surprise>": 640, "<huh>": 520, "<sigh>": 480}
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); a = ap.parse_args()
rng = random.Random(23); rows = []
for tag, n in N.items():
    fam = FAM[tag]
    for i in range(n):
        t, lang, _ = rng.choices(fam, weights=[f[2] for f in fam])[0]
        rows.append(dict(id=f"x_{tag.strip('<>')}_{i:04d}", text=t, lang=lang, tag=tag, gs=rng.choice([2.0, 2.0, 3.0]), seed=500 + i, speed=rng.choice([0.9, 1.0, 1.0, 1.1])))
rows = [r for i, r in enumerate(rows) if i % a.nshards == a.shard]
os.makedirs(a.out + "/wavs", exist_ok=True); mp = f"{a.out}/manifest_{a.shard}.jsonl"
done = {json.loads(l)["id"] for l in open(mp)} if os.path.exists(mp) else set()
M = "/work/sp/dl/v4"; m = OmniVoice.from_pretrained(M, device_map="cuda", dtype=torch.bfloat16)
prompt = m.create_voice_clone_prompt(ref_audio=f"{M}/anchor_ref.wav", ref_text=json.load(open(f"{M}/anchor_ref.json"))["ref_text"])
t0 = time.time(); n = 0
with open(mp, "a", encoding="utf-8") as f:
    for r in rows:
        if r["id"] in done: continue
        try:
            torch.manual_seed(r["seed"]); cfg = OmniVoiceGenerationConfig(num_step=32, guidance_scale=r["gs"])
            w = np.asarray(m.generate(text=r["text"], language=r["lang"], generation_config=cfg, speed=r["speed"], voice_clone_prompt=prompt)[0], dtype=np.float32)
            if m.sampling_rate != 24000: w = librosa.resample(w, orig_sr=m.sampling_rate, target_sr=24000)
            if len(w) < 3000 or not np.isfinite(w).all() or float(np.abs(w).max()) < 0.02: continue
            w = trim(w, 24000, lead=0.03, tail=0.10, rel=0.01); dur = len(w) / 24000
            if dur < 0.2 or dur > 3.5: continue
            w = w * min(1.0, 0.9 / float(np.abs(w).max())); p = f"{a.out}/wavs/{r['id']}.wav"; sf.write(p, w, 24000, subtype="PCM_16")
            f.write(json.dumps(dict(id=r["id"], text=r["text"], wav=p, dur=round(dur, 3), tag=r["tag"], src="omni", fam=r["text"]), ensure_ascii=False) + "\n"); f.flush(); n += 1
            if n % 50 == 0: print(f"[bank s{a.shard}] {n}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
        except Exception as e: print("fail", r["id"], repr(e)[:120], flush=True)
print("DONE", n, flush=True)

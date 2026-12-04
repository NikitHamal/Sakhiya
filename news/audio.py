#!/usr/bin/env python3
"""NEBians News — audio compiler (v2: voice-only, real-sound beats, zero BGM).

  python3 news/audio.py news/projects/ep02

Reads  PROJECT/script.json, PROJECT/build/sources.json (real audio beats, from prep_media.py), PROJECT/build/credits.json
Writes PROJECT/build/{timeline.json, voice.wav, mix.wav, subtitles.srt, chapters.txt, audio_report.json}

House rules (enforced here, verified by qa.py):
  * Narration = Sakhiya VocaRenderer (default docs/models_sakhiya_new2b, override SAKHIYA_MODEL_DIR), prosody planned, -16 LUFS per line.
  * NO background music, NO synthetic SFX, NO room tone. The mix is the voice plus (optionally) short REAL-sound beats.
  * A real-sound beat plays only inside a scene's silent `pre` window, at -26 LUFS, hard-gated to 0.0 while Sakhiya speaks.
  * Final programme = -16 LUFS integrated, true-peak <= -1.5 dBFS.
Env: TTS_ROOT (dir holding the private `sakhiya/` python package + scripts/ampixa_render.py), default /work/tts
"""
import glob, json, os, shutil, sys
import numpy as np, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__))
TTS_ROOT = os.environ.get("TTS_ROOT", "e:/tts-1" if os.path.isdir("e:/tts-1") else "/work/tts")
sys.path.insert(0, TTS_ROOT); sys.path.insert(0, os.path.join(TTS_ROOT, "scripts")); sys.path.insert(0, os.path.join(HERE, "kit"))
import studio_audio as SA  # shared helpers: narrate(), set_lufs(), fade(), trim(), build_speech_mute_envelope(), write_srt() ...
from studio_audio import SR, PK_HZ, narrate, set_lufs, fade, trim, softlimit, lufs, to_sr, mono, build_speech_mute_envelope, fmt_srt_time

BEAT_LUFS = -26.0
DEFAULT_MODEL = os.environ.get("SAKHIYA_MODEL_DIR", os.path.join(TTS_ROOT, "docs", "models_sakhiya_new2b", "model.fp16.onnx"))


def find_ffmpeg():
    p = shutil.which("ffmpeg")
    if p and "namida" not in p.lower():
        return p
    for pat in [
        r"C:\Users\Acer\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\ffmpeg.exe",
        r"C:\Users\Acer\AppData\Local\Microsoft\WinGet\Links\ffmpeg.exe",
    ]:
        hits = glob.glob(pat)
        if hits:
            return hits[0]
    return p or "ffmpeg"


FFMPEG = find_ffmpeg()


def load_beat(src, B):
    p = src["file"] if os.path.isabs(src["file"]) else os.path.join(B, src["file"])
    w, sr = sf.read(p, dtype="float32"); w = to_sr(mono(w), sr)
    a, b = int(src.get("a", 0) * SR), int(src["b"] * SR) if "b" in src else None
    return w[a:b]


def master(B, target=-15.55, ceiling=0.84):
    """Broadcast master: gentle vocal leveling + presence EQ to -15.55 LUFS + brick-wall peak limiter."""
    import subprocess
    gain = 0.0
    chain = (
        "highpass=f=65,"
        "acompressor=threshold=-22dB:ratio=2.4:attack=6:release=120:makeup=1.5:knee=4,"
        "equalizer=f=2400:t=q:w=1.0:g=1.8,"
        "equalizer=f=3600:t=q:w=1.1:g=1.0,"
        "equalizer=f=185:t=q:w=1.0:g=0.8"
    )
    for it in range(4):
        af = f"{chain},volume={gain}dB,alimiter=limit={ceiling}:attack=4:release=70:level=disabled"
        subprocess.check_call([FFMPEG, "-y", "-loglevel", "error", "-i", B + "/mix_raw.wav", "-af", af, "-c:a", "pcm_s24le", B + "/mix.wav"])
        mx, _ = sf.read(B + "/mix.wav", dtype="float32"); lu = float(lufs(mx)); pk = float(np.abs(mx).max())  # measure the STEREO file (a mono downmix reads 3 LU lower than players do)
        print(f"master pass {it}: {lu:.2f} LUFS, peak {20 * np.log10(pk):.2f} dBFS", flush=True)
        if abs(lu - target) < 0.18: break
        gain += target - lu
    return mx.T, lu, pk


def main(proj):
    # NOTE: a beat whose source failed to download is skipped (warned), never fatal
    S = json.load(open(proj + "/script.json", encoding="utf-8")); B = proj + "/build"; os.makedirs(B + "/lines", exist_ok=True)
    srcs = json.load(open(B + "/sources.json")) if os.path.exists(B + "/sources.json") else {}
    credits = json.load(open(B + "/credits.json")) if os.path.exists(B + "/credits.json") else []
    voice_cfg = dict(S.get("voice", {})); voice_cfg.setdefault("model", DEFAULT_MODEL)
    if not os.path.isabs(voice_cfg["model"]): voice_cfg["model"] = os.path.join(TTS_ROOT, voice_cfg["model"])  # relative model dirs live in the TTS repo (docs/models_*)
    pron = S.get("pron", {})
    tl = dict(scenes=[], **S.get("canvas", {})); cur = 0.0; voice, beats, sent_counter, rep = [], [], 0, {}
    nlines = sum(1 for sc in S["scenes"] for it in sc["items"] if it["t"] == "line"); done = 0
    for sc in S["scenes"]:
        pre = sc.get("pre", 0.8); s_enter = cur; cur += pre; s0 = cur
        scn = dict(id=sc["id"], kind=sc["kind"], t0=round(s0, 3), items=[], **{k: v for k, v in sc.items() if k not in ("items", "id", "kind", "pre", "post")})
        if sc.get("beat") and sc["beat"]["key"] in srcs:  # real-sound beat inside the silent pre-window, ends >= 0.35 s before the first word
            bt = sc["beat"]; w = load_beat(srcs[bt["key"]], B); dur = min(len(w) / SR, float(bt.get("dur", 2.2)), max(0.4, pre - 0.5)); w = w[: int(dur * SR)]
            w = fade(set_lufs(w, bt.get("lufs", BEAT_LUFS)), 120, 420); beats.append((w, s_enter + 0.12, bt["key"])); scn["beat"] = dict(bt, t0=round(s_enter + 0.12, 3), d=round(dur, 3))
        for it in sc["items"]:
            ty = it["t"]
            if ty == "pause": cur += it["d"]; continue
            assert ty == "line", f"unknown item type {ty}"
            text = it.get("tts", it["ne"])
            for a, b in pron.items(): text = text.replace(a, b)
            w, cuts = narrate(text, voice_cfg, sent_base=sent_counter, cache=B + "/lines"); sent_counter += len(cuts)
            w = set_lufs(w, SA.NARR_LUFS); d = len(w) / SR; voice.append((int(cur * SR), w, "line"))
            scn["items"].append(dict(it, t0=round(cur, 3), d=round(d, 3), cuts=cuts)); done += 1
            words = len(it["ne"].split()); rep[it["id"]] = dict(dur=round(d, 2), words_per_s=round(words / d, 2), sentences=len(cuts)); print(f"[{done}/{nlines}] {it['id']} {d:.1f}s", flush=True)
            cur += d + it.get("gap", 0.36)
        cur += sc.get("post", 0.5); scn["t1"] = round(cur, 3); tl["scenes"].append(scn)
    total = cur + float(S.get("outro", 2.6)); tl["total"] = round(total, 3); n = int(total * SR); v = np.zeros(n, np.float32)
    for s, w, _ in voice: v[s:s + len(w)] += w[: n - s]
    gate = build_speech_mute_envelope(n, voice, min_open_gap_s=0.0, fade_s=0.10)
    bus = np.zeros(n, np.float32)
    for w, at, _ in beats:
        s = int(at * SR); e = min(n, s + len(w))
        if e > s: bus[s:e] += w[: e - s] * gate[s:e]
    mx = np.stack([v + bus, v + bus]).astype(np.float32); sf.write(B + "/mix_raw.wav", mx.T, SR, subtype="PCM_24")
    mx, lu, pk = master(B)
    sf.write(B + "/voice.wav", v, SR, subtype="PCM_24")
    SA.write_srt(tl, B + "/subtitles.srt")
    hop = SR // PK_HZ; m = len(v) // hop; pkv = np.abs((v + bus)[: m * hop]).reshape(m, hop).max(1); pkv = pkv / (np.percentile(pkv, 99.5) + 1e-9)
    tl["peaks"] = [int(x) for x in np.clip(pkv * 255, 0, 255)]; tl["pk_hz"] = PK_HZ; tl["credits"] = credits
    json.dump(tl, open(B + "/timeline.json", "w", encoding="utf-8"), ensure_ascii=False)
    with open(B + "/chapters.txt", "w", encoding="utf-8") as f:
        for sc in tl["scenes"]:
            t0 = max(0, sc["t0"] - 0.4) if sc["t0"] > 1 else 0; f.write(f"{int(t0 // 60):02d}:{int(t0 % 60):02d} {sc.get('title') or sc.get('h') or sc['id']}\n")
    leak = max((float(np.max(np.abs(bus[s:s + len(w)]))) for s, w, _ in voice), default=0.0)
    out = dict(total=round(total, 2), final_lufs=round(lu, 2), peak_dbfs=round(20 * np.log10(max(pk, 1e-9)), 2), beats=[(k, round(t, 2)) for _, t, k in beats], beat_speech_leak=round(leak, 8), lines=rep)
    json.dump(out, open(B + "/audio_report.json", "w"), indent=1)
    print("total", out["total"], "s | LUFS", out["final_lufs"], "| peak dBFS", out["peak_dbfs"], "| beats", len(beats), "| beat->speech leak", leak)
    assert leak < 1e-6, "real-sound beat leaked into speech"


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))

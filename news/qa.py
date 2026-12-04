#!/usr/bin/env python3
"""NEBians News — QA gates. Run all three before anything is released.

  python3 news/qa.py lint  PROJECT        script lint: Nepali style, banned literal translations, TTS-unsafe characters, caption/sentence parity
  python3 news/qa.py audio PROJECT        loudness, true-peak, beat->speech leak, pacing, silence/noise floor in gaps, subtitle parity
  python3 news/qa.py video PROJECT FILE   container checks: 1920x1080, fps, duration == timeline, audio stream, loudness of the muxed audio
Exit code != 0 on any FAIL. WARNs are listed for a human to look at.
"""
import glob, json, os, re, shutil, subprocess, sys


def _find_bin(name):
    p = shutil.which(name)
    if p and "namida" not in p.lower():
        return p
    for pat in [
        rf"C:\Users\Acer\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\{name}.exe",
        rf"C:\Users\Acer\AppData\Local\Microsoft\WinGet\Links\{name}.exe",
    ]:
        hits = glob.glob(pat)
        if hits:
            return hits[0]
    return p or name


# Devs/techies say these in English. Literal Nepali coinages sound stiff and unfamiliar -> keep the (Devanagari) English word.
BANNED = {"कृत्रिम बुद्धिमत्ता": "एआई", "कृत्रिम बौद्धिकता": "एआई", "अन्तर्जाल": "इन्टरनेट", "सङ्गणक": "कम्प्युटर", "संगणक": "कम्प्युटर", "अर्धचालक": "सेमिकन्डक्टर / चिप",
          "सामाजिक सञ्जाल": "सोसल मिडिया", "सामाजिक सन्जाल": "सोसल मिडिया", "अनुप्रयोग": "एप", "भण्डारण": "स्टोरेज", "यन्त्रमानव": "रोबोट", "सूचना प्रविधि": "आईटी",
          "गुप्तिकरण": "इन्क्रिप्सन", "कूटलेखन": "इन्क्रिप्सन", "मोडेल": "मोडल", "आँकडा": "डेटा", "तथ्याङ्क आधार": "डेटाबेस", "आभासी वास्तविकता": "भीआर", "दत्तांश": "डेटा", "ज्ञात": ""}
BANNED.pop("ज्ञात")
LATIN = re.compile(r"[A-Za-z]")
FAIL, WARN = [], []


def lint(proj):
    S = json.load(open(proj + "/script.json", encoding="utf-8")); ids = set(); words = 0
    for sc in S["scenes"]:
        for it in sc["items"]:
            if it["t"] != "line": continue
            ne, en, i = it["ne"], it["en"], it["id"]
            if i in ids: FAIL.append(f"duplicate id {i}")
            ids.add(i); words += len(ne.split()); spoken = it.get("tts", ne)
            for b, good in BANNED.items():
                if b in spoken: FAIL.append(f"{i}: literal term '{b}' -> use '{good}'")
            if LATIN.search(spoken): FAIL.append(f"{i}: Latin letters in spoken text (write Devanagari): {LATIN.search(spoken).group(0)}")
            if not re.search(r"[।?!]\s*$", ne): FAIL.append(f"{i}: line must end with । ? or !")
            if re.search(r"[0-9]", spoken) and not it.get("tts") and re.search(r"[0-9]+[.,][0-9]", spoken): WARN.append(f"{i}: Latin digits with separators in TTS text — spell it (tts field)")
            ns, es = len(re.split(r"(?<=[।?!])\s*", ne.strip())) - (1 if ne.strip().endswith(("।", "?", "!")) else 0), len([s for s in re.split(r"(?<=[.!?])\s+", en.strip()) if s])
            if ns != es: WARN.append(f"{i}: {ns} Nepali sentences vs {es} English sentences (caption pages will not split per sentence)")
            if max(len(s.split()) for s in re.split(r"(?<=[।?!])\s*", ne) if s) > 34: WARN.append(f"{i}: a sentence has >34 words — split it for TTS stability")
            if len(en) > 330: WARN.append(f"{i}: English caption too long for the pill")
            if "media" not in it and sc["kind"] == "story": FAIL.append(f"{i}: story line without media")
    print(f"lint: {len(ids)} lines, {words} Nepali words")


def audio(proj):
    B = proj + "/build"; R = json.load(open(B + "/audio_report.json")); TL = json.load(open(B + "/timeline.json"))
    import soundfile as sf, numpy as np
    if not (-16.6 <= R["final_lufs"] <= -15.4): FAIL.append(f"programme loudness {R['final_lufs']} LUFS (want -16 ±0.6)")
    if R["peak_dbfs"] > -1.4: FAIL.append(f"peak {R['peak_dbfs']} dBFS above -1.5")
    if R["beat_speech_leak"] > 1e-6: FAIL.append("real-sound beat leaks into speech")
    for lid, r in R["lines"].items():
        if not (1.3 <= r["words_per_s"] <= 3.8): WARN.append(f"{lid}: pacing {r['words_per_s']} words/s")
    v, sr = sf.read(B + "/voice.wav", dtype="float32"); m, _ = sf.read(B + "/mix.wav", dtype="float32"); m = m.mean(1) if m.ndim > 1 else m
    spans = [(int(it["t0"] * sr), int((it["t0"] + it["d"]) * sr)) for sc in TL["scenes"] for it in sc["items"] if it["t"] == "line"]
    for (a0, a1), (b0, _) in zip(spans, spans[1:]):
        if b0 < a1: FAIL.append("overlapping narration lines")
    gate = np.ones(len(m), bool)
    for a0, a1 in spans: gate[max(0, a0 - sr // 4): a1 + sr // 4] = False
    for sc in TL["scenes"]:
        if sc.get("beat"): gate[int(sc["beat"]["t0"] * sr): int((sc["beat"]["t0"] + sc["beat"]["d"] + .5) * sr)] = False
    gap = m[gate]
    if gap.size: 
        floor = 20 * np.log10(np.sqrt(np.mean(gap ** 2)) + 1e-12)
        print(f"gap noise floor (no speech, no beat): {floor:.1f} dBFS")
        if floor > -60: FAIL.append(f"noise/bed in gaps {floor:.1f} dBFS (must be < -60: no BGM, no room tone)")
    srt = open(B + "/subtitles.srt", encoding="utf-8").read().count(" --> ")
    nl = sum(1 for sc in TL["scenes"] for it in sc["items"] if it["t"] == "line")
    if srt != nl: FAIL.append(f"subtitle blocks {srt} != lines {nl}")
    print(f"audio: total {R['total']} s, LUFS {R['final_lufs']}, peak {R['peak_dbfs']} dBFS, beats {R['beats']}")


def video(proj, f):
    TL = json.load(open(proj + "/build/timeline.json"))
    j = json.loads(subprocess.check_output([_find_bin("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", f]))
    v = next(s for s in j["streams"] if s["codec_type"] == "video"); a = [s for s in j["streams"] if s["codec_type"] == "audio"]
    if (v["width"], v["height"]) != (TL.get("w", 1920), TL.get("h", 1080)): FAIL.append(f"size {v['width']}x{v['height']}")
    if not a: FAIL.append("no audio stream")
    dur = float(j["format"]["duration"])
    if abs(dur - TL["total"]) > 0.35: FAIL.append(f"duration {dur:.2f} vs timeline {TL['total']:.2f}")
    r = subprocess.run([_find_bin("ffmpeg"), "-nostats", "-i", f, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    lu = re.findall(r"I:\s+(-?\d+\.\d) LUFS", r); tp = re.findall(r"Peak:\s+(-?\d+\.\d) dBFS", r)
    print(f"video: {v['width']}x{v['height']} {v['r_frame_rate']} {dur:.1f}s, muxed LUFS {lu[-1] if lu else '?'}, true-peak {tp[-1] if tp else '?'}")
    if lu and not (-17 <= float(lu[-1]) <= -15): FAIL.append(f"muxed loudness {lu[-1]}")
    sz = os.path.getsize(f)  # SIZE GATE: release delivery file must be <= 80 MB (master*.mp4 exempt)
    print(f"video: file size {sz/1e6:.1f} MB, avg {sz*8/dur/1000:.0f} kb/s")
    if sz > 80_000_000 and not os.path.basename(f).startswith("master"): FAIL.append(f"file is {sz/1e6:.1f} MB (> 80 MB): compress to 50-80 MB")


if __name__ == "__main__":
    mode, proj = sys.argv[1], os.path.abspath(sys.argv[2])
    {"lint": lambda: lint(proj), "audio": lambda: audio(proj), "video": lambda: video(proj, sys.argv[3])}[mode]()
    for w in WARN: print("WARN", w)
    for f in FAIL: print("FAIL", f)
    print("QA", mode.upper(), "FAILED" if FAIL else "PASSED"); sys.exit(1 if FAIL else 0)

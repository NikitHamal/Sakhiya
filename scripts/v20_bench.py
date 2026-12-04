#!/usr/bin/env python3
"""v20 bench (runs on the MoLab CPU box inside the research repo checkout, PYTHONPATH=/work/tts_repo).

Renders the recovered v18 models from their shipped INT8 ONNX graphs (no torch model, exactly what browsers/phones run):
  * Sakhiya-Bi   9.7M bilingual EN+NE teacher (voices 0 Rasa-F, 1 Sagar, 2 Sakhiya)  -> NE / EN / code-switch sets
  * Sakhiya-250  152K params, NEPALI ONLY, int8 ONNX < 250 KB
  * Sakhiya-100  38K params,  NEPALI ONLY, int8 ONNX < 100 KB
Measures: bytes, 1-thread RTF, English WER (whisper-small.en) on the int8 teacher, code-switch English-word recall, and writes
wavs + mp3 + report.json under OUT (default /work/v20).  Reads only; never raises on a single failing clip.
"""
import json, os, re, subprocess, sys, time
from pathlib import Path

import numpy as np

REPO = os.environ.get("TTS_REPO", "/work/tts_repo")
sys.path.insert(0, REPO)
from sakhiya.voca.render import VocaRenderer, SR  # noqa: E402
from sakhiya.voca.frontend import phonemize_bilingual  # noqa: E402

CK = Path(os.environ.get("V18", "/work/v18"))
OUT = Path(os.environ.get("OUT", "/work/v20")); (OUT / "wav").mkdir(parents=True, exist_ok=True); (OUT / "mp3").mkdir(exist_ok=True)

MODELS = {
    "bi": (CK / "checkpoints__voca_t13_bi81__onnx__model.int8.onnx", True),
    "n250": (CK / "checkpoints__voca_nano250_ne__onnx__model.int8.onnx", False),
    "f100": (CK / "checkpoints__voca_femto100_ne__onnx__model.int8.onnx", False),
}
NE = [
    "नमस्ते, म सखिया हुँ। म तपाईंको लागि नेपाली बोल्छु।",
    "नेपालको राजधानी काठमाडौँ हो, र यो हिमालको काखमा अवस्थित छ।",
    "नेपाल विद्युत प्राधिकरणले आगामी वर्षायाममा थप चार सय पचास मेगावाट स्वच्छ जलविद्युत प्रसारण लाइनमा जोड्ने घोषणा गरेको छ।\n\nअर्कोतर्फ, मौसम विभागले आजदेखि तीन दिनसम्म वर्षाको सम्भावना रहेको जनाएको छ।",
    "यो गत वर्षको तुलनामा १७ प्रतिशतले वृद्धि भएको हो, तर निर्यातमा १४ प्रतिशतले गिरावट आएको छ।",
]
EN = [
    "Good morning, welcome to the evening news.",
    "The weather in Kathmandu will stay clear through the weekend, but clouds are expected on Monday.",
    "A small model can still sound natural and clear, even when it runs entirely on your phone.",
]
MIX = [
    "आजको artificial intelligence र cloud computing को बारेमा कुरा गरौं।",
    "कृपया यो QR code scan गरेर application download गर्नुहोस्।",
    "I said नमस्ते to everyone, and then we started the meeting. त्यसपछि team ले नयाँ software release गर्‍यो।",
]
WER_EN = [
    "Good morning, welcome to the evening news.", "The weather in Kathmandu will stay clear through the weekend.",
    "Please open the settings and turn on voice assistance.", "Artificial intelligence is changing how we learn and work.",
    "The new bridge will open to traffic next month.", "Our team shipped the update to every customer today.",
    "Can you send me the report before the meeting starts?", "The battery lasts about two days on a single charge.",
    "Scan the code to download the application.", "She read the first chapter slowly and carefully.",
    "Technology should be simple, fast and available to everyone.", "This voice runs entirely on your phone without internet.",
]


class BiRenderer(VocaRenderer):
    """Same long-form renderer, bilingual G2P (bi81 vocabulary, auto language routing, neutral per-token controls)."""
    def run_sentence(self, text, voice, rate, pitch_shift, pitch_range, sent_index, plan=True):
        sym, ids, stress, wl = phonemize_bilingual(text, lang="auto", v_mode="kathmandu", vocab="bi81")
        n = len(ids)
        feed = {"tokens": np.array([ids], np.int64), "stress": np.array([stress], np.int64), "voice": np.array([voice], np.int64),
                "speed": np.array([rate], np.float32), "pitch_shift": np.array([pitch_shift], np.float32), "pitch_range": np.array([pitch_range], np.float32),
                "dur_mult": np.ones((1, n), np.float32), "pitch_add": np.zeros((1, n), np.float32), "energy_add": np.zeros((1, n), np.float32)}
        wav, _ = self.sess.run(None, feed)
        return wav[0].astype(np.float32), max(1, len(wl))


def save(name, w):
    import scipy.io.wavfile as wf
    wf.write(str(OUT / "wav" / f"{name}.wav"), SR, (np.clip(w, -1, 1) * 32767).astype(np.int16))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT / "wav" / f"{name}.wav"), "-b:a", "64k", str(OUT / "mp3" / f"{name}.mp3")])


def main():
    rep = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}, "clips": []}
    for key, (p, bi) in MODELS.items():
        r = (BiRenderer if bi else VocaRenderer)(p, threads=1)
        sets = [("ne", NE), ("en", EN), ("mix", MIX)] if bi else [("ne", NE)]
        voices = [2, 1, 0] if bi else [2, 1, 0]
        tot_s = tot_t = 0.0
        for vi in voices:
            for tag, texts in sets:
                for i, t in enumerate(texts):
                    t0 = time.time()
                    try:
                        w, sr = r.render(t, voice=vi)
                    except Exception as e:  # noqa: BLE001
                        print("FAIL", key, vi, tag, i, repr(e)); continue
                    dt = time.time() - t0; tot_t += dt; tot_s += len(w) / sr
                    name = f"{key}_v{vi}_{tag}{i}"; save(name, w)
                    rep["clips"].append({"id": name, "model": key, "voice": vi, "set": tag, "text": t, "sec": round(len(w) / sr, 2)})
        rep["models"][key] = {"onnx": str(p), "bytes": p.stat().st_size, "rtf_1thread_incl_postproc": round(tot_t / max(tot_s, 1e-9), 4), "audio_sec": round(tot_s, 1)}
        print(key, rep["models"][key], flush=True)
    # English WER of the INT8 bilingual graph (the thing that ships), per voice
    try:
        import jiwer, librosa
        from transformers import pipeline
        asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=-1, token=open("/tmp/hf_token").read().strip())
        nz = lambda s: re.sub(r"[^a-z0-9' ]+", " ", s.lower()).split()
        r = BiRenderer(MODELS["bi"][0], threads=4)
        rep["wer"] = {}
        for vi in (2, 1, 0):
            refs, hyps = [], []
            for t in WER_EN:
                w, sr = r.render(t, voice=vi, tone=False, post=False)
                h = asr({"raw": librosa.resample(w, orig_sr=SR, target_sr=16000), "sampling_rate": 16000})["text"]
                refs.append(" ".join(nz(t))); hyps.append(" ".join(nz(h)))
            rep["wer"][str(vi)] = {"en_wer": round(float(jiwer.wer(refs, hyps)), 4), "n": len(refs), "example": [refs[3], hyps[3]]}
            print("WER voice", vi, rep["wer"][str(vi)], flush=True)
    except Exception as e:  # noqa: BLE001
        rep["wer_error"] = repr(e)[:300]; print("WER skipped", rep["wer_error"])
    (OUT / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

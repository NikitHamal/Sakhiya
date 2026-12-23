"""The native engine must give the same durations, spectrum and sound as the ONNX models with the website's vocoder."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).parent))
from engine import ROOT, Voice, library

MODELS = ROOT.parent / "docs/models"
VOICES = {"laya": "sakhiya-laya", "lite": "micro-am2", "english": "sakhiya-laya-en"}
PHRASES = {
    "ne": ["n ʌ m ʌ s t̪ e | , | m e r o | n a m | s ʌ kʰ i j a | h o | .", "a m a", "k", "n e p a l | s u n d̪ ʌ r | d̪ e s | h o | ; | ts ʌ l ʌ n u | dz a u | ?"],
    "en": ["h ə l oʊ , <sp> w ɜː l d .", "s t ɑːɹ t <sp> m ɛ n j uː", "b"],
}


def reference(folder, ids, stress):
    c = json.loads((folder / "config.json").read_text())
    enc, dec = (ort.InferenceSession(str(folder / c[k])) for k in ("enc_file", "dec_file"))
    feeds = {"tokens": np.int64([ids]), "stress": np.int64([stress])}
    hid, dlog, plog = enc.run(["hidden", "dur_log", "pause_logit"], feeds)
    phones, edges, vowels = set(c["phone_ids"]), set(c["edge_ids"]), set(c["vowel_ids"])
    dur = []
    for i, t in enumerate(ids):
        fr = max(1, int(np.floor(np.expm1(np.clip(dlog[0, i], 0, np.log1p(400))) + 0.5)))
        if not (t in phones or t in edges or plog[0, i] > 0):
            fr = 0
        if t == c["comma_id"] and 0 < i < len(ids) - 2:
            fr = max(fr, c["comma_min_frames"])
        dur.append(fr)
    rep = np.repeat(np.arange(len(ids)), dur)
    rel = np.concatenate([(np.arange(d) + 0.5) / d for d in dur if d])
    ff = np.stack([rel, 1 - rel, np.log1p(np.array(dur)[rep]) / 4], -1).astype(np.float32)
    vm = np.float32([ids[i] in vowels for i in rep])
    out = dec.run(["h_coeffs", "n_coeffs", "f0_hz"], {"expanded_hidden": hid[:, rep], "frame_feat": ff[None], "vowel_mask": vm[None], "pitch_range": np.array(1, np.float32)})
    mvf = None
    if c.get("split_band"):
        k = [c["sound_kinds"][ids[i]] for i in rep]
        mvf = [c["open_limit"] if x == 1 else c["consonant_limit"] if x in (2, 4) else 0.0 for x in k]
    h, n, f0 = (x.reshape(-1) for x in out)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "in.json").write_text(json.dumps(dict(h=h.tolist(), n=n.tolist(), f0=f0.tolist(), T=len(rep), lead=dur[0], trail=dur[-1], vm=vm.tolist(), mvf=mvf)))
        subprocess.run(["node", str(ROOT / "tests/vocode.cjs"), str(folder / "config.json"), str(d / "in.json"), str(d / "out")], check=True)
        wav = np.fromfile(d / "out", np.float32)
    return dur, h, n, f0, wav


def snr(ref, x):
    return 10 * np.log10(np.sum(ref**2) / max(np.sum((ref - x) ** 2), 1e-20))


def hiss(x):
    """Loudest 10 ms with more above 3.5 kHz than below, against the loudest 10 ms, in dB."""
    f = x[: len(x) // 240 * 240].reshape(-1, 240)
    e = np.abs(np.fft.rfft(f * np.hanning(240))) ** 2
    high = e[:, 35:].sum(1)
    return 10 * np.log10(high[high > e[:, :35].sum(1)].max() / e.sum(1).max())


def main():
    bad = 0
    for cpu in (None, b"sse2"):
        lib = library()
        lib.sk_force_cpu(cpu)
        for name, folder in VOICES.items():
            c = json.loads((MODELS / folder / "config.json").read_text())
            sym = {s: i for i, s in enumerate(c["symbols"])}
            edge = [c["symbols"][i] for i in c["edge_ids"]]
            v = Voice(name, lib)
            for text in PHRASES["en" if name == "english" else "ne"]:
                toks = [edge[0]] + text.split() + [edge[1]]
                ids = [sym[t] for t in toks]
                st = [1 if i in c["vowel_ids"] else 0 for i in ids]
                dur, h, n, f0, wav = reference(MODELS / folder, ids, st)
                mine = v.say(ids, st, raw=1)
                peak = max(1e-9, np.abs(mine).max())
                same = dur == [int(x) for x in v.debug("dur")]
                eh, en, ef = np.abs(v.debug("h") - h).max(), np.abs(v.debug("n") - n).max(), np.abs(v.debug("f0") / f0 - 1).max()
                s = snr(wav, mine * np.dot(wav, mine) / np.dot(mine, mine))
                # the breath gate of the English voice is normalised by its average, not by the finished utterance, hence the lower limit
                ok = same and eh < 5e-3 and en < 5e-3 and ef < 1e-3 and s > (25 if name == "english" else 45)
                bad += not ok
                print(f"{'ok ' if ok else 'BAD'} {lib.sk_cpu().decode()} {name:8} T={sum(dur):4} dur={same} h={eh:.1e} n={en:.1e} f0={ef:.1e} audio={s:.1f} dB peak={peak:.2f}")
    # reading in odd block sizes must not change a single sample
    v = Voice("laya")
    ids, st = [2, 28, 45, 33, 45, 39, 24, 49, 3], [0, 0, 1, 0, 0, 0, 0, 1, 0]
    same = np.array_equal(v.say(ids, st, block=100000), v.say(ids, st, block=77))
    print("block size does not matter:", same)
    # the level control must not turn up the hiss of छ against its vowel
    for name in ("laya", "lite"):
        c = json.loads((MODELS / VOICES[name] / "config.json").read_text())
        sym = c["symbols"].index
        for word in ("tsʰ ʌ", "tsʰ u", "ts i", "s a", "g ʌ r tsʰ ʌ", "b ʌ s"):
            ids = [sym(t) for t in ["<s>"] + word.split() + ["</s>"]]
            v = Voice(name)
            up = hiss(v.say(ids, [int(i in c["vowel_ids"]) for i in ids])) - hiss(v.say(ids, [int(i in c["vowel_ids"]) for i in ids], raw=1))
            bad += up > 2
            print("ok " if up <= 2 else "BAD", f"hiss of {word}, {name}: {up:+.1f} dB against the vowel")
    assert Voice("laya").lib.sk_load(b"SKV1garbage", 11) is None
    return int(bad + (not same))


if __name__ == "__main__":
    sys.exit(main())

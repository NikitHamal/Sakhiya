"""The native C++17 engine must match the WASM golden reference (docs/wasm/sakhiya_laya_wasm.wasm)
on durations, spectrum, F0, and waveform across both AVX2 and SSE2.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from engine import ROOT, Voice, library  # noqa: E402

MODELS = ROOT.parent / "docs/models"
VOICES = {"bilingual": "sakhiya-laya-bi", "lite": "micro-am2", "english": "sakhiya-laya-en"}
PHRASES = {
    "ne": [
        "n ʌ m ʌ s t̪ e | , | m e r o | n a m | s ʌ kʰ i j a | h o | .",
        "a m a",
        "k",
        "n e p a l | s u n d̪ ʌ r | d̪ e s | h o | ; | ts ʌ l ʌ n u | dz a u | ?",
    ],
    "en": ["h ə l oʊ , <sp> w ɜː l d .", "s t ɑːɹ t <sp> m ɛ n j uː", "b"],
    "bi81": [
        "n ʌ m ʌ s t̪ e ! a dz ʌ k o | m i t̪ ɪ ŋ | s t̪ ɑ ɹ t̪ | h u n tsʰ ʌ .",
        "h ə l oʊ , w ɜ ɹ l d̪ !",
        "j o | r a m r o | tsʰ ʌ , | t̪ ʌ r ʌ | t̪ j o | p ʌ n i | tsʰ ʌ .",
    ],
}


def tame_pre_comma_f0(f0, ids, dur, c):
    """In-place nonlinear tanh pre-comma pitch-spike tamer matching sakhiya_laya.hpp and docs/tts.js."""
    comma_id = c.get("comma_id", -1)
    T = len(f0)
    if comma_id is None or comma_id < 0 or T == 0:
        return f0
    out = np.array(f0, dtype=np.float32, copy=True)
    phones, vowels = set(c["phone_ids"]), set(c["vowel_ids"])
    tok_start = np.zeros(len(ids) + 1, dtype=np.int32)
    np.cumsum(dur, out=tok_start[1:])
    f0_lo = max(1.0, float(c.get("f0_min", 50.0)))
    f0_hi = float(c.get("f0_max", 0.0))
    max_up, max_dn = 0.085, 0.12
    for ci in range(1, len(ids) - 1):
        if ids[ci] != comma_id:
            continue
        vi, steps = ci - 1, 0
        while vi > 0 and steps < 5 and ids[vi] not in vowels:
            if ids[vi] not in phones:
                vi = -1
                break
            vi -= 1
            steps += 1
        if vi <= 0 or ids[vi] not in vowels:
            continue
        syl_start = int(tok_start[vi])
        syl_end = int(tok_start[ci])
        comma_end = min(T, int(tok_start[ci + 1]))
        if syl_start >= syl_end or syl_start >= T:
            continue
        ref = float(np.log(max(f0_lo, float(out[syl_start]))))
        for t in range(syl_start, comma_end):
            wt = 1.0 - (t - syl_end) / (comma_end - syl_end) if (t >= syl_end and comma_end > syl_end) else 1.0
            d_lf = float(np.log(max(f0_lo, float(out[t])))) - ref
            if d_lf > 0.0:
                d_new = max_up * float(np.tanh(d_lf / (max_up * 2.2)))
            elif d_lf < 0.0:
                d_new = -max_dn * float(np.tanh((-d_lf) / (max_dn * 2.0)))
            else:
                d_new = 0.0
            val = float(np.exp(ref + (1.0 - wt) * d_lf + wt * d_new))
            if val < f0_lo:
                val = f0_lo
            if f0_hi > 0.0 and val > f0_hi:
                val = f0_hi
            out[t] = np.float32(val)
    return out


def wasm_reference(folder, ids, stress, seed=42):
    """Run docs/wasm/sakhiya_laya_wasm.wasm against model.q8_0.gguf as the golden reference."""
    c = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    gguf = folder / c.get("gguf_file", "model.q8_0.gguf")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        in_path = d / "in.json"
        out_dir = d / "out"
        in_path.write_text(json.dumps({"ids": ids, "stress": stress, "seed": seed}), encoding="utf-8")
        subprocess.run(
            ["node", str(ROOT / "tests/wasm_ref.mjs"), str(gguf), str(folder / "config.json"), str(in_path), str(out_dir)],
            check=True,
        )
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        dur = meta["dur"]
        h = np.fromfile(out_dir / "h.f32", np.float32)
        n = np.fromfile(out_dir / "n.f32", np.float32)
        f0 = tame_pre_comma_f0(np.fromfile(out_dir / "f0.f32", np.float32), ids, dur, c)
        wav = np.fromfile(out_dir / "wav.f32", np.float32)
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
            c = json.loads((MODELS / folder / "config.json").read_text(encoding="utf-8"))
            sym = {s: i for i, s in enumerate(c["symbols"])}
            edge = [c["symbols"][i] for i in c["edge_ids"]]
            v = Voice(name, lib)
            n_syms = v.lib.sk_symbols(v.h)
            for text in PHRASES["ne" if n_syms == 61 else "en" if n_syms == 76 else "bi81"]:
                toks = [edge[0]] + text.split() + [edge[1]]
                ids = [sym[t] for t in toks]
                st = [1 if i in c["vowel_ids"] else 0 for i in ids]
                dur, h, n, f0, wav = wasm_reference(MODELS / folder, ids, st)
                mine = v.say(ids, st, raw=1)
                peak = max(1e-9, np.abs(mine).max())
                got_dur = [int(x) for x in v.debug("dur")]
                same = dur == got_dur
                eh = np.abs(v.debug("h") - h).max()
                en = np.abs(v.debug("n") - n).max()
                ef = np.abs(v.debug("f0") / f0 - 1).max()
                s = snr(wav, mine * np.dot(wav, mine) / np.dot(mine, mine))
                # the English voice's raw float32 peak can exceed 1.0 before int16 clipping (and its breath gate is average-normalised), hence the lower limit
                ok = same and eh < 5e-3 and en < 5e-3 and ef < 1e-3 and s > (25 if name == "english" else 45)
                bad += not ok
                print(f"{'ok ' if ok else 'BAD'} {lib.sk_cpu().decode()} {name:8} T={sum(dur):4} dur={same} h={eh:.1e} n={en:.1e} f0={ef:.1e} audio={s:.1f} dB peak={peak:.2f}")

    # reading in odd block sizes must not change a single sample
    lib = library()
    lib.sk_force_cpu(None)
    v = Voice("lite", lib)
    ids, st = [2, 28, 45, 33, 45, 39, 24, 49, 3], [0, 0, 1, 0, 0, 0, 0, 1, 0]
    same = np.array_equal(v.say(ids, st, block=100000), v.say(ids, st, block=77))
    print("block size does not matter:", same)

    # a word that ends in a hiss must not end in scraps of what was said before it
    for name in ("bilingual", "lite"):
        c = json.loads((MODELS / VOICES[name] / "config.json").read_text(encoding="utf-8"))
        sym = c["symbols"].index
        line = lambda text: ([sym(t) for t in ["<s>"] + text.split() + ["</s>"]], [int(t in "aeiouʌ") for t in ["<s>"] + text.split() + ["</s>"]])  # noqa: E731
        for word in ("s a s", "r a i s", "b a ts", "k ʌ ʃ"):
            alone, after = Voice(name, lib), Voice(name, lib)
            for text in ("a m a l e | b a b a l a i | b o l a u n u | bʱ ʌ j o .", "g a u | g a u | g a u | g a u ."):
                after.say(*line(text))
            same_end = np.array_equal(alone.say(*line(word), trail=0, block=2400), after.say(*line(word), trail=0, block=2400))
            bad += not same_end
            print("ok " if same_end else "BAD", f"{word}, {name}: the same after other speech")

    # the level control must not turn up the hiss of छ against its vowel
    for name in ("bilingual", "lite"):
        c = json.loads((MODELS / VOICES[name] / "config.json").read_text(encoding="utf-8"))
        sym = c["symbols"].index
        for word in ("tsʰ ʌ", "tsʰ u", "ts i", "s a", "g ʌ r tsʰ ʌ", "b ʌ s"):
            ids = [sym(t) for t in ["<s>"] + word.split() + ["</s>"]]
            v = Voice(name, lib)
            up = hiss(v.say(ids, [int(i in c["vowel_ids"]) for i in ids])) - hiss(v.say(ids, [int(i in c["vowel_ids"]) for i in ids], raw=1))
            bad += up > 2
            print("ok " if up <= 2 else "BAD", f"hiss of {word}, {name}: {up:+.1f} dB against the vowel")

    # malformed voice buffers must fail cleanly
    assert Voice("lite", lib).lib.sk_load(b"GGUFgarbage", 11) is None
    assert Voice("lite", lib).lib.sk_load(b"SKV1garbage", 11) is None
    return int(bad + (not same))


if __name__ == "__main__":
    sys.exit(main())

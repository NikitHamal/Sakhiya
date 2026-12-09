#!/usr/bin/env python3
"""Sakhiya CPU ONNX TTS Evaluation CI Gate (`scripts/tts_eval_gate.py`).

Self-contained CPU ONNX evaluation gate for `NikitHamal/Sakhiya` (requires only `Sakhiya`
and public `NikitHamal/asr/model_base_v4` — no private repos, CUDA GPUs, or HF tokens).

Evaluates every shipped model tier under `Sakhiya/docs/models/` (`v2b`, `micro-am2`, `nano`,
`femto`, `apex-tiny`, `apex-50m`, or any newly added tier) on leak-free `scripts/heldout_v4.json`
using:
  - Canonical browser JS frontend (`docs/g2p.js` + `docs/voca_frontend.js` + `docs/data/frontend.json`)
    executed via Node.js so CI exercises the exact phonemizer shipped to GitHub Pages.
  - Single-thread ONNX Runtime (`intra_op_num_threads=1`, `inter_op_num_threads=1`) to match
    GitHub Pages WASM execution.
  - Pinned `Shrota Base v4` ONNX ASR (22 MB int8, SHA-256 verified) — pure NumPy/SciPy + ORT.
  - Exact ONNX byte size vs `size.json` (`int8_bytes`).
  - Duration-stratified (`full_length` `dur_s > 1.0` vs `short_clip` `dur_s <= 1.0`) `raw_cer`,
    `num_norm_cer`, `pCER`, and `aFER`.
  - Pure NumPy acoustic forensics: `air_db`, `sib_peak_db`, `snr_db`, and `clicks`.
  - Per-tier JSON reports (`<out_dir>/<tier>.json`) and strict fail-closed verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

# Per-tier CI gate thresholds grounded in single-thread CPU / WASM budgets.
# Known tiers: v2b, micro-am2, nano, femto, apex-tiny, apex-50m.
TIER_THRESHOLDS: dict[str, dict[str, Any]] = {
    "v2b": {
        "max_int8_bytes": 12_000_000,
        "max_rtf_1thread": 0.25,
        "max_num_norm_cer": 0.25,
        "min_air_db": -45.0,
        "max_sib_peak_db": 10.0,
        "min_snr_db": 18.0,
        "max_clicks": 2,
    },
    "micro-am2": {
        "max_int8_bytes": 2_500_000,
        "max_rtf_1thread": 0.20,
        "max_num_norm_cer": 0.35,
        "min_air_db": -50.0,
        "max_sib_peak_db": 10.0,
        "min_snr_db": 15.0,
        "max_clicks": 2,
    },
    "nano": {
        "max_int8_bytes": 500_000,
        "max_rtf_1thread": 0.15,
        "max_num_norm_cer": 0.55,
        "min_air_db": -55.0,
        "max_sib_peak_db": 12.0,
        "min_snr_db": 12.0,
        "max_clicks": 3,
    },
    "femto": {
        "max_int8_bytes": 200_000,
        "max_rtf_1thread": 0.15,
        "max_num_norm_cer": 0.70,
        "min_air_db": -60.0,
        "max_sib_peak_db": 12.0,
        "min_snr_db": 10.0,
        "max_clicks": 4,
    },
    "apex-tiny": {
        "max_int8_bytes": 15_000_000,
        "max_rtf_1thread": 0.30,
        "max_num_norm_cer": 0.22,
        "min_air_db": -45.0,
        "max_sib_peak_db": 10.0,
        "min_snr_db": 18.0,
        "max_clicks": 2,
    },
    "apex-50m": {
        "max_int8_bytes": 60_000_000,
        "max_rtf_1thread": 0.50,
        "max_num_norm_cer": 0.18,
        "min_air_db": -45.0,
        "max_sib_peak_db": 10.0,
        "min_snr_db": 18.0,
        "max_clicks": 2,
    },
}

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "max_int8_bytes": 60_000_000,
    "max_rtf_1thread": 0.50,
    "max_num_norm_cer": 0.30,
    "min_air_db": -50.0,
    "max_sib_peak_db": 10.0,
    "min_snr_db": 15.0,
    "max_clicks": 2,
}

SR = 24000
ASR_SR = 16000
MAX_SEG_SEC = 22.0
BLANK_ID = 0
SP_CHAR = "\u2581"

# Pinned SHA-256 of NikitHamal/asr model_base_v4/model.int8.onnx (21,573,046 bytes)
SHROTA_BASE_V4_SHA256 = "759a716a04e7874f73b1c16e329120c3a36647be48dac130b5c4a6463cd015f1"

# Conformer-CTC log-mel constants (matches asr/js/features.js)
_N_FFT = 400
_HOP = 160
_N_MELS = 80
_N_FREQ = _N_FFT // 2 + 1
_FMIN = 20.0
_FMAX = 7600.0
_LOGMEL_CACHE: tuple[np.ndarray, np.ndarray] | None = None

PAUSE_SYMS = frozenset({"<s>", "</s>", "|", ",", ".", "?", "!", ";", "_"})
_NORM_PUNCT = re.compile(r"[।॥,.;:?!\"'()\[\]{}\-–—_/\u200c\u200d\s]+")

# Canonical spoken Nepali spelling normalizations for numeral & orthographic variants
CANONICAL_SPELLING_MAP: tuple[tuple[str, str], ...] = (
    ("रूपैयाँ", "रुपैयाँ"),
    ("रुपियाँ", "रुपैयाँ"),
    ("रूपियाँ", "रुपैयाँ"),
    ("रुपया", "रुपैयाँ"),
    ("पैंसट्ठी", "पैँसट्ठी"),
    ("पसठी", "पैँसट्ठी"),
    ("पैँसठी", "पैँसट्ठी"),
    ("चौँसट्ठी", "चौँसट्ठी"),
    ("चौंसट्ठी", "चौँसट्ठी"),
    ("छैसट्ठी", "छैसट्ठी"),
    ("छयासट्ठी", "छैसट्ठी"),
    ("पैँतालिस", "पैँतालिस"),
    ("पैंतालिस", "पैँतालिस"),
    ("पैंतालीस", "पैँतालिस"),
    ("पैँतीस", "पैँतिस"),
    ("पैंतीस", "पैँतिस"),
    ("पैंतिस", "पैँतिस"),
    ("चौँतीस", "चौँतिस"),
    ("चौंतीस", "चौँतिस"),
    ("सैँतीस", "सैँतिस"),
    ("सैंतीस", "सैँतिस"),
    ("बीस", "बिस"),
    ("तीस", "तिस"),
    ("चालीस", "चालिस"),
    ("साठ्ठी", "साठी"),
    ("अस्सी", "असी"),
    ("नब्बे", "नब्बे"),
    ("हजारौँ", "हजारौ"),
    ("तपाईं", "तपाई"),
    ("तपाइँ", "तपाई"),
    ("छैनन्", "छैनन"),
    ("हुनुहुन्छ", "हुनुहुन्छ"),
    ("गर्नुभयो", "गर्नुभयो"),
    ("ौँ", "ौ"),
    ("ैं", "ै"),
    ("ूँ", "ू"),
    ("ँ", "ं"),
    ("ई", "इ"),
    ("ऊ", "उ"),
    ("ी", "ि"),
    ("ू", "ु"),
    ("श", "स"),
    ("ष", "स"),
)

_NODE_FRONTEND_SCRIPT = r"""
const fs = require("fs");
const vm = require("vm");
const path = require("path");
const docsDir = process.argv[1];
const sandbox = {
  console, Math, Set, Map, Array, Object, String, Number, RegExp, JSON,
  Float32Array, Int32Array, Uint32Array,
};
sandbox.window = sandbox;
sandbox.self = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(docsDir, "g2p.js"), "utf8"), sandbox);
const frontendJson = JSON.parse(fs.readFileSync(path.join(docsDir, "data", "frontend.json"), "utf8"));
sandbox.F = frontendJson;
vm.runInContext("F = window.F; SK.F = window.F; window.SK = SK;", sandbox);
vm.runInContext(fs.readFileSync(path.join(docsDir, "voca_frontend.js"), "utf8"), sandbox);
const sym2id = Object.fromEntries(frontendJson.symbols.map((s, i) => [s, i]));
const texts = JSON.parse(fs.readFileSync(0, "utf8"));
const out = texts.map(t => {
  const r = sandbox.SK.vocaSymbols(String(t || ""), "ne");
  return {
    sym: r.sym,
    ids: r.sym.map(s => sym2id[s]),
    stress: r.stress,
    expanded: sandbox.expandNumbers(String(t || "")),
  };
});
process.stdout.write(JSON.stringify(out));
"""


def _build_articulatory_table() -> dict[str, np.ndarray]:
    tbl: dict[str, np.ndarray] = {}

    def v(
        syl=0.0, con=0.0, son=0.0, cnt=0.0, nas=0.0, voi=0.0, asp=0.0, mur=0.0,
        lab=0.0, den=0.0, alv=0.0, ret=0.0, pal=0.0, vel=0.0, glo=0.0,
        sib=0.0, aff=0.0, lat=0.0, rho=0.0, hi=0.0, lo=0.0, br=0.0,
    ) -> np.ndarray:
        return np.array([
            syl, con, son, cnt, nas, voi, asp, mur,
            lab, den, alv, ret, pal, vel, glo,
            sib, aff, lat, rho, hi, lo, br,
        ], dtype=np.float32)

    tbl["ʌ"] = v(syl=1, son=1, cnt=1, voi=1, hi=0.3, lo=0.4, br=0.6)
    tbl["a"] = v(syl=1, son=1, cnt=1, voi=1, hi=0.0, lo=1.0, br=0.3)
    tbl["i"] = v(syl=1, son=1, cnt=1, voi=1, pal=0.5, hi=1.0, lo=0.0, br=0.0)
    tbl["u"] = v(syl=1, son=1, cnt=1, voi=1, lab=0.5, vel=0.5, hi=1.0, lo=0.0, br=1.0)
    tbl["e"] = v(syl=1, son=1, cnt=1, voi=1, pal=0.4, hi=0.6, lo=0.0, br=0.0)
    tbl["o"] = v(syl=1, son=1, cnt=1, voi=1, lab=0.5, vel=0.4, hi=0.6, lo=0.0, br=0.9)
    tbl["ɛ"] = v(syl=1, son=1, cnt=1, voi=1, pal=0.3, hi=0.3, lo=0.5, br=0.0)
    tbl["ɔ"] = v(syl=1, son=1, cnt=1, voi=1, lab=0.4, vel=0.3, hi=0.3, lo=0.5, br=0.8)

    for base, nsym in (
        ("ʌ", "ʌ̃"), ("a", "ã"), ("i", "ĩ"), ("u", "ũ"), ("e", "ẽ"), ("o", "õ"), ("ɛ", "ɛ̃"), ("ɔ", "ɔ̃"),
        ("a", "ã"), ("i", "ĩ"), ("u", "ũ"), ("e", "ẽ"), ("o", "õ"),
    ):
        arr = tbl[base].copy()
        arr[4] = 1.0
        tbl[nsym] = arr

    tbl["k"] = v(con=1, vel=1)
    tbl["kʰ"] = v(con=1, asp=1, vel=1)
    tbl["g"] = v(con=1, voi=1, vel=1)
    tbl["gʱ"] = v(con=1, voi=1, asp=1, mur=1, vel=1)
    tbl["ŋ"] = v(con=1, son=1, nas=1, voi=1, vel=1)

    tbl["ts"] = v(con=1, alv=0.6, pal=0.4, sib=0.6, aff=1)
    tbl["tsʰ"] = v(con=1, asp=1, alv=0.6, pal=0.4, sib=0.6, aff=1)
    tbl["dz"] = v(con=1, voi=1, alv=0.6, pal=0.4, sib=0.6, aff=1)
    tbl["dzʱ"] = v(con=1, voi=1, asp=1, mur=1, alv=0.6, pal=0.4, sib=0.6, aff=1)
    tbl["ɲ"] = v(con=1, son=1, nas=1, voi=1, pal=1)

    tbl["ʈ"] = v(con=1, ret=1)
    tbl["ʈʰ"] = v(con=1, asp=1, ret=1)
    tbl["ɖ"] = v(con=1, voi=1, ret=1)
    tbl["ɖʱ"] = v(con=1, voi=1, asp=1, mur=1, ret=1)
    tbl["ɳ"] = v(con=1, son=1, nas=1, voi=1, ret=1)
    tbl["ɽ"] = v(con=1, son=0.7, cnt=0.5, voi=1, ret=1, rho=0.8)
    tbl["ɽʱ"] = v(con=1, son=0.7, cnt=0.5, voi=1, asp=1, mur=1, ret=1, rho=0.8)

    tbl["t̪"] = v(con=1, den=1)
    tbl["t̪ʰ"] = v(con=1, asp=1, den=1)
    tbl["d̪"] = v(con=1, voi=1, den=1)
    tbl["d̪ʱ"] = v(con=1, voi=1, asp=1, mur=1, den=1)
    tbl["n"] = v(con=1, son=1, nas=1, voi=1, den=0.5, alv=0.5)

    tbl["p"] = v(con=1, lab=1)
    tbl["pʰ"] = v(con=1, asp=1, lab=1)
    tbl["b"] = v(con=1, voi=1, lab=1)
    tbl["bʱ"] = v(con=1, voi=1, asp=1, mur=1, lab=1)
    tbl["m"] = v(con=1, son=1, nas=1, voi=1, lab=1)

    tbl["j"] = v(son=1, cnt=1, voi=1, pal=1, hi=0.8)
    tbl["r"] = v(con=1, son=1, cnt=1, voi=1, alv=1, rho=1)
    tbl["l"] = v(con=1, son=1, cnt=1, voi=1, alv=1, lat=1)
    tbl["w"] = v(son=1, cnt=1, voi=1, lab=0.8, vel=0.5, hi=0.8, br=0.8)
    tbl["ʃ"] = v(con=1, cnt=1, pal=0.8, alv=0.4, sib=1)
    tbl["s"] = v(con=1, cnt=1, alv=1, sib=1)
    tbl["h"] = v(cnt=1, voi=0.5, asp=1, mur=0.5, glo=1)
    tbl["z"] = v(con=1, cnt=1, voi=1, alv=1, sib=1)
    tbl["f"] = v(con=1, cnt=1, lab=1, den=0.4)
    return tbl


ARTICULATORY_FEATURES: dict[str, np.ndarray] = _build_articulatory_table()
_ART_WEIGHTS = np.array([
    2.0, 1.8, 1.5, 1.2, 1.5, 1.0, 0.5, 0.5,
    1.4, 1.2, 1.0, 1.3, 1.2, 1.4, 1.0,
    1.3, 1.1, 1.2, 1.2, 1.0, 1.0, 0.9,
], dtype=np.float32)
_ART_ZERO = np.zeros(22, dtype=np.float32)


def articulatory_distance(sym_a: str, sym_b: str) -> float:
    if sym_a == sym_b:
        return 0.0
    if {sym_a, sym_b} == {"s", "ʃ"}:
        return 0.08
    va = ARTICULATORY_FEATURES.get(sym_a, _ART_ZERO)
    vb = ARTICULATORY_FEATURES.get(sym_b, _ART_ZERO)
    diff = float(np.sum(np.abs(va - vb) * _ART_WEIGHTS) / np.sum(_ART_WEIGHTS))
    return min(1.0, diff * 2.2)


def _levenshtein(seq_a: list[Any], seq_b: list[Any]) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


def _articulatory_dtw_edit(ref_phones: list[str], hyp_phones: list[str]) -> float:
    n, m = len(ref_phones), len(hyp_phones)
    if n == 0:
        return float(m)
    if m == 0:
        return float(n)
    dp = np.zeros((n + 1, m + 1), dtype=np.float32)
    dp[:, 0] = np.arange(n + 1, dtype=np.float32) * 0.65
    dp[0, :] = np.arange(m + 1, dtype=np.float32) * 0.65
    for i in range(1, n + 1):
        ra = ref_phones[i - 1]
        for j in range(1, m + 1):
            hb = hyp_phones[j - 1]
            sub = articulatory_distance(ra, hb)
            dp[i, j] = min(dp[i - 1, j] + 0.65, dp[i, j - 1] + 0.65, dp[i - 1, j - 1] + sub)
    return float(dp[n, m])


def normalize_nepali_orthography(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text).strip())
    return _NORM_PUNCT.sub("", t)


def normalize_spoken_nepali_from_expanded(expanded_text: str) -> str:
    t = unicodedata.normalize("NFC", str(expanded_text).strip())
    for src, dst in CANONICAL_SPELLING_MAP:
        t = t.replace(src, dst)
    return _NORM_PUNCT.sub("", t)


class JSFrontend:
    """Runs Sakhiya's canonical browser JS frontend (`docs/g2p.js` + `docs/voca_frontend.js`) via Node.js."""

    def __init__(self, docs_dir: Path):
        self.docs_dir = docs_dir.resolve()
        for req in ("g2p.js", "voca_frontend.js", "data/frontend.json"):
            if not (self.docs_dir / req).is_file():
                raise FileNotFoundError(f"Missing Sakhiya JS frontend asset: {self.docs_dir / req}")

    def analyze_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        res = subprocess.run(
            ["node", "-e", _NODE_FRONTEND_SCRIPT, str(self.docs_dir)],
            input=json.dumps(texts, ensure_ascii=False),
            text=True,
            capture_output=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Node.js Sakhiya frontend failed (rc={res.returncode}): {res.stderr.strip()}")
        return json.loads(res.stdout)


def score_nepali_transcription(
    ref_text: str,
    hyp_text: str,
    ref_fe: dict[str, Any],
    hyp_fe: dict[str, Any],
) -> dict[str, Any]:
    ref_chars = list(normalize_nepali_orthography(ref_text))
    hyp_chars = list(normalize_nepali_orthography(hyp_text))
    ocer = _levenshtein(ref_chars, hyp_chars) / max(len(ref_chars), 1)

    ref_norm_chars = list(normalize_spoken_nepali_from_expanded(ref_fe["expanded"]))
    hyp_norm_chars = list(normalize_spoken_nepali_from_expanded(hyp_fe["expanded"]))
    num_norm_cer = _levenshtein(ref_norm_chars, hyp_norm_chars) / max(len(ref_norm_chars), 1)

    ref_phones = [s for s in ref_fe["sym"] if s not in PAUSE_SYMS]
    hyp_phones = [s for s in hyp_fe["sym"] if s not in PAUSE_SYMS]
    ref_p = ["s" if p == "ʃ" else p for p in ref_phones]
    hyp_p = ["s" if p == "ʃ" else p for p in hyp_phones]
    pcer = _levenshtein(ref_p, hyp_p) / max(len(ref_p), 1)
    afer = _articulatory_dtw_edit(ref_phones, hyp_phones) / max(len(ref_phones), 1)

    return {
        "raw_cer": round(float(ocer), 4),
        "num_norm_cer": round(float(num_norm_cer), 4),
        "pCER": round(float(pcer), 4),
        "aFER": round(float(afer), 4),
    }


def _hz2mel(f: float) -> float:
    return 2595.0 * math.log10(1.0 + f / 700.0)


def _mel2hz(m: float) -> float:
    return 700.0 * (10.0 ** (m / 2595.0)) - 700.0


def _logmel_tables() -> tuple[np.ndarray, np.ndarray]:
    global _LOGMEL_CACHE
    if _LOGMEL_CACHE is not None:
        return _LOGMEL_CACHE
    n = np.arange(_N_FFT, dtype=np.float64)
    win = (0.5 - 0.5 * np.cos((2.0 * np.pi * n) / _N_FFT)).astype(np.float32)

    fft_freqs = np.linspace(0.0, ASR_SR / 2.0, _N_FREQ, dtype=np.float64)
    mel_pts = np.linspace(_hz2mel(_FMIN), _hz2mel(_FMAX), _N_MELS + 2, dtype=np.float64)
    hz_pts = np.array([_mel2hz(float(m)) for m in mel_pts], dtype=np.float64)

    fb = np.zeros((_N_FREQ, _N_MELS), dtype=np.float32)
    for i in range(_N_MELS):
        lo, c, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        en = 2.0 / max(hi - lo, 1e-8)
        up = (fft_freqs - lo) / max(c - lo, 1e-8)
        dn = (hi - fft_freqs) / max(hi - c, 1e-8)
        fb[:, i] = (np.maximum(0.0, np.minimum(up, dn)) * en).astype(np.float32)

    _LOGMEL_CACHE = (win, fb)
    return _LOGMEL_CACHE


def extract_conformer_logmel(wave: np.ndarray, cmvn: dict[str, Any]) -> np.ndarray:
    win, fb = _logmel_tables()
    mean = np.asarray(cmvn["mean"], dtype=np.float32)
    istd = 1.0 / np.maximum(np.asarray(cmvn["std"], dtype=np.float32), 1e-5)

    w = np.asarray(wave, dtype=np.float32).reshape(-1)
    pad = _N_FFT - _HOP
    x = np.concatenate([np.zeros(pad, dtype=np.float32), w])
    if x.size < _N_FFT:
        return np.zeros((0, _N_MELS), dtype=np.float32)
    n_frames = (x.size - _N_FFT) // _HOP + 1
    idx = np.arange(_N_FFT)[None, :] + _HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * win[None, :]
    spec = np.fft.rfft(frames, n=_N_FFT, axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = power @ fb
    log_mel = np.log(np.maximum(mel, 1e-10))
    return ((log_mel - mean[None, :]) * istd[None, :]).astype(np.float32)


def ctc_greedy_decode(logp: np.ndarray, pieces: list[str]) -> str:
    if logp.size == 0:
        return ""
    best = np.argmax(logp, axis=-1).tolist()
    ids: list[int] = []
    prev = -1
    for bi in best:
        if bi != prev and bi != BLANK_ID:
            ids.append(int(bi))
        prev = bi
    txt = "".join(pieces[i] for i in ids).replace(SP_CHAR, " ").strip()
    return " ".join(txt.split())


def _segments(wave: np.ndarray) -> list[tuple[int, int]]:
    max_len = int(MAX_SEG_SEC * ASR_SR)
    n = int(wave.size)
    if n <= max_len:
        return [(0, n)]
    segs: list[tuple[int, int]] = []
    start = 0
    while n - start > max_len:
        lo = start + int(0.6 * max_len)
        hi = start + max_len
        win = 3200
        best = hi
        best_e = float("inf")
        for p in range(lo, hi - win, 800):
            seg = wave[p:p + win:4]
            e = float(np.dot(seg, seg))
            if e < best_e:
                best_e = e
                best = p + (win >> 1)
        segs.append((start, best))
        start = best
    segs.append((start, n))
    return segs


def resample_to_16k(wave: np.ndarray, sr: int) -> np.ndarray:
    w = np.asarray(wave, dtype=np.float32).reshape(-1)
    if sr == ASR_SR or w.size == 0:
        return w
    from scipy.signal import resample_poly

    g = math.gcd(int(sr), ASR_SR)
    return resample_poly(w, ASR_SR // g, int(sr) // g).astype(np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ShrotaBaseV4ONNX:
    """Self-contained deterministic CPU ONNX Runtime `Shrota Base v4` Conformer-CTC ASR."""

    def __init__(
        self,
        model_dir: Path,
        *,
        threads: int = 1,
        expected_sha256: str = SHROTA_BASE_V4_SHA256,
    ):
        import onnxruntime as ort

        self.model_dir = model_dir.resolve()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Shrota Base v4 model_dir does not exist: {self.model_dir}")

        tok_path = self.model_dir / "tokenizer.json"
        cmvn_path = self.model_dir / "cmvn.json"
        onnx_path = self.model_dir / "model.int8.onnx"
        for req in (tok_path, cmvn_path, onnx_path):
            if not req.is_file():
                raise FileNotFoundError(f"Missing Shrota Base v4 asset: {req}")

        self.onnx_sha256 = sha256_file(onnx_path)
        if expected_sha256 and self.onnx_sha256 != expected_sha256:
            raise RuntimeError(
                f"Shrota Base v4 ONNX SHA-256 mismatch for {onnx_path}: "
                f"expected {expected_sha256}, got {self.onnx_sha256}"
            )

        self.pieces: list[str] = list(json.loads(tok_path.read_text(encoding="utf-8"))["pieces"])
        self.cmvn: dict[str, Any] = json.loads(cmvn_path.read_text(encoding="utf-8"))

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = int(threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    def transcribe(self, wave: np.ndarray, sr: int = SR) -> str:
        w16 = resample_to_16k(wave, sr)
        if w16.size == 0 or not np.isfinite(w16).all():
            raise ValueError("ShrotaBaseV4ONNX.transcribe received empty or non-finite waveform")
        parts: list[str] = []
        for s_idx, e_idx in _segments(w16):
            feats = extract_conformer_logmel(w16[s_idx:e_idx], self.cmvn)
            if feats.shape[0] < 8:
                continue
            out = self.session.run(None, {"feats": feats[None, :, :]})[0]
            parts.append(ctc_greedy_decode(np.asarray(out[0], dtype=np.float32), self.pieces))
        return " ".join(" ".join(parts).split())


def duration_stratum(dur_s: float) -> str:
    return "full_length" if float(dur_s) > 1.0 else "short_clip"


def stratify_rows(
    rows: list[dict[str, Any]],
    metric_keys: tuple[str, ...] = ("raw_cer", "num_norm_cer", "pcer", "afer"),
) -> dict[str, dict[str, Any]]:
    buckets = {
        "all": rows,
        "full_length": [r for r in rows if float(r.get("dur_s", 0.0)) > 1.0],
        "short_clip": [r for r in rows if float(r.get("dur_s", 0.0)) <= 1.0],
    }
    out: dict[str, dict[str, Any]] = {}
    for bname, brows in buckets.items():
        summary: dict[str, Any] = {"n": len(brows)}
        for k in metric_keys:
            vals = [float(r[k]) for r in brows if r.get(k) is not None]
            if vals:
                summary[k] = round(float(np.mean(vals)), 4)
        out[bname] = summary
    return out


def compute_acoustic_forensics(wave: np.ndarray, sr: int = SR) -> dict[str, Any]:
    """Pure NumPy acoustic forensics: `air_db`, `sib_peak_db`, `snr_db`, and `clicks`."""
    w = np.asarray(wave, dtype=np.float32).reshape(-1)
    if w.size < 1024 or not np.isfinite(w).all():
        return {"air_db": -99.0, "sib_peak_db": 99.0, "snr_db": 0.0, "clicks": 99}

    fft, hop = 1024, 256
    n_f = max(1, (w.size - fft) // hop + 1)
    win = np.hanning(fft).astype(np.float32)
    idx = np.arange(fft)[None, :] + hop * np.arange(n_f)[:, None]
    frames = w[idx] * win[None, :]
    specs = np.abs(np.fft.rfft(frames, n=fft, axis=-1)) + 1e-7
    frame_e = np.mean(frames ** 2, axis=1)

    freqs = np.fft.rfftfreq(fft, 1.0 / sr)
    mid_band = (freqs >= 600.0) & (freqs <= 4000.0)
    sib_band = (freqs >= 5000.0) & (freqs <= 9500.0)
    air_band = (freqs >= 8500.0) & (freqs <= 11500.0)

    max_e = float(np.max(frame_e)) + 1e-12
    active = frame_e > 0.02 * max_e
    if not np.any(active):
        active = np.ones(n_f, dtype=bool)

    mid_pow = np.mean(specs[:, mid_band] ** 2, axis=1) + 1e-12
    air_pow = np.mean(specs[:, air_band] ** 2, axis=1) + 1e-12
    air_db = float(10.0 * np.log10(float(np.mean(air_pow[active])) / float(np.mean(mid_pow[active]))))

    sib_pow = np.mean(specs[:, sib_band] ** 2, axis=1)
    sib_top = np.argsort(sib_pow)[-max(1, n_f // 8):]
    sib_db = 20.0 * np.log10(specs[sib_top][:, sib_band])
    k5 = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float32)
    sib_smooth = np.apply_along_axis(
        lambda r: np.convolve(np.pad(r, (2, 2), mode="edge"), k5, mode="valid"),
        1,
        sib_db,
    )
    sib_peak_db = float(np.percentile(np.abs(sib_db - sib_smooth), 90))

    rms_frames = np.sqrt(frame_e + 1e-12)
    speech_rms = float(np.percentile(rms_frames[active], 75))
    floor_rms = float(np.percentile(rms_frames, 5)) + 1e-7
    snr_db = float(20.0 * np.log10(max(speech_rms, 1e-7) / floor_rms))

    c_fft, c_hop = 512, 256
    c_nf = max(2, (w.size - c_fft) // c_hop + 1)
    c_win = np.hanning(c_fft).astype(np.float32)
    c_idx = np.arange(c_fft)[None, :] + c_hop * np.arange(c_nf)[:, None]
    c_spec = np.abs(np.fft.rfft(w[c_idx] * c_win[None, :], n=c_fft, axis=-1))
    flux = np.sqrt(np.mean(np.maximum(0.0, np.diff(np.log(c_spec + 1e-4), axis=0)) ** 2, axis=1))
    flux_z = (flux - float(np.median(flux))) / (float(np.std(flux)) + 1e-5)
    clicks = int(np.sum(flux_z > 8.0))

    return {
        "air_db": round(air_db, 2),
        "sib_peak_db": round(sib_peak_db, 2),
        "snr_db": round(snr_db, 2),
        "clicks": clicks,
    }


def _synthesize_single_thread(
    sess,
    ids: list[int],
    stress: list[int],
    text: str,
    voice: int = 2,
    rate: float = 1.0,
) -> tuple[np.ndarray, float]:
    n = len(ids)
    in_names = {i.name for i in sess.get_inputs()}
    feed: dict[str, Any] = {
        "tokens": np.array([ids], dtype=np.int64),
        "stress": np.array([stress], dtype=np.int64),
        "voice": np.array([voice], dtype=np.int64),
        "speed": np.array([rate], dtype=np.float32),
        "pitch_shift": np.array([0.0], dtype=np.float32),
        "pitch_range": np.array([1.0], dtype=np.float32),
    }
    if "dur_mult" in in_names:
        feed["dur_mult"] = np.ones((1, n), dtype=np.float32)
        feed["pitch_add"] = np.zeros((1, n), dtype=np.float32)
        feed["energy_add"] = np.zeros((1, n), dtype=np.float32)

    t0 = time.perf_counter()
    wav = sess.run(None, feed)[0][0].astype(np.float32)
    elapsed = time.perf_counter() - t0
    if wav.size == 0 or not np.isfinite(wav).all():
        raise RuntimeError(f"ONNX synthesis produced empty or non-finite waveform for {text!r}")
    dur_s = float(wav.size) / SR
    rtf = elapsed / max(dur_s, 1e-6)
    return wav, rtf


def evaluate_tier(
    tier: str,
    tier_dir: Path,
    prompts: list[dict[str, str]],
    prompt_fe: list[dict[str, Any]],
    warmup_fe: dict[str, Any],
    frontend: JSFrontend,
    asr: ShrotaBaseV4ONNX,
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    import onnxruntime as ort

    onnx_path = tier_dir / "model.int8.onnx"
    size_path = tier_dir / "size.json"
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Missing ONNX model for tier {tier}: {onnx_path}")

    actual_bytes = onnx_path.stat().st_size
    size_json = json.loads(size_path.read_text(encoding="utf-8")) if size_path.is_file() else {}
    declared_bytes = size_json.get("int8_bytes")

    # Single-thread ONNX Runtime session (intra=1, inter=1) matching GitHub Pages WASM
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    # Warmup once so first-call JIT/cache init doesn't distort RTF
    _synthesize_single_thread(sess, warmup_fe["ids"], warmup_fe["stress"], "नमस्ते।")

    synth_items: list[tuple[int, dict[str, str], dict[str, Any], float, float, str, dict[str, Any]]] = []
    hyps: list[str] = []
    for i, (item, ref_fe) in enumerate(zip(prompts, prompt_fe)):
        txt = item["text"]
        wav, rtf = _synthesize_single_thread(sess, ref_fe["ids"], ref_fe["stress"], txt)
        dur_s = round(float(wav.size) / SR, 3)
        hyp = asr.transcribe(wav, sr=SR)
        ac = compute_acoustic_forensics(wav, sr=SR)
        hyps.append(hyp)
        synth_items.append((i, item, ref_fe, dur_s, rtf, hyp, ac))

    hyp_fes = frontend.analyze_batch(hyps)

    rows: list[dict[str, Any]] = []
    rtfs: list[float] = []
    air_vals: list[float] = []
    sib_vals: list[float] = []
    snr_vals: list[float] = []
    click_counts: list[int] = []

    for (i, item, ref_fe, dur_s, rtf, hyp, ac), hyp_fe in zip(synth_items, hyp_fes):
        txt = item["text"]
        cat = item.get("cat", "heldout")
        sc = score_nepali_transcription(txt, hyp, ref_fe, hyp_fe)

        rtfs.append(rtf)
        if dur_s > 1.0:
            air_vals.append(ac["air_db"])
            sib_vals.append(ac["sib_peak_db"])
            snr_vals.append(ac["snr_db"])
            click_counts.append(ac["clicks"])

        rows.append(
            {
                "id": f"{cat}_{i:02d}",
                "cat": cat,
                "dur_s": dur_s,
                "stratum": duration_stratum(dur_s),
                "rtf_1thread": round(rtf, 5),
                "ref": txt,
                "hyp": hyp,
                "raw_cer": sc["raw_cer"],
                "num_norm_cer": sc["num_norm_cer"],
                "pcer": sc["pCER"],
                "afer": sc["aFER"],
                **ac,
            }
        )

    by_stratum = stratify_rows(rows)
    mean_rtf = round(float(np.mean(rtfs)), 5)
    p95_rtf = round(float(np.percentile(rtfs, 95)), 5)
    full_cer = by_stratum["full_length"].get("num_norm_cer", by_stratum["all"].get("num_norm_cer", 1.0))
    mean_air_db = round(float(np.mean(air_vals)), 2) if air_vals else -99.0
    mean_sib_peak_db = round(float(np.mean(sib_vals)), 2) if sib_vals else 99.0
    mean_snr_db = round(float(np.mean(snr_vals)), 2) if snr_vals else 0.0
    max_clicks = int(max(click_counts)) if click_counts else 0
    total_clicks = int(sum(click_counts)) if click_counts else 0

    violations: list[str] = []
    if declared_bytes is None:
        violations.append("missing size.json int8_bytes")
    elif int(declared_bytes) != actual_bytes:
        violations.append(f"exact size mismatch: size.json int8_bytes={declared_bytes} != actual={actual_bytes}")
    if actual_bytes > int(thresholds["max_int8_bytes"]):
        violations.append(f"int8_bytes {actual_bytes} > budget {thresholds['max_int8_bytes']}")
    if mean_rtf > float(thresholds["max_rtf_1thread"]):
        violations.append(f"rtf_1thread {mean_rtf:.4f} > budget {thresholds['max_rtf_1thread']}")
    if full_cer > float(thresholds["max_num_norm_cer"]):
        violations.append(f"full_length num_norm_cer {full_cer:.4f} > budget {thresholds['max_num_norm_cer']}")
    if mean_air_db < float(thresholds["min_air_db"]):
        violations.append(f"air_db {mean_air_db:.2f} < floor {thresholds['min_air_db']}")
    if mean_sib_peak_db > float(thresholds["max_sib_peak_db"]):
        violations.append(f"sib_peak_db {mean_sib_peak_db:.2f} > ceiling {thresholds['max_sib_peak_db']}")
    if mean_snr_db < float(thresholds["min_snr_db"]):
        violations.append(f"snr_db {mean_snr_db:.2f} < floor {thresholds['min_snr_db']}")
    if max_clicks > int(thresholds["max_clicks"]):
        violations.append(f"clicks {max_clicks} > budget {thresholds['max_clicks']}")

    return {
        "tier": tier,
        "model_path": str(onnx_path),
        "int8_bytes": actual_bytes,
        "declared_int8_bytes": declared_bytes,
        "int8_mb": round(actual_bytes / 1e6, 3),
        "asr_engine": "shrota_onnx_base_v4",
        "asr_sha256": asr.onnx_sha256,
        "threads": {"intra_op_num_threads": 1, "inter_op_num_threads": 1},
        "n_prompts": len(rows),
        "rtf_1thread": mean_rtf,
        "rtf_1thread_p95": p95_rtf,
        "num_norm_cer": full_cer,
        "raw_cer": by_stratum["full_length"].get("raw_cer", by_stratum["all"].get("raw_cer")),
        "pcer": by_stratum["full_length"].get("pcer", by_stratum["all"].get("pcer")),
        "afer": by_stratum["full_length"].get("afer", by_stratum["all"].get("afer")),
        "by_duration_stratum": by_stratum,
        "acoustics": {
            "air_db": mean_air_db,
            "sib_peak_db": mean_sib_peak_db,
            "snr_db": mean_snr_db,
            "clicks_max": max_clicks,
            "clicks_total": total_clicks,
        },
        "thresholds": thresholds,
        "violations": violations,
        "gate_pass": len(violations) == 0,
        "rows": rows,
    }


def verify_reports_complete(out_dir: Path, expected_tiers: list[str]) -> list[str]:
    """Verify every evaluated tier has a valid non-empty JSON report on disk and passes."""
    errors: list[str] = []
    for tier in expected_tiers:
        rp = out_dir / f"{tier}.json"
        if not rp.is_file():
            errors.append(f"Missing model eval JSON report for tier '{tier}': {rp}")
            continue
        try:
            data = json.loads(rp.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Corrupt eval JSON for tier '{tier}': {exc}")
            continue
        if not data.get("gate_pass", False):
            errors.append(f"Tier '{tier}' failed gate: {data.get('violations')}")
    return errors


def _resolve_asr_dir(asr_dir_arg: str | None, sakhiya_dir: Path) -> Path:
    if asr_dir_arg:
        p = Path(asr_dir_arg).resolve()
        if (p / "tokenizer.json").is_file():
            return p
        if (p / "model_base_v4" / "tokenizer.json").is_file():
            return p / "model_base_v4"
        raise FileNotFoundError(f"Shrota Base v4 model not found at {p}")
    for cand in (
        sakhiya_dir.parent / "asr" / "model_base_v4",
        Path.cwd() / "asr" / "model_base_v4",
        Path("/app/asr/model_base_v4"),
    ):
        if (cand / "tokenizer.json").is_file():
            return cand
    raise FileNotFoundError("Shrota Base v4 model_base_v4 not found; pass --asr-dir or set SHROTA_BASE_V4_DIR.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Sakhiya CPU ONNX TTS Evaluation CI Gate")
    ap.add_argument("--sakhiya-dir", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--asr-dir", default=os.environ.get("SHROTA_BASE_V4_DIR"))
    ap.add_argument("--prompts", default=None, help="Path to heldout_v4.json (default: scripts/heldout_v4.json)")
    ap.add_argument("--tiers", default="", help="Comma-separated tier subset (default: all dirs under docs/models/)")
    ap.add_argument("--out-dir", default="eval_reports", help="Output directory for per-tier JSON reports")
    ap.add_argument("--verify-only", action="store_true", help="Only verify existing per-tier JSON reports in --out-dir")
    args = ap.parse_args()

    sakhiya_dir = Path(args.sakhiya_dir).resolve()
    models_root = sakhiya_dir / "docs" / "models"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.tiers:
        tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    else:
        tiers = sorted(d.name for d in models_root.iterdir() if d.is_dir() and not d.name.startswith("."))

    if not tiers:
        print(f"ERROR: No model tiers found under {models_root}", file=sys.stderr)
        return 1

    if args.verify_only:
        errs = verify_reports_complete(out_dir, tiers)
        if errs:
            for e in errs:
                print(f"FAIL: {e}", file=sys.stderr)
            return 1
        print(f"PASS: Verified {len(tiers)} tier eval JSON reports in {out_dir}")
        return 0

    prompts_path = Path(args.prompts).resolve() if args.prompts else (sakhiya_dir / "scripts" / "heldout_v4.json")
    if not prompts_path.is_file():
        print(f"ERROR: Missing held-out prompt file: {prompts_path}", file=sys.stderr)
        return 1
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))["rows"]

    frontend = JSFrontend(sakhiya_dir / "docs")
    all_ref_fe = frontend.analyze_batch(["नमस्ते।"] + [p["text"] for p in prompts])
    warmup_fe = all_ref_fe[0]
    prompt_fe = all_ref_fe[1:]

    t_start = time.perf_counter()
    asr_dir = _resolve_asr_dir(args.asr_dir, sakhiya_dir)
    asr = ShrotaBaseV4ONNX(asr_dir, threads=1, expected_sha256=SHROTA_BASE_V4_SHA256)
    print(f"Loaded Shrota Base v4 ONNX (sha256={asr.onnx_sha256[:16]}...)", flush=True)

    summary_tiers: dict[str, Any] = {}
    any_fail = False
    for tier in tiers:
        tier_dir = models_root / tier
        thresholds = dict(TIER_THRESHOLDS.get(tier, DEFAULT_THRESHOLDS))
        t0 = time.perf_counter()
        report = evaluate_tier(tier, tier_dir, prompts, prompt_fe, warmup_fe, frontend, asr, thresholds)
        dt = round(time.perf_counter() - t0, 2)
        report["elapsed_s"] = dt

        report_path = out_dir / f"{tier}.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        status = "PASS" if report["gate_pass"] else "FAIL"
        if not report["gate_pass"]:
            any_fail = True
        print(
            f"[{status}] tier={tier:10s} mb={report['int8_mb']:6.3f} rtf_1t={report['rtf_1thread']:.4f} "
            f"cer_full={report['num_norm_cer']:.4f} air={report['acoustics']['air_db']:+.1f}dB "
            f"sib={report['acoustics']['sib_peak_db']:.1f}dB snr={report['acoustics']['snr_db']:.1f}dB "
            f"clicks={report['acoustics']['clicks_max']} ({dt:.1f}s)",
            flush=True,
        )
        if report["violations"]:
            for v in report["violations"]:
                print(f"   VIOLATION ({tier}): {v}", file=sys.stderr)

        summary_tiers[tier] = {k: v for k, v in report.items() if k != "rows"}

    total_s = round(time.perf_counter() - t_start, 2)
    summary = {
        "asr_engine": "shrota_onnx_base_v4",
        "asr_sha256": asr.onnx_sha256,
        "prompts_file": str(prompts_path),
        "n_prompts": len(prompts),
        "elapsed_s": total_s,
        "tiers": summary_tiers,
        "all_pass": not any_fail,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Post-verification: ensure no missing eval JSON report
    post_errs = verify_reports_complete(out_dir, tiers)
    if post_errs or any_fail:
        for e in post_errs:
            print(f"FAIL: {e}", file=sys.stderr)
        print(f"TTS EVAL GATE FAILED in {total_s:.1f}s", file=sys.stderr)
        return 1

    print(f"TTS EVAL GATE PASSED ({len(tiers)} tiers in {total_s:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

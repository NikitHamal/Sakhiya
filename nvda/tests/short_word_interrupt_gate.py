#!/usr/bin/env python3
"""CPU-only 1-core NVDA short-word and interrupt release gate.

Evaluates a candidate Sakhiya voice on a fixed 200-item prompt suite
(50 Nepali single words, 50 English UI words, 50 isolated Devanagari/Latin letters,
and 50 Hindi/code-mixed short tokens) at 1.0x, 1.5x, and 2.5x speech rates with:

  - LRU cache disabled (KEEP_BYTES = 0)
  - Raw model mode (bypasses SHORT, SHORT_NE, LETTER, SQUEEZE_FROM, OPENING,
    LETTER_LEAST, hidden carriers, and post-trimming in speaker.py)
  - Single CPU core execution (sk_threads(1) + 1-thread ORT/BLAS)

Pass thresholds (release mode is fail-closed):
  - Single-word ASR WER <= 12% at 1.0x (also reported at 1.5x and 2.5x)
  - Zero clipped stops (> 15 ms onset ramp, hard onset clip, offset truncation, or silent)
  - Cold-start time-to-first-audio <= 35 ms on 1 CPU core
  - Mid-utterance cancel() stop latency < 30 ms with 0 post-cancel frames and 0 click spikes
  - Zero audio click spikes (|diff(x)| > 0.35)

Usage:
  python3 nvda/tests/short_word_interrupt_gate.py --self-test
  SAKHIYA_LIB=nvda/build/libsakhiya.so python3 nvda/tests/short_word_interrupt_gate.py \\
      --voice bilingual --smoke --audit-baseline --report /tmp/gate_report.json
  SAKHIYA_LIB=nvda/build/libsakhiya.so python3 nvda/tests/short_word_interrupt_gate.py \\
      --voice bilingual --ne-asr-model /path/ne_asr --en-asr-model /path/en_asr \\
      --report /tmp/gate_report.json
"""
from __future__ import annotations

import argparse
import ctypes as C
import difflib
import json
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

# Enforce 1-thread BLAS/OMP/ORT before importing numpy/onnxruntime
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
NVDA_ROOT = HERE.parent
REPO_ROOT = NVDA_ROOT.parent
DEFAULT_PROMPTS_PATH = HERE / "short_word_prompts_200.json"

SAMPLE_RATE = 24000
SPEECH_RATES: tuple[float, ...] = (1.0, 1.5, 2.5)
REQUIRED_CATEGORY_COUNTS: dict[str, int] = {
    "nepali_single_words": 50,
    "english_ui_words": 50,
    "isolated_letters": 50,
    "hindi_and_code_mixed": 50,
}

# Release gate thresholds
MAX_WER_1_0X = 0.12
MAX_ONSET_RAMP_MS = 15.0
MAX_CLIPPED_STOPS = 0
MAX_TTFA_MS = 35.0
MAX_CANCEL_LATENCY_MS = 30.0
MAX_POST_CANCEL_FRAMES = 0
MAX_CLICK_SPIKES = 0
CLICK_DIFF_THRESHOLD = 0.35
SILENCE_PEAK_THRESHOLD = 0.01

# Reference duration spread ratios from tts/docs/breakthrough/2026-12-04_AUDIT.md
AUDIT_BASELINE_REFS: dict[str, float] = {
    "b01_word": 2.44,
    "b16_short": 2.28,
    "b18_question": 2.26,
}

LATIN_LETTER_ALIASES: dict[str, set[str]] = {
    "a": {"a", "ay", "eh", "hey"},
    "b": {"b", "be", "bee"},
    "c": {"c", "see", "sea"},
    "d": {"d", "dee"},
    "e": {"e", "ee", "he"},
    "f": {"f", "ef", "eff"},
    "g": {"g", "gee"},
    "h": {"h", "aitch"},
    "i": {"i", "eye"},
    "j": {"j", "jay"},
    "k": {"k", "kay", "okay"},
    "l": {"l", "el", "ell"},
    "m": {"m", "em"},
    "n": {"n", "en"},
    "o": {"o", "oh"},
    "p": {"p", "pee", "pea"},
    "q": {"q", "queue", "cue"},
    "r": {"r", "are"},
    "s": {"s", "es", "ess"},
    "t": {"t", "tea", "tee"},
    "u": {"u", "you"},
    "v": {"v", "vee", "we"},
    "w": {"w", "doubleyou", "double"},
    "x": {"x", "ex"},
    "y": {"y", "why"},
    "z": {"z", "zed", "zee", "said"},
}


# ---- 1. Prompt suite validation ----


def load_prompt_suite(path: Path = DEFAULT_PROMPTS_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("items", [])
    if len(items) != 200:
        raise ValueError(f"Expected exactly 200 prompt items, got {len(items)}")
    counts: dict[str, int] = {}
    seen_ids: set[str] = set()
    for it in items:
        item_id = it["id"]
        if item_id in seen_ids:
            raise ValueError(f"Duplicate prompt id: {item_id}")
        seen_ids.add(item_id)
        cat = it["category"]
        counts[cat] = counts.get(cat, 0) + 1
        if not it.get("text"):
            raise ValueError(f"Empty text for item {item_id}")
    if counts != REQUIRED_CATEGORY_COUNTS:
        raise ValueError(f"Category counts mismatch: got {counts}, expected {REQUIRED_CATEGORY_COUNTS}")
    return data


# ---- 2. Pure signal analysis helpers ----


def detect_click_spikes(wav: np.ndarray, threshold: float = CLICK_DIFF_THRESHOLD) -> int:
    """Count isolated sample-to-sample discontinuities exceeding threshold (matches audio_forensics.py)."""
    arr = np.asarray(wav, dtype=np.float64)
    if arr.size < 2:
        return 0
    return int(np.sum(np.abs(np.diff(arr)) > threshold))


def _rms_envelope_1ms(wav: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """1 ms-hop RMS envelope using a 2 ms analysis window."""
    arr = np.asarray(wav, dtype=np.float64)
    hop = max(1, sr // 1000)  # 24 samples at 24 kHz
    win = hop * 2  # 48 samples (2 ms)
    if arr.size < win:
        arr = np.pad(arr, (0, win - arr.size))
    n_frames = 1 + (arr.size - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = arr[idx]
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-18)


def analyze_stop_clipping(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    max_onset_ramp_ms: float = MAX_ONSET_RAMP_MS,
) -> dict[str, Any]:
    """Analyze onset/offset stop clipping including the > 15 ms onset ramp check.

    Checks:
      1. Silent output (peak < SILENCE_PEAK_THRESHOLD).
      2. Slow onset ramp (> max_onset_ramp_ms from onset floor to initial local peak),
         which smears/erodes initial stop bursts.
      3. Hard onset clip (waveform starts abruptly at sample 0 with high amplitude).
      4. Offset truncation (waveform ends abruptly without decay to silence).
    """
    arr = np.asarray(wav, dtype=np.float64)
    dur_s = float(arr.size) / float(sr)
    if arr.size == 0:
        return {
            "duration_s": 0.0,
            "peak": 0.0,
            "silent": True,
            "onset_ramp_ms": 0.0,
            "slow_onset_ramp": False,
            "hard_onset_clip": False,
            "onset_clipped": True,
            "offset_clipped": True,
            "stop_clipped": True,
        }

    peak = float(np.max(np.abs(arr)))
    if peak < SILENCE_PEAK_THRESHOLD:
        return {
            "duration_s": round(dur_s, 4),
            "peak": round(peak, 4),
            "silent": True,
            "onset_ramp_ms": 0.0,
            "slow_onset_ramp": False,
            "hard_onset_clip": False,
            "onset_clipped": True,
            "offset_clipped": True,
            "stop_clipped": True,
        }

    env = _rms_envelope_1ms(arr, sr=sr)
    env_peak = float(np.max(env))
    active_floor = max(0.005, 0.05 * env_peak)
    active_idx = np.where(env >= active_floor)[0]
    if active_idx.size == 0:
        return {
            "duration_s": round(dur_s, 4),
            "peak": round(peak, 4),
            "silent": True,
            "onset_ramp_ms": 0.0,
            "slow_onset_ramp": False,
            "hard_onset_clip": False,
            "onset_clipped": True,
            "offset_clipped": True,
            "stop_clipped": True,
        }

    s0 = int(active_idx[0])
    s1 = int(active_idx[-1])

    # Locate initial onset peak (first local maximum of the opening burst/attack in [s0, s0+40ms])
    win_end = min(env.size, s0 + 40)
    min_burst = max(0.02, 0.15 * env_peak)
    p0 = None
    for t in range(s0, win_end):
        if env[t] < min_burst:
            continue
        ge_next1 = (t + 1 >= env.size) or (env[t] >= env[t + 1])
        ge_next2 = (t + 2 >= env.size) or (env[t] >= env[t + 2])
        if ge_next1 and ge_next2:
            p0 = t
            break
    if p0 is None:
        p0 = s0 + int(np.argmax(env[s0:win_end]))

    onset_ramp_ms = float(p0 - s0)  # 1 ms per frame
    slow_onset_ramp = onset_ramp_ms > max_onset_ramp_ms
    hard_onset_clip = bool(s0 == 0 and env[0] >= 0.35 * max(float(env[p0]), 1e-6))
    onset_clipped = bool(slow_onset_ramp or hard_onset_clip)

    # Offset truncation: abrupt cutoff at the very end without release/decay
    active_p75 = float(np.percentile(env[active_idx], 75))
    offset_clipped = bool(s1 >= env.size - 2 and env[-1] >= 0.25 * max(active_p75, 1e-6))

    return {
        "duration_s": round(dur_s, 4),
        "peak": round(peak, 4),
        "silent": False,
        "onset_ramp_ms": round(onset_ramp_ms, 2),
        "slow_onset_ramp": slow_onset_ramp,
        "hard_onset_clip": hard_onset_clip,
        "onset_clipped": onset_clipped,
        "offset_clipped": offset_clipped,
        "stop_clipped": bool(onset_clipped or offset_clipped),
    }


def compute_duration_spread(durations: list[float]) -> dict[str, Any]:
    """Compute min, max, median, spread_ratio (max/min), and coefficient of variation."""
    valid = [float(d) for d in durations if d is not None and d > 0.0]
    if not valid:
        return {"n": 0, "min_s": 0.0, "max_s": 0.0, "median_s": 0.0, "spread_ratio": 0.0, "cv": 0.0}
    arr = np.asarray(valid, dtype=np.float64)
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    med = float(np.median(arr))
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    return {
        "n": len(valid),
        "min_s": round(mn, 4),
        "max_s": round(mx, 4),
        "median_s": round(med, 4),
        "spread_ratio": round(mx / mn, 3) if mn > 0 else 0.0,
        "cv": round(std / mean, 4) if mean > 0 else 0.0,
    }


# ---- 3. ASR normalization and WER scoring ----


def _to_16k(wav: np.ndarray) -> np.ndarray:
    """Resample 24 kHz mono float32 audio to 16 kHz with 150 ms edge padding for CTC ASR."""
    x = np.asarray(wav, dtype=np.float32)
    n = (len(x) // 3) * 3
    if n == 0:
        return np.zeros(4800, dtype=np.float32)
    y = np.fft.irfft(np.fft.rfft(x[:n])[: n // 3 + 1] * (2.0 / 3.0), n * 2 // 3)
    return np.concatenate([np.zeros(2400, dtype=np.float32), y.astype(np.float32), np.zeros(2400, dtype=np.float32)])


def _normalize_en_tokens(s: str) -> list[str]:
    return [re.sub(r"(.)\1+", r"\1", w) for w in re.findall(r"[a-z]+", s.lower())]


def _normalize_deva_tokens(s: str) -> list[str]:
    # Normalize Devanagari text for single-word comparison (strip punctuation/nukta/zwj)
    cleaned = re.sub(r"[\u200c\u200d\u093c।॥?!.,]", "", s)
    return re.findall(r"[\u0900-\u0963]+", cleaned)


def _same_token(ref: str, hyp: str) -> bool:
    if ref == hyp:
        return True
    # Allow single recogniser stutter (same rule as nvda/tests/listen.py)
    return any(
        hyp[:i] + hyp[i + n:] == ref and hyp[i:i + n] in (hyp[i + n:i + 2 * n], hyp[max(0, i - n):i])
        for n in range(1, len(hyp) // 2 + 1)
        for i in range(len(hyp) - n + 1)
    )


def _word_errors(ref_tokens: list[str], hyp_tokens: list[str]) -> int:
    if not ref_tokens:
        return 0
    if _same_token("".join(ref_tokens), "".join(hyp_tokens)):
        return 0
    errors = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ref_tokens, hyp_tokens, False).get_opcodes():
        if op == "replace":
            if i2 - i1 == j2 - j1:
                errors += sum(1 for a, b in zip(ref_tokens[i1:i2], hyp_tokens[j1:j2]) if not _same_token(a, b))
            else:
                errors += max(i2 - i1, j2 - j1)
        elif op == "delete":
            errors += i2 - i1
        elif op == "insert":
            errors += j2 - j1
    return min(errors, len(ref_tokens))


def score_asr_item(item: dict[str, Any], hypothesis: str) -> tuple[int, int]:
    """Return (errors, total_words) for one prompt item and its ASR hypothesis."""
    text = item["text"]
    lang = item["lang"]
    mode = item["mode"]
    hyp = (hypothesis or "").strip()

    if mode == "characters" and lang == "en":
        key = text.lower()
        aliases = LATIN_LETTER_ALIASES.get(key, {key})
        toks = re.findall(r"[a-z]+", hyp.lower())
        matched = bool(toks) and (toks[-1] in aliases or "".join(toks) in aliases)
        return (0 if matched else 1, 1)

    if lang == "en":
        ref_t = _normalize_en_tokens(text)
        hyp_t = _normalize_en_tokens(hyp)
        return (_word_errors(ref_t, hyp_t), max(1, len(ref_t)))

    if lang in ("ne", "hi"):
        ref_t = _normalize_deva_tokens(text)
        hyp_t = _normalize_deva_tokens(hyp)
        return (_word_errors(ref_t, hyp_t), max(1, len(ref_t)))

    # Code-mixed: combine normalized Latin + Devanagari tokens
    ref_t = _normalize_en_tokens(text) + _normalize_deva_tokens(text)
    hyp_t = _normalize_en_tokens(hyp) + _normalize_deva_tokens(hyp)
    return (_word_errors(ref_t, hyp_t), max(1, len(ref_t)))


def score_asr_transcripts(
    items: list[dict[str, Any]],
    transcripts_by_rate: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Compute overall and per-category single-word ASR WER at each speech rate."""
    by_rate: dict[str, Any] = {}
    for rate in SPEECH_RATES:
        rkey = f"{rate:.1f}x"
        hyps = transcripts_by_rate.get(rkey, {})
        total_words = 0
        total_errors = 0
        per_cat: dict[str, dict[str, Any]] = {
            c: {"words": 0, "errors": 0, "wer": 0.0, "examples": []}
            for c in REQUIRED_CATEGORY_COUNTS
        }
        for it in items:
            err, n_w = score_asr_item(it, hyps.get(it["id"], ""))
            cat = it["category"]
            total_words += n_w
            total_errors += err
            per_cat[cat]["words"] += n_w
            per_cat[cat]["errors"] += err
            if err > 0 and len(per_cat[cat]["examples"]) < 10:
                per_cat[cat]["examples"].append(f"{it['text']}>{hyps.get(it['id'], '')}")
        for cat_info in per_cat.values():
            cat_info["wer"] = round(cat_info["errors"] / max(1, cat_info["words"]), 4)
        by_rate[rkey] = {
            "total_words": total_words,
            "total_errors": total_errors,
            "wer": round(total_errors / max(1, total_words), 4),
            "by_category": per_cat,
        }
    return by_rate


# ---- 4. Release gate evaluator (pure, fail-closed) ----


def evaluate_gate(
    metrics: dict[str, Any],
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate all NVDA short-word and interrupt release gate thresholds.

    Returns a structured gate report with `passed` (bool), `gates` (dict), and `failures` (list).
    """
    gates: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    # Gate 1: Raw model bypass + LRU cache disabled
    cfg = metrics.get("harness_config", {})
    raw_ok = bool(cfg.get("raw_model") is True)
    cache_ok = (cfg.get("keep_bytes") == 0) and (cfg.get("cache_entries_after_run", -1) == 0)
    core_ok = cfg.get("cpu_threads") == 1
    cfg_errors = []
    if not raw_ok:
        cfg_errors.append("raw_model workaround bypass is not active")
    if not cache_ok:
        cfg_errors.append(
            f"LRU cache must be disabled (keep_bytes={cfg.get('keep_bytes')}, "
            f"cache_entries_after_run={cfg.get('cache_entries_after_run')})"
        )
    if not core_ok:
        cfg_errors.append(f"single CPU core required (cpu_threads={cfg.get('cpu_threads')})")
    gates["raw_model_and_cache_disabled"] = {
        "status": "PASS" if not cfg_errors else "FAIL",
        "details": cfg,
        "errors": cfg_errors,
    }
    failures.extend(cfg_errors)

    # Gate 2: Single-word ASR WER <= 12% at 1.0x (reported at 1.0x, 1.5x, 2.5x)
    asr = metrics.get("asr", {})
    asr_available = bool(asr.get("available"))
    if not asr_available:
        if smoke:
            gates["single_word_asr_wer"] = {
                "status": "SKIP",
                "details": {"reason": asr.get("reason", "ASR models not supplied in --smoke mode")},
                "errors": [],
            }
        else:
            msg = f"ASR evaluation unavailable in release mode: {asr.get('reason', 'missing ASR models')}"
            gates["single_word_asr_wer"] = {"status": "FAIL", "details": asr, "errors": [msg]}
            failures.append(msg)
    else:
        by_rate = asr.get("by_rate", {})
        wer_1_0x = by_rate.get("1.0x", {}).get("wer")
        asr_errors = []
        for rkey in ("1.0x", "1.5x", "2.5x"):
            if rkey not in by_rate:
                asr_errors.append(f"missing ASR WER for speech rate {rkey}")
        if wer_1_0x is None:
            asr_errors.append("missing single-word ASR WER at 1.0x")
        elif float(wer_1_0x) > MAX_WER_1_0X:
            asr_errors.append(
                f"single-word ASR WER at 1.0x is {wer_1_0x:.4f} ({wer_1_0x * 100:.2f}%), "
                f"exceeds threshold {MAX_WER_1_0X:.2f} ({MAX_WER_1_0X * 100:.0f}%)"
            )
        gates["single_word_asr_wer"] = {
            "status": "PASS" if not asr_errors else "FAIL",
            "details": {
                "threshold_1_0x": MAX_WER_1_0X,
                "wer_1_0x": wer_1_0x,
                "wer_1_5x": by_rate.get("1.5x", {}).get("wer"),
                "wer_2_5x": by_rate.get("2.5x", {}).get("wer"),
            },
            "errors": asr_errors,
        }
        failures.extend(asr_errors)

    # Gate 3: Zero clipped stops (> 15 ms onset ramp / hard onset / offset truncation / silent)
    clip = metrics.get("stop_clipping", {})
    clipped_stops = int(clip.get("clipped_stops_1_0x", clip.get("total_clipped_stops", 0)))
    clip_errors = []
    if clipped_stops > MAX_CLIPPED_STOPS:
        clip_errors.append(
            f"detected {clipped_stops} clipped stop(s) (> {MAX_ONSET_RAMP_MS:.0f} ms onset ramp or boundary truncation); "
            f"threshold is {MAX_CLIPPED_STOPS}"
        )
    gates["stop_clipping"] = {
        "status": "PASS" if not clip_errors else "FAIL",
        "details": {
            "max_onset_ramp_ms_threshold": MAX_ONSET_RAMP_MS,
            "clipped_stops_1_0x": clipped_stops,
            "total_clipped_stops_all_rates": int(clip.get("total_clipped_stops", clipped_stops)),
        },
        "errors": clip_errors,
    }
    failures.extend(clip_errors)

    # Gate 4: Cold-start TTFA <= 35 ms on 1 CPU core
    lat = metrics.get("latency", {})
    ttfa_ms = lat.get("ttfa_p95_ms")
    if ttfa_ms is None:
        ttfa_ms = lat.get("ttfa_median_ms")
    lat_errors = []
    if ttfa_ms is None:
        lat_errors.append("missing cold-start TTFA measurement")
    elif float(ttfa_ms) > MAX_TTFA_MS:
        lat_errors.append(f"cold-start TTFA is {float(ttfa_ms):.2f} ms on 1 CPU core, exceeds threshold {MAX_TTFA_MS:.1f} ms")
    gates["cold_start_ttfa_1_core"] = {
        "status": "PASS" if not lat_errors else "FAIL",
        "details": {
            "threshold_ms": MAX_TTFA_MS,
            "ttfa_median_ms": lat.get("ttfa_median_ms"),
            "ttfa_p95_ms": lat.get("ttfa_p95_ms"),
            "ttfa_max_ms": lat.get("ttfa_max_ms"),
        },
        "errors": lat_errors,
    }
    failures.extend(lat_errors)

    # Gate 5: Mid-utterance cancel() < 30 ms and 0 post-cancel frames and 0 click spikes
    cancel = metrics.get("cancel_interrupt", {})
    max_cancel_ms = cancel.get("max_cancel_latency_ms")
    post_cancel = int(cancel.get("post_cancel_frames", 0))
    cancel_clicks = int(cancel.get("cancel_click_spikes", 0))
    cancel_errors = []
    if max_cancel_ms is None:
        cancel_errors.append("missing mid-utterance cancel() latency measurement")
    elif float(max_cancel_ms) >= MAX_CANCEL_LATENCY_MS:
        cancel_errors.append(
            f"cancel() latency is {float(max_cancel_ms):.2f} ms, must be < {MAX_CANCEL_LATENCY_MS:.1f} ms"
        )
    if post_cancel > MAX_POST_CANCEL_FRAMES:
        cancel_errors.append(f"heard {post_cancel} audio frame(s) after cancel()")
    if cancel_clicks > MAX_CLICK_SPIKES:
        cancel_errors.append(f"detected {cancel_clicks} click spike(s) during cancel() interrupt")
    gates["cancel_interrupt"] = {
        "status": "PASS" if not cancel_errors else "FAIL",
        "details": {
            "threshold_ms": MAX_CANCEL_LATENCY_MS,
            "median_cancel_latency_ms": cancel.get("median_cancel_latency_ms"),
            "max_cancel_latency_ms": max_cancel_ms,
            "post_cancel_frames": post_cancel,
            "cancel_click_spikes": cancel_clicks,
        },
        "errors": cancel_errors,
    }
    failures.extend(cancel_errors)

    # Gate 6: Zero audio click spikes across synthesized utterances
    clicks = metrics.get("audio_clicks", {})
    total_clicks = int(clicks.get("total_click_spikes", 0))
    click_errors = []
    if total_clicks > MAX_CLICK_SPIKES:
        click_errors.append(f"detected {total_clicks} audio click spike(s) (|diff| > {CLICK_DIFF_THRESHOLD})")
    gates["audio_clicks"] = {
        "status": "PASS" if not click_errors else "FAIL",
        "details": {
            "threshold": MAX_CLICK_SPIKES,
            "total_click_spikes": total_clicks,
        },
        "errors": click_errors,
    }
    failures.extend(click_errors)

    passed = len(failures) == 0
    return {
        "mode": "smoke" if smoke else "release",
        "passed": passed,
        "gates": gates,
        "failures": failures,
    }


# ---- 5. Live NVDA Speaker harness on 1 CPU core ----


def _install_nvda_imports() -> tuple[Any, Any, Any, Any]:
    """Install fake_nvda and import Sakhiya NVDA speaker/text/engine modules."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import fake_nvda  # noqa: E402

    fake_nvda.install(None)
    driver_parent = str(NVDA_ROOT / "addon" / "synthDrivers")
    if driver_parent not in sys.path:
        sys.path.insert(0, driver_parent)
    os.environ.setdefault("SAKHIYA_LIB", str(NVDA_ROOT / "build" / "libsakhiya.so"))

    from sakhiya import engine as sk_engine  # noqa: E402
    from sakhiya import speaker as sk_speaker  # noqa: E402
    from sakhiya import text as sk_text  # noqa: E402

    return fake_nvda, sk_engine, sk_speaker, sk_text


def _enforce_single_cpu_core(lib: Any) -> dict[str, Any]:
    """Pin the native Sakhiya engine to 1 CPU core and attempt OS process affinity."""
    lib.sk_threads.argtypes = [C.c_int]
    lib.sk_threads.restype = None
    lib.sk_threads(1)
    affinity_pinned = False
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {0})
            affinity_pinned = True
        except OSError:
            affinity_pinned = False
    return {
        "cpu_threads": 1,
        "cpu_isa": lib.sk_cpu().decode("ascii", errors="replace"),
        "affinity_pinned": affinity_pinned,
    }


class _InterruptProbePlayer:
    """WavePlayer stand-in that tracks exact first-audio timestamp, cancel state, and post-cancel frames."""

    def __init__(self, speed: float = 1e6):
        self.speed = speed
        self.rate = SAMPLE_RATE
        self.lock = threading.Condition()
        self.playing: list[tuple[bytes, Any]] = []
        self.heard: list[bytes] = []
        self.first_fed_event = threading.Event()
        self.first_fed: float | None = None
        self.stops = 0
        self.closed = False
        self.paused = False
        self.cancel_armed = False
        self.post_cancel_feeds = 0
        threading.Thread(target=self._run, daemon=True).start()

    def reset(self, *, speed: float | None = None) -> None:
        with self.lock:
            if speed is not None:
                self.speed = speed
            self.playing.clear()
            self.heard.clear()
            self.first_fed = None
            self.first_fed_event.clear()
            self.cancel_armed = False
            self.post_cancel_feeds = 0

    def _run(self) -> None:
        while not self.closed:
            with self.lock:
                while (not self.playing or self.paused) and not self.closed:
                    self.lock.wait(0.2)
                if self.closed:
                    return
                item = self.playing[0]
            if self.speed < 1e5:
                time.sleep(len(item[0]) / 2.0 / self.rate / self.speed)
            with self.lock:
                if not self.playing or self.playing[0] is not item:
                    continue
                self.heard.append(item[0])
                self.playing.pop(0)
                self.lock.notify_all()
            if item[1]:
                item[1]()

    def feed(self, data: bytes, size: int | None = None, onDone: Any = None) -> None:
        with self.lock:
            if self.cancel_armed:
                self.post_cancel_feeds += 1
            if self.first_fed is None:
                self.first_fed = time.perf_counter()
                self.first_fed_event.set()
            stops = self.stops
            self.playing.append((data, onDone))
            self.lock.notify_all()
            while sum(len(d) for d, _ in self.playing) > 0.4 * 2 * self.rate and stops == self.stops and not self.closed:
                self.lock.wait(0.2)

    def idle(self) -> None:
        with self.lock:
            stops = self.stops
            while self.playing and stops == self.stops and not self.closed:
                self.lock.wait(0.2)

    def stop(self) -> None:
        with self.lock:
            self.stops += 1
            self.playing.clear()
            self.paused = False
            self.lock.notify_all()

    def pause(self, switch: bool) -> None:
        with self.lock:
            self.paused = switch
            self.lock.notify_all()

    def close(self) -> None:
        self.stop()
        self.closed = True


def _run_asr_models(
    items: list[dict[str, Any]],
    wavs_by_rate: dict[str, dict[str, np.ndarray]],
    ne_asr_dir: Path | None,
    en_asr_dir: Path | None,
) -> tuple[bool, dict[str, dict[str, str]], str]:
    """Run local onnx-asr NeMo CTC models on 1 CPU core if provided."""
    if not ne_asr_dir or not en_asr_dir:
        return False, {}, "missing --ne-asr-model and/or --en-asr-model"
    try:
        import onnx_asr  # type: ignore
        import onnxruntime  # type: ignore
    except ImportError as exc:
        return False, {}, f"onnx-asr/onnxruntime not installed: {exc}"

    opts = onnxruntime.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    ne_judge = onnx_asr.load_model(
        "nemo-conformer-ctc", str(ne_asr_dir), quantization="int8", sess_options=opts, providers=["CPUExecutionProvider"]
    )
    en_judge = onnx_asr.load_model(
        "nemo-conformer-ctc", str(en_asr_dir), quantization="int8", sess_options=opts, providers=["CPUExecutionProvider"]
    )

    transcripts: dict[str, dict[str, str]] = {}
    for rate in SPEECH_RATES:
        rkey = f"{rate:.1f}x"
        transcripts[rkey] = {}
        en_batch_ids, en_batch_wavs = [], []
        ne_batch_ids, ne_batch_wavs = [], []
        for it in items:
            wav = wavs_by_rate[rkey].get(it["id"], np.zeros(0, dtype=np.float32))
            if it["lang"] == "en":
                en_batch_ids.append(it["id"])
                en_batch_wavs.append(_to_16k(wav))
            else:
                ne_batch_ids.append(it["id"])
                ne_batch_wavs.append(_to_16k(wav))
        for ids, wavs, judge in ((en_batch_ids, en_batch_wavs, en_judge), (ne_batch_ids, ne_batch_wavs, ne_judge)):
            for i in range(0, len(ids), 8):
                hyps = judge.recognize(wavs[i:i + 8], sample_rate=16000)
                for item_id, h in zip(ids[i:i + 8], hyps):
                    transcripts[rkey][item_id] = h
    return True, transcripts, "ok"


def measure_audit_baseline(
    audit_prompts: list[dict[str, Any]],
    *,
    convert_all_shipped: bool = False,
) -> dict[str, Any]:
    """Reproduce the short-word duration spread baseline from tts/docs/breakthrough/2026-12-04_AUDIT.md
    across shipped models in Sakhiya.
    """
    _, sk_engine, sk_speaker, _ = _install_nvda_imports()
    voices_dir = NVDA_ROOT / "addon" / "synthDrivers" / "sakhiya" / "voices"
    voice_names = sorted(p.stem for p in voices_dir.glob("*.skv") if p.stem != "english")

    tmp_skvs: list[Path] = []
    if convert_all_shipped:
        tools_dir = str(NVDA_ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from convert_voice import main as convert_voice  # noqa: E402

        models_dir = REPO_ROOT / "docs" / "models"
        for mdir in sorted(models_dir.iterdir()):
            if not (mdir / "config.json").is_file():
                continue
            cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
            if len(list(mdir.glob("*.onnx"))) != 2 or len(cfg.get("symbols", [])) == 76:
                continue  # skip non-Laya or English-only models for Nepali audit prompts
            tmp_name = f"_audit_{mdir.name}"
            out_skv = voices_dir / f"{tmp_name}.skv"
            if not out_skv.exists():
                try:
                    convert_voice(mdir, out_skv)
                except Exception:
                    out_skv.unlink(missing_ok=True)
                    continue
                tmp_skvs.append(out_skv)
            if tmp_name not in voice_names:
                voice_names.append(tmp_name)

    per_prompt: dict[str, dict[str, Any]] = {}
    try:
        for pr in audit_prompts:
            pid = pr["id"]
            durs_by_model: dict[str, float] = {}
            for vname in voice_names:
                done = threading.Event()
                player = _InterruptProbePlayer(speed=1e6)
                sp = sk_speaker.Speaker(
                    player,
                    on_index=lambda _idx: None,
                    on_done=done.set,
                    on_error=done.set,
                    voice=vname,
                    keep_bytes=0,
                    raw_model=True,
                )
                try:
                    _enforce_single_cpu_core(sp._lib)
                    how = sk_speaker.Settings(vname, True, "ne", 1.0, 1.0, 1.0, 1.0)
                    done.clear()
                    player.reset(speed=1e6)
                    sp.speak([("text", [pr["text"]], how)])
                    assert done.wait(20.0), f"timeout on audit prompt {pid} with {vname}"
                    pcm = b"".join(player.heard)
                    durs_by_model[vname.removeprefix("_audit_")] = round(len(pcm) / (2.0 * SAMPLE_RATE), 4)
                finally:
                    sp.close()
            spread = compute_duration_spread(list(durs_by_model.values()))
            per_prompt[pid] = {
                "text": pr["text"],
                "audit_ref_spread_ratio": pr["audit_ref_spread_ratio"],
                "measured_durations_s": durs_by_model,
                "measured_spread": spread,
            }
    finally:
        for p in tmp_skvs:
            p.unlink(missing_ok=True)

    return {
        "audit_source": "tts/docs/breakthrough/2026-12-04_AUDIT.md",
        "reference_spreads": AUDIT_BASELINE_REFS,
        "prompts": per_prompt,
    }


def run_harness(
    *,
    voice: str = "bilingual",
    prompts_path: Path = DEFAULT_PROMPTS_PATH,
    ne_asr_model: Path | None = None,
    en_asr_model: Path | None = None,
    asr_transcripts_path: Path | None = None,
    smoke: bool = False,
    include_audit_baseline: bool = False,
    convert_all_shipped: bool = False,
    repeat_count: int = 5,
    cancel_trials: int = 12,
    item_limit: int = 0,
) -> dict[str, Any]:
    """Run the full CPU-only 1-core NVDA short-word and interrupt release gate harness."""
    t_start = time.perf_counter()
    suite = load_prompt_suite(prompts_path)
    items = suite["items"][:item_limit] if item_limit > 0 else suite["items"]

    _, _, sk_speaker, _ = _install_nvda_imports()

    done = threading.Event()
    errors: list[str] = []
    player = _InterruptProbePlayer(speed=1e6)
    sp = sk_speaker.Speaker(
        player,
        on_index=lambda _idx: None,
        on_done=done.set,
        on_error=lambda: (errors.append("speaker error"), done.set()),
        voice=voice,
        keep_bytes=0,
        raw_model=True,
    )

    try:
        cpu_info = _enforce_single_cpu_core(sp._lib)
        is_bilingual = sp._voice(voice).bilingual

        # Wait for warm-up job to drain, then verify LRU cache is empty
        done.clear()
        player.reset(speed=1e6)
        sp.speak([("text", ["नमस्ते"], sk_speaker.Settings(voice, is_bilingual, "ne", 1.0, 1.0, 1.0, 1.0))])
        done.wait(20.0)
        assert len(sp._kept) == 0 and sp._kept_bytes == 0, "LRU cache must remain empty when keep_bytes=0"

        wavs_by_rate: dict[str, dict[str, np.ndarray]] = {}
        ttfa_samples_ms: list[float] = []
        ttfa_by_rate: dict[str, list[float]] = {}
        total_clicks = 0
        clicks_by_rate: dict[str, int] = {}
        clipped_by_rate: dict[str, dict[str, Any]] = {}
        per_item_summary: dict[str, dict[str, Any]] = {}

        for rate in SPEECH_RATES:
            rkey = f"{rate:.1f}x"
            wavs_by_rate[rkey] = {}
            ttfa_by_rate[rkey] = []
            clicks_by_rate[rkey] = 0
            per_item_summary[rkey] = {}
            clipped_stop_items: list[dict[str, Any]] = []
            all_onset_ramps: list[float] = []

            for it in items:
                item_id = it["id"]
                kind = "characters" if it["mode"] == "characters" else "text"
                fallback = "en" if it["lang"] == "en" else "ne"
                english_voice = is_bilingual
                how = sk_speaker.Settings(voice, english_voice, fallback, rate, 1.0, 1.0, 1.0)

                done.clear()
                player.reset(speed=1e6)
                t0 = time.perf_counter()
                sp.speak([(kind, [it["text"]], how)])
                finished = done.wait(20.0)
                if not finished:
                    raise TimeoutError(f"Timeout speaking {item_id} ({it['text']!r}) at {rkey}")
                ttfa_ms = ((player.first_fed or time.perf_counter()) - t0) * 1000.0
                ttfa_samples_ms.append(ttfa_ms)
                ttfa_by_rate[rkey].append(ttfa_ms)

                pcm = b"".join(player.heard)
                wav = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                wavs_by_rate[rkey][item_id] = wav

                c_spikes = detect_click_spikes(wav)
                total_clicks += c_spikes
                clicks_by_rate[rkey] += c_spikes

                clip_info = analyze_stop_clipping(wav, sr=SAMPLE_RATE, max_onset_ramp_ms=MAX_ONSET_RAMP_MS)
                all_onset_ramps.append(clip_info["onset_ramp_ms"])

                boundary = it.get("stop_boundary", "none")
                boundary_clipped = (
                    (boundary in ("onset", "both") and clip_info["onset_clipped"])
                    or (boundary in ("offset", "both") and clip_info["offset_clipped"])
                )
                if boundary_clipped or clip_info["silent"]:
                    clipped_stop_items.append({"id": item_id, "text": it["text"], "stop_boundary": boundary, **clip_info})

                per_item_summary[rkey][item_id] = {
                    "duration_s": clip_info["duration_s"],
                    "ttfa_ms": round(ttfa_ms, 2),
                    "onset_ramp_ms": clip_info["onset_ramp_ms"],
                    "stop_clipped": clip_info["stop_clipped"],
                    "click_spikes": c_spikes,
                }

            clipped_by_rate[rkey] = {
                "clipped_stop_count": len(clipped_stop_items),
                "median_onset_ramp_ms": round(float(np.median(all_onset_ramps)) if all_onset_ramps else 0.0, 2),
                "max_onset_ramp_ms": round(float(np.max(all_onset_ramps)) if all_onset_ramps else 0.0, 2),
                "examples": clipped_stop_items[:15],
            }

        # Repeated-prompt duration spread (cold-start, cache disabled)
        repeat_prompts = [
            ("b01_word", "पानी", "ne", "text"),
            ("b16_short", "हो।", "ne", "text"),
            ("b18_question", "को आयो?", "ne", "text"),
            ("en_save", "Save", "en", "text"),
            ("en_cut", "Cut", "en", "text"),
            ("let_ka", "क", "ne", "characters"),
            ("let_a", "a", "en", "characters"),
        ]
        repeated_spread: dict[str, Any] = {}
        for pid, ptext, plang, pmode in repeat_prompts:
            durs = []
            for _ in range(max(2, repeat_count)):
                how = sk_speaker.Settings(voice, is_bilingual, plang, 1.0, 1.0, 1.0, 1.0)
                done.clear()
                player.reset(speed=1e6)
                sp.speak([(pmode, [ptext], how)])
                assert done.wait(20.0), f"timeout on repeat prompt {pid}"
                pcm = b"".join(player.heard)
                durs.append(len(pcm) / (2.0 * SAMPLE_RATE))
            repeated_spread[pid] = {"text": ptext, **compute_duration_spread(durs)}

        # Mid-utterance cancel() interrupt latency + click-spike verification
        cancel_prompts = [
            ("ne_sentence", "नेपालको राजधानी काठमाडौँ हिमालको काखमा रहेको एउटा ऐतिहासिक सहर हो।", "ne"),
            ("en_phrase", "Settings button checked notifications volume network properties", "en"),
            ("mix_phrase", "Save गर्नुहोस् Open बटन Settings मेनु Delete लिङ्क", "ne"),
            ("ne_word", "खोल्नुहोस्", "ne"),
        ]
        cancel_latencies_ms: list[float] = []
        post_cancel_frames = 0
        cancel_click_spikes = 0
        trials_run = 0
        for rate in SPEECH_RATES:
            for pid, ptext, plang in cancel_prompts:
                if trials_run >= cancel_trials:
                    break
                how = sk_speaker.Settings(voice, is_bilingual, plang, rate, 1.0, 1.0, 1.0)
                done.clear()
                player.reset(speed=1.0)  # real-time playback so utterance is active mid-stream
                sp.speak([("text", [ptext], how)])
                got_first = player.first_fed_event.wait(5.0)
                if not got_first:
                    raise TimeoutError(f"Never received first audio before cancel on {pid} at {rate}x")
                time.sleep(0.005)  # let playback enter mid-utterance
                t_c0 = time.perf_counter()
                sp.cancel()
                t_c1 = time.perf_counter()
                with player.lock:
                    player.cancel_armed = True
                cancel_latencies_ms.append((t_c1 - t_c0) * 1000.0)
                time.sleep(0.03)
                with player.lock:
                    post_cancel_frames += player.post_cancel_feeds
                    pre_cancel_pcm = b"".join(player.heard)
                if pre_cancel_pcm:
                    pre_wav = np.frombuffer(pre_cancel_pcm, dtype=np.int16).astype(np.float32) / 32768.0
                    cancel_click_spikes += detect_click_spikes(pre_wav)
                trials_run += 1

        cache_entries_after_run = len(sp._kept)
        cache_bytes_after_run = sp._kept_bytes
    finally:
        sp.close()

    # ASR scoring
    asr_available = False
    asr_reason = "no ASR models or transcript file provided"
    asr_by_rate: dict[str, Any] = {}
    if asr_transcripts_path is not None:
        raw_tr = json.loads(asr_transcripts_path.read_text(encoding="utf-8"))
        asr_by_rate = score_asr_transcripts(items, raw_tr)
        asr_available = True
        asr_reason = f"loaded from {asr_transcripts_path}"
    elif ne_asr_model is not None or en_asr_model is not None:
        asr_available, transcripts, asr_reason = _run_asr_models(items, wavs_by_rate, ne_asr_model, en_asr_model)
        if asr_available:
            asr_by_rate = score_asr_transcripts(items, transcripts)

    audit_baseline = (
        measure_audit_baseline(suite["audit_baseline_prompts"], convert_all_shipped=convert_all_shipped)
        if include_audit_baseline
        else None
    )

    elapsed_s = time.perf_counter() - t_start
    metrics: dict[str, Any] = {
        "voice": voice,
        "item_count": len(items),
        "speech_rates": [f"{r:.1f}x" for r in SPEECH_RATES],
        "elapsed_s": round(elapsed_s, 2),
        "harness_config": {
            "raw_model": True,
            "keep_bytes": 0,
            "cache_entries_after_run": cache_entries_after_run,
            "cache_bytes_after_run": cache_bytes_after_run,
            "bypassed_workarounds": ["SHORT", "SHORT_NE", "LETTER", "SQUEEZE_FROM", "OPENING", "LETTER_LEAST", "KEEP_BYTES"],
            **cpu_info,
        },
        "asr": {
            "available": asr_available,
            "reason": asr_reason,
            "by_rate": asr_by_rate,
        },
        "stop_clipping": {
            "max_onset_ramp_ms_threshold": MAX_ONSET_RAMP_MS,
            "clipped_stops_1_0x": clipped_by_rate["1.0x"]["clipped_stop_count"],
            "total_clipped_stops": sum(v["clipped_stop_count"] for v in clipped_by_rate.values()),
            "by_rate": clipped_by_rate,
        },
        "duration_spread": {
            "repeated_prompts": repeated_spread,
            "audit_baseline": audit_baseline,
        },
        "latency": {
            "ttfa_median_ms": round(float(np.median(ttfa_samples_ms)), 2) if ttfa_samples_ms else None,
            "ttfa_p95_ms": round(float(np.percentile(ttfa_samples_ms, 95)), 2) if ttfa_samples_ms else None,
            "ttfa_max_ms": round(float(np.max(ttfa_samples_ms)), 2) if ttfa_samples_ms else None,
            "by_rate_median_ms": {
                rkey: round(float(np.median(vals)), 2) for rkey, vals in ttfa_by_rate.items() if vals
            },
        },
        "cancel_interrupt": {
            "trials": trials_run,
            "median_cancel_latency_ms": round(float(np.median(cancel_latencies_ms)), 3) if cancel_latencies_ms else None,
            "max_cancel_latency_ms": round(float(np.max(cancel_latencies_ms)), 3) if cancel_latencies_ms else None,
            "post_cancel_frames": post_cancel_frames,
            "cancel_click_spikes": cancel_click_spikes,
        },
        "audio_clicks": {
            "threshold": CLICK_DIFF_THRESHOLD,
            "total_click_spikes": total_clicks,
            "by_rate": clicks_by_rate,
        },
        "speaker_errors": errors,
    }

    gate_eval = evaluate_gate(metrics, smoke=smoke)
    return {
        **gate_eval,
        "metrics": metrics,
    }


# ---- 6. Self-test for all pass/fail release gate conditions ----


def run_self_test() -> int:
    """Validate prompt suite, signal detectors, and all release gate fail triggers."""
    suite = load_prompt_suite(DEFAULT_PROMPTS_PATH)
    assert len(suite["items"]) == 200

    # Synthetic clean stop burst (5 ms onset ramp, clean decay, 0 clicks)
    sr = SAMPLE_RATE
    t = np.arange(int(0.25 * sr), dtype=np.float64) / sr
    clean = np.zeros_like(t)
    # 20 ms silence, 5 ms ramp, 150 ms tone, 30 ms fade-out, 45 ms silence
    s0 = int(0.020 * sr)
    ramp = int(0.005 * sr)
    s1 = s0 + ramp
    s2 = int(0.175 * sr)
    s3 = int(0.205 * sr)
    tone = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    clean[s0:s1] = tone[s0:s1] * np.linspace(0.0, 1.0, ramp)
    clean[s1:s2] = tone[s1:s2]
    clean[s2:s3] = tone[s2:s3] * np.linspace(1.0, 0.0, s3 - s2)
    clean_res = analyze_stop_clipping(clean, sr=sr)
    assert not clean_res["stop_clipped"], f"Expected clean signal to pass, got {clean_res}"
    assert detect_click_spikes(clean) == 0

    # Synthetic slow onset ramp (25 ms > 15 ms -> must flag clipped stop)
    slow = np.zeros_like(t)
    slow_ramp = int(0.025 * sr)
    slow[s0:s0 + slow_ramp] = tone[s0:s0 + slow_ramp] * np.linspace(0.0, 1.0, slow_ramp)
    slow[s0 + slow_ramp:s2] = tone[s0 + slow_ramp:s2]
    slow[s2:s3] = tone[s2:s3] * np.linspace(1.0, 0.0, s3 - s2)
    slow_res = analyze_stop_clipping(slow, sr=sr)
    assert slow_res["slow_onset_ramp"] and slow_res["stop_clipped"], f"Expected >15 ms ramp to fail: {slow_res}"

    # Synthetic click spike
    clicky = clean.copy()
    clicky[s1 + 200] += 0.65
    assert detect_click_spikes(clicky) >= 1

    # Synthetic gate pass / fail checks
    base_metrics = {
        "harness_config": {"raw_model": True, "keep_bytes": 0, "cache_entries_after_run": 0, "cpu_threads": 1},
        "asr": {
            "available": True,
            "by_rate": {"1.0x": {"wer": 0.08}, "1.5x": {"wer": 0.11}, "2.5x": {"wer": 0.19}},
        },
        "stop_clipping": {"clipped_stops_1_0x": 0, "total_clipped_stops": 0},
        "latency": {"ttfa_median_ms": 14.0, "ttfa_p95_ms": 24.5, "ttfa_max_ms": 29.0},
        "cancel_interrupt": {"median_cancel_latency_ms": 0.4, "max_cancel_latency_ms": 2.1, "post_cancel_frames": 0, "cancel_click_spikes": 0},
        "audio_clicks": {"total_click_spikes": 0},
    }
    assert evaluate_gate(base_metrics, smoke=False)["passed"] is True

    # Fail when WER > 12%
    m_wer = json.loads(json.dumps(base_metrics))
    m_wer["asr"]["by_rate"]["1.0x"]["wer"] = 0.125
    assert evaluate_gate(m_wer, smoke=False)["passed"] is False

    # Fail when TTFA > 35 ms
    m_ttfa = json.loads(json.dumps(base_metrics))
    m_ttfa["latency"]["ttfa_p95_ms"] = 36.0
    assert evaluate_gate(m_ttfa, smoke=False)["passed"] is False

    # Fail when cancel >= 30 ms
    m_cancel = json.loads(json.dumps(base_metrics))
    m_cancel["cancel_interrupt"]["max_cancel_latency_ms"] = 30.5
    assert evaluate_gate(m_cancel, smoke=False)["passed"] is False

    # Fail when audio clicks > 0
    m_click = json.loads(json.dumps(base_metrics))
    m_click["audio_clicks"]["total_click_spikes"] = 1
    assert evaluate_gate(m_click, smoke=False)["passed"] is False

    # Fail when clipped stops > 0
    m_clip = json.loads(json.dumps(base_metrics))
    m_clip["stop_clipping"]["clipped_stops_1_0x"] = 1
    assert evaluate_gate(m_clip, smoke=False)["passed"] is False

    # Fail closed in release mode when ASR missing; pass in smoke mode
    m_no_asr = json.loads(json.dumps(base_metrics))
    m_no_asr["asr"] = {"available": False, "reason": "no weights"}
    assert evaluate_gate(m_no_asr, smoke=False)["passed"] is False
    assert evaluate_gate(m_no_asr, smoke=True)["passed"] is True

    print("OK short_word_interrupt_gate --self-test passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU-only 1-core NVDA short-word and interrupt release gate.")
    ap.add_argument("--voice", default="bilingual", help="Voice name in nvda/addon/synthDrivers/sakhiya/voices (default: bilingual)")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS_PATH, help="Path to 200-item prompt suite JSON")
    ap.add_argument("--ne-asr-model", type=Path, default=None, help="Nepali/Devanagari NeMo CTC ONNX ASR model folder")
    ap.add_argument("--en-asr-model", type=Path, default=None, help="English NeMo CTC ONNX ASR model folder")
    ap.add_argument("--asr-transcripts", type=Path, default=None, help="Pre-recorded ASR transcript JSON for offline scoring")
    ap.add_argument("--report", type=Path, default=None, help="Write machine-readable JSON report to this path")
    ap.add_argument("--smoke", action="store_true", help="Allow missing ASR weights (mark ASR as SKIP) while enforcing all other gates")
    ap.add_argument("--audit-baseline", action="store_true", help="Reproduce 2026-12-04_AUDIT.md duration spread baseline across shipped voices")
    ap.add_argument("--all-shipped-models", action="store_true", help="Convert all shipped Laya models in docs/models/ for audit baseline spread")
    ap.add_argument("--repeat-count", type=int, default=5, help="Repeats per prompt for repeated-prompt duration spread")
    ap.add_argument("--cancel-trials", type=int, default=12, help="Number of mid-utterance cancel() interrupt trials")
    ap.add_argument("--item-limit", type=int, default=0, help="Optional limit on number of items (0 = all 200)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic self-test of all gate checks and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    report = run_harness(
        voice=args.voice,
        prompts_path=args.prompts,
        ne_asr_model=args.ne_asr_model,
        en_asr_model=args.en_asr_model,
        asr_transcripts_path=args.asr_transcripts,
        smoke=args.smoke,
        include_audit_baseline=args.audit_baseline,
        convert_all_shipped=args.all_shipped_models,
        repeat_count=args.repeat_count,
        cancel_trials=args.cancel_trials,
        item_limit=args.item_limit,
    )

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    status = "PASS" if report["passed"] else "FAIL"
    m = report["metrics"]
    print(
        f"[{status}] NVDA short-word & interrupt gate ({report['mode']}) "
        f"voice={m['voice']} items={m['item_count']} elapsed={m['elapsed_s']}s "
        f"ttfa_med={m['latency']['ttfa_median_ms']}ms ttfa_p95={m['latency']['ttfa_p95_ms']}ms "
        f"cancel_max={m['cancel_interrupt']['max_cancel_latency_ms']}ms "
        f"clipped_1.0x={m['stop_clipping']['clipped_stops_1_0x']} clicks={m['audio_clicks']['total_click_spikes']}"
    )
    for gname, gres in report["gates"].items():
        print(f"  {gres['status']:4s} {gname}: {gres['errors'] or gres['details']}")
    if args.report is not None:
        print(f"Report written to {args.report}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

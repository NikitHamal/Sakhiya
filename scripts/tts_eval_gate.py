#!/usr/bin/env python3
"""Sakhiya CPU ONNX TTS Evaluation CI Gate (`scripts/tts_eval_gate.py`).

Evaluates every shipped model tier under `Sakhiya/docs/models/` (`v2b`, `micro-am2`, `nano`,
`femto`, `apex-tiny`, `apex-50m`, or any newly added tier) on leak-free `eval/heldout_v4.json`
using:
  - Single-thread ONNX Runtime (`intra_op_num_threads=1`, `inter_op_num_threads=1`) to match
    GitHub Pages WASM execution.
  - Pinned `Shrota Base v4` ONNX ASR (22 MB int8, SHA-256 verified) — no CUDA or HF token.
  - Exact ONNX byte size vs `size.json` (`int8_bytes`).
  - Duration-stratified (`full_length` `dur_s > 1.0` vs `short_clip` `dur_s <= 1.0`) `raw_cer`,
    `num_norm_cer`, `pCER`, and `aFER`.
  - Pure NumPy/SciPy acoustic forensics: `air_db`, `sib_peak_db`, `snr_db`, and `clicks`.
  - Per-tier JSON reports (`<out_dir>/<tier>.json`) and strict fail-closed verification.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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


def _ensure_tts_on_path(tts_repo: Path) -> None:
    if not tts_repo.is_dir():
        raise FileNotFoundError(f"tts repository not found at {tts_repo}")
    s = str(tts_repo.resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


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

    # Active speech RMS vs quietest 5% frame floor (dB)
    rms_frames = np.sqrt(frame_e + 1e-12)
    speech_rms = float(np.percentile(rms_frames[active], 75))
    floor_rms = float(np.percentile(rms_frames, 5)) + 1e-7
    snr_db = float(20.0 * np.log10(max(speech_rms, 1e-7) / floor_rms))

    # Spectral-flux impulse click detector (n_fft=512, hop=256, z > 8.0)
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


def _synthesize_single_thread(sess, text: str, voice: int = 2, rate: float = 1.0) -> tuple[np.ndarray, float]:
    from sakhiya.voca.frontend import phonemize_with_words

    symbols, ids, stress, _ = phonemize_with_words(text)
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
    asr,
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    import onnxruntime as ort
    from sakhiya.bench.nepali_asr import score_nepali_transcription
    from sakhiya.bench.shrota_onnx import duration_stratum, stratify_rows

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
    _synthesize_single_thread(sess, "नमस्ते।")

    rows: list[dict[str, Any]] = []
    rtfs: list[float] = []
    air_vals: list[float] = []
    sib_vals: list[float] = []
    snr_vals: list[float] = []
    click_counts: list[int] = []

    for i, item in enumerate(prompts):
        txt = item["text"]
        cat = item.get("cat", "heldout")
        wav, rtf = _synthesize_single_thread(sess, txt)
        dur_s = round(float(wav.size) / SR, 3)
        hyp = asr.transcribe(wav, sr=SR)
        sc = score_nepali_transcription(txt, hyp, lang="ne")
        ac = compute_acoustic_forensics(wav, sr=SR)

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


def main() -> int:
    ap = argparse.ArgumentParser(description="Sakhiya CPU ONNX TTS Evaluation CI Gate")
    ap.add_argument("--sakhiya-dir", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--tts-dir", default=os.environ.get("TTS_REPO", str(Path(__file__).resolve().parents[2] / "tts")))
    ap.add_argument("--asr-dir", default=os.environ.get("SHROTA_BASE_V4_DIR"))
    ap.add_argument("--prompts", default=None, help="Path to heldout_v4.json")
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

    tts_dir = Path(args.tts_dir).resolve()
    _ensure_tts_on_path(tts_dir)

    from sakhiya.bench.shrota_onnx import SHROTA_BASE_V4_SHA256, ShrotaONNXASR

    prompts_path = Path(args.prompts) if args.prompts else (tts_dir / "eval" / "heldout_v4.json")
    if not prompts_path.is_file():
        print(f"ERROR: Missing held-out prompt file: {prompts_path}", file=sys.stderr)
        return 1
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))["rows"]

    t_start = time.perf_counter()
    asr = ShrotaONNXASR(
        model_dir=args.asr_dir,
        tier="base_v4",
        threads=1,
        verify_checksum=True,
        expected_sha256=SHROTA_BASE_V4_SHA256,
    )
    print(f"Loaded Shrota Base v4 ONNX (sha256={asr.onnx_sha256[:16]}...)", flush=True)

    summary_tiers: dict[str, Any] = {}
    any_fail = False
    for tier in tiers:
        tier_dir = models_root / tier
        thresholds = dict(TIER_THRESHOLDS.get(tier, DEFAULT_THRESHOLDS))
        t0 = time.perf_counter()
        report = evaluate_tier(tier, tier_dir, prompts, asr, thresholds)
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

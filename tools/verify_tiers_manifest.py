#!/usr/bin/env python3
"""Verify docs/tiers.json against docs/models/ artifacts and model-manifest.v1 schema.

Usage:
  python3 tools/verify_tiers_manifest.py [--docs-dir docs]
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import struct
import sys
from pathlib import Path

from manifest_v1 import REQUIRED_GATE_NAMES, validate_manifest
from verify_bilingual_gate_report import verify_gate_report_file

INCL_FRONTEND_TOLERANCE = 0.01  # 1% max overrun on any 'incl frontend' size claim
INCL_FRONTEND_DESC_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(KB|KiB|MB|MiB|B)\s*(?:incl\.?|including)\s+frontend",
    re.IGNORECASE,
)
LAYA_WEB_RUNTIME_FILES = (
    "wasm/sakhiya_laya_wasm.wasm",
    "wasm/sakhiya_laya_wasm.js",
    "laya_sf.js",
    "gguf_session.js",
)
VOCA_WEB_RUNTIME_FILES = (
    "wasm/sakhiya_voca_wasm.wasm",
    "wasm/sakhiya_voca_wasm.js",
    "gguf_session.js",
)
WEB_FRONTEND_FILES: dict[str, tuple[str, ...]] = {
    "ne": ("voca_frontend.js", "data/linguistic-rules.v1.json"),
    "en": ("data/en_lexicon.v2.bin.gz",),
}
NVDA_FRONTEND_FILES: dict[str, tuple[str, ...]] = {
    "ne": (
        "text/__init__.py", "text/nepali.py", "text/numbers.py", "text/joints.py",
        "text/names.py", "text/roman.py", "text/tidy.py", "data/names.tsv", "data/roman.tsv",
    ),
    "en": ("text/english.py", "data/neg_en_stems.txt"),
}


def _gz_size(path: Path) -> int:
    raw = path.read_bytes()
    if path.name.endswith(".gz"):
        return len(raw)
    return len(gzip.compress(raw, compresslevel=9, mtime=0))


def _parse_desc_incl_frontend_bytes(desc: str) -> int | None:
    m = INCL_FRONTEND_DESC_RE.search(desc or "")
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    mult = {
        "b": 1,
        "kb": 1000,
        "kib": 1024,
        "mb": 1_000_000,
        "mib": 1024 * 1024,
    }[unit]
    return int(round(val * mult))


def _verify_split_packaging(
    mid: str,
    m: dict,
    leg: dict | None,
    canonical_bytes: int,
    docs_dir: Path,
    errors: list[str],
) -> None:
    """Verify explicit model-weight, synth-runtime, and per-language frontend byte budgets."""
    sz = m.get("size") or {}
    art = m.get("artifacts") or {}
    is_laya = isinstance(art.get("parts"), list) and bool(art.get("parts"))
    desc = m.get("desc") or ""

    weights_b = sz.get("model_weights_bytes")
    if weights_b != canonical_bytes:
        errors.append(f"{mid}: manifest size.model_weights_bytes ({weights_b}) != canonical model bytes ({canonical_bytes})")

    sr = sz.get("synth_runtime_bytes")
    fb = sz.get("frontend_bytes")
    cold_start_b = sz.get("cold_start_web_gz_bytes")

    if not isinstance(sr, dict):
        errors.append(f"{mid}: manifest size.synth_runtime_bytes must be an object")
        return
    if not isinstance(fb, dict):
        errors.append(f"{mid}: manifest size.frontend_bytes must be an object")
        return

    web_wasm_b = sr.get("web_wasm_bytes")
    web_wasm_gz_b = sr.get("web_wasm_gz_bytes")
    if web_wasm_b is None or web_wasm_b <= 0:
        errors.append(f"{mid}: manifest size.synth_runtime_bytes.web_wasm_bytes must be > 0")
    if web_wasm_gz_b is None or web_wasm_gz_b <= 0:
        errors.append(f"{mid}: manifest size.synth_runtime_bytes.web_wasm_gz_bytes must be > 0")
    if is_laya:
        bss = sr.get("vocoder_os_bss_bytes")
        if bss is None or bss < 65536:
            errors.append(f"{mid}: manifest size.synth_runtime_bytes.vocoder_os_bss_bytes ({bss}) must be >= 65536")

    # Verify against on-disk web runtime files when present in docs_dir
    rt_files = LAYA_WEB_RUNTIME_FILES if is_laya else VOCA_WEB_RUNTIME_FILES
    if all((docs_dir / rel).is_file() for rel in rt_files):
        actual_rt_raw = sum((docs_dir / rel).stat().st_size for rel in rt_files)
        actual_rt_gz = sum(_gz_size(docs_dir / rel) for rel in rt_files)
        if web_wasm_b != actual_rt_raw:
            errors.append(f"{mid}: synth_runtime_bytes.web_wasm_bytes ({web_wasm_b}) != on-disk ({actual_rt_raw})")
        if web_wasm_gz_b != actual_rt_gz:
            errors.append(f"{mid}: synth_runtime_bytes.web_wasm_gz_bytes ({web_wasm_gz_b}) != on-disk ({actual_rt_gz})")

    req_langs = fb.get("required_languages") or []
    web_raw = fb.get("web_raw") or {}
    web_gz = fb.get("web_gz") or {}
    nvda_raw = fb.get("nvda_raw") or {}
    nvda_gz = fb.get("nvda_gz") or {}
    web_total_gz = fb.get("web_total_gz_bytes")
    nvda_total_gz = fb.get("nvda_total_gz_bytes")

    if not req_langs:
        errors.append(f"{mid}: frontend_bytes.required_languages must be non-empty")
    else:
        missing_lang_gz = [l for l in req_langs if web_gz.get(l) is None]
        if missing_lang_gz:
            errors.append(f"{mid}: frontend_bytes.web_gz missing non-null byte budget for required languages {missing_lang_gz}")
        else:
            expected_web_fe_gz = sum(int(web_gz[l]) for l in req_langs)
            if web_total_gz != expected_web_fe_gz:
                errors.append(f"{mid}: frontend_bytes.web_total_gz_bytes ({web_total_gz}) != sum(web_gz[req]) ({expected_web_fe_gz})")
        missing_nvda_gz = [l for l in req_langs if nvda_gz.get(l) is None]
        if missing_nvda_gz:
            errors.append(f"{mid}: frontend_bytes.nvda_gz missing non-null byte budget for required languages {missing_nvda_gz}")
        else:
            expected_nvda_fe_gz = sum(int(nvda_gz[l]) for l in req_langs)
            if nvda_total_gz != expected_nvda_fe_gz:
                errors.append(f"{mid}: frontend_bytes.nvda_total_gz_bytes ({nvda_total_gz}) != sum(nvda_gz[req]) ({expected_nvda_fe_gz})")

    # Verify against on-disk web frontend files when present
    for lang, rels in WEB_FRONTEND_FILES.items():
        if all((docs_dir / rel).is_file() for rel in rels):
            exp_raw = sum((docs_dir / rel).stat().st_size for rel in rels)
            exp_gz = sum(_gz_size(docs_dir / rel) for rel in rels)
            if web_raw.get(lang) != exp_raw:
                errors.append(f"{mid}: frontend_bytes.web_raw.{lang} ({web_raw.get(lang)}) != on-disk ({exp_raw})")
            if web_gz.get(lang) != exp_gz:
                errors.append(f"{mid}: frontend_bytes.web_gz.{lang} ({web_gz.get(lang)}) != on-disk ({exp_gz})")

    # Verify against on-disk NVDA frontend files when present
    nvda_root = docs_dir.parent / "nvda" / "addon" / "synthDrivers" / "sakhiya"
    for lang, rels in NVDA_FRONTEND_FILES.items():
        if all((nvda_root / rel).is_file() for rel in rels):
            exp_raw = sum((nvda_root / rel).stat().st_size for rel in rels)
            exp_gz = sum(_gz_size(nvda_root / rel) for rel in rels)
            if nvda_raw.get(lang) != exp_raw:
                errors.append(f"{mid}: frontend_bytes.nvda_raw.{lang} ({nvda_raw.get(lang)}) != on-disk ({exp_raw})")
            if nvda_gz.get(lang) != exp_gz:
                errors.append(f"{mid}: frontend_bytes.nvda_gz.{lang} ({nvda_gz.get(lang)}) != on-disk ({exp_gz})")

    if weights_b is not None and web_wasm_gz_b is not None and web_total_gz is not None:
        expected_cold_start = int(weights_b) + int(web_wasm_gz_b) + int(web_total_gz)
        if cold_start_b != expected_cold_start:
            errors.append(
                f"{mid}: size.cold_start_web_gz_bytes ({cold_start_b}) != "
                f"weights + synth_runtime + frontend ({expected_cold_start})"
            )

    if leg is not None:
        if leg.get("model_weights_bytes") != weights_b:
            errors.append(f"{mid}: legacy tiers[].model_weights_bytes ({leg.get('model_weights_bytes')}) != {weights_b}")
        if leg.get("cold_start_web_gz_bytes") != cold_start_b:
            errors.append(f"{mid}: legacy tiers[].cold_start_web_gz_bytes ({leg.get('cold_start_web_gz_bytes')}) != {cold_start_b}")

    # Enforce 1% budget gate on any 'incl frontend' size claim
    claimed_field = sz.get("claimed_incl_frontend_bytes")
    claimed_desc = _parse_desc_incl_frontend_bytes(desc)
    for source_label, claimed in (
        ("size.claimed_incl_frontend_bytes", claimed_field),
        ("desc 'incl frontend' claim", claimed_desc),
    ):
        if claimed is not None and cold_start_b is not None:
            max_allowed = claimed * (1.0 + INCL_FRONTEND_TOLERANCE)
            if cold_start_b > max_allowed:
                over_pct = ((cold_start_b - claimed) / max(claimed, 1)) * 100.0
                errors.append(
                    f"{mid}: {source_label} declares {claimed} B, but actual cold-start bytes "
                    f"({cold_start_b} B) exceed budget by {over_pct:.1f}% (> 1.0% CI limit)"
                )

GGUF_MAGIC = 0x46554747
GGML_TYPE_Q8_0 = 8
GGML_TYPE_I8 = 24
REMAKE = "run scripts/make_laya_gguf.py from the tts repository"
BILINGUAL_MAX_ENGLISH_WER = 0.05  # Gate 1 threshold: < 5.0%
# December 26 shipped checkpoints that predate five-gate CI enforcement.
# They must still satisfy english_wer/closed_loop_wer/cer ceilings and carry
# honest release_gates metadata, but any new model_rev or checkpoint MUST pass
# all five gates with no exemption.
GRANDFATHERED_BILINGUAL_REVS: dict[str, dict[str, object]] = {
    "sakhiya-laya-bi": {
        "model_rev": "04410fc9b083fd2e",
        "checkpoint": "laya6_bi@step8000",
        "baseline_english_wer": 0.044,
        "baseline_closed_loop_wer": 0.1467,
    },
    "sakhiya-2-lite-bi": {
        "model_rev": "aa2f193265df41d2",
        "checkpoint": "lite3_bi@step9000",
        "baseline_english_wer": 0.048,
        "baseline_closed_loop_wer": 0.1822,
    },
}
LAYA_DSP_TOL = 1e-5
LAYA_DSP_FIELDS = (
    ("phase_noise", 0.0),
    ("phase_noise_start", 500.0),
    ("phase_noise_full", 2000.0),
    ("jitter", 0.0),
    ("shimmer", 0.0),
    ("breath_depth", 0.0),
    ("breath_kappa", 0.0),
    ("noise_scale", 1.0),
)

# Explicit upper bounds for ready-tier intelligibility metrics.
# Calibrated from current shipped baselines with headroom for recognizer variance.
# Update a tier's entry here in a reviewed PR when an intentional size-vs-quality
# trade-off is approved (for example, the 1 MB sakhiya-2-lite-bi or 55 KB femto tier).
DEFAULT_METRIC_CEILINGS: dict[str, float] = {
    "english_wer": 0.08,
    "closed_loop_wer": 0.18,
    "closed_loop_cer": 0.05,
}
TIER_METRIC_CEILINGS: dict[str, dict[str, float]] = {
    # 4.7 MB default Nepali voice (baseline 0.1111 / 0.0281)
    "sakhiya-laya": {"closed_loop_wer": 0.15, "closed_loop_cer": 0.04},
    # 4.8 MB Nepali v2 voice (baseline 0.1244 / 0.0266)
    "sakhiya-laya-v2": {"closed_loop_wer": 0.16, "closed_loop_cer": 0.04},
    # 4.8 MB English voice (baseline 0.0365)
    "sakhiya-laya-en": {"english_wer": 0.08},
    # 4.8 MB bilingual voice (baseline 0.0051 / 0.1467 / 0.0399)
    "sakhiya-laya-bi": {"english_wer": 0.08, "closed_loop_wer": 0.18, "closed_loop_cer": 0.055},
    # 1.1 MB Nepali lite voice (baseline 0.1022 / 0.0229)
    "sakhiya-2-lite": {"closed_loop_wer": 0.15, "closed_loop_cer": 0.04},
    # 1.1 MB bilingual lite voice (baseline 0.0077 / 0.1822 / 0.0510; compact bilingual trade-off)
    "sakhiya-2-lite-bi": {"english_wer": 0.10, "closed_loop_wer": 0.22, "closed_loop_cer": 0.065},
    # 10.5 MB earlier-generation Nepali voice (baseline 0.1556 / 0.0325)
    "sakhiya-2": {"closed_loop_wer": 0.19, "closed_loop_cer": 0.05},
    # 211 KB nano Nepali voice (baseline 0.1156 / 0.0273)
    "sakhiya-2-nano": {"closed_loop_wer": 0.16, "closed_loop_cer": 0.045},
    # 55 KB femto Nepali voice (baseline 0.2133 / 0.0532; ultra-compact trade-off)
    "sakhiya-2-femto": {"closed_loop_wer": 0.25, "closed_loop_cer": 0.07},
}
ACCURACY_METRIC_KEYS = ("english_wer", "closed_loop_wer", "closed_loop_cer")


def _metric_ceiling(model_id: str, metric: str) -> float | None:
    tier_limits = TIER_METRIC_CEILINGS.get(model_id, {})
    if metric in tier_limits:
        return tier_limits[metric]
    return DEFAULT_METRIC_CEILINGS.get(metric)


def _is_valid_number(value: object) -> bool:
    return value is not None and not isinstance(value, bool) and isinstance(value, (int, float))


def _check_ready_metrics(
    mid: str,
    met: dict,
    leg: dict | None,
    req_metrics: tuple[str, ...],
    is_ready: bool,
    errors: list[str],
) -> None:
    for k in req_metrics:
        v = met.get(k)
        if not _is_valid_number(v):
            errors.append(f"{mid}: manifest metrics.{k} must be a non-null number")
            continue
        if k in ACCURACY_METRIC_KEYS:
            if v < 0:
                errors.append(f"{mid}: manifest metrics.{k} ({v}) must be non-negative")
            ceiling = _metric_ceiling(mid, k)
            if ceiling is not None and v > ceiling:
                errors.append(f"{mid}: manifest metrics.{k} ({v}) exceeds ceiling {ceiling}")
    if is_ready and leg is not None:
        parity_keys = tuple(k for k in ACCURACY_METRIC_KEYS if k in req_metrics or leg.get(k) is not None or met.get(k) is not None)
        if "ggml_min_cosine_exact" in req_metrics:
            parity_keys = parity_keys + ("ggml_min_cosine_exact",)
        for k in parity_keys:
            if leg.get(k) != met.get(k):
                errors.append(
                    f"{mid}: legacy tiers[].{k} ({leg.get(k)}) != manifest_v1.models[].metrics.{k} ({met.get(k)})"
                )


def read_gguf(gguf_path: Path) -> tuple[dict, int]:
    """The file's text and number fields, and how many quantized tensors it holds."""
    data = gguf_path.read_bytes()
    magic, _ver, n_tensors, n_kv = struct.unpack_from("<IIQQ", data, 0)
    if magic != GGUF_MAGIC:
        raise ValueError(f"{gguf_path} is not a valid GGUF file")
    pos = 24

    def rstr() -> str:
        nonlocal pos
        n = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        s = data[pos : pos + n].decode("utf-8")
        pos += n
        return s

    kv: dict = {}
    for _ in range(n_kv):
        key = rstr()
        vt = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if vt in (4, 5, 6):
            kv[key] = struct.unpack_from({4: "<I", 5: "<i", 6: "<f"}[vt], data, pos)[0]
            pos += 4
        elif vt == 8:
            kv[key] = rstr()
        else:
            raise ValueError(f"Unsupported GGUF metadata type {vt} in {gguf_path}")

    q8_count = 0
    for _ in range(n_tensors):
        rstr()
        nd = struct.unpack_from("<I", data, pos)[0]
        pos += 4 + 8 * nd
        ttype, _off = struct.unpack_from("<IQ", data, pos)
        pos += 12
        if ttype in (GGML_TYPE_Q8_0, GGML_TYPE_I8):
            q8_count += 1
    return kv, q8_count


def fmt_size(n_bytes: int) -> str:
    if n_bytes < 1_000_000:
        return f"{round(n_bytes / 1000)} KB"
    if n_bytes < 100_000_000:
        return f"{n_bytes / 1e6:.1f} MB"
    return f"{n_bytes / 1e6:.0f} MB"


COUNT_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
}


def _verify_bilingual_gates(
    mid: str,
    m: dict,
    leg: dict | None,
    cfg: dict,
    docs_dir: Path,
    errors: list[str],
) -> None:
    """Enforce bilingual WER ceilings, baseline parity, and five-gate provenance for ready ne-en tiers."""
    met = m.get("metrics") or {}
    en_wer = met.get("english_wer")
    cl_wer = met.get("closed_loop_wer")
    baseline = GRANDFATHERED_BILINGUAL_REVS.get(mid)

    if isinstance(en_wer, (int, float)) and not isinstance(en_wer, bool):
        if float(en_wer) >= BILINGUAL_MAX_ENGLISH_WER:
            errors.append(
                f"{mid}: manifest metrics.english_wer ({float(en_wer):.4f}) >= "
                f"{BILINGUAL_MAX_ENGLISH_WER:.4f} (Gate 1 5.0% ceiling)"
            )
        if baseline is not None and float(en_wer) > float(baseline["baseline_english_wer"]):
            errors.append(
                f"{mid}: manifest metrics.english_wer ({float(en_wer):.4f}) regressed above "
                f"baseline ({float(baseline['baseline_english_wer']):.4f})"
            )
        if leg and "english_wer" in leg and leg["english_wer"] != en_wer:
            errors.append(
                f"{mid}: legacy tiers.english_wer ({leg.get('english_wer')}) != "
                f"manifest metrics.english_wer ({en_wer})"
            )

    if (
        baseline is not None
        and isinstance(cl_wer, (int, float))
        and not isinstance(cl_wer, bool)
        and float(cl_wer) > float(baseline["baseline_closed_loop_wer"])
    ):
        errors.append(
            f"{mid}: manifest metrics.closed_loop_wer ({float(cl_wer):.4f}) regressed above "
            f"baseline ({float(baseline['baseline_closed_loop_wer']):.4f})"
        )

    rg = m.get("release_gates")
    if not isinstance(rg, dict):
        errors.append(f"{mid}: ready bilingual tier missing release_gates provenance")
        return

    cfg_rev = cfg.get("model_rev")
    rg_rev = rg.get("model_rev")
    if rg_rev and cfg_rev and rg_rev != cfg_rev:
        errors.append(f"{mid}: release_gates.model_rev ({rg_rev}) != config.json model_rev ({cfg_rev})")

    is_grandfathered = (
        baseline is not None
        and cfg_rev == baseline["model_rev"]
        and rg.get("checkpoint") == baseline["checkpoint"]
        and rg_rev in (None, baseline["model_rev"])
    )

    if not is_grandfathered:
        if rg.get("passed") is not True:
            errors.append(
                f"{mid}: ready bilingual tier must have release_gates.passed=true "
                f"(checkpoint={rg.get('checkpoint')!r})"
            )
        gates = rg.get("gates") if isinstance(rg.get("gates"), dict) else {}
        for gname in REQUIRED_GATE_NAMES:
            if gates.get(gname) != "PASS":
                errors.append(
                    f"{mid}: ready bilingual tier gate {gname} must be 'PASS', got {gates.get(gname)!r}"
                )

    report_path = rg.get("report_path")
    if report_path:
        errors.extend(verify_gate_report_file(docs_dir.parent / report_path))


def verify(docs_dir: Path) -> list[str]:
    errors: list[str] = []
    tiers_path = docs_dir / "tiers.json"
    if not tiers_path.is_file():
        return [f"Missing {tiers_path}"]

    doc = json.loads(tiers_path.read_text(encoding="utf-8"))
    errors.extend(validate_manifest(doc))

    legacy_by_id = {t["id"]: t for t in doc.get("tiers", [])}
    manifest_v1 = doc.get("manifest_v1", {})
    models = manifest_v1.get("models", [])
    default_model = manifest_v1.get("default_model")
    if len(models) != len(legacy_by_id):
        errors.append(f"tiers count ({len(legacy_by_id)}) != manifest_v1.models count ({len(models)})")

    sakhiya_js_path = docs_dir / "sakhiya.js"
    if not sakhiya_js_path.is_file():
        errors.append(f"Missing {sakhiya_js_path}")
        return errors
    sakhiya_js = sakhiya_js_path.read_text(encoding="utf-8")

    canonical_sizes: list[int] = []
    multipart_models: list[tuple[str, str, list[str]]] = []

    for m in models:
        mid = m["id"]
        mdir = docs_dir / m["dir"]
        art = m.get("artifacts") or {}
        gguf_name = art.get("gguf_file")
        parts = art.get("parts")
        sz = m["size"]
        lat = m.get("latency") or {}
        met = m.get("metrics") or {}
        leg = legacy_by_id.get(mid)

        cfg_path = mdir / "config.json"
        if not cfg_path.is_file():
            errors.append(f"{mid}: missing config.json at {cfg_path}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        multipart = isinstance(parts, list) and bool(parts)
        if (cfg.get("gguf_file") or None) != (gguf_name or None) and multipart:
            errors.append(f"{mid}: config.json gguf_file ({cfg.get('gguf_file')}) != tiers.json ({gguf_name}): {REMAKE}")
        if multipart and cfg.get("enc_file") and not gguf_name and not cfg.get("gguf_skip"):
            errors.append(f"{mid}: has no GGUF and config.json gives no reason in gguf_skip: {REMAKE}")
        if gguf_name:
            gguf_path = mdir / gguf_name
            if not gguf_path.is_file():
                errors.append(f"{mid}: missing GGUF file {gguf_path}")
                continue
            if isinstance(parts, list) and parts:
                missing_parts = [p for p in parts if not (mdir / p).is_file()]
                if missing_parts:
                    for p in missing_parts:
                        errors.append(f"{mid}: missing ONNX part file {mdir / p}")
                    continue
                actual_onnx = sum((mdir / p).stat().st_size for p in parts)
                multipart_models.append((mid, m["dir"], parts))
            else:
                onnx_path = mdir / "model.int8.onnx"
                if not onnx_path.is_file():
                    errors.append(f"{mid}: missing ONNX file {onnx_path}")
                    continue
                actual_onnx = onnx_path.stat().st_size

            actual_gguf = gguf_path.stat().st_size
            expected_gguf_mb = round(actual_gguf / 1e6, 3)
            expected_onnx_mb = round(actual_onnx / 1e6, 3)
            canonical_bytes = actual_gguf

            if sz.get("bytes") != actual_gguf:
                errors.append(f"{mid}: manifest size.bytes ({sz.get('bytes')}) != {gguf_name} ({actual_gguf})")
            if sz.get("int8_bytes") != actual_onnx:
                errors.append(f"{mid}: manifest size.int8_bytes ({sz.get('int8_bytes')}) != ONNX bytes ({actual_onnx})")
            if sz.get("gguf_exact_mb") != expected_gguf_mb:
                errors.append(f"{mid}: manifest size.gguf_exact_mb ({sz.get('gguf_exact_mb')}) != {expected_gguf_mb}")
            if sz.get("mb") != expected_gguf_mb:
                errors.append(f"{mid}: manifest size.mb ({sz.get('mb')}) != {expected_gguf_mb}")
            if sz.get("onnx_mb") != expected_onnx_mb:
                errors.append(f"{mid}: manifest size.onnx_mb ({sz.get('onnx_mb')}) != {expected_onnx_mb}")
            if not (isinstance(parts, list) and parts):
                if sz.get("gguf_f16_mb") is None or sz["gguf_f16_mb"] <= 0:
                    errors.append(f"{mid}: manifest size.gguf_f16_mb must be a positive number")

            if lat.get("rtf") is None or lat["rtf"] <= 0:
                errors.append(f"{mid}: manifest latency.rtf must be a positive number")
            if lat.get("rtf_ggml_mt") is None or lat["rtf_ggml_mt"] <= 0:
                errors.append(f"{mid}: manifest latency.rtf_ggml_mt must be a positive number")

            is_en = (leg and leg.get("lang") == "en") or any(v.get("language") == "en" for v in (m.get("voices") or []))
            is_bi = (leg and leg.get("lang") == "ne-en") or any(v.get("language") == "ne-en" for v in (m.get("voices") or []))
            is_ready = m.get("ready", True) and (leg.get("ready", True) if leg else True)
            if not is_ready:
                req_metrics = ("ggml_min_cosine_exact",)
            elif is_en:
                req_metrics = ("english_wer", "ggml_min_cosine_exact")
            elif is_bi:
                req_metrics = ("english_wer", "closed_loop_wer", "closed_loop_cer", "ggml_min_cosine_exact")
            elif not (isinstance(parts, list) and parts):
                req_metrics = ("wer", "cer", "closed_loop_wer", "closed_loop_cer", "ggml_min_cosine_exact")
            else:
                req_metrics = ("closed_loop_wer", "closed_loop_cer", "ggml_min_cosine_exact")
            _check_ready_metrics(mid, met, leg, req_metrics, is_ready, errors)
            if is_bi and is_ready:
                _verify_bilingual_gates(mid, m, leg, cfg, docs_dir, errors)

            kv, q8_count = read_gguf(gguf_path)
            if kv.get("laya.model_rev") and cfg.get("model_rev") and kv["laya.model_rev"] != cfg["model_rev"]:
                errors.append(f"{mid}: {gguf_name} was made from revision {kv['laya.model_rev']}, the model is now {cfg['model_rev']}: {REMAKE}")
            if any(k.startswith("laya.") for k in kv):
                for field, default in LAYA_DSP_FIELDS:
                    kv_key = f"laya.{field}"
                    if kv_key not in kv:
                        errors.append(f"{mid}: {gguf_name} is missing DSP KV field {kv_key}: {REMAKE}")
                        continue
                    expected_val = float(cfg.get(field, default))
                    actual_val = float(kv[kv_key])
                    if abs(actual_val - expected_val) > LAYA_DSP_TOL:
                        errors.append(
                            f"{mid}: {gguf_name} {kv_key}={actual_val:g} != config.json {field}={expected_val:g} "
                            f"(tol {LAYA_DSP_TOL:g}): {REMAKE}"
                        )
            if q8_count <= 0:
                errors.append(f"{mid}: {gguf_name} contains 0 quantized (Q8_0/I8) tensors")
            if mid in ("nano", "sakhiya-2-nano") and actual_gguf >= 250_000:
                errors.append(f"{mid}: {gguf_name} ({actual_gguf} B) must be under 250,000 B")

            if leg:
                if leg.get("int8_bytes") != actual_onnx:
                    errors.append(f"{mid}: legacy tiers.int8_bytes ({leg.get('int8_bytes')}) != {actual_onnx}")
                if leg.get("gguf_bytes") != actual_gguf:
                    errors.append(f"{mid}: legacy tiers.gguf_bytes ({leg.get('gguf_bytes')}) != {actual_gguf}")
                if leg.get("mb") != expected_gguf_mb:
                    errors.append(f"{mid}: legacy tiers.mb ({leg.get('mb')}) != {expected_gguf_mb}")
                if leg.get("gguf_exact_mb") != expected_gguf_mb:
                    errors.append(f"{mid}: legacy tiers.gguf_exact_mb ({leg.get('gguf_exact_mb')}) != {expected_gguf_mb}")
        elif isinstance(parts, list) and parts:
            missing_parts = [p for p in parts if not (mdir / p).is_file()]
            if missing_parts:
                for p in missing_parts:
                    errors.append(f"{mid}: missing ONNX part file {mdir / p}")
                continue

            multipart_models.append((mid, m["dir"], parts))
            actual_total = sum((mdir / p).stat().st_size for p in parts)
            expected_mb = round(actual_total / 1e6, 2)
            canonical_bytes = actual_total

            if sz.get("bytes") != actual_total:
                errors.append(f"{mid}: manifest size.bytes ({sz.get('bytes')}) != sum(parts) ({actual_total})")
            if sz.get("int8_bytes") != actual_total:
                errors.append(f"{mid}: manifest size.int8_bytes ({sz.get('int8_bytes')}) != sum(parts) ({actual_total})")
            if round(sz.get("mb", -1), 2) != expected_mb:
                errors.append(f"{mid}: manifest size.mb ({sz.get('mb')}) != {expected_mb}")
            if sz.get("onnx_mb") is None or round(sz["onnx_mb"], 2) != expected_mb:
                errors.append(f"{mid}: manifest size.onnx_mb ({sz.get('onnx_mb')}) != {expected_mb}")
            if (lat.get("rtf") is None or lat["rtf"] <= 0) and not cfg.get("gguf_skip"):
                errors.append(f"{mid}: manifest latency.rtf must be a positive number")
            is_en = (leg and leg.get("lang") == "en") or any(v.get("language") == "en" for v in (m.get("voices") or []))
            is_bi = (leg and leg.get("lang") == "ne-en") or any(v.get("language") == "ne-en" for v in (m.get("voices") or []))
            is_ready = m.get("ready", True) and (leg.get("ready", True) if leg else True)
            if is_ready:
                if is_en:
                    req_metrics = ("english_wer",)
                elif is_bi:
                    req_metrics = ("english_wer", "closed_loop_wer", "closed_loop_cer")
                else:
                    req_metrics = ("closed_loop_wer", "closed_loop_cer")
                _check_ready_metrics(mid, met, leg, req_metrics, is_ready, errors)
                if is_bi:
                    _verify_bilingual_gates(mid, m, leg, cfg, docs_dir, errors)
            if mid in ("nano", "sakhiya-2-nano") and actual_total >= 250_000:
                errors.append(f"{mid}: ONNX parts ({actual_total} B) must be under 250,000 B")

            if leg:
                if leg.get("int8_bytes") != actual_total:
                    errors.append(f"{mid}: legacy tiers.int8_bytes ({leg.get('int8_bytes')}) != {actual_total}")
                if round(leg.get("mb", -1), 2) != expected_mb:
                    errors.append(f"{mid}: legacy tiers.mb ({leg.get('mb')}) != {expected_mb}")
        else:
            errors.append(f"{mid}: artifacts must specify either gguf_file or a non-empty parts list")
            continue

        canonical_sizes.append(canonical_bytes)
        _verify_split_packaging(mid, m, leg, canonical_bytes, docs_dir, errors)

        # Verify manifest_v1 desc agrees with size.mb and legacy tiers[].desc
        desc = m.get("desc") or ""
        size_in_desc = re.search(r"\((\d+(?:\.\d+)?)\s*(MB|KB)\)", desc)
        if size_in_desc:
            expected_label = fmt_size(canonical_bytes)
            found_label = f"{size_in_desc.group(1)} {size_in_desc.group(2)}"
            if found_label != expected_label:
                errors.append(f"{mid}: manifest_v1 desc size ({found_label}) != {expected_label} (from size.mb={sz.get('mb')})")
        if leg and (leg.get("desc") or "") != desc:
            errors.append(f"{mid}: manifest_v1 desc disagrees with legacy tiers[].desc")

        # Verify docs/sakhiya.js MODELS table matches on-disk canonical byte size
        pat = re.compile(rf'(?:["\']?{re.escape(mid)}["\']?)\s*:\s*\{{[^}}]*bytes\s*:\s*(\d+)')
        match = pat.search(sakhiya_js)
        if not match:
            errors.append(f"{mid}: missing from MODELS table in docs/sakhiya.js")
        elif int(match.group(1)) != canonical_bytes:
            errors.append(f"{mid}: docs/sakhiya.js bytes ({match.group(1)}) != on-disk ({canonical_bytes})")

    # Verify docs/sakhiya.js default model matches manifest_v1.default_model
    if default_model:
        load_def = re.search(r'Object\.assign\(\{\s*model:\s*["\']([^"\']+)["\']', sakhiya_js)
        warm_def = re.search(r'model\s*=\s*model\s*\|\|\s*["\']([^"\']+)["\']', sakhiya_js)
        if not load_def or load_def.group(1) != default_model:
            errors.append(f"docs/sakhiya.js Sakhiya.load default ({load_def.group(1) if load_def else None}) != manifest_v1.default_model ({default_model})")
        if not warm_def or warm_def.group(1) != default_model:
            errors.append(f"docs/sakhiya.js Sakhiya.warm default ({warm_def.group(1) if warm_def else None}) != manifest_v1.default_model ({default_model})")

    # Verify docs/index.html metadata and #models subtitle agree with tiers.json
    index_path = docs_dir / "index.html"
    if index_path.is_file() and canonical_sizes:
        index_html = index_path.read_text(encoding="utf-8")
        min_sz = fmt_size(min(canonical_sizes))
        max_sz = fmt_size(max(canonical_sizes))
        count_word = COUNT_WORDS.get(len(models), str(len(models)))
        for label, pattern in (
            ("meta description", r'<meta\s+name="description"\s+content="([^"]+)"'),
            ("og:description", r'<meta\s+property="og:description"\s+content="([^"]+)"'),
            ("#models subtitle", r'<section\s+id="models">[\s\S]*?<p>([^<]+)</p>'),
        ):
            m_html = re.search(pattern, index_html)
            if not m_html:
                errors.append(f"docs/index.html: could not find {label}")
            else:
                text = m_html.group(1)
                if count_word not in text.lower() and str(len(models)) not in text:
                    errors.append(f"docs/index.html {label} does not mention {count_word}/{len(models)} models: {text!r}")
                if min_sz not in text or max_sz not in text:
                    errors.append(f"docs/index.html {label} must state size range {min_sz} to {max_sz}: {text!r}")

    # Verify docs/integrate.html agrees with tiers.json and sakhiya-worker.js
    integrate_path = docs_dir / "integrate.html"
    if integrate_path.is_file():
        integrate_html = integrate_path.read_text(encoding="utf-8")
        for m in models:
            mid = m["id"]
            if f"<code>{mid}</code>" not in integrate_html:
                errors.append(f"docs/integrate.html: missing model id <code>{mid}</code>")
        if default_model:
            default_row = re.search(
                r'<td><code>model</code></td>\s*<td><code>(?:&quot;|")([^"&]+)(?:&quot;|")</code></td>',
                integrate_html,
            )
            if not default_row or default_row.group(1) != default_model:
                errors.append(
                    f"docs/integrate.html: Sakhiya.load default model ({default_row.group(1) if default_row else None}) != {default_model}"
                )
        self_host = re.search(r'<h2\s+id="self-hosting">[\s\S]*?<pre><code>([\s\S]*?)</code></pre>', integrate_html)
        if not self_host:
            errors.append("docs/integrate.html: missing #self-hosting file tree")
        else:
            tree = self_host.group(1)
            worker_path = docs_dir / "sakhiya-worker.js"
            if worker_path.is_file():
                worker_js = worker_path.read_text(encoding="utf-8")
                ws_match = re.search(r'WORKER_SCRIPTS\s*=\s*\[([^\]]+)\]', worker_js)
                if ws_match:
                    for script in re.findall(r'["\']([^"\']+)["\']', ws_match.group(1)):
                        if script not in tree:
                            errors.append(f"docs/integrate.html #self-hosting tree missing worker script {script}")
            for mid, mdir_rel, parts in multipart_models:
                if mdir_rel not in tree:
                    errors.append(f"docs/integrate.html #self-hosting tree missing multi-part model folder {mdir_rel}")
                for part in parts:
                    if part not in tree:
                        errors.append(f"docs/integrate.html #self-hosting tree missing {mid} part {part}")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify docs/tiers.json against docs/models/")
    ap.add_argument("--docs-dir", type=Path, default=Path(__file__).resolve().parent.parent / "docs")
    args = ap.parse_args()
    errs = verify(args.docs_dir)
    if errs:
        print("FAIL tiers.json verification:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    doc = json.loads((args.docs_dir / "tiers.json").read_text(encoding="utf-8"))
    n_tiers = len(doc.get("manifest_v1", {}).get("models", []))
    print(f"OK   {args.docs_dir / 'tiers.json'} matches docs/models/ and web surfaces (all {n_tiers} tiers verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

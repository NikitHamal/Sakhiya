#!/usr/bin/env python3
"""Canonical model-manifest.v1 dual-write generator, read adapter, and zero-dependency validator.

Usage:
  python3 manifest_v1.py validate path/to/tiers.json [...]
  python3 manifest_v1.py upgrade --modality asr path/to/tiers.json --in-place [--repo-dir .]
  python3 manifest_v1.py upgrade --modality tts path/to/tiers.json --in-place
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "model-manifest.v1"
VALID_MODALITIES = ("asr", "tts")
VALID_PRECISIONS = ("int8", "fp16", "fp32", "q8_0", "mixed")

ALLOWED_MANIFEST_KEYS = {"schema_version", "modality", "default_model", "note", "models"}
ALLOWED_MODEL_KEYS = {
    "id", "label", "modality", "dir", "precision", "ready", "desc",
    "size", "latency", "metrics", "voices", "artifacts", "audio_contract",
}
ALLOWED_SIZE_KEYS = {
    "bytes", "int8_bytes", "fp16_bytes", "mb", "onnx_mb", "gguf_exact_mb", "gguf_f16_mb",
}
ALLOWED_LATENCY_KEYS = {"rtf", "rtf_onnx", "rtf_ggml_mt"}
ALLOWED_METRICS_KEYS = {
    "wer", "wer_all", "cer", "utmos", "ne_pcer", "sa_pcer",
    "ggml_min_cosine_exact", "closed_loop_wer", "closed_loop_cer",
}
ALLOWED_ARTIFACTS_KEYS = {"variant", "params", "gguf_file", "parts"}


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _asr_model_bytes(repo_dir: Path | None, model_id: str, parts: list[str] | None) -> int | None:
    if repo_dir is None:
        return None
    mdir = repo_dir / model_id
    if not mdir.is_dir():
        return None
    if parts:
        total = 0
        for p in parts:
            fp = mdir / p
            if fp.is_file():
                total += fp.stat().st_size
        return total if total > 0 else None
    onnx_fp = mdir / "model.int8.onnx"
    if onnx_fp.is_file():
        return onnx_fp.stat().st_size
    part_files = sorted(glob.glob(str(mdir / "model.int8.onnx.part*")))
    if part_files:
        return sum(os.path.getsize(p) for p in part_files)
    return None


def upgrade_asr_manifest(legacy: dict[str, Any], repo_dir: str | Path | None = None) -> dict[str, Any]:
    """Dual-write adapter for ASR tiers.json. Preserves all legacy keys verbatim."""
    out = copy.deepcopy(legacy)
    rdir = Path(repo_dir) if repo_dir else None
    model_ids = list(legacy.get("models") or [])
    if not model_ids:
        default_id = legacy.get("default") or "model"
        model_ids = [default_id]
        if "model_fast" not in model_ids and "fast_mean_wer" in legacy:
            model_ids.append("model_fast")

    canonical_models: list[dict[str, Any]] = []
    for mid in model_ids:
        meta: dict[str, Any] = {}
        if rdir is not None:
            meta_fp = rdir / mid / "meta.json"
            if meta_fp.is_file():
                meta = json.loads(meta_fp.read_text(encoding="utf-8"))

        parts = meta.get("parts")
        n_bytes = _asr_model_bytes(rdir, mid, parts)
        if meta.get("size_mb") is not None:
            mb = float(meta["size_mb"])
        elif mid == "model" and legacy.get("pro_size_mb") is not None:
            mb = float(legacy["pro_size_mb"])
        elif mid == "model_base_v4" and legacy.get("base_v4_size_mb") is not None:
            mb = float(legacy["base_v4_size_mb"])
        elif n_bytes is not None:
            mb = round(n_bytes / 1e6, 3)
        else:
            mb = 0.0

        mtype = meta.get("type") or ("w2v-ctc" if mid == "model" else "conformer-ctc")
        wer = None
        wer_all = None
        if mid == "model":
            wer = legacy.get("pro_mean_wer")
            wer_all = legacy.get("pro_mean_wer_all")
        elif mid == "model_fast":
            wer = legacy.get("fast_mean_wer")

        audio_contract = {
            "sample_rate_hz": 16000,
            "channels": 1,
            "amplitude_range": [-1.0, 1.0],
            "amplitude_scale": 32768.0 if mtype == "w2v-ctc" else 1.0,
            "mastering": "kaldi_fbank_32768" if mtype == "w2v-ctc" else "logmel_cmvn",
            "eval_clean_supported": True,
        }

        canonical_models.append({
            "id": mid,
            "label": meta.get("label") or mid,
            "modality": "asr",
            "dir": f"{mid}/",
            "precision": "int8",
            "ready": True,
            "desc": meta.get("build"),
            "size": {
                "bytes": n_bytes,
                "int8_bytes": n_bytes,
                "fp16_bytes": None,
                "mb": mb,
                "onnx_mb": mb,
            },
            "latency": {
                "rtf": None,
                "rtf_onnx": None,
                "rtf_ggml_mt": None,
            },
            "metrics": {
                "wer": wer,
                "wer_all": wer_all,
                "cer": None,
                "utmos": None,
                "ne_pcer": None,
                "sa_pcer": None,
                "closed_loop_wer": None,
                "closed_loop_cer": None,
            },
            "voices": [],
            "artifacts": {
                "variant": mtype,
                "params": None,
                "gguf_file": None,
                "parts": parts if isinstance(parts, list) else None,
            },
            "audio_contract": audio_contract,
        })

    manifest_v1 = {
        "schema_version": SCHEMA_VERSION,
        "modality": "asr",
        "default_model": legacy.get("default") or (model_ids[0] if model_ids else None),
        "note": legacy.get("note"),
        "models": canonical_models,
    }
    out["schema_version"] = SCHEMA_VERSION
    out["modality"] = "asr"
    out["manifest_v1"] = manifest_v1
    return out


def _normalize_voices(raw_voices: Any) -> list[dict[str, Any]]:
    if isinstance(raw_voices, list) and raw_voices:
        out = []
        for v in raw_voices:
            if isinstance(v, str):
                out.append({"id": v, "label": v, "gender": None, "language": "ne"})
            elif isinstance(v, dict) and v.get("id"):
                out.append({
                    "id": str(v["id"]),
                    "label": v.get("label") or str(v["id"]),
                    "gender": v.get("gender"),
                    "language": v.get("language") or "ne",
                })
        return out
    return [{"id": "sakhiya", "label": "Sakhiya", "gender": "f", "language": "ne"}]


def upgrade_tts_manifest(legacy: dict[str, Any]) -> dict[str, Any]:
    """Dual-write adapter for Sakhiya/docs/tiers.json and tts/docs/tiers.json. Preserves all legacy keys verbatim."""
    out = copy.deepcopy(legacy)
    tiers = legacy.get("tiers") or []
    canonical_models: list[dict[str, Any]] = []

    for t in tiers:
        int8_b = t.get("int8_bytes")
        fp16_b = t.get("fp16_bytes")
        mb = float(t.get("mb") if t.get("mb") is not None else (t.get("onnx_mb") or 0.0))
        onnx_mb = float(t["onnx_mb"]) if t.get("onnx_mb") is not None else mb
        prec = str(t.get("prec") or "int8")
        if prec not in VALID_PRECISIONS:
            prec = "int8"

        canonical_models.append({
            "id": str(t["id"]),
            "label": t.get("label") or str(t["id"]),
            "modality": "tts",
            "dir": t.get("dir"),
            "precision": prec,
            "ready": bool(t.get("ready", True)),
            "desc": t.get("desc"),
            "size": {
                "bytes": int8_b if int8_b is not None else (round(mb * 1_000_000) if mb else None),
                "int8_bytes": int8_b,
                "fp16_bytes": fp16_b,
                "mb": mb,
                "onnx_mb": onnx_mb,
                "gguf_exact_mb": t.get("gguf_exact_mb"),
                "gguf_f16_mb": t.get("gguf_f16_mb"),
            },
            "latency": {
                "rtf": t.get("rtf"),
                "rtf_onnx": t.get("rtf_onnx") if t.get("rtf_onnx") is not None else t.get("rtf"),
                "rtf_ggml_mt": t.get("rtf_ggml_mt"),
            },
            "metrics": {
                "wer": None,
                "wer_all": None,
                "cer": None,
                "utmos": t.get("utmos"),
                "ne_pcer": t.get("ne_pcer"),
                "sa_pcer": t.get("sa_pcer"),
                "ggml_min_cosine_exact": t.get("ggml_min_cosine_exact"),
                "closed_loop_wer": t.get("closed_loop_wer"),
                "closed_loop_cer": t.get("closed_loop_cer"),
            },
            "voices": _normalize_voices(t.get("voices")),
            "artifacts": {
                "variant": t.get("variant"),
                "params": t.get("params"),
                "gguf_file": t.get("gguf_file"),
                "parts": None,
            },
            "audio_contract": {
                "sample_rate_hz": 24000,
                "channels": 1,
                "amplitude_range": [-1.0, 1.0],
                "amplitude_scale": 1.0,
                "mastering": "peak_0.89_rms_0.085_roomtone_-62db",
                "eval_clean_supported": True,
            },
        })

    manifest_v1 = {
        "schema_version": SCHEMA_VERSION,
        "modality": "tts",
        "default_model": canonical_models[0]["id"] if canonical_models else None,
        "note": legacy.get("note"),
        "models": canonical_models,
    }
    out["schema_version"] = SCHEMA_VERSION
    out["modality"] = "tts"
    out["manifest_v1"] = manifest_v1
    return out


def read_canonical_manifest(doc: dict[str, Any], repo_dir: str | Path | None = None) -> dict[str, Any]:
    """Read adapter returning canonical manifest_v1 from either v1 or legacy tiers.json."""
    if isinstance(doc.get("manifest_v1"), dict) and doc.get("schema_version") == SCHEMA_VERSION:
        return doc["manifest_v1"]
    if "tiers" in doc:
        return upgrade_tts_manifest(doc)["manifest_v1"]
    return upgrade_asr_manifest(doc, repo_dir=repo_dir)["manifest_v1"]


def validate_manifest(doc: Any) -> list[str]:
    """Strict zero-dependency validator against model-manifest.v1.schema.json."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["root must be a JSON object"]

    if doc.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"root.schema_version must be {SCHEMA_VERSION!r}, got {doc.get('schema_version')!r}")
    if doc.get("modality") not in VALID_MODALITIES:
        errors.append(f"root.modality must be one of {VALID_MODALITIES}, got {doc.get('modality')!r}")

    m = doc.get("manifest_v1")
    if not isinstance(m, dict):
        errors.append("root.manifest_v1 must be an object")
        return errors

    extra_m = set(m.keys()) - ALLOWED_MANIFEST_KEYS
    if extra_m:
        errors.append(f"manifest_v1 has unexpected keys: {sorted(extra_m)}")
    if m.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"manifest_v1.schema_version must be {SCHEMA_VERSION!r}")
    if m.get("modality") != doc.get("modality"):
        errors.append("manifest_v1.modality must match root.modality")

    models = m.get("models")
    if not isinstance(models, list) or len(models) < 1:
        errors.append("manifest_v1.models must be a non-empty array")
        return errors

    seen_ids: set[str] = set()
    for idx, entry in enumerate(models):
        pfx = f"manifest_v1.models[{idx}]"
        if not isinstance(entry, dict):
            errors.append(f"{pfx} must be an object")
            continue
        extra_e = set(entry.keys()) - ALLOWED_MODEL_KEYS
        if extra_e:
            errors.append(f"{pfx} has unexpected keys: {sorted(extra_e)}")

        mid = entry.get("id")
        if not isinstance(mid, str) or not mid:
            errors.append(f"{pfx}.id must be a non-empty string")
        elif mid in seen_ids:
            errors.append(f"{pfx}.id duplicate model id {mid!r}")
        else:
            seen_ids.add(mid)

        if entry.get("modality") not in VALID_MODALITIES:
            errors.append(f"{pfx}.modality must be one of {VALID_MODALITIES}")
        if entry.get("precision") not in VALID_PRECISIONS:
            errors.append(f"{pfx}.precision must be one of {VALID_PRECISIONS}")
        if "ready" in entry and not isinstance(entry["ready"], bool):
            errors.append(f"{pfx}.ready must be a boolean")

        sz = entry.get("size")
        if not isinstance(sz, dict):
            errors.append(f"{pfx}.size must be an object")
        else:
            extra_sz = set(sz.keys()) - ALLOWED_SIZE_KEYS
            if extra_sz:
                errors.append(f"{pfx}.size has unexpected keys: {sorted(extra_sz)}")
            if not _is_num(sz.get("mb")) or sz["mb"] < 0:
                errors.append(f"{pfx}.size.mb must be a non-negative number")
            for k in ("bytes", "int8_bytes", "fp16_bytes"):
                if k in sz and sz[k] is not None and (not _is_int(sz[k]) or sz[k] < 0):
                    errors.append(f"{pfx}.size.{k} must be a non-negative integer or null")
            for k in ("onnx_mb", "gguf_exact_mb", "gguf_f16_mb"):
                if k in sz and sz[k] is not None and (not _is_num(sz[k]) or sz[k] < 0):
                    errors.append(f"{pfx}.size.{k} must be a non-negative number or null")

        if "latency" in entry:
            lat = entry["latency"]
            if not isinstance(lat, dict):
                errors.append(f"{pfx}.latency must be an object")
            else:
                extra_l = set(lat.keys()) - ALLOWED_LATENCY_KEYS
                if extra_l:
                    errors.append(f"{pfx}.latency has unexpected keys: {sorted(extra_l)}")
                for k, v in lat.items():
                    if v is not None and not _is_num(v):
                        errors.append(f"{pfx}.latency.{k} must be number or null")

        if "metrics" in entry:
            met = entry["metrics"]
            if not isinstance(met, dict):
                errors.append(f"{pfx}.metrics must be an object")
            else:
                extra_met = set(met.keys()) - ALLOWED_METRICS_KEYS
                if extra_met:
                    errors.append(f"{pfx}.metrics has unexpected keys: {sorted(extra_met)}")
                for k, v in met.items():
                    if v is not None and not _is_num(v):
                        errors.append(f"{pfx}.metrics.{k} must be number or null")

        if "voices" in entry:
            vs = entry["voices"]
            if not isinstance(vs, list):
                errors.append(f"{pfx}.voices must be an array")
            else:
                for vi, v in enumerate(vs):
                    if not isinstance(v, dict) or not isinstance(v.get("id"), str) or not v["id"]:
                        errors.append(f"{pfx}.voices[{vi}] must be an object with non-empty id")

        if "artifacts" in entry:
            art = entry["artifacts"]
            if not isinstance(art, dict):
                errors.append(f"{pfx}.artifacts must be an object")
            else:
                extra_a = set(art.keys()) - ALLOWED_ARTIFACTS_KEYS
                if extra_a:
                    errors.append(f"{pfx}.artifacts has unexpected keys: {sorted(extra_a)}")

        if "audio_contract" in entry:
            ac = entry["audio_contract"]
            if not isinstance(ac, dict):
                errors.append(f"{pfx}.audio_contract must be an object")
            else:
                if not _is_int(ac.get("sample_rate_hz")) or ac["sample_rate_hz"] < 8000:
                    errors.append(f"{pfx}.audio_contract.sample_rate_hz must be int >= 8000")
                if not _is_int(ac.get("channels")) or ac["channels"] < 1:
                    errors.append(f"{pfx}.audio_contract.channels must be int >= 1")
                ar = ac.get("amplitude_range")
                if not (isinstance(ar, list) and len(ar) == 2 and all(_is_num(x) for x in ar)):
                    errors.append(f"{pfx}.audio_contract.amplitude_range must be [min, max]")

    # Enforce tiers <-> manifest_v1 parity for TTS manifests
    if doc.get("modality") == "tts" and isinstance(doc.get("tiers"), list):
        tiers = doc["tiers"]
        tier_ids = [str(t.get("id")) for t in tiers if isinstance(t, dict) and t.get("id")]
        model_ids = [str(e.get("id")) for e in models if isinstance(e, dict) and e.get("id")]
        if tier_ids != model_ids:
            errors.append(
                f"tiers and manifest_v1.models IDs/order diverge: tiers={tier_ids} vs manifest_v1={model_ids}"
            )
        if tier_ids and m.get("default_model") != tier_ids[0]:
            errors.append(
                f"manifest_v1.default_model must match first tier {tier_ids[0]!r}, got {m.get('default_model')!r}"
            )
        if len(tiers) == len(models):
            for idx, (t, cm) in enumerate(zip(tiers, models)):
                if not isinstance(t, dict) or not isinstance(cm, dict):
                    continue
                pfx = f"tiers[{idx}]<->manifest_v1.models[{idx}] ({t.get('id')})"
                exp_label = t.get("label") or str(t.get("id"))
                if cm.get("label") != exp_label:
                    errors.append(f"{pfx}.label mismatch: {t.get('label')!r} vs {cm.get('label')!r}")
                if cm.get("dir") != t.get("dir"):
                    errors.append(f"{pfx}.dir mismatch: {t.get('dir')!r} vs {cm.get('dir')!r}")
                if bool(cm.get("ready", True)) != bool(t.get("ready", True)):
                    errors.append(f"{pfx}.ready mismatch: {t.get('ready')!r} vs {cm.get('ready')!r}")
                if cm.get("desc") != t.get("desc"):
                    errors.append(f"{pfx}.desc mismatch")
                sz = cm.get("size") if isinstance(cm.get("size"), dict) else {}
                if t.get("int8_bytes") is not None and sz.get("int8_bytes") != t.get("int8_bytes"):
                    errors.append(
                        f"{pfx}.int8_bytes mismatch: {t.get('int8_bytes')!r} vs {sz.get('int8_bytes')!r}"
                    )
                if t.get("mb") is not None and sz.get("mb") != float(t["mb"]):
                    errors.append(f"{pfx}.mb mismatch: {t.get('mb')!r} vs {sz.get('mb')!r}")
                art = cm.get("artifacts") if isinstance(cm.get("artifacts"), dict) else {}
                if t.get("params") is not None and art.get("params") != t.get("params"):
                    errors.append(
                        f"{pfx}.params mismatch: {t.get('params')!r} vs {art.get('params')!r}"
                    )

    return errors


BEGIN_MARKER = "/* BEGIN GENERATED MANIFEST METADATA (tools/manifest_v1.py sync) */"
END_MARKER = "/* END GENERATED MANIFEST METADATA */"


def _fmt_size(n_bytes: int | None, mb: float | None) -> str:
    if n_bytes is not None:
        if n_bytes < 1_000_000:
            return f"{round(n_bytes / 1000)} KB"
        return f"{n_bytes / 1_000_000:.1f} MB"
    if mb is not None:
        if mb < 1.0:
            return f"{round(mb * 1000)} KB"
        return f"{mb:.1f} MB"
    return "0 KB"


def _fmt_params(params: int | None) -> str:
    if params is None:
        return "—"
    if params >= 1_000_000:
        return f"{params / 1_000_000:.1f}M"
    return f"{round(params / 1000)}K"


def render_sakhiya_js_metadata(manifest_v1: dict[str, Any], indent: str = "  ") -> str:
    default_model = manifest_v1["default_model"]
    lines = [
        f"{indent}{BEGIN_MARKER}",
        f"{indent}var DEFAULT_MODEL = {json.dumps(default_model, ensure_ascii=False)};",
        f"{indent}var MODELS = {{",
    ]
    models = manifest_v1["models"]
    for idx, m in enumerate(models):
        mid = m["id"]
        key = mid if mid.isidentifier() else json.dumps(mid, ensure_ascii=False)
        n_bytes = (m.get("size") or {}).get("bytes")
        note = m.get("desc") or ""
        comma = "," if idx + 1 < len(models) else ""
        lines.append(
            f"{indent}  {key}: {{ label: {json.dumps(m['label'], ensure_ascii=False)}, "
            f"bytes: {json.dumps(n_bytes)}, note: {json.dumps(note, ensure_ascii=False)} }}{comma}"
        )
    lines.append(f"{indent}}};")
    lines.append(f"{indent}{END_MARKER}")
    return "\n".join(lines)


def render_compare_js_metadata(manifest_v1: dict[str, Any], indent: str = "  ") -> str:
    default_model = manifest_v1["default_model"]
    lines = [
        f"{indent}{BEGIN_MARKER}",
        f"{indent}const DEFAULT_MODEL = {json.dumps(default_model, ensure_ascii=False)};",
        f"{indent}const MODELS = [",
    ]
    models = manifest_v1["models"]
    for idx, m in enumerate(models):
        sz = m.get("size") or {}
        art = m.get("artifacts") or {}
        size_str = _fmt_size(sz.get("bytes"), sz.get("mb"))
        params = art.get("params")
        params_str = _fmt_params(params)
        if idx == 0:
            badge, badge_cls, featured = "Flagship", "top", True
        elif idx == 1 and "previous" in (m.get("desc") or "").lower():
            badge, badge_cls, featured = "Previous", "", False
        elif params is not None and params >= 500_000:
            badge, badge_cls, featured = f"{params / 1_000_000:.0f}M tiny", "", False
        else:
            badge, badge_cls, featured = size_str, "", False
        parts = [
            f"id: {json.dumps(m['id'], ensure_ascii=False)}",
            f"label: {json.dumps(m['label'], ensure_ascii=False)}",
            f"badge: {json.dumps(badge, ensure_ascii=False)}",
            f"badgeCls: {json.dumps(badge_cls, ensure_ascii=False)}",
            f"size: {json.dumps(size_str, ensure_ascii=False)}",
            f"params: {json.dumps(params_str, ensure_ascii=False)}",
        ]
        if featured:
            parts.append("featured: true")
        parts.append(f"note: {json.dumps(m.get('desc') or '', ensure_ascii=False)}")
        lines.append(f"{indent}  {{ {', '.join(parts)} }},")
    lines.append(f"{indent}];")
    lines.append(f"{indent}{END_MARKER}")
    return "\n".join(lines)


def replace_generated_block(content: str, rendered_block: str, path_label: str) -> str:
    start = content.find(BEGIN_MARKER)
    end = content.find(END_MARKER)
    if start == -1 or end == -1 or end < start:
        raise ValueError(
            f"{path_label} is missing generated metadata markers ({BEGIN_MARKER!r} ... {END_MARKER!r})"
        )
    line_start = content.rfind("\n", 0, start)
    line_start = 0 if line_start == -1 else line_start + 1
    block_end = end + len(END_MARKER)
    return content[:line_start] + rendered_block + content[block_end:]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="model-manifest.v1 dual-write adapter & validator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate one or more manifest JSON files")
    p_val.add_argument("files", nargs="+", help="Path(s) to tiers.json")

    p_up = sub.add_parser("upgrade", help="Dual-write upgrade legacy tiers.json to model-manifest.v1")
    p_up.add_argument("--modality", choices=VALID_MODALITIES, required=True)
    p_up.add_argument("file", help="Path to tiers.json")
    p_up.add_argument("--repo-dir", default=None, help="Repo root for inspecting ASR meta.json/sizes")
    p_up.add_argument("--in-place", action="store_true", help="Write back in place")

    p_sync = sub.add_parser(
        "sync",
        help="Sync manifest_v1 from tiers.json and inject derived metadata into sakhiya.js and compare.js",
    )
    p_sync.add_argument("file", help="Path to tiers.json")
    p_sync.add_argument("--sakhiya-js", default=None, help="Path to docs/sakhiya.js")
    p_sync.add_argument("--compare-js", default=None, help="Path to docs/compare.js")
    p_sync.add_argument("--check", action="store_true", help="Check parity without modifying files")

    args = ap.parse_args(argv)

    if args.cmd == "validate":
        ok = True
        for fp in args.files:
            doc = json.loads(Path(fp).read_text(encoding="utf-8"))
            errs = validate_manifest(doc)
            if errs:
                ok = False
                print(f"FAIL {fp}:", file=sys.stderr)
                for e in errs:
                    print(f"  - {e}", file=sys.stderr)
            else:
                n = len(doc["manifest_v1"]["models"])
                print(f"OK   {fp} ({doc['modality']}, {n} models, schema={doc['schema_version']})")
        return 0 if ok else 1

    if args.cmd == "upgrade":
        p = Path(args.file)
        legacy = json.loads(p.read_text(encoding="utf-8"))
        if args.modality == "asr":
            rdir = args.repo_dir or str(p.parent)
            upgraded = upgrade_asr_manifest(legacy, repo_dir=rdir)
        else:
            upgraded = upgrade_tts_manifest(legacy)
        errs = validate_manifest(upgraded)
        if errs:
            print("Generated manifest failed validation:", errs, file=sys.stderr)
            return 1
        txt = json.dumps(upgraded, indent=2, ensure_ascii=False) + "\n"
        if args.in_place:
            p.write_text(txt, encoding="utf-8")
            print(f"Upgraded {p} ({upgraded['modality']}, {len(upgraded['manifest_v1']['models'])} models)")
        else:
            sys.stdout.write(txt)
        return 0

    if args.cmd == "sync":
        p = Path(args.file)
        raw_text = p.read_text(encoding="utf-8")
        doc = json.loads(raw_text)
        upgraded = upgrade_tts_manifest(doc)
        errs = validate_manifest(upgraded)
        if errs:
            print("Generated manifest failed validation:", errs, file=sys.stderr)
            return 1
        expected_tiers_txt = json.dumps(upgraded, indent=2, ensure_ascii=False) + "\n"
        manifest_v1 = upgraded["manifest_v1"]

        drifted: list[str] = []
        if args.check:
            val_errs = validate_manifest(doc)
            if val_errs:
                drifted.append(f"{p}: manifest validation errors: {val_errs}")
        elif raw_text != expected_tiers_txt:
            p.write_text(expected_tiers_txt, encoding="utf-8")
            print(f"Updated {p} (default_model={manifest_v1['default_model']}, {len(manifest_v1['models'])} models)")

        targets = [
            (args.sakhiya_js, render_sakhiya_js_metadata),
            (args.compare_js, render_compare_js_metadata),
        ]
        for target_str, renderer in targets:
            if not target_str:
                continue
            tp = Path(target_str)
            cur = tp.read_text(encoding="utf-8")
            rendered = renderer(manifest_v1)
            nxt = replace_generated_block(cur, rendered, str(tp))
            if args.check:
                if cur != nxt:
                    drifted.append(f"{tp}: generated metadata block diverges from {p}")
            elif cur != nxt:
                tp.write_text(nxt, encoding="utf-8")
                print(f"Updated {tp} from {p}")

        if args.check:
            if drifted:
                for msg in drifted:
                    print(f"FAIL {msg}", file=sys.stderr)
                return 1
            print(f"OK   manifest sync check passed ({manifest_v1['default_model']}, {len(manifest_v1['models'])} models)")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

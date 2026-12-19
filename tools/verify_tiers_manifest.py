#!/usr/bin/env python3
"""Verify docs/tiers.json against docs/models/ artifacts and model-manifest.v1 schema.

Usage:
  python3 tools/verify_tiers_manifest.py [--docs-dir docs]
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

from manifest_v1 import validate_manifest

GGUF_MAGIC = 0x46554747
GGML_TYPE_Q8_0 = 8


def count_q8_tensors(gguf_path: Path) -> int:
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

    for _ in range(n_kv):
        rstr()
        vt = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if vt in (4, 5, 6):
            pos += 4
        elif vt == 8:
            rstr()
        else:
            raise ValueError(f"Unsupported GGUF metadata type {vt} in {gguf_path}")

    q8_count = 0
    for _ in range(n_tensors):
        rstr()
        nd = struct.unpack_from("<I", data, pos)[0]
        pos += 4 + 8 * nd
        ttype, _off = struct.unpack_from("<IQ", data, pos)
        pos += 12
        if ttype == GGML_TYPE_Q8_0:
            q8_count += 1
    return q8_count


def verify(docs_dir: Path) -> list[str]:
    errors: list[str] = []
    tiers_path = docs_dir / "tiers.json"
    if not tiers_path.is_file():
        return [f"Missing {tiers_path}"]

    doc = json.loads(tiers_path.read_text(encoding="utf-8"))
    errors.extend(validate_manifest(doc))

    legacy_by_id = {t["id"]: t for t in doc.get("tiers", [])}
    models = doc.get("manifest_v1", {}).get("models", [])
    if len(models) != len(legacy_by_id):
        errors.append(f"tiers count ({len(legacy_by_id)}) != manifest_v1.models count ({len(models)})")

    sakhiya_js = (docs_dir / "sakhiya.js").read_text(encoding="utf-8")

    for m in models:
        mid = m["id"]
        mdir = docs_dir / m["dir"]
        artifacts = m.get("artifacts") or {}
        parts = artifacts.get("parts")
        gguf_file = artifacts.get("gguf_file")

        if isinstance(parts, list) and parts and not gguf_file:
            missing_parts = [p for p in parts if not (mdir / p).is_file()]
            if missing_parts:
                for p in missing_parts:
                    errors.append(f"{mid}: missing ONNX part file {mdir / p}")
                continue

            actual_total = sum((mdir / p).stat().st_size for p in parts)
            expected_mb_2 = round(actual_total / 1e6, 2)
            expected_mb_3 = round(actual_total / 1e6, 3)

            sz = m["size"]
            if sz.get("bytes") != actual_total:
                errors.append(f"{mid}: manifest size.bytes ({sz.get('bytes')}) != parts total ({actual_total})")
            if sz.get("int8_bytes") != actual_total:
                errors.append(f"{mid}: manifest size.int8_bytes ({sz.get('int8_bytes')}) != parts total ({actual_total})")
            if sz.get("mb") not in (expected_mb_2, expected_mb_3):
                errors.append(f"{mid}: manifest size.mb ({sz.get('mb')}) != {expected_mb_2} or {expected_mb_3}")
            if sz.get("onnx_mb") not in (expected_mb_2, expected_mb_3):
                errors.append(f"{mid}: manifest size.onnx_mb ({sz.get('onnx_mb')}) != {expected_mb_2} or {expected_mb_3}")

            lat = m.get("latency") or {}
            if lat.get("rtf") is None or lat["rtf"] <= 0:
                errors.append(f"{mid}: manifest latency.rtf must be a positive number")
            if lat.get("rtf_onnx") is None or lat["rtf_onnx"] <= 0:
                errors.append(f"{mid}: manifest latency.rtf_onnx must be a positive number")

            leg = legacy_by_id.get(mid)
            if leg:
                if leg.get("int8_bytes") != actual_total:
                    errors.append(f"{mid}: legacy tiers.int8_bytes ({leg.get('int8_bytes')}) != {actual_total}")
                if leg.get("mb") not in (expected_mb_2, expected_mb_3):
                    errors.append(f"{mid}: legacy tiers.mb ({leg.get('mb')}) != {expected_mb_2} or {expected_mb_3}")

            pat = re.compile(rf'(?:["\']?{re.escape(mid)}["\']?)\s*:\s*\{{[^}}]*bytes\s*:\s*(\d+)')
            match = pat.search(sakhiya_js)
            if not match:
                errors.append(f"{mid}: missing from MODELS table in docs/sakhiya.js")
            elif int(match.group(1)) != actual_total:
                errors.append(f"{mid}: docs/sakhiya.js bytes ({match.group(1)}) != parts total ({actual_total})")
            continue

        gguf_name = gguf_file or "model.q8_0.gguf"
        gguf_path = mdir / gguf_name
        onnx_path = mdir / "model.int8.onnx"

        if not gguf_path.is_file():
            errors.append(f"{mid}: missing GGUF file {gguf_path}")
            continue
        if not onnx_path.is_file():
            errors.append(f"{mid}: missing ONNX file {onnx_path}")
            continue

        actual_gguf = gguf_path.stat().st_size
        actual_onnx = onnx_path.stat().st_size
        expected_gguf_mb = round(actual_gguf / 1e6, 3)
        expected_onnx_mb = round(actual_onnx / 1e6, 3)

        sz = m["size"]
        if sz.get("bytes") != actual_gguf:
            errors.append(f"{mid}: manifest size.bytes ({sz.get('bytes')}) != {gguf_name} ({actual_gguf})")
        if sz.get("int8_bytes") != actual_onnx:
            errors.append(f"{mid}: manifest size.int8_bytes ({sz.get('int8_bytes')}) != model.int8.onnx ({actual_onnx})")
        if sz.get("gguf_exact_mb") != expected_gguf_mb:
            errors.append(f"{mid}: manifest size.gguf_exact_mb ({sz.get('gguf_exact_mb')}) != {expected_gguf_mb}")
        if sz.get("mb") != expected_gguf_mb:
            errors.append(f"{mid}: manifest size.mb ({sz.get('mb')}) != {expected_gguf_mb}")
        if sz.get("onnx_mb") != expected_onnx_mb:
            errors.append(f"{mid}: manifest size.onnx_mb ({sz.get('onnx_mb')}) != {expected_onnx_mb}")
        if sz.get("gguf_f16_mb") is None or sz["gguf_f16_mb"] <= 0:
            errors.append(f"{mid}: manifest size.gguf_f16_mb must be a positive number")

        lat = m.get("latency") or {}
        if lat.get("rtf") is None or lat["rtf"] <= 0:
            errors.append(f"{mid}: manifest latency.rtf must be a positive number")
        if lat.get("rtf_ggml_mt") is None or lat["rtf_ggml_mt"] <= 0:
            errors.append(f"{mid}: manifest latency.rtf_ggml_mt must be a positive number")

        met = m.get("metrics") or {}
        for k in ("wer", "cer", "closed_loop_wer", "closed_loop_cer", "ggml_min_cosine_exact"):
            if met.get(k) is None:
                errors.append(f"{mid}: manifest metrics.{k} must not be null")

        q8_count = count_q8_tensors(gguf_path)
        if q8_count <= 0:
            errors.append(f"{mid}: {gguf_name} contains 0 Q8_0 tensors")
        if mid in ("nano", "sakhiya-2-nano") and actual_gguf >= 250_000:
            errors.append(f"{mid}: {gguf_name} ({actual_gguf} B) must be under 250,000 B")

        leg = legacy_by_id.get(mid)
        if leg:
            if leg.get("int8_bytes") != actual_onnx:
                errors.append(f"{mid}: legacy tiers.int8_bytes ({leg.get('int8_bytes')}) != {actual_onnx}")
            if leg.get("gguf_bytes") != actual_gguf:
                errors.append(f"{mid}: legacy tiers.gguf_bytes ({leg.get('gguf_bytes')}) != {actual_gguf}")
            if leg.get("mb") != expected_gguf_mb:
                errors.append(f"{mid}: legacy tiers.mb ({leg.get('mb')}) != {expected_gguf_mb}")
            if leg.get("gguf_exact_mb") != expected_gguf_mb:
                errors.append(f"{mid}: legacy tiers.gguf_exact_mb ({leg.get('gguf_exact_mb')}) != {expected_gguf_mb}")

        # Verify docs/sakhiya.js MODELS table matches on-disk GGUF byte size
        pat = re.compile(rf'(?:["\']?{re.escape(mid)}["\']?)\s*:\s*\{{[^}}]*bytes\s*:\s*(\d+)')
        match = pat.search(sakhiya_js)
        if not match:
            errors.append(f"{mid}: missing from MODELS table in docs/sakhiya.js")
        elif int(match.group(1)) != actual_gguf:
            errors.append(f"{mid}: docs/sakhiya.js bytes ({match.group(1)}) != {gguf_name} ({actual_gguf})")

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
    n_models = len(json.loads((args.docs_dir / "tiers.json").read_text(encoding="utf-8")).get("manifest_v1", {}).get("models", []))
    print(f"OK   {args.docs_dir / 'tiers.json'} matches docs/models/ (all {n_models} tiers verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Verify docs/tiers.json against docs/models/ artifacts and model-manifest.v1 schema.

Usage:
  python3 tools/verify_tiers_manifest.py [--docs-dir docs]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

from manifest_v1 import validate_manifest

GGUF_MAGIC = 0x46554747
GGML_TYPE_Q8_0 = 8


def read_gguf_info(gguf_path: Path) -> tuple[int, dict[str, int | float | str]]:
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

    kv: dict[str, int | float | str] = {}
    for _ in range(n_kv):
        key = rstr()
        vt = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if vt == 4:
            kv[key] = struct.unpack_from("<I", data, pos)[0]
            pos += 4
        elif vt == 5:
            kv[key] = struct.unpack_from("<i", data, pos)[0]
            pos += 4
        elif vt == 6:
            kv[key] = struct.unpack_from("<f", data, pos)[0]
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
        if ttype == GGML_TYPE_Q8_0:
            q8_count += 1
    return q8_count, kv


def count_q8_tensors(gguf_path: Path) -> int:
    q8_count, _kv = read_gguf_info(gguf_path)
    return q8_count


def _pb_fields(buf: memoryview):
    """Minimal zero-dependency protobuf wire-format iterator yielding (field_no, wire_type, value)."""
    pos = 0
    n = len(buf)
    while pos < n:
        tag = 0
        shift = 0
        while True:
            b = buf[pos]
            pos += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        fno, wt = tag >> 3, tag & 7
        if wt == 0:
            v = 0
            shift = 0
            while True:
                b = buf[pos]
                pos += 1
                v |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            yield fno, wt, v
        elif wt == 1:
            yield fno, wt, buf[pos : pos + 8]
            pos += 8
        elif wt == 2:
            ln = 0
            shift = 0
            while True:
                b = buf[pos]
                pos += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            yield fno, wt, buf[pos : pos + ln]
            pos += ln
        elif wt == 5:
            yield fno, wt, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")


def _decode_tensor_floats(t_buf: memoryview) -> list[float]:
    raw = None
    floats: list[float] = []
    for fno, wt, val in _pb_fields(t_buf):
        if fno == 4 and wt == 5:
            floats.append(struct.unpack("<f", val)[0])
        elif fno == 4 and wt == 2:
            cnt = len(val) // 4
            floats.extend(struct.unpack(f"<{cnt}f", val))
        elif fno == 9 and wt == 2:
            raw = val
    if raw is not None:
        cnt = len(raw) // 4
        return list(struct.unpack(f"<{cnt}f", raw))
    return floats


def read_onnx_polish_nodes(onnx_path: Path, target_names: set[str]) -> dict[str, dict]:
    """Zero-dependency extractor for named ONNX Constant/ConstantOfShape/Where polish nodes."""
    data = memoryview(onnx_path.read_bytes())
    graph_buf = None
    for fno, wt, val in _pb_fields(data):
        if fno == 7 and wt == 2:
            graph_buf = val
            break
    if graph_buf is None:
        return {}
    found: dict[str, dict] = {}
    for fno, wt, node_buf in _pb_fields(graph_buf):
        if fno != 1 or wt != 2:
            continue
        name = ""
        inputs: list[str] = []
        attr_bufs: list[memoryview] = []
        for nfno, nwt, nval in _pb_fields(node_buf):
            if nfno == 3 and nwt == 2:
                name = bytes(nval).decode("utf-8", errors="replace")
            elif nfno == 1 and nwt == 2:
                inputs.append(bytes(nval).decode("utf-8", errors="replace"))
            elif nfno == 5 and nwt == 2:
                attr_bufs.append(nval)
        if name not in target_names:
            continue
        floats: list[float] = []
        for ab in attr_bufs:
            for afno, awt, aval in _pb_fields(ab):
                if afno == 5 and awt == 2:
                    floats = _decode_tensor_floats(aval)
        found[name] = {"inputs": inputs, "floats": floats}
    return found


def verify_polish_parity(mid: str, cfg: dict, gguf_kv: dict, onnx_path: Path) -> list[str]:
    errs: list[str] = []
    dp = cfg.get("default_polish")
    if not isinstance(dp, dict):
        return errs

    float_keys = ("open_limit", "consonant_limit", "noise_cap_db", "sharpen", "octave_fix")
    int_keys = ("sharpen_from", "sharpen_to", "pitch_smooth")
    for k in float_keys:
        if k in dp:
            gk = f"sakhiya.polish.{k}"
            gv = gguf_kv.get(gk)
            if gv is None or abs(float(gv) - float(dp[k])) > 1e-3:
                errs.append(f"{mid}: GGUF {gk}={gv} != config default_polish.{k}={dp[k]}")
    for k in int_keys:
        if k in dp:
            gk = f"sakhiya.polish.{k}"
            gv = gguf_kv.get(gk)
            if gv is None or int(gv) != int(dp[k]):
                errs.append(f"{mid}: GGUF {gk}={gv} != config default_polish.{k}={dp[k]}")
    if "voiced_vowels" in dp:
        gk = "sakhiya.polish.voiced_vowels"
        exp_vv = 1 if dp["voiced_vowels"] else 0
        gv = gguf_kv.get(gk)
        if gv is None or int(gv) != exp_vv:
            errs.append(f"{mid}: GGUF {gk}={gv} != config default_polish.voiced_vowels={exp_vv}")

    # Verify baked ONNX polish nodes match default_polish
    nodes = read_onnx_polish_nodes(onnx_path, {"qv", "qE", "qN", "qO", "Cl", "HX", "H3", "Kt", "Ku"})
    if len(nodes) == 9:
        if "open_limit" in dp and abs(nodes["HX"]["floats"][0] - float(dp["open_limit"])) > 1e-2:
            errs.append(f"{mid}: ONNX HX open_limit={nodes['HX']['floats'][0]} != {dp['open_limit']}")
        if "consonant_limit" in dp and abs(nodes["H3"]["floats"][0] - float(dp["consonant_limit"])) > 1e-2:
            errs.append(f"{mid}: ONNX H3 consonant_limit={nodes['H3']['floats'][0]} != {dp['consonant_limit']}")
        if "noise_cap_db" in dp:
            exp_cap = 10.0 ** (float(dp["noise_cap_db"]) / 10.0)
            if abs(nodes["Ku"]["floats"][0] - exp_cap) > 1e-4 or abs(nodes["Kt"]["floats"][0] - 0.5 * exp_cap) > 1e-4:
                errs.append(f"{mid}: ONNX Kt/Ku noise_cap={nodes['Ku']['floats'][0]} != {exp_cap:.6f}")
        if "octave_fix" in dp:
            exp_lim = math.log(float(dp["octave_fix"]))
            if abs(nodes["qO"]["floats"][0] - exp_lim) > 1e-4 or abs(nodes["qN"]["floats"][0] + exp_lim) > 1e-4:
                errs.append(f"{mid}: ONNX qN/qO octave_fix={nodes['qO']['floats'][0]} != {exp_lim:.6f}")
        if all(k in dp for k in ("sharpen", "sharpen_from", "sharpen_to")):
            cl = nodes["Cl"]["floats"]
            sf, st, sh = int(dp["sharpen_from"]), int(dp["sharpen_to"]), float(dp["sharpen"])
            if len(cl) != 96 or any(abs(cl[i] - (sh if sf <= i < st else 1.0)) > 1e-4 for i in range(96)):
                errs.append(f"{mid}: ONNX Cl sharpen buffer does not match default_polish ({sh}, [{sf}:{st}])")
        if "pitch_smooth" in dp:
            k = int(dp["pitch_smooth"])
            tri = list(range(1, k + 2)) + list(range(k, 0, -1))
            s = float(sum(tri))
            exp_k = [0.0] * 7
            pad = 3 - k
            for i, v in enumerate(tri):
                exp_k[pad + i] = v / s
            got_k = nodes["qv"]["floats"]
            if len(got_k) != 7 or any(abs(got_k[i] - exp_k[i]) > 1e-4 for i in range(7)):
                errs.append(f"{mid}: ONNX qv pitch_smooth kernel does not match pitch_smooth={k}")
        if "voiced_vowels" in dp:
            inp = nodes["qE"]["inputs"]
            want_distinct = bool(dp["voiced_vowels"])
            is_distinct = len(inp) >= 3 and inp[1] != inp[2]
            if is_distinct != want_distinct:
                errs.append(f"{mid}: ONNX qE voiced_vowels={is_distinct} != {want_distinct}")
    elif mid == "sakhiya-2":
        errs.append(f"{mid}: expected 9 baked polish nodes in {onnx_path.name}, found {sorted(nodes)}")
    return errs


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
        gguf_name = artifacts.get("gguf_file")
        parts = artifacts.get("parts")
        sz = m["size"]
        lat = m.get("latency") or {}
        met = m.get("metrics") or {}
        leg = legacy_by_id.get(mid)

        if gguf_name:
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

            if lat.get("rtf") is None or lat["rtf"] <= 0:
                errors.append(f"{mid}: manifest latency.rtf must be a positive number")
            if lat.get("rtf_ggml_mt") is None or lat["rtf_ggml_mt"] <= 0:
                errors.append(f"{mid}: manifest latency.rtf_ggml_mt must be a positive number")

            for k in ("wer", "cer", "closed_loop_wer", "closed_loop_cer", "ggml_min_cosine_exact"):
                if met.get(k) is None:
                    errors.append(f"{mid}: manifest metrics.{k} must not be null")

            q8_count, gguf_kv = read_gguf_info(gguf_path)
            if q8_count <= 0:
                errors.append(f"{mid}: {gguf_name} contains 0 Q8_0 tensors")
            if mid in ("nano", "sakhiya-2-nano") and actual_gguf >= 250_000:
                errors.append(f"{mid}: {gguf_name} ({actual_gguf} B) must be under 250,000 B")

            cfg_path = mdir / "config.json"
            if cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                cfg_rev = cfg.get("model_rev")
                if mid == "sakhiya-2":
                    onnx_rev = hashlib.sha256(onnx_path.read_bytes()).hexdigest()[:16]
                    if cfg_rev != onnx_rev:
                        errors.append(f"{mid}: config.json model_rev ({cfg_rev}) != model.int8.onnx sha256[:16] ({onnx_rev})")
                    if m.get("model_rev") != cfg_rev:
                        errors.append(f"{mid}: manifest model_rev ({m.get('model_rev')}) != config.json model_rev ({cfg_rev})")
                elif cfg_rev and m.get("model_rev") is not None and m.get("model_rev") != cfg_rev:
                    errors.append(f"{mid}: manifest model_rev ({m.get('model_rev')}) != config.json model_rev ({cfg_rev})")
                errors.extend(verify_polish_parity(mid, cfg, gguf_kv, onnx_path))

            if leg:
                if leg.get("int8_bytes") != actual_onnx:
                    errors.append(f"{mid}: legacy tiers.int8_bytes ({leg.get('int8_bytes')}) != {actual_onnx}")
                if leg.get("gguf_bytes") != actual_gguf:
                    errors.append(f"{mid}: legacy tiers.gguf_bytes ({leg.get('gguf_bytes')}) != {actual_gguf}")
                if leg.get("mb") != expected_gguf_mb:
                    errors.append(f"{mid}: legacy tiers.mb ({leg.get('mb')}) != {expected_gguf_mb}")
                if leg.get("gguf_exact_mb") != expected_gguf_mb:
                    errors.append(f"{mid}: legacy tiers.gguf_exact_mb ({leg.get('gguf_exact_mb')}) != {expected_gguf_mb}")
                if mid == "sakhiya-2" and leg.get("model_rev") != m.get("model_rev"):
                    errors.append(f"{mid}: legacy tiers.model_rev ({leg.get('model_rev')}) != manifest model_rev ({m.get('model_rev')})")

            expected_sdk_bytes = actual_gguf
            expected_sdk_label = gguf_name
        elif isinstance(parts, list) and parts:
            missing_part = False
            actual_onnx = 0
            for part in parts:
                part_path = mdir / part
                if not part_path.is_file():
                    errors.append(f"{mid}: missing ONNX part file {part_path}")
                    missing_part = True
                else:
                    actual_onnx += part_path.stat().st_size
            if missing_part:
                continue

            if sz.get("bytes") != actual_onnx:
                errors.append(f"{mid}: manifest size.bytes ({sz.get('bytes')}) != sum(parts) ({actual_onnx})")
            if sz.get("int8_bytes") != actual_onnx:
                errors.append(f"{mid}: manifest size.int8_bytes ({sz.get('int8_bytes')}) != sum(parts) ({actual_onnx})")
            if lat.get("rtf") is None or lat["rtf"] <= 0:
                errors.append(f"{mid}: manifest latency.rtf must be a positive number")
            if mid in ("nano", "sakhiya-2-nano") and actual_onnx >= 250_000:
                errors.append(f"{mid}: ONNX parts ({actual_onnx} B) must be under 250,000 B")

            if leg:
                if leg.get("int8_bytes") != actual_onnx:
                    errors.append(f"{mid}: legacy tiers.int8_bytes ({leg.get('int8_bytes')}) != {actual_onnx}")

            expected_sdk_bytes = actual_onnx
            expected_sdk_label = "+".join(parts)
        else:
            errors.append(f"{mid}: must specify artifacts.gguf_file or non-empty artifacts.parts")
            continue

        # Verify docs/sakhiya.js MODELS table matches on-disk model byte size
        pat = re.compile(rf'(?:["\']?{re.escape(mid)}["\']?)\s*:\s*\{{[^}}]*bytes\s*:\s*(\d+)')
        match = pat.search(sakhiya_js)
        if not match:
            errors.append(f"{mid}: missing from MODELS table in docs/sakhiya.js")
        elif int(match.group(1)) != expected_sdk_bytes:
            errors.append(f"{mid}: docs/sakhiya.js bytes ({match.group(1)}) != {expected_sdk_label} ({expected_sdk_bytes})")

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
    n_models = len(doc.get("manifest_v1", {}).get("models", []))
    print(f"OK   {args.docs_dir / 'tiers.json'} matches docs/models/ (all {n_models} tiers verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

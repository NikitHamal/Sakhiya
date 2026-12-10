#!/usr/bin/env python3
"""Verify SHA-256 parity between Sakhiya/docs/translit/ and tts/docs/translit/.

Usage:
  python3 tools/verify_translit_parity.py --sakhiya-dir /app/Sakhiya --tts-dir /app/tts
  python3 tools/verify_translit_parity.py --sakhiya-dir . --tts-dir ../tts --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files(root: pathlib.Path) -> dict[str, pathlib.Path]:
    out: dict[str, pathlib.Path] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = p
    return out


def verify_parity(sakhiya_dir: pathlib.Path, tts_dir: pathlib.Path) -> dict:
    s_root = sakhiya_dir / "docs" / "translit"
    t_root = tts_dir / "docs" / "translit"
    if not s_root.is_dir():
        raise FileNotFoundError(f"Missing translit dir: {s_root}")
    if not t_root.is_dir():
        raise FileNotFoundError(f"Missing translit dir: {t_root}")

    s_files = collect_files(s_root)
    t_files = collect_files(t_root)
    all_keys = sorted(set(s_files) | set(t_files))

    rows = []
    diverged = 0
    for rel in all_keys:
        sp = s_files.get(rel)
        tp = t_files.get(rel)
        if sp is None:
            rows.append({"file": rel, "status": "MISSING_IN_SAKHIYA", "tts_sha256": sha256_file(tp)})
            diverged += 1
        elif tp is None:
            rows.append({"file": rel, "status": "MISSING_IN_TTS", "sakhiya_sha256": sha256_file(sp)})
            diverged += 1
        else:
            sh = sha256_file(sp)
            th = sha256_file(tp)
            status = "MATCH" if sh == th else "DIFF"
            if status != "MATCH":
                diverged += 1
            rows.append({
                "file": rel,
                "status": status,
                "bytes": sp.stat().st_size,
                "sakhiya_sha256": sh,
                "tts_sha256": th,
            })

    return {
        "sakhiya_dir": str(s_root),
        "tts_dir": str(t_root),
        "total": len(rows),
        "matched": len(rows) - diverged,
        "diverged": diverged,
        "files": rows,
    }


def main() -> int:
    default_root = pathlib.Path(__file__).resolve().parents[1]
    parent = default_root.parent
    ap = argparse.ArgumentParser(description="Verify SHA-256 parity of docs/translit/ between Sakhiya and tts.")
    ap.add_argument("--sakhiya-dir", type=pathlib.Path, default=parent / "Sakhiya")
    ap.add_argument("--tts-dir", type=pathlib.Path, default=parent / "tts")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON report.")
    args = ap.parse_args()

    report = verify_parity(args.sakhiya_dir, args.tts_dir)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for r in report["files"]:
            h = (r.get("sakhiya_sha256") or r.get("tts_sha256") or "")[:12]
            print(f"  {r['status']:18s} {r['file']:30s} {h}")
        print(f"Translit parity: {report['matched']}/{report['total']} matched, {report['diverged']} diverged")
    return 0 if report["diverged"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

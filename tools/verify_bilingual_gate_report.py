#!/usr/bin/env python3
"""Fail-closed verifier for bilingual five-gate release report JSON artifacts.

Usage:
  python3 tools/verify_bilingual_gate_report.py --docs-dir docs [--check-git-diff origin/main]
  python3 tools/verify_bilingual_gate_report.py --report path/to/gate_report.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from manifest_v1 import REQUIRED_GATE_NAMES

MAX_GATE1_HELDOUT_WER = 0.05
MIN_GATE1_WORDS = 500
REQUIRED_WATCHLIST_COUNT = 19


def verify_gate_report_data(report: Any, label: str = "gate report") -> list[str]:
    """Validate a five-gate release report JSON dict (fail-closed)."""
    errors: list[str] = []
    if not isinstance(report, dict):
        return [f"{label}: root must be a JSON object"]

    if report.get("mode") != "release":
        errors.append(f"{label}: mode must be 'release', got {report.get('mode')!r}")
    if report.get("passed") is not True:
        errors.append(f"{label}: passed must be true, got {report.get('passed')!r}")

    gates = report.get("gates")
    if not isinstance(gates, dict):
        errors.append(f"{label}: missing 'gates' object")
        return errors

    for gname in REQUIRED_GATE_NAMES:
        g = gates.get(gname)
        if not isinstance(g, dict):
            errors.append(f"{label}: missing gate {gname!r}")
            continue
        status = g.get("status")
        if status != "PASS":
            errors.append(f"{label}: gate {gname} status must be 'PASS', got {status!r}")

    g1 = gates.get("gate1_isolated_en_500_and_watchlist")
    if isinstance(g1, dict) and isinstance(g1.get("details"), dict):
        d1 = g1["details"]
        wer = d1.get("wer")
        if wer is None or isinstance(wer, bool) or not isinstance(wer, (int, float)):
            errors.append(f"{label}: gate1 details.wer must be numeric")
        elif float(wer) >= MAX_GATE1_HELDOUT_WER:
            errors.append(
                f"{label}: gate1 details.wer ({float(wer):.4f}) >= {MAX_GATE1_HELDOUT_WER:.4f}"
            )
        n_words = d1.get("n_words")
        if not isinstance(n_words, int) or isinstance(n_words, bool) or n_words < MIN_GATE1_WORDS:
            errors.append(f"{label}: gate1 details.n_words ({n_words!r}) < {MIN_GATE1_WORDS}")
        if int(d1.get("silent_count", 0)) > 0:
            errors.append(f"{label}: gate1 details.silent_count > 0")
        if int(d1.get("clipped_count", 0)) > 0:
            errors.append(f"{label}: gate1 details.clipped_count > 0")
        wl_passed = d1.get("watchlist_passed")
        if wl_passed is not None and int(wl_passed) < REQUIRED_WATCHLIST_COUNT:
            errors.append(
                f"{label}: gate1 details.watchlist_passed ({wl_passed}) < {REQUIRED_WATCHLIST_COUNT}"
            )

    return errors


def verify_gate_report_file(report_path: Path) -> list[str]:
    if not report_path.is_file():
        return [f"Missing five-gate report file: {report_path}"]
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Invalid JSON in five-gate report {report_path}: {exc}"]
    return verify_gate_report_data(data, label=str(report_path))


def _changed_files_since(repo_root: Path, base_ref: str) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff against {base_ref!r} failed: {proc.stderr.strip()}")
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def verify_docs_bilingual_reports(
    docs_dir: Path,
    *,
    check_git_diff: str | None = None,
    changed_files: list[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    repo_root = docs_dir.parent
    tiers_path = docs_dir / "tiers.json"
    if not tiers_path.is_file():
        return [f"Missing {tiers_path}"]

    doc = json.loads(tiers_path.read_text(encoding="utf-8"))
    legacy_by_id = {t["id"]: t for t in doc.get("tiers", [])}
    models = doc.get("manifest_v1", {}).get("models", [])

    if changed_files is None and check_git_diff:
        changed_files = _changed_files_since(repo_root, check_git_diff)
    changed_set = changed_files or []

    for m in models:
        mid = m["id"]
        leg = legacy_by_id.get(mid)
        is_bi = (leg and leg.get("lang") == "ne-en") or any(
            v.get("language") == "ne-en" for v in (m.get("voices") or [])
        )
        is_ready = m.get("ready", True) and (leg.get("ready", True) if leg else True)
        if not is_bi or not is_ready:
            continue

        rg = m.get("release_gates")
        report_rel = rg.get("report_path") if isinstance(rg, dict) else None
        if report_rel:
            errors.extend(verify_gate_report_file(repo_root / report_rel))

        # If a bilingual checkpoint directory was updated in this PR/diff,
        # require a committed, passing five-gate report JSON (fail closed).
        mdir_rel = m.get("dir") or ""
        norm_prefix = f"docs/{mdir_rel.rstrip('/')}/" if mdir_rel else ""
        tier_updated = bool(norm_prefix) and any(f.startswith(norm_prefix) for f in changed_set)
        if tier_updated:
            if not isinstance(rg, dict):
                errors.append(f"{mid}: bilingual checkpoint updated without release_gates provenance")
                continue
            if rg.get("passed") is not True:
                errors.append(f"{mid}: bilingual checkpoint updated but release_gates.passed is not true")
            gates = rg.get("gates") if isinstance(rg.get("gates"), dict) else {}
            failing = [g for g in REQUIRED_GATE_NAMES if gates.get(g) != "PASS"]
            if failing:
                errors.append(f"{mid}: bilingual checkpoint updated with non-PASS gates: {failing}")
            if not report_rel:
                errors.append(
                    f"{mid}: bilingual checkpoint updated without committed five-gate report_path"
                )

    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify bilingual five-gate release report artifacts")
    ap.add_argument("--docs-dir", type=Path, default=Path(__file__).resolve().parent.parent / "docs")
    ap.add_argument("--report", type=Path, default=None, help="Verify a single gate report JSON file")
    ap.add_argument(
        "--check-git-diff",
        default=None,
        help="Git base ref (e.g. origin/main) to check whether bilingual checkpoints were modified",
    )
    args = ap.parse_args(argv)

    if args.report:
        errs = verify_gate_report_file(args.report)
    else:
        errs = verify_docs_bilingual_reports(args.docs_dir, check_git_diff=args.check_git_diff)

    if errs:
        print("FAIL bilingual gate report verification:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    target = str(args.report) if args.report else str(args.docs_dir / "tiers.json")
    print(f"OK   bilingual five-gate report check passed ({target})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

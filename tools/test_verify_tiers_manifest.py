#!/usr/bin/env python3
"""Regression tests for tools/verify_tiers_manifest.py fail-closed accuracy gates."""
from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
DOCS_DIR = REPO_ROOT / "docs"
sys.path.insert(0, str(TOOLS_DIR))

from verify_tiers_manifest import verify  # noqa: E402


def _make_temp_docs(mutate) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="sakhiya_manifest_test_"))
    docs = tmp / "docs"
    docs.mkdir()
    for name in ("sakhiya.js", "sakhiya-worker.js", "index.html", "integrate.html"):
        shutil.copy2(DOCS_DIR / name, docs / name)
    (docs / "models").symlink_to(DOCS_DIR / "models")
    doc = json.loads((DOCS_DIR / "tiers.json").read_text(encoding="utf-8"))
    mutate(doc)
    (docs / "tiers.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return tmp


def _find_model(doc: dict, model_id: str) -> tuple[dict, dict]:
    leg = next(t for t in doc["tiers"] if t["id"] == model_id)
    mod = next(m for m in doc["manifest_v1"]["models"] if m["id"] == model_id)
    return leg, mod


def main() -> int:
    # 1. Live docs/tiers.json must pass cleanly
    errs = verify(DOCS_DIR)
    assert not errs, f"Expected live docs/tiers.json to pass, got: {errs}"

    # 2. Ready Nepali multipart tier with null closed_loop_wer must fail
    tmp = _make_temp_docs(lambda d: _find_model(d, "sakhiya-laya-v2")[1]["metrics"].update({"closed_loop_wer": None}))
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-laya-v2" in e and "closed_loop_wer" in e for e in errs), (
            f"Expected null closed_loop_wer to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 3. Ready Nepali multipart tier with null closed_loop_cer must fail
    tmp = _make_temp_docs(lambda d: _find_model(d, "sakhiya-laya-v2")[1]["metrics"].update({"closed_loop_cer": None}))
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-laya-v2" in e and "closed_loop_cer" in e for e in errs), (
            f"Expected null closed_loop_cer to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 4. Ready Nepali multipart tier omitting closed_loop_wer must fail
    def _omit_wer(d: dict) -> None:
        _, mod = _find_model(d, "sakhiya-laya-v2")
        mod["metrics"].pop("closed_loop_wer", None)

    tmp = _make_temp_docs(_omit_wer)
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-laya-v2" in e and "closed_loop_wer" in e for e in errs), (
            f"Expected missing closed_loop_wer to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 5. Unready Nepali tier (ready=False) may have null closed_loop_*
    def _mark_unready(d: dict) -> None:
        leg, mod = _find_model(d, "sakhiya-laya-v2")
        leg["ready"] = False
        mod["ready"] = False
        mod["metrics"]["closed_loop_wer"] = None
        mod["metrics"]["closed_loop_cer"] = None

    tmp = _make_temp_docs(_mark_unready)
    try:
        errs = verify(tmp / "docs")
        assert not errs, f"Expected ready=False tier with null closed_loop_* to pass, got: {errs}"
    finally:
        shutil.rmtree(tmp)

    # 6. English tier with null closed_loop_* remains valid
    tmp = _make_temp_docs(
        lambda d: _find_model(d, "sakhiya-laya-en")[1]["metrics"].update(
            {"closed_loop_wer": None, "closed_loop_cer": None}
        )
    )
    try:
        errs = verify(tmp / "docs")
        assert not errs, f"Expected English tier with null closed_loop_* to pass, got: {errs}"
    finally:
        shutil.rmtree(tmp)

    # 7. Ready English tier with null english_wer must fail
    tmp = _make_temp_docs(
        lambda d: _find_model(d, "sakhiya-laya-en")[1]["metrics"].update({"english_wer": None})
    )
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-laya-en" in e and "english_wer" in e for e in errs), (
            f"Expected null english_wer on sakhiya-laya-en to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    print("PASS: verify_tiers_manifest.py fail-closed accuracy gate tests succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

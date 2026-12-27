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

    # 8. Ready bilingual tiers with missing or null english_wer must fail
    for bi_id in ("sakhiya-laya-bi", "sakhiya-2-lite-bi"):
        def _null_bi_en(d: dict, mid: str = bi_id) -> None:
            leg, mod = _find_model(d, mid)
            leg["english_wer"] = None
            mod["metrics"]["english_wer"] = None

        tmp = _make_temp_docs(_null_bi_en)
        try:
            errs = verify(tmp / "docs")
            assert any(bi_id in e and "english_wer" in e for e in errs), (
                f"Expected null english_wer on {bi_id} to fail, got: {errs}"
            )
        finally:
            shutil.rmtree(tmp)

        def _omit_bi_en(d: dict, mid: str = bi_id) -> None:
            leg, mod = _find_model(d, mid)
            leg.pop("english_wer", None)
            mod["metrics"].pop("english_wer", None)

        tmp = _make_temp_docs(_omit_bi_en)
        try:
            errs = verify(tmp / "docs")
            assert any(bi_id in e and "english_wer" in e for e in errs), (
                f"Expected missing english_wer on {bi_id} to fail, got: {errs}"
            )
        finally:
            shutil.rmtree(tmp)

    # 9. Legacy tiers[] english_wer mismatch vs manifest_v1.models[].metrics must fail
    def _legacy_mismatch(d: dict) -> None:
        leg, _ = _find_model(d, "sakhiya-laya-bi")
        leg["english_wer"] = 0.04

    tmp = _make_temp_docs(_legacy_mismatch)
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-laya-bi" in e and "legacy tiers[].english_wer" in e for e in errs), (
            f"Expected legacy english_wer mismatch to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 10. Bilingual ONNX-only multipart tier missing closed_loop_wer or english_wer must fail
    def _bilingual_onnx_multipart_missing_wer(d: dict) -> None:
        leg, mod = _find_model(d, "sakhiya-laya-bi")
        mod["artifacts"]["gguf_file"] = None
        leg.pop("gguf_file", None)
        leg.pop("closed_loop_wer", None)
        mod["metrics"].pop("closed_loop_wer", None)

    tmp = _make_temp_docs(_bilingual_onnx_multipart_missing_wer)
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-laya-bi" in e and "closed_loop_wer" in e for e in errs), (
            f"Expected missing closed_loop_wer on bilingual ONNX multipart tier to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 11. WER and CER values above explicit ceilings must fail with model ID, metric, and threshold
    ceiling_cases = (
        ("sakhiya-laya-en", "english_wer", 0.12),
        ("sakhiya-laya-bi", "english_wer", 0.12),
        ("sakhiya-laya-bi", "closed_loop_wer", 0.25),
        ("sakhiya-laya-bi", "closed_loop_cer", 0.08),
        ("sakhiya-2-lite-bi", "english_wer", 0.15),
        ("sakhiya-2-lite-bi", "closed_loop_wer", 0.28),
        ("sakhiya-2-lite-bi", "closed_loop_cer", 0.09),
        ("sakhiya-laya", "closed_loop_wer", 0.20),
        ("sakhiya-laya", "closed_loop_cer", 0.06),
    )
    for model_id, metric_key, bad_val in ceiling_cases:
        def _breach(d: dict, mid: str = model_id, k: str = metric_key, v: float = bad_val) -> None:
            leg, mod = _find_model(d, mid)
            leg[k] = v
            mod["metrics"][k] = v

        tmp = _make_temp_docs(_breach)
        try:
            errs = verify(tmp / "docs")
            assert any(model_id in e and metric_key in e and "exceeds ceiling" in e for e in errs), (
                f"Expected {model_id} {metric_key}={bad_val} to breach ceiling, got: {errs}"
            )
        finally:
            shutil.rmtree(tmp)

    # 12. GGUF DSP KV mismatch against config.json must fail
    tmp = Path(tempfile.mkdtemp(prefix="sakhiya_manifest_dsp_test_"))
    try:
        docs = tmp / "docs"
        docs.mkdir()
        for name in ("sakhiya.js", "sakhiya-worker.js", "index.html", "integrate.html", "tiers.json"):
            shutil.copy2(DOCS_DIR / name, docs / name)
        models_dir = docs / "models"
        models_dir.mkdir()
        for child in (DOCS_DIR / "models").iterdir():
            if child.name == "sakhiya-laya":
                dst = models_dir / child.name
                dst.mkdir()
                for f in child.iterdir():
                    if f.name == "config.json":
                        cfg = json.loads(f.read_text(encoding="utf-8"))
                        cfg["noise_scale"] = round(float(cfg.get("noise_scale", 1.0)) + 0.05, 4)
                        (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
                    else:
                        (dst / f.name).symlink_to(f)
            else:
                (models_dir / child.name).symlink_to(child)
        errs = verify(docs)
        assert any("sakhiya-laya" in e and "laya.noise_scale" in e for e in errs), (
            f"Expected GGUF DSP mismatch to fail, got: {errs}"
        )

        # Float32 rounding within 1e-5 tolerance must still pass
        cfg_path = models_dir / "sakhiya-laya" / "config.json"
        orig_cfg = json.loads((DOCS_DIR / "models" / "sakhiya-laya" / "config.json").read_text(encoding="utf-8"))
        orig_cfg["noise_scale"] = float(orig_cfg["noise_scale"]) + 1e-6
        cfg_path.write_text(json.dumps(orig_cfg, indent=2), encoding="utf-8")
        errs = verify(docs)
        assert not errs, f"Expected GGUF DSP delta within 1e-5 tolerance to pass, got: {errs}"
    finally:
        shutil.rmtree(tmp)

    print("PASS: verify_tiers_manifest.py fail-closed accuracy and GGUF DSP gate tests succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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

from manifest_v1 import REQUIRED_GATE_NAMES, validate_manifest  # noqa: E402
from verify_bilingual_gate_report import verify_docs_bilingual_reports, verify_gate_report_data  # noqa: E402
from verify_tiers_manifest import verify  # noqa: E402


def _passing_gate_report(wer: float = 0.032) -> dict:
    return {
        "mode": "release",
        "passed": True,
        "gates": {
            "gate1_isolated_en_500_and_watchlist": {
                "status": "PASS",
                "details": {
                    "n_words": 500,
                    "wer": wer,
                    "silent_count": 0,
                    "clipped_count": 0,
                    "watchlist_passed": 19,
                    "watchlist_total": 19,
                },
                "errors": [],
            },
            "gate2_en_letters_26": {"status": "PASS", "details": {}, "errors": []},
            "gate3_ne_letters_digits_symbols": {"status": "PASS", "details": {}, "errors": []},
            "gate4_full_sentence_ab_and_listen": {"status": "PASS", "details": {}, "errors": []},
            "gate5_onnx_gguf_nvda_parity": {"status": "PASS", "details": {}, "errors": []},
        },
    }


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

    # 8. Schema rejects unknown keys in release_gates and release_gates.gates
    doc_schema = json.loads((DOCS_DIR / "tiers.json").read_text(encoding="utf-8"))
    _, bi_mod = _find_model(doc_schema, "sakhiya-laya-bi")
    bi_mod["release_gates"]["unexpected_key"] = 123
    errs = validate_manifest(doc_schema)
    assert any("release_gates has unexpected keys" in e for e in errs), (
        f"Expected unknown release_gates key to fail schema validation, got: {errs}"
    )

    doc_schema2 = json.loads((DOCS_DIR / "tiers.json").read_text(encoding="utf-8"))
    _, bi_mod2 = _find_model(doc_schema2, "sakhiya-laya-bi")
    bi_mod2["release_gates"]["gates"]["gate6_extra"] = "PASS"
    errs = validate_manifest(doc_schema2)
    assert any("release_gates.gates has unexpected keys" in e for e in errs), (
        f"Expected unknown gate key to fail schema validation, got: {errs}"
    )

    doc_schema3 = json.loads((DOCS_DIR / "tiers.json").read_text(encoding="utf-8"))
    _, bi_mod3 = _find_model(doc_schema3, "sakhiya-laya-bi")
    bi_mod3["release_gates"]["passed"] = True  # gates 1-4 are FAIL
    errs = validate_manifest(doc_schema3)
    assert any("passed is true but not all five gates are PASS" in e for e in errs), (
        f"Expected passed=true with failing gates to fail schema validation, got: {errs}"
    )

    # 9. Ready bilingual tier omitting english_wer must fail
    def _omit_bi_en_wer(d: dict) -> None:
        leg, mod = _find_model(d, "sakhiya-laya-bi")
        leg.pop("english_wer", None)
        mod["metrics"].pop("english_wer", None)

    tmp = _make_temp_docs(_omit_bi_en_wer)
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-laya-bi" in e and "english_wer" in e for e in errs), (
            f"Expected missing english_wer on sakhiya-laya-bi to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 10. Ready bilingual tier with null english_wer must fail (both 5MB and 1MB)
    for bi_id in ("sakhiya-laya-bi", "sakhiya-2-lite-bi"):
        def _null_bi_en_wer(d: dict, mid: str = bi_id) -> None:
            leg, mod = _find_model(d, mid)
            leg["english_wer"] = None
            mod["metrics"]["english_wer"] = None

        tmp = _make_temp_docs(_null_bi_en_wer)
        try:
            errs = verify(tmp / "docs")
            assert any(bi_id in e and "english_wer" in e for e in errs), (
                f"Expected null english_wer on {bi_id} to fail, got: {errs}"
            )
        finally:
            shutil.rmtree(tmp)

    # 11. Ready bilingual tier exceeding 5.0% Gate 1 ceiling or regressing above baseline must fail
    def _exceed_ceiling(d: dict) -> None:
        leg, mod = _find_model(d, "sakhiya-laya-bi")
        leg["english_wer"] = 0.064
        mod["metrics"]["english_wer"] = 0.064

    tmp = _make_temp_docs(_exceed_ceiling)
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-laya-bi" in e and "5.0% ceiling" in e for e in errs), (
            f"Expected english_wer >= 0.05 to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    def _regress_baseline(d: dict) -> None:
        leg, mod = _find_model(d, "sakhiya-laya-bi")
        leg["english_wer"] = 0.049
        mod["metrics"]["english_wer"] = 0.049

    tmp = _make_temp_docs(_regress_baseline)
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-laya-bi" in e and "regressed above baseline" in e for e in errs), (
            f"Expected english_wer regression above baseline to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 12. Ready bilingual tier omitting release_gates provenance must fail
    tmp = _make_temp_docs(lambda d: _find_model(d, "sakhiya-laya-bi")[1].pop("release_gates", None))
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-laya-bi" in e and "release_gates" in e for e in errs), (
            f"Expected missing release_gates on sakhiya-laya-bi to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 13. Non-grandfathered bilingual checkpoint with failed gate status must fail
    def _new_ckpt_failed_gate(d: dict) -> None:
        _, mod = _find_model(d, "sakhiya-laya-bi")
        mod["release_gates"]["checkpoint"] = "laya7_bi@step12000"
        mod["release_gates"]["evaluated_at"] = "2026-12-27"
        mod["release_gates"]["passed"] = False
        mod["release_gates"]["gates"]["gate1_isolated_en_500_and_watchlist"] = "FAIL"

    tmp = _make_temp_docs(_new_ckpt_failed_gate)
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-laya-bi" in e and "release_gates.passed=true" in e for e in errs), (
            f"Expected failed gate on new bilingual checkpoint to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 14. Non-grandfathered bilingual checkpoint with all 5 gates PASS and valid report_path passes
    def _new_ckpt_all_pass(d: dict) -> None:
        _, mod = _find_model(d, "sakhiya-laya-bi")
        mod["release_gates"] = {
            "checkpoint": "laya7_bi@step12000",
            "model_rev": "04410fc9b083fd2e",
            "evaluated_at": "2026-12-27",
            "passed": True,
            "report_path": "eval/reports/laya7_bi_gates.json",
            "gates": {g: "PASS" for g in REQUIRED_GATE_NAMES},
        }

    tmp = _make_temp_docs(_new_ckpt_all_pass)
    try:
        rep_path = tmp / "eval" / "reports" / "laya7_bi_gates.json"
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(_passing_gate_report(0.032), indent=2), encoding="utf-8")
        errs = verify(tmp / "docs")
        assert not errs, f"Expected all-pass bilingual checkpoint with valid report to pass, got: {errs}"

        # Corrupting the report to failing WER must fail closed
        rep_path.write_text(json.dumps(_passing_gate_report(0.064), indent=2), encoding="utf-8")
        errs = verify(tmp / "docs")
        assert any("gate1 details.wer" in e for e in errs), (
            f"Expected gate report with wer >= 0.05 to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 15. Unready bilingual tier (ready=False) is exempt from english_wer, closed_loop_*, and release_gates
    def _mark_bi_unready(d: dict) -> None:
        leg, mod = _find_model(d, "sakhiya-2-lite-bi")
        leg["ready"] = False
        leg["english_wer"] = None
        mod["ready"] = False
        mod["metrics"]["english_wer"] = None
        mod["metrics"]["closed_loop_wer"] = None
        mod["metrics"]["closed_loop_cer"] = None
        mod.pop("release_gates", None)

    tmp = _make_temp_docs(_mark_bi_unready)
    try:
        errs = verify(tmp / "docs")
        assert not errs, f"Expected ready=False ne-en tier with null metrics to pass, got: {errs}"
    finally:
        shutil.rmtree(tmp)

    # 16. Non-GGUF multipart bilingual tier must not be exempted from english_wer / closed_loop_*
    def _multipart_bi_no_gguf(d: dict) -> None:
        leg, mod = _find_model(d, "sakhiya-2-lite-bi")
        mod["artifacts"]["gguf_file"] = None
        leg.pop("gguf_file", None)
        leg.pop("english_wer", None)
        mod["metrics"]["english_wer"] = None
        mod["metrics"]["closed_loop_wer"] = None

    tmp = _make_temp_docs(_multipart_bi_no_gguf)
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-2-lite-bi" in e and "english_wer" in e for e in errs), (
            f"Expected non-GGUF multipart ne-en tier missing english_wer to fail, got: {errs}"
        )
        assert any("sakhiya-2-lite-bi" in e and "closed_loop_wer" in e for e in errs), (
            f"Expected non-GGUF multipart ne-en tier missing closed_loop_wer to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 17. verify_bilingual_gate_report fails closed when bilingual checkpoint files change without passing report
    assert not verify_gate_report_data(_passing_gate_report(0.03))
    assert verify_gate_report_data({**_passing_gate_report(0.03), "mode": "smoke"})
    errs = verify_docs_bilingual_reports(
        DOCS_DIR,
        changed_files=["docs/models/sakhiya-laya-bi/model.q8_0.gguf"],
    )
    assert any("sakhiya-laya-bi" in e and "report_path" in e for e in errs), (
        f"Expected bilingual model diff without committed passing report to fail closed, got: {errs}"
    )

    # 18. Split packaging: claiming 58.7 KB 'incl frontend' on sakhiya-2-femto must fail (> 1% over budget)
    def _femto_fake_incl_frontend_field(d: dict) -> None:
        _, mod = _find_model(d, "sakhiya-2-femto")
        mod["size"]["claimed_incl_frontend_bytes"] = 58700

    tmp = _make_temp_docs(_femto_fake_incl_frontend_field)
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-2-femto" in e and "> 1.0% CI limit" in e for e in errs), (
            f"Expected 58.7 KB claimed_incl_frontend_bytes to fail 1% CI gate, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    def _femto_fake_incl_frontend_desc(d: dict) -> None:
        leg, mod = _find_model(d, "sakhiya-2-femto")
        new_desc = "The smallest Nepali voice we ship (58.7 KB incl frontend)."
        leg["desc"] = new_desc
        mod["desc"] = new_desc

    tmp = _make_temp_docs(_femto_fake_incl_frontend_desc)
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-2-femto" in e and "desc 'incl frontend' claim" in e and "> 1.0% CI limit" in e for e in errs), (
            f"Expected desc '58.7 KB incl frontend' claim to fail 1% CI gate, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    # 19. Split packaging: honest claimed_incl_frontend_bytes within 1% passes
    def _femto_honest_budget(d: dict) -> None:
        _, mod = _find_model(d, "sakhiya-2-femto")
        actual = mod["size"]["cold_start_web_gz_bytes"]
        mod["size"]["claimed_incl_frontend_bytes"] = actual

    tmp = _make_temp_docs(_femto_honest_budget)
    try:
        errs = verify(tmp / "docs")
        assert not errs, f"Expected honest claimed_incl_frontend_bytes == actual to pass, got: {errs}"
    finally:
        shutil.rmtree(tmp)

    # 20. Split packaging: corrupted cold_start_web_gz_bytes or missing frontend_bytes must fail
    def _corrupt_cold_start(d: dict) -> None:
        leg, mod = _find_model(d, "sakhiya-2-femto")
        mod["size"]["cold_start_web_gz_bytes"] = 58700
        leg["cold_start_web_gz_bytes"] = 58700

    tmp = _make_temp_docs(_corrupt_cold_start)
    try:
        errs = verify(tmp / "docs")
        assert any("sakhiya-2-femto" in e and "cold_start_web_gz_bytes" in e for e in errs), (
            f"Expected mismatched cold_start_web_gz_bytes to fail, got: {errs}"
        )
    finally:
        shutil.rmtree(tmp)

    print("PASS: verify_tiers_manifest.py fail-closed accuracy, bilingual WER, split packaging, and GGUF DSP gate tests succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

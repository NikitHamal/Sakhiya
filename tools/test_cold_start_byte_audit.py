#!/usr/bin/env python3
"""Regression tests for tools/cold_start_byte_audit.py."""
from __future__ import annotations

import math
import socket
import struct
import sys
import tempfile
import urllib.request
import wave
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import cold_start_byte_audit as audit  # noqa: E402


def _write_wav(path: Path, samples: list[float], sr: int = 24000) -> None:
    ints = [max(-32767, min(32767, int(round(s * 32767.0)))) for s in samples]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(ints)}h", *ints))


def main() -> int:
    # 1. Offline guard must block Python socket and urllib calls immediately
    audit.install_offline_guard()
    blocked_socket = False
    try:
        socket.socket()
    except audit.OfflineNetworkBlockedError:
        blocked_socket = True
    assert blocked_socket, "Expected socket.socket() to be blocked by offline guard"

    blocked_url = False
    try:
        urllib.request.urlopen("https://example.com")
    except audit.OfflineNetworkBlockedError:
        blocked_url = True
    assert blocked_url, "Expected urllib.request.urlopen() to be blocked by offline guard"

    # 2. Uncompiled .c source size must be refused as a substitute for stripped binary + .text/.bss
    c_errs = audit.validate_no_c_source_substitution(audit.NVDA_ENGINE_DIR / "vocoder.c")
    assert c_errs and "Refused uncompiled source file" in c_errs[0], f"Expected .c rejection, got {c_errs}"

    # 3. Full CI-mode cold-start audit passes cleanly offline
    ci_report = audit.run_audit(mode="ci", tier_id="sakhiya-2-femto")
    assert ci_report["passed"], f"Expected CI-mode cold-start audit to pass, got errors: {ci_report['errors']}"
    assert ci_report["offline_network_blocked"] is True
    assert ci_report["elapsed_s"] < 900.0, f"Audit exceeded 15-minute ceiling: {ci_report['elapsed_s']}s"

    ba = ci_report["byte_audit"]
    assert ba["model_weights_bytes"] == 55200, f"Unexpected femto weight bytes: {ba['model_weights_bytes']}"
    os_sec = ba["synth_runtime"]["vocoder_Os"]
    o3_sec = ba["synth_runtime"]["vocoder_O3"]
    assert os_sec["text_bytes"] > 0 and os_sec["rodata_bytes"] > 0 and os_sec["bss_bytes"] >= 65536
    assert o3_sec["text_bytes"] > os_sec["text_bytes"], (
        f"Expected gcc -O3 .text ({o3_sec['text_bytes']}) > gcc -Os .text ({os_sec['text_bytes']})"
    )
    assert ba["synth_runtime"]["nvda_stripped_so_bytes"] > 100_000
    assert ba["frontend"]["web"]["hi"] is None, "Hindi web frontend should be explicitly null (unshipped)"
    assert ba["frontend"]["nvda"]["hi"] is None, "Hindi NVDA frontend should be explicitly null (unshipped)"

    # 4. 1% 'incl frontend' budget gate: 58.7 KB femto claim fails; honest budget passes
    with tempfile.TemporaryDirectory(prefix="sakhiya_budget_test_") as tmp:
        w = Path(tmp)
        fail_58k = audit.audit_cold_start_bytes(w, tier_id="sakhiya-2-femto", budget_bytes=58700)
        assert not fail_58k["passed"] and any("> 1.0% CI limit" in e for e in fail_58k["errors"]), (
            f"Expected 58.7 KB budget to fail 1% CI gate, got: {fail_58k['errors']}"
        )
        actual = fail_58k["totals"]["cold_start_web_ne_only_gz_bytes"]
        pass_exact = audit.audit_cold_start_bytes(w, tier_id="sakhiya-2-femto", budget_bytes=actual)
        assert pass_exact["passed"], f"Expected exact budget {actual} B to pass, got: {pass_exact['errors']}"
        fail_2pct = audit.audit_cold_start_bytes(w, tier_id="sakhiya-2-femto", budget_bytes=int(actual / 1.02))
        assert not fail_2pct["passed"], "Expected 2% overrun to fail 1% CI gate"

    # 5. 200-word G2P falsification:
    #    - Lexicon-less English G2P must fail (>15% error on 100 irregular words)
    #    - Trilingual Hindi schwa requirement must fail on shipped ne-only G2P (<95% accuracy)
    g2p_no_lex = audit.run_g2p_falsification(require_hi=False, use_en_lexicon=False)
    assert not g2p_no_lex["english_irregular"]["passed"], (
        f"Expected lexicon-less English G2P to fail 15% gate, got error_rate={g2p_no_lex['english_irregular']['error_rate']}"
    )
    g2p_tri = audit.run_g2p_falsification(require_hi=True, use_en_lexicon=True)
    assert not g2p_tri["passed"] and any("Nepali+Hindi" in e for e in g2p_tri["errors"]), (
        f"Expected trilingual Hindi schwa gate to fail without Hindi rules, got: {g2p_tri['errors']}"
    )

    # 6. Audio forensics: candidate WAV with injected clicks fails; air-stripped pure sine fails
    with tempfile.TemporaryDirectory(prefix="sakhiya_audio_test_") as tmp:
        w = Path(tmp)
        click_dir = w / "click_cand"
        click_dir.mkdir()
        # Broad-band signal with an injected 0.8-amplitude sample click
        sig = [0.15 * math.sin(2.0 * math.pi * 220.0 * i / 24000.0) + 0.05 * math.sin(2.0 * math.pi * 9500.0 * i / 24000.0) for i in range(12000)]
        sig[5000] = 0.85
        sig[5001] = -0.85
        _write_wav(click_dir / "clicky.wav", sig)
        click_res = audit.run_vocoder_audio_forensics(w / "work1", candidate_wav_dir=click_dir)
        assert not click_res["passed"] and any("more sample clicks" in e for e in click_res["errors"]), (
            f"Expected clicky candidate WAV to fail audio forensics, got: {click_res['errors']}"
        )

        dull_dir = w / "dull_cand"
        dull_dir.mkdir()
        # Pure 300 Hz sine wave with zero 8-12 kHz air energy
        dull = [0.25 * math.sin(2.0 * math.pi * 300.0 * i / 24000.0) for i in range(12000)]
        _write_wav(dull_dir / "dull.wav", dull)
        dull_res = audit.run_vocoder_audio_forensics(w / "work2", candidate_wav_dir=dull_dir)
        assert not dull_res["passed"] and any("lost 8-12 kHz air" in e for e in dull_res["errors"]), (
            f"Expected air-stripped candidate WAV to fail audio forensics, got: {dull_res['errors']}"
        )

    print("PASS: cold_start_byte_audit.py offline, byte-budget, G2P-200, and audio forensics tests succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

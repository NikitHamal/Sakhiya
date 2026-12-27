"""Regression and contract tests for the NVDA short-word and interrupt release gate.

Run on Linux with:
    SAKHIYA_LIB=nvda/build/libsakhiya.so python3 nvda/tests/test_short_word_interrupt_gate.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NVDA_ROOT = HERE.parent
os.environ.setdefault("SAKHIYA_LIB", str(NVDA_ROOT / "build" / "libsakhiya.so"))

sys.path.insert(0, str(HERE))
import short_word_interrupt_gate as gate  # noqa: E402

bad = 0


def check(name: str, ok: bool, note: object = "") -> None:
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, note)
    sys.stdout.flush()


def test_prompt_suite_contract() -> None:
    suite = gate.load_prompt_suite(gate.DEFAULT_PROMPTS_PATH)
    items = suite["items"]
    check("prompt suite has exactly 200 items", len(items) == 200, len(items))
    counts: dict[str, int] = {}
    for it in items:
        counts[it["category"]] = counts.get(it["category"], 0) + 1
    check("prompt suite has 50 items per category", counts == gate.REQUIRED_CATEGORY_COUNTS, counts)
    ids = [it["id"] for it in items]
    check("prompt suite ids are unique", len(ids) == len(set(ids)), len(set(ids)))

    audit_ids = {p["id"] for p in suite["audit_baseline_prompts"]}
    check(
        "audit baseline prompts match 2026-12-04_AUDIT.md",
        audit_ids == {"b01_word", "b16_short", "b18_question"},
        sorted(audit_ids),
    )


def test_speaker_raw_model_and_cache_disable() -> None:
    fake_nvda, _, sk_speaker, _ = gate._install_nvda_imports()

    # Record exact arguments passed to voice.start() under raw_model=True, keep_bytes=0
    done = threading.Event()
    player = gate._InterruptProbePlayer(speed=1e6)
    sp = sk_speaker.Speaker(
        player,
        on_index=lambda _i: None,
        on_done=done.set,
        on_error=done.set,
        voice="bilingual",
        keep_bytes=0,
        raw_model=True,
    )
    recorded_calls: list[dict[str, object]] = []
    try:
        voice_obj = sp._voice("bilingual")
        orig_start = voice_obj.start

        def spy_start(phones, stress, speed, squeeze_from, pitch, expression, gain, opening=0, before=(), after=(), least=0, max_lead=1, max_trail=3):
            recorded_calls.append({
                "phones": list(phones),
                "speed": speed,
                "squeeze_from": squeeze_from,
                "opening": opening,
                "before": before,
                "after": after,
                "least": least,
            })
            return orig_start(phones, stress, speed, squeeze_from, pitch, expression, gain, opening, before, after, least, max_lead, max_trail)

        voice_obj.start = spy_start

        for kind, txt, fallback, speed in (
            ("text", "Settings", "en", 2.5),
            ("text", "पानी", "ne", 1.5),
            ("characters", "a", "en", 2.5),
            ("characters", "क", "ne", 1.0),
            # Repeat "Settings" to verify LRU cache stays disabled (KEEP_BYTES = 0)
            ("text", "Settings", "en", 2.5),
        ):
            done.clear()
            player.reset(speed=1e6)
            how = sk_speaker.Settings("bilingual", True, fallback, speed, 1.0, 1.0, 1.0)
            sp.speak([(kind, [txt], how)])
            assert done.wait(20.0), f"timeout on {txt}"

        check("raw_model made all 5 uncached voice.start() calls", len(recorded_calls) == 5, len(recorded_calls))
        check("LRU cache remains empty with keep_bytes=0", len(sp._kept) == 0 and sp._kept_bytes == 0, (len(sp._kept), sp._kept_bytes))
        check(
            "raw_model bypasses SHORT/SHORT_NE/LETTER speed slowdowns",
            [c["speed"] for c in recorded_calls] == [2.5, 1.5, 2.5, 1.0, 2.5],
            [c["speed"] for c in recorded_calls],
        )
        check(
            "raw_model bypasses SQUEEZE_FROM (0.0), carriers, opening, and LETTER_LEAST",
            all(
                c["squeeze_from"] == 0.0 and c["opening"] == 0 and c["before"] == () and c["after"] == () and c["least"] == 0
                for c in recorded_calls
            ),
            recorded_calls[0],
        )
    finally:
        sp.close()


def test_signal_detectors_and_gate_thresholds() -> None:
    sr = gate.SAMPLE_RATE
    t = np.arange(int(0.25 * sr), dtype=np.float64) / sr
    tone = 0.4 * np.sin(2.0 * np.pi * 240.0 * t)
    s0 = int(0.020 * sr)
    s2 = int(0.180 * sr)
    s3 = int(0.210 * sr)

    # Clean 4 ms onset ramp + clean 30 ms fade-out
    clean = np.zeros_like(t)
    r_ok = int(0.004 * sr)
    clean[s0:s0 + r_ok] = tone[s0:s0 + r_ok] * np.linspace(0.0, 1.0, r_ok)
    clean[s0 + r_ok:s2] = tone[s0 + r_ok:s2]
    clean[s2:s3] = tone[s2:s3] * np.linspace(1.0, 0.0, s3 - s2)
    res_ok = gate.analyze_stop_clipping(clean, sr=sr)
    check("clean 4 ms onset passes stop clipping check", not res_ok["stop_clipped"], res_ok)

    # Slow 24 ms onset ramp (> 15 ms -> must fail)
    slow = np.zeros_like(t)
    r_slow = int(0.024 * sr)
    slow[s0:s0 + r_slow] = tone[s0:s0 + r_slow] * np.linspace(0.0, 1.0, r_slow)
    slow[s0 + r_slow:s2] = tone[s0 + r_slow:s2]
    slow[s2:s3] = tone[s2:s3] * np.linspace(1.0, 0.0, s3 - s2)
    res_slow = gate.analyze_stop_clipping(slow, sr=sr)
    check(">15 ms onset ramp flagged as clipped stop", res_slow["slow_onset_ramp"] and res_slow["onset_clipped"], res_slow)

    # Abrupt offset truncation -> must flag offset_clipped
    trunc = clean[:s2].copy()
    res_trunc = gate.analyze_stop_clipping(trunc, sr=sr)
    check("abrupt offset truncation flagged", res_trunc["offset_clipped"], res_trunc)

    # Click spike detector
    clicky = clean.copy()
    clicky[s0 + r_ok + 500] += 0.6
    check("click spike detector catches jump > 0.35", gate.detect_click_spikes(clicky) >= 1, gate.detect_click_spikes(clicky))

    # Duration spread calculation
    spread = gate.compute_duration_spread([0.57, 1.39])
    check("duration spread reproduces 2.44x ratio", abs(spread["spread_ratio"] - 2.439) < 0.01, spread)

    # Gate pass/fail thresholds
    passing = {
        "harness_config": {"raw_model": True, "keep_bytes": 0, "cache_entries_after_run": 0, "cpu_threads": 1},
        "asr": {"available": True, "by_rate": {"1.0x": {"wer": 0.11}, "1.5x": {"wer": 0.14}, "2.5x": {"wer": 0.22}}},
        "stop_clipping": {"clipped_stops_1_0x": 0, "total_clipped_stops": 0},
        "latency": {"ttfa_median_ms": 12.0, "ttfa_p95_ms": 20.0, "ttfa_max_ms": 28.0},
        "cancel_interrupt": {"median_cancel_latency_ms": 0.2, "max_cancel_latency_ms": 1.5, "post_cancel_frames": 0, "cancel_click_spikes": 0},
        "audio_clicks": {"total_click_spikes": 0},
    }
    check("gate passes when all thresholds met", gate.evaluate_gate(passing, smoke=False)["passed"] is True)

    for label, mutate in (
        ("WER > 12% at 1.0x fails", lambda m: m["asr"]["by_rate"]["1.0x"].update({"wer": 0.121})),
        ("TTFA > 35 ms fails", lambda m: m["latency"].update({"ttfa_p95_ms": 35.1})),
        ("cancel >= 30 ms fails", lambda m: m["cancel_interrupt"].update({"max_cancel_latency_ms": 30.0})),
        ("audio clicks > 0 fails", lambda m: m["audio_clicks"].update({"total_click_spikes": 1})),
        ("clipped stops > 0 fails", lambda m: m["stop_clipping"].update({"clipped_stops_1_0x": 1})),
        ("missing ASR fails closed in release mode", lambda m: m["asr"].update({"available": False})),
    ):
        cand = json.loads(json.dumps(passing))
        mutate(cand)
        res = gate.evaluate_gate(cand, smoke=False)
        check(label, res["passed"] is False, res["failures"])


def test_cli_self_test_and_live_json_report() -> None:
    script = str(HERE / "short_word_interrupt_gate.py")
    p_self = subprocess.run([sys.executable, script, "--self-test"], capture_output=True, text=True)
    check("CLI --self-test exits 0", p_self.returncode == 0, p_self.stdout.strip() or p_self.stderr.strip())

    with tempfile.TemporaryDirectory() as td:
        rep_path = Path(td) / "report.json"
        # Run live 1-core release mode without ASR on a 12-item slice: must fail closed and write JSON report
        p_rel = subprocess.run(
            [sys.executable, script, "--voice", "bilingual", "--item-limit", "12", "--cancel-trials", "3", "--audit-baseline", "--report", str(rep_path)],
            capture_output=True,
            text=True,
        )
        check("CLI release mode without ASR fails closed (non-zero)", p_rel.returncode != 0, p_rel.returncode)
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        m = rep["metrics"]
        check("JSON report records 1 CPU core and keep_bytes=0", m["harness_config"]["cpu_threads"] == 1 and m["harness_config"]["keep_bytes"] == 0, m["harness_config"])
        check("JSON report records 1.0x/1.5x/2.5x rates", m["speech_rates"] == ["1.0x", "1.5x", "2.5x"], m["speech_rates"])
        check("JSON report records cold-start TTFA <= 35 ms on 1 core", m["latency"]["ttfa_p95_ms"] <= 35.0, m["latency"])
        check("JSON report records cancel() < 30 ms and 0 post-cancel frames", m["cancel_interrupt"]["max_cancel_latency_ms"] < 30.0 and m["cancel_interrupt"]["post_cancel_frames"] == 0, m["cancel_interrupt"])
        audit = m["duration_spread"]["audit_baseline"]
        check("JSON report includes audit baseline prompts", audit is not None and set(audit["prompts"].keys()) == {"b01_word", "b16_short", "b18_question"}, list((audit or {}).get("prompts", {}).keys()))


if __name__ == "__main__":
    test_prompt_suite_contract()
    test_speaker_raw_model_and_cache_disable()
    test_signal_detectors_and_gate_thresholds()
    test_cli_self_test_and_live_json_report()
    sys.exit(1 if bad else 0)

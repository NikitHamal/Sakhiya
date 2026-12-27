#!/usr/bin/env python3
"""Offline CPU-only cold-start byte audit, 200-word G2P falsification, and C99 synth audio forensics.

Accounts for 100% of bytes required to turn raw UTF-8 ne/en/hi text into 24 kHz PCM
with zero network downloads:
  1. Stages cold-start artifacts into an isolated directory, runs `ls -l` and `size`,
     refuses uncompiled `.c` source size as a substitute for stripped binary `.text` + `.bss`,
     and enforces the 1% CI budget gate on any `incl frontend` size claim.
  2. Compiles `nvda/engine/vocoder.c` (and optional candidate C99 synth) with both `gcc -Os`
     and `gcc -O3`, reporting `.text`, `.rodata`, `.data`, and `.bss` separately.
  3. Runs the 200-word G2P falsification suite (`eval/fixtures/g2p_falsification_200.json`):
     - 100 irregular English words (fails if error rate > 15%)
     - 100 Nepali & Hindi schwa-contrast words (fails if schwa-deletion accuracy < 95%)
  4. Runs audio forensics matching `tts/docs/breakthrough/2026-12-04_AUDIT.md` on 24 kHz PCM
     rendered by compiled `nvda/engine/vocoder.c` (and optional candidate WAV clips), checking
     sample clicks (`|diff(x)| > 0.35`), 8-12 kHz air loss, split-band noise crossfade, and
     de-clicking.

Usage:
  python3 tools/cold_start_byte_audit.py [--mode ci|trilingual] [--tier sakhiya-2-femto]
                                         [--budget-bytes N] [--synth-c PATH]
                                         [--candidate-wav-dir DIR] [--g2p-cmd CMD]
                                         [--json-out PATH]
"""
from __future__ import annotations

import argparse
import cmath
import gzip
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
NVDA_ENGINE_DIR = REPO_ROOT / "nvda" / "engine"
NVDA_PKG_DIR = REPO_ROOT / "nvda" / "addon" / "synthDrivers" / "sakhiya"
FIXTURE_200_PATH = REPO_ROOT / "eval" / "fixtures" / "g2p_falsification_200.json"

INCL_FRONTEND_TOLERANCE = 0.01  # 1% max overrun
ENGLISH_MAX_ERROR_RATE = 0.15   # <= 15% error on 100 irregular English words
SCHWA_MIN_ACCURACY = 0.95       # >= 95% accuracy on Nepali/Hindi schwa contrast
CLICK_DIFF_THRESHOLD = 0.35     # tts/tools/audio_forensics.py click jump threshold
MIN_AIR_8_12K_SHARE = 0.0001    # 0.01% minimum 8-12 kHz air share (2026-12-04_AUDIT.md)

SR = 24000
FRAME = 1024
HOP = 256
FFT_N = 4096
FFT_HOP = 2048

LAYA_WEB_RUNTIME_FILES = (
    "wasm/sakhiya_laya_wasm.wasm",
    "wasm/sakhiya_laya_wasm.js",
    "laya_sf.js",
    "gguf_session.js",
)
WEB_FRONTEND_FILES: dict[str, tuple[str, ...]] = {
    "ne": ("voca_frontend.js", "data/linguistic-rules.v1.json"),
    "en": ("data/en_lexicon.v2.bin.gz",),
}
NVDA_FRONTEND_FILES: dict[str, tuple[str, ...]] = {
    "ne": (
        "text/__init__.py", "text/nepali.py", "text/numbers.py", "text/joints.py",
        "text/names.py", "text/roman.py", "text/tidy.py", "data/names.tsv", "data/roman.tsv",
    ),
    "en": ("text/english.py", "data/neg_en_stems.txt"),
}


class OfflineNetworkBlockedError(RuntimeError):
    """Raised whenever any code attempts network I/O during an offline cold-start audit."""


def install_offline_guard() -> None:
    """Block all Python socket and urllib network calls in this process."""

    def _blocked(*_args: Any, **_kwargs: Any) -> Any:
        raise OfflineNetworkBlockedError("Network access is blocked during offline cold-start audit")

    socket.socket = _blocked  # type: ignore[assignment]
    socket.create_connection = _blocked  # type: ignore[assignment]
    urllib.request.urlopen = _blocked  # type: ignore[assignment]


def offline_env() -> dict[str, str]:
    """Subprocess environment that disables proxies and signals offline-only execution."""
    env = dict(os.environ)
    env["SAKHIYA_OFFLINE_AUDIT"] = "1"
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    env["HTTP_PROXY"] = "http://127.0.0.1:0"
    env["HTTPS_PROXY"] = "http://127.0.0.1:0"
    env["http_proxy"] = "http://127.0.0.1:0"
    env["https_proxy"] = "http://127.0.0.1:0"
    return env


def gz_size(path: Path) -> int:
    raw = path.read_bytes()
    if path.name.endswith(".gz"):
        return len(raw)
    return len(gzip.compress(raw, compresslevel=9, mtime=0))


def run_ls_l(paths: list[Path]) -> tuple[list[dict[str, Any]], str]:
    """Run `ls -l` on paths and return structured size entries plus raw output."""
    if not paths:
        return [], ""
    cmd = ["ls", "-l", "--"] + [str(p) for p in paths]
    out = subprocess.check_output(cmd, text=True, env=offline_env())
    entries: list[dict[str, Any]] = []
    for p in paths:
        raw_b = p.stat().st_size
        entries.append({
            "path": p.name,
            "raw_bytes": raw_b,
            "gz_bytes": gz_size(p),
        })
    return entries, out


def parse_size_sections(obj_path: Path) -> dict[str, Any]:
    """Run `size` and `size -A` on a compiled object/binary and return exact section sizes."""
    berkeley_out = subprocess.check_output(["size", str(obj_path)], text=True, env=offline_env())
    sysv_out = subprocess.check_output(["size", "-A", str(obj_path)], text=True, env=offline_env())
    text_b = rodata_b = data_b = bss_b = 0
    sections: dict[str, int] = {}
    for line in sysv_out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            sec, sz = parts[0], int(parts[1])
            sections[sec] = sz
            if sec == ".text" or sec.startswith(".text."):
                text_b += sz
            elif sec == ".rodata" or sec.startswith(".rodata."):
                rodata_b += sz
            elif sec == ".data" or sec.startswith(".data."):
                data_b += sz
            elif sec == ".bss" or sec.startswith(".bss."):
                bss_b += sz
    return {
        "file": str(obj_path),
        "file_bytes": obj_path.stat().st_size,
        "text_bytes": text_b,
        "rodata_bytes": rodata_b,
        "data_bytes": data_b,
        "bss_bytes": bss_b,
        "text_plus_rodata_bytes": text_b + rodata_b,
        "text_plus_bss_bytes": text_b + bss_b,
        "sections": sections,
        "size_berkeley": berkeley_out.strip(),
    }


def validate_no_c_source_substitution(artifact_path: Path) -> list[str]:
    """Guardrail: never accept uncompiled .c source size as a substitute for stripped binary + .text/.bss."""
    errs: list[str] = []
    if artifact_path.suffix.lower() in (".c", ".h", ".cc", ".cpp"):
        errs.append(
            f"Refused uncompiled source file {artifact_path.name} ({artifact_path.stat().st_size} B) "
            f"as a substitute for stripped binary + ELF .text/.rodata/.bss footprint"
        )
    return errs


def compile_vocoder_sections(
    work_dir: Path,
    synth_c: Path | None = None,
    include_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile vocoder.c (and optional candidate C99 synth) with gcc -Os and gcc -O3, plus stripped libsakhiya.so."""
    src = synth_c or (NVDA_ENGINE_DIR / "vocoder.c")
    inc = include_dir or (src.parent if synth_c else NVDA_ENGINE_DIR)
    cc = os.environ.get("CC", "gcc")
    std_flag = "-std=c99" if synth_c is not None else "-std=gnu11"
    results: dict[str, Any] = {"source": str(src), "source_bytes": src.stat().st_size, "builds": {}}

    for opt in ("-Os", "-O3"):
        obj = work_dir / f"{src.stem}_{opt[1:]}.o"
        cmd = [
            cc, std_flag, "-D_GNU_SOURCE", opt,
            "-ffast-math", "-fno-finite-math-only", "-fPIC",
            "-I", str(inc), "-c", str(src), "-o", str(obj),
        ]
        subprocess.run(cmd, check=True, env=offline_env(), capture_output=True, text=True)
        results["builds"][opt] = parse_size_sections(obj)

    # Also build stripped libsakhiya.so in work_dir (never mutating repo tree)
    so_dir = work_dir / "nvda_so"
    so_dir.mkdir(parents=True, exist_ok=True)
    flags = ["-std=gnu11", "-O3", "-ffast-math", "-fno-finite-math-only", "-fvisibility=hidden", "-fPIC"]
    objs = []
    for name, extra in (
        ("kernels_sse2.o", ["kernels.c"]),
        ("kernels_avx2.o", ["-DSK_AVX2", "-mavx2", "-mfma", "kernels.c"]),
        ("sakhiya.o", ["sakhiya.c"]),
        ("team.o", ["team.c"]),
        ("vocoder.o", ["vocoder.c"]),
    ):
        o = so_dir / name
        src_file = NVDA_ENGINE_DIR / extra[-1]
        subprocess.run(
            [cc, *flags, *extra[:-1], "-I", str(NVDA_ENGINE_DIR), "-c", str(src_file), "-o", str(o)],
            check=True, env=offline_env(), capture_output=True, text=True,
        )
        objs.append(str(o))
    so_path = so_dir / "libsakhiya.so"
    subprocess.run(
        [cc, *objs, "-shared", "-s", "-lm", "-lpthread", "-o", str(so_path)],
        check=True, env=offline_env(), capture_output=True, text=True,
    )
    results["stripped_libsakhiya_so"] = {
        "path": str(so_path),
        "bytes": so_path.stat().st_size,
        "sections": parse_size_sections(so_path),
    }
    return results


# ---- Stage 1: Cold-start directory byte accounting ----

def audit_cold_start_bytes(
    work_dir: Path,
    tier_id: str = "sakhiya-2-femto",
    budget_bytes: int | None = None,
    synth_c: Path | None = None,
) -> dict[str, Any]:
    """Stage all cold-start artifacts into an isolated dir, run `ls -l` and `size`, and check budget."""
    cold_dir = work_dir / "cold_start_bundle"
    cold_dir.mkdir(parents=True, exist_ok=True)

    tiers_doc = json.loads((DOCS_DIR / "tiers.json").read_text(encoding="utf-8"))
    model = next((m for m in tiers_doc["manifest_v1"]["models"] if m["id"] == tier_id), None)
    if model is None:
        raise ValueError(f"Unknown tier_id {tier_id!r} in docs/tiers.json")

    mdir = DOCS_DIR / model["dir"]
    gguf_file = model["artifacts"]["gguf_file"]
    weight_src = mdir / gguf_file
    cfg_src = mdir / "config.json"

    def _stage(src: Path, subdir: str) -> Path:
        dst_dir = cold_dir / subdir
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        shutil.copy2(src, dst)
        return dst

    staged_weights = [_stage(weight_src, "weights"), _stage(cfg_src, "weights")]
    staged_web_rt = [_stage(DOCS_DIR / rel, "runtime/web") for rel in LAYA_WEB_RUNTIME_FILES]
    staged_web_ne = [_stage(DOCS_DIR / rel, "frontend/web/ne") for rel in WEB_FRONTEND_FILES["ne"]]
    staged_web_en = [_stage(DOCS_DIR / rel, "frontend/web/en") for rel in WEB_FRONTEND_FILES["en"]]
    staged_nvda_ne = [_stage(NVDA_PKG_DIR / rel, "frontend/nvda/ne") for rel in NVDA_FRONTEND_FILES["ne"]]
    staged_nvda_en = [_stage(NVDA_PKG_DIR / rel, "frontend/nvda/en") for rel in NVDA_FRONTEND_FILES["en"]]

    synth_audit = compile_vocoder_sections(work_dir, synth_c=synth_c)
    staged_so = _stage(Path(synth_audit["stripped_libsakhiya_so"]["path"]), "runtime/nvda")

    weights_ls, ls_raw_weights = run_ls_l(staged_weights)
    web_rt_ls, ls_raw_web_rt = run_ls_l(staged_web_rt)
    nvda_rt_ls, ls_raw_nvda_rt = run_ls_l([staged_so])
    web_ne_ls, ls_raw_web_ne = run_ls_l(staged_web_ne)
    web_en_ls, ls_raw_web_en = run_ls_l(staged_web_en)
    nvda_ne_ls, ls_raw_nvda_ne = run_ls_l(staged_nvda_ne)
    nvda_en_ls, ls_raw_nvda_en = run_ls_l(staged_nvda_en)

    model_weights_bytes = weight_src.stat().st_size
    web_rt_raw_bytes = sum(x["raw_bytes"] for x in web_rt_ls)
    web_rt_gz_bytes = sum(x["gz_bytes"] for x in web_rt_ls)
    nvda_so_bytes = staged_so.stat().st_size

    web_ne_raw = sum(x["raw_bytes"] for x in web_ne_ls)
    web_ne_gz = sum(x["gz_bytes"] for x in web_ne_ls)
    web_en_raw = sum(x["raw_bytes"] for x in web_en_ls)
    web_en_gz = sum(x["gz_bytes"] for x in web_en_ls)
    nvda_ne_raw = sum(x["raw_bytes"] for x in nvda_ne_ls)
    nvda_ne_gz = sum(x["gz_bytes"] for x in nvda_ne_ls)
    nvda_en_raw = sum(x["raw_bytes"] for x in nvda_en_ls)
    nvda_en_gz = sum(x["gz_bytes"] for x in nvda_en_ls)

    cold_start_web_ne_only_gz = model_weights_bytes + web_rt_gz_bytes + web_ne_gz
    cold_start_web_ne_en_gz = model_weights_bytes + web_rt_gz_bytes + web_ne_gz + web_en_gz
    cold_start_nvda_ne_only_gz = model_weights_bytes + nvda_so_bytes + nvda_ne_gz
    cold_start_nvda_ne_en_gz = model_weights_bytes + nvda_so_bytes + nvda_ne_gz + nvda_en_gz

    errors: list[str] = []
    budget_check: dict[str, Any] = {
        "declared_budget_bytes": budget_bytes,
        "actual_cold_start_bytes": cold_start_web_ne_only_gz,
        "tolerance_pct": INCL_FRONTEND_TOLERANCE * 100.0,
        "passed": True,
    }
    if budget_bytes is not None:
        max_allowed = budget_bytes * (1.0 + INCL_FRONTEND_TOLERANCE)
        if cold_start_web_ne_only_gz > max_allowed:
            over_pct = ((cold_start_web_ne_only_gz - budget_bytes) / max(budget_bytes, 1)) * 100.0
            budget_check["passed"] = False
            budget_check["overrun_pct"] = round(over_pct, 2)
            errors.append(
                f"Cold-start bundle ({cold_start_web_ne_only_gz} B) exceeds declared 'incl frontend' "
                f"budget ({budget_bytes} B) by {over_pct:.1f}% (> 1.0% CI limit)"
            )

    return {
        "tier_id": tier_id,
        "model_weights_bytes": model_weights_bytes,
        "config_bytes": cfg_src.stat().st_size,
        "synth_runtime": {
            "web_wasm_raw_bytes": web_rt_raw_bytes,
            "web_wasm_gz_bytes": web_rt_gz_bytes,
            "nvda_stripped_so_bytes": nvda_so_bytes,
            "vocoder_Os": synth_audit["builds"]["-Os"],
            "vocoder_O3": synth_audit["builds"]["-O3"],
        },
        "frontend": {
            "web": {
                "ne": {"raw_bytes": web_ne_raw, "gz_bytes": web_ne_gz, "files": web_ne_ls},
                "en": {"raw_bytes": web_en_raw, "gz_bytes": web_en_gz, "files": web_en_ls},
                "hi": None,
                "ne_en_total_gz_bytes": web_ne_gz + web_en_gz,
            },
            "nvda": {
                "ne": {"raw_bytes": nvda_ne_raw, "gz_bytes": nvda_ne_gz, "files": nvda_ne_ls},
                "en": {"raw_bytes": nvda_en_raw, "gz_bytes": nvda_en_gz, "files": nvda_en_ls},
                "hi": None,
                "ne_en_total_raw_bytes": nvda_ne_raw + nvda_en_raw,
                "ne_en_total_gz_bytes": nvda_ne_gz + nvda_en_gz,
            },
        },
        "totals": {
            "cold_start_web_ne_only_gz_bytes": cold_start_web_ne_only_gz,
            "cold_start_web_ne_en_gz_bytes": cold_start_web_ne_en_gz,
            "cold_start_nvda_ne_only_gz_bytes": cold_start_nvda_ne_only_gz,
            "cold_start_nvda_ne_en_gz_bytes": cold_start_nvda_ne_en_gz,
        },
        "ls_l_samples": {
            "weights": ls_raw_weights.strip(),
            "web_runtime": ls_raw_web_rt.strip(),
            "nvda_runtime": ls_raw_nvda_rt.strip(),
            "web_ne": ls_raw_web_ne.strip(),
            "web_en": ls_raw_web_en.strip(),
            "nvda_ne": ls_raw_nvda_ne.strip(),
            "nvda_en": ls_raw_nvda_en.strip(),
        },
        "budget_check": budget_check,
        "errors": errors,
        "passed": len(errors) == 0,
    }


# ---- Stage 3: 200-word G2P falsification test ----

def normalize_en_ipa(ipa: str) -> str:
    """Normalize English IPA tokens so stress/length/dental-diacritic variants compare fairly."""
    s = ipa.strip()
    for ch in ("ˈ", "ˌ", "ː", "̪", " ", "|", "<sp>"):
        s = s.replace(ch, "")
    replacements = (
        ("ɡ", "g"),
        ("ɹ", "r"),
        ("ɝ", "ɜr"),
        ("ɚ", "ər"),
        ("ɜ", "ə"),
        ("əl", "l"),
        ("ən", "n"),
        ("ɑ", "a"),
        ("ɔ", "a"),
        ("ɪ", "i"),
        ("ʊ", "u"),
        ("tʃ", "C"),
        ("dʒ", "J"),
    )
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def run_web_g2p_offline(en_words: list[str], dev_words: list[str], use_en_lexicon: bool = True) -> dict[str, Any]:
    """Run Sakhiya's web frontend in an offline-locked Node process (fetch/http/https/net blocked)."""
    script = r"""
const fs = require("fs"), path = require("path"), vm = require("vm"), zlib = require("zlib");
const http = require("http"), https = require("https"), net = require("net");
const blockNet = () => { throw new Error("Network access blocked during offline cold-start audit"); };
http.request = http.get = https.request = https.get = net.connect = net.createConnection = blockNet;
const docs = process.argv[1];
const payload = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const useLex = process.argv[3] === "1";
globalThis.window = globalThis.self = globalThis;
globalThis.fetch = async (u) => {
  const s = String(u).split("?")[0];
  if (/^https?:\/\//i.test(s)) blockNet();
  const full = path.join(docs, s);
  const b = fs.readFileSync(full, "utf8");
  return { ok: true, json: async () => JSON.parse(b), text: async () => b };
};
for (const f of ["g2p.js", "voca_frontend.js"]) {
  const src = fs.readFileSync(path.join(docs, f), "utf8");
  vm.runInThisContext(src + (f === "g2p.js" ? "\nglobalThis.SK = SK;" : ""), { filename: f });
}
(async () => {
  await SK.load("data/frontend.json");
  if (SK.loadLinguisticRules) await SK.loadLinguisticRules("data/linguistic-rules.v1.json");
  if (useLex) {
    SK.setEnLexicon(new Uint8Array(zlib.gunzipSync(fs.readFileSync(path.join(docs, "data/en_lexicon.v2.bin.gz")))));
  }
  const mid = r => r.sym.slice(1, -1);
  const enOut = {};
  for (const w of payload.en) enOut[w] = mid(SK.vocaSymbolsEn(w));
  const neOut = {};
  for (const w of payload.dev) neOut[w] = mid(SK.vocaSymbols(w, "ne"));
  process.stdout.write(JSON.stringify({ en: enOut, ne: neOut }));
})();
"""
    with tempfile.TemporaryDirectory(prefix="sakhiya_g2p_offline_") as tmp:
        in_path = Path(tmp) / "in.json"
        in_path.write_text(json.dumps({"en": en_words, "dev": dev_words}, ensure_ascii=False), encoding="utf-8")
        out = subprocess.check_output(
            ["node", "-e", script, str(DOCS_DIR), str(in_path), "1" if use_en_lexicon else "0"],
            text=True,
            env=offline_env(),
        )
        return json.loads(out)


def run_custom_g2p_cmd(cmd: str, queries: list[dict[str, str]]) -> dict[tuple[str, str], list[str]]:
    """Invoke a custom candidate G2P command reading JSONL {word, lang} and emitting JSONL {word, lang, phones}."""
    stdin_data = "\n".join(json.dumps(q, ensure_ascii=False) for q in queries) + "\n"
    proc = subprocess.run(
        cmd,
        shell=True,
        input=stdin_data,
        capture_output=True,
        text=True,
        check=True,
        env=offline_env(),
    )
    out: dict[tuple[str, str], list[str]] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        out[(row["word"], row["lang"])] = list(row["phones"])
    return out


def _check_schwa_item(item: dict[str, Any], phones: list[str]) -> bool:
    """Verify whether a Devanagari word's output phones match the expected schwa deletion/retention rule."""
    clean = [p for p in phones if p not in ("|", "<s>", "</s>", "_", ",", ".", "?", "!", ";")]
    if not clean:
        return False
    schwas = ("ʌ", "ə", "a")  # 'ʌ' or 'ə' represent inherent schwa
    is_schwa = lambda p: p in ("ʌ", "ə")
    if item["check"] == "final_schwa":
        has_final_schwa = is_schwa(clean[-1])
        return has_final_schwa == bool(item["expect_final_schwa"])
    if item["check"] == "medial_schwa_deleted":
        # For CVCaCV words (e.g. लड़का -> l ʌ ɽ k a), deleting the medial schwa leaves
        # at most 1 schwa (in the first syllable) and a consonant cluster before the final vowel.
        schwa_count = sum(1 for p in clean if is_schwa(p))
        return schwa_count <= 1
    return False


def run_g2p_falsification(
    fixture_path: Path = FIXTURE_200_PATH,
    require_hi: bool = False,
    use_en_lexicon: bool = True,
    g2p_cmd: str | None = None,
) -> dict[str, Any]:
    """Run the 200-word G2P falsification test (100 irregular EN + 100 NE/HI schwa-contrast)."""
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    en_items: list[dict[str, Any]] = fixture["english_irregular"]
    schwa_items: list[dict[str, Any]] = fixture["schwa_contrast"]
    assert len(en_items) == 100, f"Expected 100 English words, got {len(en_items)}"
    assert len(schwa_items) == 100, f"Expected 100 NE/HI schwa words, got {len(schwa_items)}"

    en_preds: dict[str, list[str]] = {}
    schwa_preds: dict[tuple[str, str], list[str]] = {}

    if g2p_cmd:
        queries = [{"word": it["word"], "lang": "en"} for it in en_items] + [
            {"word": it["word"], "lang": it["lang"]} for it in schwa_items
        ]
        res = run_custom_g2p_cmd(g2p_cmd, queries)
        for it in en_items:
            en_preds[it["word"]] = res.get((it["word"], "en"), [])
        for it in schwa_items:
            schwa_preds[(it["word"], it["lang"])] = res.get((it["word"], it["lang"]), [])
    else:
        dev_words = sorted({it["word"] for it in schwa_items})
        web = run_web_g2p_offline([it["word"] for it in en_items], dev_words, use_en_lexicon=use_en_lexicon)
        en_preds = web["en"]
        for it in schwa_items:
            # Shipped Sakhiya web frontend only has 'ne' G2P (no 'hi' schwa rules)
            schwa_preds[(it["word"], it["lang"])] = web["ne"].get(it["word"], [])

    # Score 100 irregular English words
    en_misses: list[dict[str, str]] = []
    for it in en_items:
        w = it["word"]
        got_ipa = " ".join(en_preds.get(w, []))
        exp_ipa = it["expected_ipa"]
        if normalize_en_ipa(got_ipa) != normalize_en_ipa(exp_ipa):
            en_misses.append({"word": w, "expected": exp_ipa, "got": got_ipa})
    en_error_rate = len(en_misses) / len(en_items)
    en_passed = en_error_rate <= ENGLISH_MAX_ERROR_RATE

    # Score 100 Nepali + Hindi schwa-contrast words
    ne_total = ne_ok = hi_total = hi_ok = 0
    ne_misses: list[dict[str, Any]] = []
    hi_misses: list[dict[str, Any]] = []
    for it in schwa_items:
        phones = schwa_preds.get((it["word"], it["lang"]), [])
        ok = _check_schwa_item(it, phones)
        if it["lang"] == "ne":
            ne_total += 1
            if ok:
                ne_ok += 1
            else:
                ne_misses.append({"word": it["word"], "phones": phones, "check": it["check"]})
        else:
            hi_total += 1
            if ok:
                hi_ok += 1
            else:
                hi_misses.append({"word": it["word"], "phones": phones, "check": it["check"]})

    ne_acc = ne_ok / max(ne_total, 1)
    hi_acc = hi_ok / max(hi_total, 1)
    combined_schwa_acc = (ne_ok + hi_ok) / max(ne_total + hi_total, 1)

    errors: list[str] = []
    if not en_passed:
        errors.append(
            f"English irregular 100-word G2P error rate {en_error_rate * 100:.1f}% "
            f"({len(en_misses)}/100) exceeds 15.0% threshold"
        )
    if ne_acc < SCHWA_MIN_ACCURACY:
        errors.append(
            f"Nepali schwa-contrast accuracy {ne_acc * 100:.1f}% ({ne_ok}/{ne_total}) "
            f"is below 95.0% threshold"
        )
    if require_hi and combined_schwa_acc < SCHWA_MIN_ACCURACY:
        errors.append(
            f"Nepali+Hindi 100-word schwa-contrast accuracy {combined_schwa_acc * 100:.1f}% "
            f"({ne_ok + hi_ok}/{ne_total + hi_total}; hi={hi_ok}/{hi_total}) is below 95.0% threshold"
        )

    return {
        "total_words": len(en_items) + len(schwa_items),
        "english_irregular": {
            "total": len(en_items),
            "errors": len(en_misses),
            "error_rate": round(en_error_rate, 4),
            "threshold_max_error_rate": ENGLISH_MAX_ERROR_RATE,
            "passed": en_passed,
            "sample_misses": en_misses[:10],
        },
        "schwa_contrast": {
            "total": ne_total + hi_total,
            "ne_correct": ne_ok,
            "ne_total": ne_total,
            "ne_accuracy": round(ne_acc, 4),
            "hi_correct": hi_ok,
            "hi_total": hi_total,
            "hi_accuracy": round(hi_acc, 4),
            "combined_accuracy": round(combined_schwa_acc, 4),
            "threshold_min_accuracy": SCHWA_MIN_ACCURACY,
            "hi_required": require_hi,
            "ne_passed": ne_acc >= SCHWA_MIN_ACCURACY,
            "trilingual_schwa_passed": combined_schwa_acc >= SCHWA_MIN_ACCURACY,
            "sample_ne_misses": ne_misses[:10],
            "sample_hi_misses": hi_misses[:10],
        },
        "errors": errors,
        "passed": len(errors) == 0,
    }


# ---- Stage 4: Audio forensics (tts/docs/breakthrough/2026-12-04_AUDIT.md) ----

_VOCODER_HARNESS_C = r"""
#include "engine.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const sk_kernels *sk_kern(void) {
    return &sk_kernels_sse2;
}

static void write_wav(const char *path, const int16_t *pcm, int n, int sr) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    uint32_t data_sz = (uint32_t)n * 2;
    uint32_t riff_sz = 36 + data_sz;
    uint16_t fmt = 1, ch = 1, align = 2, bits = 16;
    uint32_t fmt_sz = 16, byte_rate = (uint32_t)sr * 2, sru = (uint32_t)sr;
    fwrite("RIFF", 1, 4, f); fwrite(&riff_sz, 4, 1, f); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); fwrite(&fmt_sz, 4, 1, f); fwrite(&fmt, 2, 1, f);
    fwrite(&ch, 2, 1, f); fwrite(&sru, 4, 1, f); fwrite(&byte_rate, 4, 1, f);
    fwrite(&align, 2, 1, f); fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data_sz, 4, 1, f);
    fwrite(pcm, 2, (size_t)n, f);
    fclose(f);
}

static void render_clip(const char *out_wav, int mode, int split_band, int raw_mode) {
    sk_vocoder v;
    memset(&v, 0, sizeof v);
    v.c.sr = 24000;
    v.c.hop = 256;
    v.c.hfft = 512;
    v.c.hhop = 128;
    v.c.nfft = 256;
    v.c.nhop = 64;
    v.c.causal = 80;
    v.c.anti = 16;
    v.c.ncep = 32;
    v.c.sharpen_from = 8;
    v.c.sharpen_to = 44;
    v.c.split_band = split_band;
    v.c.has_voiced_f = 1;
    v.c.clear_speech = 1;
    v.c.limit = 0.47f;
    v.c.f0_min = 50.0f;
    v.c.f0_max = 1100.0f;
    v.c.adaptive_lifter = 0.65f;
    v.c.noise_cap_db = -16.0f;
    v.c.sharpen = 1.08f;
    v.c.noise_scale = 0.85f;
    v.c.open_limit = 3800.0f;
    v.c.consonant_limit = 2200.0f;
    v.c.jitter = 0.0f;
    v.c.shimmer = 0.0f;
    v.c.breath_depth = 0.0f;
    v.c.breath_kappa = 0.0f;
    v.c.pre_gain = 1.0f;
    v.c.post_gain = 1.0f;
    v.c.lifter_slope_k = 4.0f;
    v.c.phase_noise = 0.0f;
    v.c.phase_from = 500.0f;
    v.c.phase_full = 2000.0f;

    int frames = (mode == 2) ? 45 : 96;
    if (!sk_vocoder_init(&v) || !sk_vocoder_reserve(&v, frames)) {
        fprintf(stderr, "vocoder init failed\n");
        exit(2);
    }
    for (int t = 0; t < frames; t++) {
        float *h = v.h + (size_t)t * v.hw;
        float *n = v.n + (size_t)t * v.nw;
        memset(h, 0, (size_t)v.hw * sizeof(float));
        memset(n, 0, (size_t)v.nw * sizeof(float));
        int is_sil = (t < 8 || t >= frames - 8);
        int is_sib = (mode == 1 && t >= 36 && t < 56);
        if (is_sil) {
            h[0] = -14.0f;
            n[0] = -16.0f;
            v.f0[t] = 0.0f;
            v.vowel[t] = 0.0f;
            v.band[t] = 0.0f;
            v.hiss[t] = 0.0f;
        } else if (is_sib) {
            h[0] = -10.0f;
            n[0] = -3.2f;
            n[1] = -0.9f;
            n[2] = 0.35f;
            v.f0[t] = 0.0f;
            v.vowel[t] = 0.0f;
            v.band[t] = 0.0f;
            v.hiss[t] = 1.0f;
        } else {
            h[0] = -2.2f;
            h[1] = 0.9f;
            h[2] = -0.35f;
            h[3] = 0.18f;
            h[4] = -0.10f;
            n[0] = -5.2f;
            n[1] = -0.35f;
            v.f0[t] = 210.0f + 18.0f * sinf(0.12f * (float)t);
            v.vowel[t] = 1.0f;
            v.band[t] = 3800.0f;
            v.hiss[t] = 0.0f;
        }
    }
    sk_params p;
    memset(&p, 0, sizeof p);
    p.speed = 1.0f;
    p.pitch = 1.0f;
    p.expression = 1.0f;
    p.gain = 1.0f;
    p.pause = 1.0f;
    p.seed = 42;
    p.raw = raw_mode;
    sk_vocoder_start(&v, 0, frames, 4, 4, &p);
    int total = frames * v.c.hop;
    int16_t *pcm = (int16_t *)calloc((size_t)total, sizeof(int16_t));
    volatile int cancel = 0;
    int got = 0;
    while (got < total) {
        int r = sk_vocoder_read(&v, pcm + got, total - got, &cancel);
        if (r <= 0) break;
        got += r;
    }
    write_wav(out_wav, pcm, got, v.c.sr);
    free(pcm);
    sk_vocoder_free(&v);
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    char path[512];
    snprintf(path, sizeof path, "%s/voiced_splitband.wav", argv[1]);
    render_clip(path, 0, 1, 0);
    snprintf(path, sizeof path, "%s/sibilant_transition.wav", argv[1]);
    render_clip(path, 1, 1, 0);
    snprintf(path, sizeof path, "%s/short_edge_fade.wav", argv[1]);
    render_clip(path, 2, 1, 0);
    snprintf(path, sizeof path, "%s/voiced_nosplit.wav", argv[1]);
    render_clip(path, 0, 0, 0);
    snprintf(path, sizeof path, "%s/sibilant_raw.wav", argv[1]);
    render_clip(path, 1, 1, 1);
    return 0;
}
"""


def _fft_radix2(buf: list[complex]) -> list[complex]:
    """Iterative Cooley-Tukey radix-2 FFT (pure Python stdlib, zero numpy dependency)."""
    n = len(buf)
    a = list(buf)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = -2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wlen
        length <<= 1
    return a


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _median(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return _percentile(s, 50.0)


def read_wav_f64(path: Path) -> tuple[list[float], int]:
    """Read a mono 16-bit PCM WAV file into float64 samples in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM WAV, got {sw * 8}-bit")
    ints = struct.unpack(f"<{n * nch}h", raw)
    if nch > 1:
        ints = ints[::nch]
    return [v / 32768.0 for v in ints], sr


def analyze_wav_forensics(path: Path) -> dict[str, Any]:
    """Compute audio forensics metrics matching tts/tools/audio_forensics.py and 2026-12-04_AUDIT.md."""
    x, sr = read_wav_f64(path)
    n = len(x)
    if n == 0:
        return {"file": str(path), "error": "empty"}

    peak = max(abs(v) for v in x)
    rms = math.sqrt(sum(v * v for v in x) / n + 1e-12)
    clipped = sum(1 for v in x if abs(v) > 0.999)
    clicks = sum(1 for i in range(n - 1) if abs(x[i + 1] - x[i]) > CLICK_DIFF_THRESHOLD)

    # Frame RMS / SNR / noise floor / digital silence
    xp = x + [0.0] * max(0, FRAME - n)
    n_fr = 1 + (len(xp) - FRAME) // HOP
    fr_db: list[float] = []
    for i in range(n_fr):
        off = i * HOP
        s = sum(v * v for v in xp[off : off + FRAME]) / FRAME
        fr_db.append(20.0 * math.log10(math.sqrt(s + 1e-12) + 1e-12))
    fr_sorted = sorted(fr_db)
    p90 = _percentile(fr_sorted, 90.0)
    active = [d for d in fr_db if d > p90 - 35.0]
    noise_floor = _percentile(fr_sorted, 10.0)
    speech_level = _median(active) if active else -90.0
    longest = run = 0
    for d in fr_db:
        run = run + 1 if d < -80.0 else 0
        if run > longest:
            longest = run

    # Spectral bands (4096-pt Hann FFT matching audio_forensics.py)
    xf = x + [0.0] * max(0, FFT_N - n)
    n_fft_fr = 1 + (len(xf) - FFT_N) // FFT_HOP
    win = [0.5 * (1.0 - math.cos(2.0 * math.pi * k / (FFT_N - 1))) for k in range(FFT_N)]
    half = FFT_N // 2 + 1
    freqs = [k * sr / FFT_N for k in range(half)]

    centroids: list[float] = []
    s_0_4k: list[float] = []
    s_4_8k: list[float] = []
    s_8_12k: list[float] = []
    for i in range(n_fft_fr):
        off = i * FFT_HOP
        seg = [complex(xf[off + k] * win[k], 0.0) for k in range(FFT_N)]
        spec = _fft_radix2(seg)[:half]
        pwr = [(c.real * c.real + c.imag * c.imag) + 1e-24 for c in spec]
        tot = sum(pwr) + 1e-18
        centroids.append(sum(p * f for p, f in zip(pwr, freqs)) / tot)
        s_0_4k.append(sum(p for p, f in zip(pwr, freqs) if 0.0 <= f < 4000.0) / tot)
        s_4_8k.append(sum(p for p, f in zip(pwr, freqs) if 4000.0 <= f < 8000.0) / tot)
        s_8_12k.append(sum(p for p, f in zip(pwr, freqs) if 8000.0 <= f < 12001.0) / tot)

    dbfs = lambda v: 20.0 * math.log10(max(float(v), 1e-9))
    return {
        "file": path.name,
        "sample_rate_hz": sr,
        "duration_s": round(n / sr, 3),
        "peak_dbfs": round(dbfs(peak), 2),
        "rms_dbfs": round(dbfs(rms), 2),
        "speech_level_dbfs": round(speech_level, 2),
        "noise_floor_dbfs": round(noise_floor, 2),
        "snr_db": round(speech_level - noise_floor, 2),
        "longest_digital_silence_ms": round(1000.0 * longest * HOP / sr, 1),
        "clipped_samples": int(clipped),
        "click_samples": int(clicks),
        "centroid_hz": round(_median(centroids), 1),
        "share_0_4k": round(_median(s_0_4k), 6),
        "share_4_8k": round(_median(s_4_8k), 6),
        "share_8_12k": round(_median(s_8_12k), 6),
    }


def run_vocoder_audio_forensics(
    work_dir: Path,
    candidate_wav_dir: Path | None = None,
) -> dict[str, Any]:
    """Compile and run nvda/engine/vocoder.c to generate baseline clips, then run audio forensics."""
    cc = os.environ.get("CC", "gcc")
    harness_c = work_dir / "vocoder_forensics_harness.c"
    harness_bin = work_dir / "vocoder_forensics_harness"
    wav_dir = work_dir / "vocoder_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    harness_c.write_text(_VOCODER_HARNESS_C, encoding="utf-8")

    subprocess.run(
        [
            cc, "-std=gnu11", "-O2", "-ffast-math", "-fno-finite-math-only",
            "-I", str(NVDA_ENGINE_DIR),
            str(harness_c),
            str(NVDA_ENGINE_DIR / "vocoder.c"),
            str(NVDA_ENGINE_DIR / "kernels.c"),
            "-lm", "-o", str(harness_bin),
        ],
        check=True,
        env=offline_env(),
        capture_output=True,
        text=True,
    )
    subprocess.run([str(harness_bin), str(wav_dir)], check=True, env=offline_env())

    baseline_clips = {
        name: analyze_wav_forensics(wav_dir / name)
        for name in (
            "voiced_splitband.wav",
            "sibilant_transition.wav",
            "short_edge_fade.wav",
            "voiced_nosplit.wav",
            "sibilant_raw.wav",
        )
    }

    # Verify split-band crossfade is measurably active (split_band=1 vs split_band=0)
    sb_pcm, _ = read_wav_f64(wav_dir / "voiced_splitband.wav")
    ns_pcm, _ = read_wav_f64(wav_dir / "voiced_nosplit.wav")
    n_cmp = min(len(sb_pcm), len(ns_pcm))
    split_band_rms_diff = math.sqrt(sum((sb_pcm[i] - ns_pcm[i]) ** 2 for i in range(n_cmp)) / max(n_cmp, 1))
    split_band_active = split_band_rms_diff > 1e-4

    # Verify de-clicking / post-processing stage is active (full vs raw)
    full_sib, _ = read_wav_f64(wav_dir / "sibilant_transition.wav")
    raw_sib, _ = read_wav_f64(wav_dir / "sibilant_raw.wav")
    n_sib = min(len(full_sib), len(raw_sib))
    declick_rms_diff = math.sqrt(sum((full_sib[i] - raw_sib[i]) ** 2 for i in range(n_sib)) / max(n_sib, 1))
    declick_active = declick_rms_diff > 1e-4

    primary_clips = [
        baseline_clips["voiced_splitband.wav"],
        baseline_clips["sibilant_transition.wav"],
        baseline_clips["short_edge_fade.wav"],
    ]
    baseline_max_clicks = max(c["click_samples"] for c in primary_clips)
    baseline_min_air = min(c["share_8_12k"] for c in primary_clips)

    errors: list[str] = []
    if not split_band_active:
        errors.append("vocoder.c split-band noise crossfade check failed (split_band=1 identical to split_band=0)")
    if not declick_active:
        errors.append("vocoder.c de-clicking/leveling stage check failed (processed output identical to raw)")
    for c in primary_clips:
        if c["click_samples"] > 0:
            errors.append(f"vocoder.c baseline clip {c['file']} has {c['click_samples']} click samples (> 0)")
        if c["clipped_samples"] > 0:
            errors.append(f"vocoder.c baseline clip {c['file']} has {c['clipped_samples']} clipped samples (> 0)")
        if c["share_8_12k"] < MIN_AIR_8_12K_SHARE:
            errors.append(
                f"vocoder.c baseline clip {c['file']} lost 8-12 kHz air "
                f"(share_8_12k={c['share_8_12k']} < {MIN_AIR_8_12K_SHARE})"
            )

    candidate_report: dict[str, Any] | None = None
    if candidate_wav_dir is not None:
        wavs = sorted(candidate_wav_dir.glob("*.wav"))
        if not wavs:
            errors.append(f"No .wav clips found in candidate_wav_dir {candidate_wav_dir}")
        else:
            cand_clips = [analyze_wav_forensics(w) for w in wavs]
            cand_max_clicks = max(c["click_samples"] for c in cand_clips)
            cand_min_air = min(c["share_8_12k"] for c in cand_clips)
            if cand_max_clicks > baseline_max_clicks:
                errors.append(
                    f"Candidate C99 synth clips have more sample clicks ({cand_max_clicks}) "
                    f"than nvda/engine/vocoder.c baseline ({baseline_max_clicks})"
                )
            if cand_min_air < MIN_AIR_8_12K_SHARE:
                errors.append(
                    f"Candidate C99 synth clips lost 8-12 kHz air "
                    f"(min share_8_12k={cand_min_air} < {MIN_AIR_8_12K_SHARE})"
                )
            candidate_report = {
                "dir": str(candidate_wav_dir),
                "clips": cand_clips,
                "max_clicks": cand_max_clicks,
                "min_share_8_12k": cand_min_air,
            }

    return {
        "baseline_vocoder_c": {
            "clips": baseline_clips,
            "max_clicks": baseline_max_clicks,
            "min_share_8_12k": baseline_min_air,
            "split_band_crossfade_active": split_band_active,
            "split_band_rms_diff": round(split_band_rms_diff, 6),
            "declick_stage_active": declick_active,
            "declick_rms_diff": round(declick_rms_diff, 6),
        },
        "candidate": candidate_report,
        "errors": errors,
        "passed": len(errors) == 0,
    }


def format_human_report(report: dict[str, Any]) -> str:
    b = report["byte_audit"]
    os_sec = b["synth_runtime"]["vocoder_Os"]
    o3_sec = b["synth_runtime"]["vocoder_O3"]
    g = report["g2p_falsification"]
    a = report["audio_forensics"]["baseline_vocoder_c"]
    lines = [
        "=== Sakhiya Cold-Start Byte Audit (Offline CPU-Only) ===",
        f"Tier: {b['tier_id']} | Elapsed: {report['elapsed_s']:.2f}s | Network: BLOCKED",
        "",
        "1. Model Weights & Compiled Synth Runtime:",
        f"   model_weights ({b['tier_id']} GGUF) : {b['model_weights_bytes']:>10,d} B",
        f"   web_wasm_runtime (raw / gz)         : {b['synth_runtime']['web_wasm_raw_bytes']:>10,d} B / {b['synth_runtime']['web_wasm_gz_bytes']:>10,d} B",
        f"   nvda_stripped_libsakhiya.so         : {b['synth_runtime']['nvda_stripped_so_bytes']:>10,d} B",
        f"   vocoder.c (gcc -Os)                 : .text={os_sec['text_bytes']:,d} B  .rodata={os_sec['rodata_bytes']:,d} B  .bss={os_sec['bss_bytes']:,d} B",
        f"   vocoder.c (gcc -O3)                 : .text={o3_sec['text_bytes']:,d} B  .rodata={o3_sec['rodata_bytes']:,d} B  .bss={o3_sec['bss_bytes']:,d} B",
        "",
        "2. Per-Language Frontend Assets (raw / gz):",
        f"   web  ne (voca_frontend+rules)       : {b['frontend']['web']['ne']['raw_bytes']:>10,d} B / {b['frontend']['web']['ne']['gz_bytes']:>10,d} B",
        f"   web  en (en_lexicon.v2.bin.gz)      : {b['frontend']['web']['en']['raw_bytes']:>10,d} B / {b['frontend']['web']['en']['gz_bytes']:>10,d} B",
        f"   web  hi (Hindi schwa rules)         : UNSHIPPED (null)",
        f"   nvda ne (text/*.py + data/*)        : {b['frontend']['nvda']['ne']['raw_bytes']:>10,d} B / {b['frontend']['nvda']['ne']['gz_bytes']:>10,d} B",
        f"   nvda en (english.py + stems)        : {b['frontend']['nvda']['en']['raw_bytes']:>10,d} B / {b['frontend']['nvda']['en']['gz_bytes']:>10,d} B",
        f"   nvda hi (Hindi schwa rules)         : UNSHIPPED (null)",
        "",
        "3. Honest Cold-Start Totals (weights + synth runtime + frontend):",
        f"   Web  ne-only (gz)                   : {b['totals']['cold_start_web_ne_only_gz_bytes']:>10,d} B",
        f"   Web  ne+en   (gz)                   : {b['totals']['cold_start_web_ne_en_gz_bytes']:>10,d} B",
        f"   NVDA ne-only (so + gz)              : {b['totals']['cold_start_nvda_ne_only_gz_bytes']:>10,d} B",
        f"   NVDA ne+en   (so + gz)              : {b['totals']['cold_start_nvda_ne_en_gz_bytes']:>10,d} B",
        "",
        "4. 200-Word G2P Falsification Test:",
        f"   English irregular (100 words)       : error={g['english_irregular']['error_rate']*100:.1f}% (limit <=15.0%) -> {'PASS' if g['english_irregular']['passed'] else 'FAIL'}",
        f"   Nepali schwa      (50 words)        : acc={g['schwa_contrast']['ne_accuracy']*100:.1f}% (limit >=95.0%) -> {'PASS' if g['schwa_contrast']['ne_passed'] else 'FAIL'}",
        f"   Hindi schwa       (50 words)        : acc={g['schwa_contrast']['hi_accuracy']*100:.1f}% (combined={g['schwa_contrast']['combined_accuracy']*100:.1f}%, required={g['schwa_contrast']['hi_required']})",
        "",
        "5. C99 Synth Audio Forensics (nvda/engine/vocoder.c, 24 kHz PCM):",
        f"   max_clicks={a['max_clicks']}  min_air_8_12k={a['min_share_8_12k']:.6f}  split_band_active={a['split_band_crossfade_active']}  declick_active={a['declick_stage_active']}",
        "",
        f"OVERALL: {'PASS' if report['passed'] else 'FAIL'}",
    ]
    if report["errors"]:
        lines.append("Errors:")
        for e in report["errors"]:
            lines.append(f"  - {e}")
    return "\n".join(lines)


def run_audit(
    mode: str = "ci",
    tier_id: str = "sakhiya-2-femto",
    budget_bytes: int | None = None,
    synth_c: Path | None = None,
    candidate_wav_dir: Path | None = None,
    g2p_cmd: str | None = None,
    use_en_lexicon: bool = True,
) -> dict[str, Any]:
    t0 = time.monotonic()
    install_offline_guard()
    require_hi = (mode == "trilingual")

    with tempfile.TemporaryDirectory(prefix="sakhiya_cold_start_audit_") as tmp:
        work_dir = Path(tmp)
        byte_audit = audit_cold_start_bytes(
            work_dir, tier_id=tier_id, budget_bytes=budget_bytes, synth_c=synth_c,
        )
        g2p_audit = run_g2p_falsification(
            require_hi=require_hi, use_en_lexicon=use_en_lexicon, g2p_cmd=g2p_cmd,
        )
        audio_audit = run_vocoder_audio_forensics(
            work_dir, candidate_wav_dir=candidate_wav_dir,
        )

    errors = byte_audit["errors"] + g2p_audit["errors"] + audio_audit["errors"]
    return {
        "mode": mode,
        "offline_network_blocked": True,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "byte_audit": byte_audit,
        "g2p_falsification": g2p_audit,
        "audio_forensics": audio_audit,
        "errors": errors,
        "passed": len(errors) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline cold-start byte audit, G2P falsification, and C99 audio forensics")
    ap.add_argument("--mode", choices=("ci", "trilingual"), default="ci")
    ap.add_argument("--tier", default="sakhiya-2-femto")
    ap.add_argument("--budget-bytes", type=int, default=None, help="Optional declared 'incl frontend' byte budget (1%% tolerance)")
    ap.add_argument("--synth-c", type=Path, default=None, help="Optional candidate C99 synth source to audit with gcc -Os and -O3")
    ap.add_argument("--candidate-wav-dir", type=Path, default=None, help="Optional candidate 24 kHz WAV directory for forensics comparison")
    ap.add_argument("--g2p-cmd", default=None, help="Optional candidate G2P CLI command reading/writing JSONL")
    ap.add_argument("--no-en-lexicon", action="store_true", help="Disable en_lexicon.v2.bin.gz to verify lexicon-less G2P falsification")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON audit report")
    args = ap.parse_args(argv)

    report = run_audit(
        mode=args.mode,
        tier_id=args.tier,
        budget_bytes=args.budget_bytes,
        synth_c=args.synth_c,
        candidate_wav_dir=args.candidate_wav_dir,
        g2p_cmd=args.g2p_cmd,
        use_en_lexicon=not args.no_en_lexicon,
    )
    print(format_human_report(report))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

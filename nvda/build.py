"""Builds the NVDA add-on: python3 build.py  ->  build/sakhiya-VERSION.nvda-addon

Needs mingw-w64 (both the 64 and 32 bit compilers), node, and Python. Parts already built are kept; --clean makes them again.
Each voice in VOICES is bundled directly from docs/models/<folder>/model.q8_0.gguf (default SAKHIYA_ENGINE=cpp), or converted to
legacy .skv via nvda/tools/convert_voice.py when SAKHIYA_ENGINE=c.
"""
import os
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADDON, DRIVER, DOCS = HERE / "addon", HERE / "addon/synthDrivers/sakhiya", HERE.parent / "docs"
# to replace a voice, name its new folder here. The add-on sees from the file itself whether a voice knows English as well as Nepali
VOICES = {"bilingual": "sakhiya-laya-bi", "lite": "micro-am2", "english": "sakhiya-laya-en"}
KEEP = {".py", ".dll", ".gguf", ".skv", ".json", ".lex", ".txt", ".tsv", ".html", ".mo", ".ini", ".md", ""}
sys.path.insert(0, str(HERE / "tools"))


def compile_po(po, mo):
    text = po.read_text(encoding="utf-8")
    unescape = lambda s: "".join(re.findall(r'"(.*)"', s)).replace("\\n", "\n").replace('\\"', '"')  # noqa: E731
    pairs = sorted((unescape(a).encode(), unescape(b).encode()) for a, b in re.findall(r"msgid ((?:\".*\"\n)+)msgstr ((?:\".*\"\n?)+)", text))
    n, at = len(pairs), 28 + 16 * len(pairs)
    heads, body = [b"", b""], b""
    for side in (0, 1):
        for p in pairs:
            heads[side] += struct.pack("<II", len(p[side]), at + len(body))
            body += p[side] + b"\0"
    mo.write_bytes(struct.pack("<7I", 0x950412DE, 0, n, 28, 28 + 8 * n, 0, 28 + 16 * n) + heads[0] + heads[1] + body)


def main():
    engine = os.environ.get("SAKHIYA_ENGINE", "cpp")
    if engine not in ("cpp", "c"):
        sys.exit(f"SAKHIYA_ENGINE must be 'cpp' or 'c' (got {engine!r})")
    voice_ext = ".gguf" if engine == "cpp" else ".skv"
    other_ext = ".skv" if engine == "cpp" else ".gguf"
    made = [DRIVER / "sakhiya64.dll", DRIVER / "sakhiya32.dll", DRIVER / "data/english.lex"] + [DRIVER / f"voices/{v}{voice_ext}" for v in VOICES]
    if "--clean" in sys.argv:
        for f in made:
            f.unlink(missing_ok=True)
        for v in VOICES:
            (DRIVER / f"voices/{v}{other_ext}").unlink(missing_ok=True)
    for bits in ("64", "32"):
        if not (DRIVER / f"sakhiya{bits}.dll").exists():
            subprocess.run(["sh", str(HERE / "engine/build.sh"), "win" + bits], check=True)
    for voice, folder in VOICES.items():
        dst = DRIVER / f"voices/{voice}{voice_ext}"
        if not dst.exists():
            src = DOCS / "models" / folder
            if engine == "cpp":
                gguf = src / "model.q8_0.gguf"
                if not gguf.is_file():
                    sys.exit(f"missing GGUF model for voice '{voice}': {gguf}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(gguf, dst)
            else:
                if not (src / "config.json").is_file():
                    sys.exit(f"missing model folder for voice '{voice}': {src} (expected exported ONNX model with config.json)")
                from convert_voice import main as convert

                convert(src, dst)
    if not (DRIVER / "data/english.lex").exists():
        from build_text import english

        english()
    for po in ADDON.glob("locale/*/LC_MESSAGES/nvda.po"):
        compile_po(po, po.with_suffix(".mo"))
    shutil.copy(HERE / "LICENSE", ADDON / "LICENSE")
    shutil.copy(HERE.parent / "LICENSE-MODELS.md", ADDON / "LICENSE-MODELS.md")
    missing = [str(f) for f in made if not f.exists()]
    if missing:
        sys.exit("missing: " + ", ".join(missing))
    version = re.search(r"^version = (\S+)", (ADDON / "manifest.ini").read_text(encoding="utf-8"), re.M).group(1)
    out = HERE / f"build/sakhiya-{version}.nvda-addon"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(ADDON.rglob("*")):
            if f.suffix == other_ext:
                continue  # omit legacy/inactive format from archive
            if f.suffix == voice_ext and f.stem not in VOICES:
                continue  # left over from an earlier version
            if f.is_file() and "__pycache__" not in f.parts and f.suffix in KEEP:
                z.write(f, f.relative_to(ADDON).as_posix())
    print(out, "%.1f MB" % (out.stat().st_size / 1e6))


if __name__ == "__main__":
    main()

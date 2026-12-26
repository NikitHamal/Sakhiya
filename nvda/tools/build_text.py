"""Makes the add-on's text data: build_text.py TTS_REPO

nepali.py is taken from the G2P the voices were trained with (sakhiya/g2p.py and sakhiya/voca/frontend.py), plus the
words the website added later. english.lex holds the website's English lexicon, one byte per phone, sorted.
"""
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent.parent / "docs"
OUT = HERE.parent / "addon/synthDrivers/sakhiya"


def nepali(tts):
    g = (tts / "sakhiya/g2p.py").read_text(encoding="utf-8")
    f = (tts / "sakhiya/voca/frontend.py").read_text(encoding="utf-8")
    core = g[g.index('HAL, ANU'): g.index("_TOK = re.compile")]
    core = core.replace("def _ctx_words" + core.split("def _ctx_words")[1].split("\n\n\n")[0] + "\n\n\n", "")
    core = re.sub(r"fp = os\.path\.join\(.*\n.*\n", "with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), \"data\", \"neg_en_stems.txt\"), encoding=\"utf-8\") as f:\n            _NEG_EN_STEMS = frozenset(f.read().split())\n", core)
    core = core.replace("set(S.VOW) | set(S.NASV)", "set(VOW) | set(NASV)").replace("S.WORD", '"|"')
    v4 = f[f.index("LOAN_W_ROOTS = {"): f.index("# Common Nepali abbreviations")]
    stems = f[f.index("COMPOUND_STEM2 = ("): f.index("GOLD_BENCHMARK_70")].rstrip()
    word = f[f.index("def g2p_v4_word"): f.index("def _neighbours")].rstrip()
    word = word.replace("g2p.word_to_phones", "word_to_phones")
    word = re.sub(r"\n    # In `v_mode=\"rasa\"`.*?for i, p in enumerate\(ph\)\]\n", "", word, flags=re.S)
    word = word.replace(', v_mode: str = "kathmandu"', "").replace(", v_mode=v_mode", "").replace(' and v_mode == "kathmandu"', "")
    word = word.replace("w: str, lang: str = \"ne\") -> list[str]", 'w, lang="ne")').replace("sorted(COMPOUND_STEM2, key=len, reverse=True)", "COMPOUND_STEM2")
    sym = (tts / "sakhiya/symbols.py").read_text(encoding="utf-8")
    vow = "\n".join(l for l in sym.splitlines() if l.startswith(("VOW =", "NASV =")))
    js = (DOCS / "g2p.js").read_text(encoding="utf-8")
    site = dict(re.findall(r'"([\u0900-\u097F]+)":(\["[^\]]*"\])', js))
    ns = {}
    exec("import re, os, unicodedata\n" + vow + "\n" + core, ns)
    extra = {w: json.loads(p) for w, p in site.items() if w not in ns["G2P_LEX"] or w == "फायरफक्स"}  # फायरफक्स is mistyped in the training lexicon
    lines = ["# words the website added after the training lexicon", "G2P_LEX.update({"]
    lines += [f'    "{w}": "{" ".join(p)}".split(),' for w, p in extra.items()] + ["})"]
    head = '''"""Nepali words to phonemes: the same rules the voices were trained with. Made by tools/build_text.py."""
import os
import re
import unicodedata

'''
    body = head + vow + "\n" + core.rstrip() + "\n\n\n" + "\n".join(lines) + "\n\n" + v4.rstrip() + "\n\n" + stems + "\nCOMPOUND_STEM2 = tuple(sorted(COMPOUND_STEM2, key=len, reverse=True))\n\n\n" + word + "\n"
    (OUT / "text/nepali.py").write_text(body, encoding="utf-8")
    (OUT / "data/neg_en_stems.txt").write_bytes((tts / "sakhiya/data/neg_en_stems.txt").read_bytes())
    rows = [l.split("\t")[:2] for l in (tts / "sakhiya/data/direct_ne.tsv").read_text(encoding="utf-8").splitlines() if "\t" in l]
    (OUT / "data/roman.tsv").write_text("".join(f"{a}\t{b.lstrip('!')}\n" for a, b in rows), encoding="utf-8")
    print("nepali.py", len(body), "characters,", len(extra), "words from the website,", len(rows), "roman words")


def joints():
    """Copies the tables of joints.py into the website, between the two JOINTS lines."""
    sys.path.insert(0, str(OUT))
    from text import joints as j
    rx = lambda r: r.pattern
    data = {"cases": j.CASES, "after": j.AFTER, "names": j.NAMES, "nouns": j.NOUNS, "loans": j.LOANS, "break": sorted(j.BREAK), "native": sorted(j.NATIVE), "stays": sorted(j.STAYS),
            "keeps": sorted(j.KEEPS), "bareWords": sorted(j.BARE_WORDS), "whole": rx(j.WHOLE), "open": rx(j.OPEN), "long": rx(j.LONG), "short": rx(j.SHORT), "bare": rx(j.BARE), "notBare": rx(j.NOT_BARE),
            "full": rx(j.FULL), "notFull": rx(j.NOT_FULL), "spell": [[rx(a), b.replace("\\1", "$1")] for a, b in j.SPELL]}
    p = DOCS / "voca_frontend.js"
    js = p.read_text(encoding="utf-8")
    a = js.index("  const JOINTS = ")
    p.write_text(js[:a] + "  const JOINTS = " + json.dumps(data, ensure_ascii=False) + ";" + js[js.index("\n", a):], encoding="utf-8")


def tidy():
    sys.path.insert(0, str(OUT))
    t = importlib.import_module("text.tidy")
    p = DOCS / "g2p.js"
    js = p.read_text(encoding="utf-8")
    a = js.index("const TIDY = ")
    rules = [[x, re.sub(r"\\(\d)", r"$\1", y)] for x, y in t.RULES]
    js = js[:a] + "const TIDY = " + json.dumps(rules, ensure_ascii=False) + ";" + js[js.index("\n", a):]
    a = js.index("const NAMES = ")
    names = (OUT / "data/names.tsv").read_text(encoding="utf-8")
    p.write_text(js[:a] + "const NAMES = " + json.dumps(names, ensure_ascii=False) + ";" + js[js.index("\n", a):], encoding="utf-8")


def english():
    import gzip
    symbols = json.loads((DOCS / "models/sakhiya-laya-en/config.json").read_text(encoding="utf-8"))["symbols"]
    js = (DOCS / "voca_frontend.js").read_text(encoding="utf-8")
    raw = js[js.index("const RAW_EN76_LEX = ") + len("const RAW_EN76_LEX = "):]
    raw = raw[: raw.index("};") + 1]
    raw_lex = json.loads(subprocess.check_output(["node", "-e", f"console.log(JSON.stringify({raw}))"]))
    # Decode SLX1 binary lexicon (docs/data/en_lexicon.v1.bin.gz) matching lookupEn76 precedence:
    # EN76_LEX_OVERRIDES > en_lexicon.v1.bin.gz > RAW_EN76_LEX
    lex = {}
    with gzip.open(DOCS / "data/en_lexicon.v1.bin.gz", "rb") as f:
        header = f.readline()
        assert header == b"SLX1\n", f"unexpected SLX1 header: {header!r}"
        for line in f:
            line = line.rstrip(b"\n")
            if not line or b"\t" not in line:
                continue
            w_b, p_b = line.split(b"\t", 1)
            w = w_b.decode("utf-8").lower()
            toks = []
            for byte in p_b:
                code = byte - 32
                st = code // 60
                sym_id = 17 + (code - st * 60)
                ph = symbols[sym_id]
                toks.append(("ˈ" if st == 1 else "ˌ" if st == 2 else "") + ph)
            lex[w] = " ".join(toks)
    for w, p in raw_lex.items():
        lex.setdefault(w.lower(), p)
    m_ov = re.search(r"for \(const \[k, spec\] of Object\.entries\((\{[^\n]+\})\)\) EN76_LEX_OVERRIDES\[k\]", js)
    if m_ov:
        for w, p in json.loads(m_ov.group(1)).items():
            lex[w.lower()] = p
    used = sorted({t.lstrip("ˈˌ") for p in lex.values() for t in p.split()} & set(symbols), key=symbols.index)
    assert 0x21 + 3 * len(used) < 256
    rows = []
    for w, p in lex.items():
        if not re.fullmatch(r"[a-z][a-z'\-]*", w):
            continue
        code = bytearray()
        for t in p.split():
            s = 1 if t[0] == "ˈ" else 2 if t[0] == "ˌ" else 0
            if t.lstrip("ˈˌ") in used:
                code.append(0x21 + used.index(t.lstrip("ˈˌ")) + s * len(used))
        rows.append(w.encode() + b"\t" + bytes(code) + b"\n")
    rows.sort(key=lambda r: r.split(b"\t")[0])
    (OUT / "data/english.lex").write_bytes((" ".join(used)).encode() + b"\n" + b"".join(rows))
    print("english.lex", len(rows), "words", len(used), "phones", (OUT / "data/english.lex").stat().st_size, "bytes")


if __name__ == "__main__":
    nepali(Path(sys.argv[1]))
    joints()
    tidy()
    english()

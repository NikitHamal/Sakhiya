"""Makes the add-on's text data: build_text.py TTS_REPO

nepali.py is taken from the G2P the voices were trained with (sakhiya/g2p.py and sakhiya/voca/frontend.py), plus the
words the website added later. english.lex holds the website's English lexicon, one byte per phone, sorted.
"""
import gzip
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


_BI81_TO_EN76 = {
    "t̪": "t", "d̪": "d", "g": "ɡ", "r": "ɾ",
    "ɑ": "ɑː", "u": "uː", "o": "oː", "ɜ": "ɜː",
}
_RAW_EN_LEX_OVERRIDES = ("putting", "kinda", "mic", "tissue", "ma")


def _extract_js_object(js, const_name):
    marker = f"const {const_name} = "
    raw = js[js.index(marker) + len(marker):]
    raw = raw[: raw.index("};") + 1]
    return json.loads(subprocess.check_output(["node", "-e", f"console.log(JSON.stringify({raw}))"]))


def _bi81_spec_to_en76(spec):
    toks = spec.split()
    out = []
    i = 0
    while i < len(toks):
        t = toks[i]
        st = t[0] if t[:1] in ("ˈ", "ˌ") else ""
        ph = t.lstrip("ˈˌ")
        if ph == "ɜ" and i + 1 < len(toks) and toks[i + 1].lstrip("ˈˌ") == "ɹ":
            out.append(st + "ɜː")
            i += 2
            continue
        out.append(st + _BI81_TO_EN76.get(ph, ph))
        i += 1
    return " ".join(out)


def english():
    symbols = json.loads((DOCS / "models/sakhiya-laya-en/config.json").read_text(encoding="utf-8"))["symbols"]
    js = (DOCS / "voca_frontend.js").read_text(encoding="utf-8")
    lex = _extract_js_object(js, "RAW_EN76_LEX")
    raw_en_lex = _extract_js_object(js, "RAW_EN_LEX")
    for w in _RAW_EN_LEX_OVERRIDES:
        if w in raw_en_lex and w not in lex:
            lex[w] = _bi81_spec_to_en76(raw_en_lex[w])
    raw_bin = gzip.decompress((DOCS / "data/en_lexicon.v2.bin.gz").read_bytes())
    assert raw_bin.startswith(b"SLX1\n"), "en_lexicon.v2.bin.gz must be SLX1 format"
    for row in raw_bin[5:].splitlines():
        if b"\t" not in row:
            continue
        w_bytes, code_bytes = row.split(b"\t", 1)
        w = w_bytes.decode("ascii").lower()
        if w in lex:
            continue
        toks = []
        for b in code_bytes:
            c = b - 32
            st = c // 60
            sym_id = 17 + (c - st * 60)
            prefix = "ˈ" if st == 1 else ("ˌ" if st == 2 else "")
            toks.append(prefix + symbols[sym_id])
        lex[w] = " ".join(toks)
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

"""Pack docs/data/en_lexicon.tsv into the smaller docs/data/en_lexicon.bin.gz that the website downloads.

    python3 tools/pack_en_lexicon.py [--check]

The packed file is "SLX1", then one line per word in byte order: word, tab, one byte per phoneme (32 + 60 * stress + symbol - 17).
Run it after every change to the .tsv. Browsers that cannot unpack gzip read the .tsv.
"""
import gzip
import json
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
SRC, OUT = DOCS / "data/en_lexicon.tsv", DOCS / "data/en_lexicon.bin.gz"
FIRST = 17  # the symbols before this one are marks, not phonemes


def pack():
    js = (DOCS / "voca_frontend.js").read_text(encoding="utf-8")
    symbols = json.loads(re.search(r"const EN76_SYMS = (\[.*?\]);", js)[1])
    assert len(symbols) - FIRST <= 60, "too many symbols for one byte"
    code = {s: i - FIRST for i, s in enumerate(symbols) if i >= FIRST}
    rows, bad = {}, []
    for line in SRC.read_text(encoding="utf-8").splitlines():
        w, _, p = line.partition("\t")
        w = w.lower()
        if not w or not p or w in rows:
            continue
        try:
            rows[w] = bytes(32 + 60 * "ˈˌ".find(t[0]) + 60 + code[t.lstrip("ˈˌ")] for t in p.split())
        except KeyError:
            bad.append(line)
    if bad:
        sys.exit("phonemes the voice does not have:\n" + "\n".join(bad[:20]))
    return b"SLX1\n" + b"".join(k + b"\t" + v + b"\n" for k, v in sorted((w.encode("ascii"), v) for w, v in rows.items())), len(rows)


if __name__ == "__main__":
    data, n = pack()
    if "--check" in sys.argv:
        if not OUT.exists() or gzip.decompress(OUT.read_bytes()) != data:
            sys.exit("en_lexicon.bin.gz is out of date: run python3 tools/pack_en_lexicon.py")
        print("en_lexicon.bin.gz matches,", n, "words")
    else:
        OUT.write_bytes(gzip.compress(data, 9, mtime=0))
        print(n, "words,", len(data), "bytes,", OUT.stat().st_size, "gzipped")

"""Adds the words of names.txt and words.txt, and British spellings, to the canonical English lexicon in tts and rebuilds en_lexicon.v2.bin.gz.

python nvda/tools/build_words.py [/path/to/tts], then build_text.py. Running it again changes nothing.
"""
import gzip
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "docs/data"
OUT = HERE.parent / "addon/synthDrivers/sakhiya"
sys.path.insert(0, str(OUT))

from text.joints import say  # noqa: E402
from text.names import anglicise  # noqa: E402

# the dictionary already says these well
KEEP = frozenset("joshi pandey shah nepali kathmandu lumbini maya mohan sarkar shiva namaste roti didi ghee mishra raj hari krishna sharma vishnu buddhist jha".split())


def spec(seq):
    return " ".join(("ˈ" if s else "") + p for p, s in seq)


# ---- British spelling ----

OUR = "col fav hon lab neighb behavi flav hum harb rum vap parl sav endeav arm cand clam od rig tum val vig splend savi demean ranc arb ferv".split()
SWAPS = [(re.compile(r"(?:(?<!s)|(?<=phas)|(?<=thes)|(?<=pris)|(?<=claus))iz(e[ds]?|er[s]?|ing|ation[s]?|ational)$"), r"is\1"), (re.compile(r"iza(tion[s]?|tional)$"), r"isa\1"), (re.compile(r"lyz(e[ds]?|ing|er[s]?)$"), r"lys\1"),
         (re.compile(r"^(%s)or" % "|".join(OUR)), r"\1our"),
         (re.compile(r"^(trave|cance|counse|mode|labe|signa|leve|fue|channe|marsha|dia|que|quarre|equa|pane|marve|fune|initia|tota|riva)l(ed|ing|er|ers|or|ors)$"), r"\1ll\2"),
         (re.compile(r"^(milli|centi|kilo|)(met|lit)er(s?)$"), r"\1\2re\3"), (re.compile(r"^(cent|theat|fib|calib|lust|spect|meag|sab|epicent)er(s?)$"), r"\1re\2"),
         (re.compile(r"^(def|off|pret)ense(s?)$"), r"\1ence\2"), (re.compile(r"^(licens)e$"), "licence"),
         (re.compile(r"^(p)ed(iatr)"), r"\1aed\2"), (re.compile(r"^anem"), "anaem"), (re.compile(r"^hem(o|at)"), r"haem\1"), (re.compile(r"^fet(us|al)"), r"foet\1"), (re.compile(r"^esthe"), "aesthe"),
         (re.compile(r"^anesth"), "anaesth"), (re.compile(r"^orthoped"), "orthopaed"), (re.compile(r"^gynec"), "gynaec"), (re.compile(r"^leukem"), "leukaem"), (re.compile(r"^diarrhe"), "diarrhoe"), (re.compile(r"^mold(?!o)"), "mould")]


def british(lex):
    out = {}
    for w, p in lex.items():
        for rx, by in SWAPS:
            b = rx.sub(by, w)
            if b != w and b not in lex:
                out[b] = p
    return out


def main(tts_dir=None):
    tts_root = Path(tts_dir) if tts_dir else HERE.parents[2] / "tts"
    path = tts_root / "data" / "en_lexicon.v2.tsv.gz"
    builder = tts_root / "scripts" / "build_en_lexicon.py"
    if not path.exists():
        sys.exit(
            f"Canonical lexicon not found at {path}. "
            "Pass the NikitHamal/tts checkout path: python3 nvda/tools/build_words.py /path/to/tts"
        )
    lex = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            w, _, p = line.rstrip("\r\n").partition("\t")
            if w and w.lower() not in lex:
                lex[w.lower()] = p
    before = dict(lex)
    names = dict(l.split("\t") for l in (HERE / "names.txt").read_text(encoding="utf-8").splitlines() if l and l[0] != "#")
    words = dict(l.split("\t") for l in (HERE / "words.txt").read_text(encoding="utf-8").splitlines() if l and l[0] != "#")
    lex.update({w: spec(anglicise(say(d), w)) for w, d in names.items() if not (w in KEEP and w in lex)})
    lex.update(words)
    while True:
        more = british(lex)
        if not more:
            break
        lex.update(more)
    if lex != before:
        rows = [f"{w}\t{lex[w]}" for w in sorted(lex)]
        payload = ("\n".join(rows) + "\n").encode("utf-8")
        with gzip.GzipFile(filename="", mode="wb", fileobj=path.open("wb"), compresslevel=9, mtime=0) as gz:
            gz.write(payload)
        subprocess.check_call([
            sys.executable,
            str(builder),
            "--src", str(path),
            "--out-tsv-gz", str(path),
            "--out-bin-gz", str(tts_root / "docs" / "data" / "en_lexicon.v2.bin.gz"),
            "--copy-bin-to", str(DATA / "en_lexicon.v2.bin.gz"),
            "--verify",
        ])
    (OUT / "data/names.tsv").write_text("\n" + "".join("%s\t%s\n" % x for x in sorted(names.items())), encoding="utf-8")
    changed = [w for w in lex if before.get(w) != lex[w]]
    print(len(before), "->", len(lex), "words,", len(changed), "new or changed;", len(names), "names")
    return lex, before


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

"""The text front end: the 70-word pronunciation benchmark, agreement with the website, and what a screen reader throws at it.

    python3 tests/test_text.py [TTS_REPO]
"""
import json
import random
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "addon/synthDrivers/sakhiya"))
import text as T  # noqa: E402
from text import english, nepali  # noqa: E402

DOCS = HERE.parent.parent / "docs"
bad = 0


def check(name, ok, note=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, note)


def said(x, **kw):
    return " / ".join(p.lang + ":" + "".join(p.phones) for p in T.pieces([x] if isinstance(x, str) else x, **kw)[0])


def gold():
    src = (Path(sys.argv[1]) / "sakhiya/voca/frontend.py").read_text(encoding="utf-8")
    ns = {}
    exec("GOLD" + src[src.index("_BENCHMARK_70 = ["):].split("\n]\n")[0].replace("_BENCHMARK_70", "") + "\n]", ns)
    wrong = [w for _, w, want in ns["GOLD"] if list(nepali.g2p_v4_word(w)) != want]
    check("70-word benchmark", not wrong, "%d words %s" % (len(ns["GOLD"]), wrong))


def website():
    words = sorted(set(json.loads((DOCS / "data/frontend.json").read_text(encoding="utf-8"))["ne"].values()))
    en = [w.split("\t")[0] for w in (DOCS / "data/en_lexicon.tsv").read_text(encoding="utf-8").splitlines()]
    random.Random(1).shuffle(en)
    en = en[:4000]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "in.json").write_text(json.dumps([words, en]))
        subprocess.run(["node", str(HERE / "site_text.cjs"), d + "/in.json", d + "/out.json"], check=True)
        ne_site, en_site, stress = json.loads((Path(d) / "out.json").read_text())
    diff = [(w, s) for w, s in zip(words, ne_site) if " ".join(p for p, _ in T._nepali_phones(w)) != s]
    check("Nepali words say what the website says", len(diff) <= 6, "%d words, different: %s" % (len(words), diff[:5]))
    diff = [w for w, p, s in zip(words, ne_site, stress) if " ".join(q for q, _ in T._nepali_phones(w)) == p and "".join(str(q) for _, q in T._nepali_phones(w)) != s]
    check("and stress them alike", not diff, "different: %s" % diff[:5])
    diff = [(w, s) for w, s in zip(en, en_site) if w not in english.EXTRA and len(w) > 1 and " ".join(p for p, _ in english.word(w)) != s.rstrip(" '")]
    check("English words say what the website says", not diff, "%d words, different: %s" % (len(en), diff[:5]))


SAYS = [
    ("नमस्ते", "ne:nʌmʌst̪e"),
    ("I am here", "en:aɪ<sp>æm<sp>hiːɹ"),
    (["नमस्ते", "link"], "ne:nʌmʌst̪e / en:lɪŋk"),
    ("Facebookमा", "ne:pʰesbukma"),
    ("25%", "ne:pʌtstsis|prʌt̪iʃʌt̪"),
    ("5:30 PM", "en:faɪv<sp>θɜːdiː<sp>piːɛm"),
    ("NVDA", "en:ɛnviːdiːeɪ"),
    ("checkbox", "en:tʃɛkbɑːks"),
    ("तापक्रम -५", "ne:t̪apkrʌm|mainʌs|pãts"),
    ("timi kasto chau", "ne:t̪imi|kʌst̪o|tsʰʌu"),
    ("Volume 50", "en:vɑːljuːm<sp>fɪfti"),
    ("cap A", "en:kæp<sp>eɪ"), ("a file", "en:ə<sp>faɪl"), ("१२", "ne:baɾʌ".replace("ɾ", "r")),
    ("", ""), ("   ", ""), ("...", ""), ("😀", ""), ("،؛", ""), ("\u200d", ""), ("(", ""),
]


# words written together are said as their parts are; (joined, the parts, what stands between them)
JOINED = [("हेलिकप्टरमार्फत", "हेलिकप्टर", "मार्फत", "|"), ("राजनीतिको", "राजनीति", "को", ""), ("नगरपालिकाको", "नगरपालिका", "को", ""), ("मोटरसाइकल", "मोटर", "साइकल", "")]
SAME = [("५ कि.मि.", "५ किलोमिटर"), ("९ः३० बजे", "९:३० बजे"), ("९.३० बजे", "९:३० बजे"), ("₹५०", "रु ५०"), ("एस.एल.सी.", "एसएलसी")]


def joined():
    say = lambda w: "".join(p for p, _ in T._nepali_phones(w))
    for w, a, b, gap in JOINED:
        check(w, say(w) == say(a) + gap + say(b), "%s, %s + %s" % (say(w), say(a), say(b)))
    for w in "हटाउन जानकारी जबरजस्ती परोपकार व्यवस्थित".split():
        check(w + " is one word", T.joints.seam(w) is None)
    for a, b in SAME:
        check("%s is %s" % (a, b), said(a + " छ") == said(b + " छ"), said(a + " छ"))
    for w, n in (("हेलिकप्टरबाट", 5), ("इजिप्ट", 2), ("माइक्रोसफ्ट", 7)):
        check("the vowel before the p of %s is stressed" % w, T._nepali_phones(w)[n][1] == 1, T._nepali_phones(w))


def letters():
    for c in "कठझnews":
        p, = T.characters(c)
        check("only the first %s is heard" % c, p.keep and p.phones[:p.keep] and (p.lang == "en" or p.phones[p.keep] == "|"), p.phones)
    check("words are heard whole", all(p.keep is None for p in T.pieces(["नमस्ते hello"])[0]))


def behaviour():
    for x, want in SAYS:
        got, want = unicodedata.normalize("NFC", said(x)), unicodedata.normalize("NFC", want)
        check(repr(x), got == want, "" if got == want else "said %s, not %s" % (got, want))
    # छ typed as x, chh or ch
    for typed, meant in (("xa", "छ"), ("xaina", "छैन"), ("xan", "छन्"), ("garxa", "गर्छ"), ("garxau", "गर्छौ"), ("janchhan", "जान्छन्"), ("xoro xito aayo", "छोरो छिटो आयो"), ("ma ghar janxu", "म घर जान्छु"), ("k garxau", "के गर्छौ")):
        check(typed, said(typed) == said(meant), "" if said(typed) == said(meant) else "said %s, not %s" % (said(typed), said(meant)))
    for w in "xerox taxi alexa texas linux relax excel xiaomi xbox next".split():
        if not said(w).startswith("en:"):
            check("English word " + w, False, said(w))
    check("file xaina", said("file xaina").startswith("ne:pʰ"), said("file xaina"))
    check("English in the Nepali voice", said("Save file", english_voice=False).startswith("ne:"), said("Save file", english_voice=False))
    for c in "अआइईउऊऋएऐओऔकखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहािीुूृेैोौंँः्।०१२३४५६७८९abcdefghijklmnopqrstuvwxyzABCXYZ0123456789":
        if not T.characters(c) or not T.characters(c, False):
            check("character " + c, False)
    names = {"".join(T.characters(c)[0].phones) for c in "इईउऊशषसकखगघ"}
    check("letters that sound alike have their own names", len(names) == 11)


def marks_and_noise():
    """Index marks must all come back, once and in order, whatever the text is; and nothing may raise or use an unknown phone."""
    rnd = random.Random(3)
    sym = {v: set(json.loads((DOCS / "models" / m / "config.json").read_text(encoding="utf-8"))["symbols"]) for v, m in (("ne", "sakhiya-laya"), ("en", "sakhiya-laya-en"))}
    bits = ["नमस्ते", "घर", "जान्छु।", "Chrome", "is", "open.", "५", "12", "3.5", ",", "?", "...", "(", ")", "-", "रु.", "Dr.", "😀", "\n", "क्", "ा", "http://a.b/c?d=1", "ma", "ho",
            "don't", "WI-FI", "x", "\u200d", "०.", "1,234,567", "99999999999999999", "£5", "5th", "²", "ß", "é", "中", "A.B.", "'", "--", "एन", "#", "1.2.3.4", "00:00", "$", "%", "5 km/h"]
    for n in range(6000):
        parts, want = [], []
        for _ in range(rnd.randint(1, 8)):
            if rnd.random() < 0.35:
                want.append(len(want) + 1)
                parts.append(want[-1])
            parts.append("".join(rnd.choice(bits) + rnd.choice(["", " ", " "]) for _ in range(rnd.randint(0, 9))))
        for english_voice in (True, False):
            got, left = T.pieces(parts, english_voice)
            back = [i for p in got for i, _ in p.marks] + left
            fine = back == want and all(set(p.phones) <= sym[p.lang] and len(p.phones) == len(p.stress) and all(0 <= at <= len(p.phones) for _, at in p.marks) for p in got)
            if not fine:
                return check("marks and random text", False, repr(parts) + repr(got) + repr(left))
    check("marks and random text", True, "12000 sequences")


def speed():
    texts = ["नेपालको राजधानी काठमाडौँ हिमालको काखमा रहेको एउटा ऐतिहासिक सहर हो।", "Desktop list Recycle Bin 1 of 25", "Settings button", "आज २०८३ साल पुष ८ गते, बिहान ८:३० बजे।"]
    t = time.perf_counter()
    for x in texts:
        T.pieces([x])
    cold = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(100):
        for x in texts:
            T.pieces([x])
    warm = (time.perf_counter() - t) / 400
    check("fast enough", warm < 0.002, "%.2f ms a phrase, %.1f ms the first time" % (warm * 1e3, cold * 1e3 / 4))


speed()
if len(sys.argv) > 1:
    gold()
website()
joined()
letters()
behaviour()
marks_and_noise()
sys.exit(1 if bad else 0)

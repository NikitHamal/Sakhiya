"""The text front end: the 70-word pronunciation benchmark, agreement with the website, and what a screen reader throws at it.

    python3 tests/test_text.py [TTS_REPO]
"""
import gzip
import json
import random
import re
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
    en = [r.split(b"\t", 1)[0].decode("ascii") for r in gzip.decompress((DOCS / "data/en_lexicon.v2.bin.gz").read_bytes())[5:].splitlines() if b"\t" in r]
    random.Random(1).shuffle(en)
    en = [w for w in en if w[-1] != "'"][:4000]  # an apostrophe at the end is a quotation mark
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "in.json").write_text(json.dumps([words, en]))
        subprocess.run(["node", str(HERE / "site_text.cjs"), d + "/in.json", d + "/out.json"], check=True)
        ne_site, en_site, stress = json.loads((Path(d) / "out.json").read_text())[:3]
    diff = [(w, s) for w, s in zip(words, ne_site) if w[-1] != "ः" and " ".join(p for p, _ in T._nepali_phones(T.tidy(w))) != s]
    check("Nepali words say what the website says", len(diff) <= 6, "%d words, different: %s" % (len(words), diff[:5]))
    diff = [w for w, p, s in zip(words, ne_site, stress) if " ".join(q for q, _ in T._nepali_phones(T.tidy(w))) == p and "".join(str(q) for _, q in T._nepali_phones(T.tidy(w))) != s]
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
JOINED = [("हेलिकप्टरमार्फत", "हेलिकप्टर", "मार्फत", "|"), ("राजनीतिको", "राजनीति", "को", ""), ("नगरपालिकाको", "नगरपालिका", "को", ""), ("मोटरसाइकल", "मोटर", "साइकल", ""),
          ("यसअघि", "यस", "अघि", "|"), ("वर्षअघिको", "वर्ष", "अघिको", "|"), ("लागुऔषध", "लागु", "औषध", "|"), ("बाबुआमाले", "बाबु", "आमाले", "|"), ("मानवअधिकार", "मानव", "अधिकार", "|")]
SAME = [("५ कि.मि.", "५ किलोमिटर"), ("९ः३० बजे", "९:३० बजे"), ("९.३० बजे", "९:३० बजे"), ("₹५०", "रु ५०"), ("एस.एल.सी.", "एसएलसी")]
# what is typed, and how it is meant; the website and the add-on must both know
MEANT = [
    ("नेपाल प्रा.लि.ले", "नेपाल प्राइभेट लिमिटेडले"),
    ("नेपाल प्रा. लि. को", "नेपाल प्राइभेट लिमिटेडको"),
    ("बैंक लि.", "बैंक लिमिटेड"),
    ("दर्ता ग¥यो", "दर्ता गर्‍यो"),
    ("पु¥याउने", "पुर्‍याउने"),
    ("माेबाइल अाज अाेली", "मोबाइल आज ओली"),
    ("नेपाल-कोरिया सम्बन्ध", "नेपाल कोरिया सम्बन्ध"),
    ("बाँकी रहेन ।", "बाँकी रहेन"),
    ("१हजार", "१ हजार"),
    ("पुस९ गते", "पुस ९ गते"),
    ("आईपी६८", "आईपी ६८"),
    ("६०देखी ७० जना", "६० देखी ७० जना"),
    ("२-१ ले", "२ १ ले"),
    ("१५–१६ जना", "१५ १६ जना"),
    ("१०–२० जना", "१० देखि २० जना"),
    ("८:०० बजेदेखि", "८ बजेदेखि"),
    ("०८१÷८२ मा", "शून्य ८१ ८२ मा"),
    ("२०८१/०८२", "२०८१ ८२"),
    ("०७४ को", "शून्य ७४ को"),
    ("२०८२।९।८", "२०८२-०९-०८"),
    ("आ.व. २०८१", "आर्थिक वर्ष २०८१"),
    ("नं. ९८४१ ३८७१७६", "नं. ९८४१३८७१७६"),
    ("सम्पर्क न. ५", "सम्पर्क नम्बर ५"),
    ("मा.वि. बन्द", "माध्यमिक विद्यालय बन्द"),
    ("जी. पी. शाह", "जी पी शाह"),
    ("न. - ९८४१३८७१७६", "नम्बर ९८४१३८७१७६"),
    ("डा.राम", "डा. राम"),
    ("5G सेवा", "फाइभ जी सेवा"),
    ("४x४", "४ गुणा ४"),
]
COLON = [("एसिया कपः नेपालको जित", 2), ("मन्त्री भन्छन्ः हामी", 2), ("पुनः शुरु भयो", 1), ("पूर्णतः ठीक", 1)]


def sounds(phones):
    return [p for p in phones if p[0].isalpha()]


def meant():
    lines = [x for pair in MEANT for x in pair]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "in.json").write_text(json.dumps([lines, []]))
        subprocess.run(["node", str(HERE / "site_text.cjs"), d + "/in.json", d + "/out.json"], check=True)
        site = [sounds(x.split()) for x in json.loads((Path(d) / "out.json").read_text())[0]]
    ours = [sounds([p for piece in T.pieces([x])[0] for p in piece.phones]) for x in lines]
    for i in range(0, len(lines), 2):
        check("%s is %s" % (lines[i], lines[i + 1]), ours[i] == ours[i + 1] == site[i] == site[i + 1], "%s / %s" % ("".join(ours[i]), "".join(site[i])))
    for x, n in COLON:
        check(x, len(T.pieces([x])[0]) == n, said(x))


def joined():
    say = lambda w: "".join(p for p, _ in T._nepali_phones(T.tidy(w)))
    for w, a, b, gap in JOINED:
        check(w, say(w) == say(a) + gap + say(b), "%s, %s + %s" % (say(w), say(a), say(b)))
    for w in "हटाउन जानकारी जबरजस्ती परोपकार व्यवस्थित".split():
        check(w + " is one word", T.joints.seam(w) is None)
    for a, b in SAME:
        check("%s is %s" % (a, b), said(a + " छ") == said(b + " छ"), said(a + " छ"))
    for w, n in (("हेलिकप्टरबाट", 5), ("इजिप्ट", 2), ("माइक्रोसफ्ट", 7)):
        check("the vowel before the p of %s is stressed" % w, T._nepali_phones(T.tidy(w))[n][1] == 1, T._nepali_phones(T.tidy(w)))


# Nepali names, British spellings and what NVDA itself says, in the English voice
ENGLISH = {
    "Shrestha": "ʃɹɛstə", "Adhikari": "ədɪkɑːɹi", "Thapa": "tɑːpə", "Chitwan": "tʃɪtwən", "Rajbhandari": "ɹɑːdʒbəndɑːɹi", "Ram": "ɹɑːm", "RAM": "ɹæm", "Thamserku": "təmsɛɹkuː", "Prasiddha": "pɹəsɪddə",
    "organised": "ɔːɹɡənaɪzd", "colours": "kʌlɚz", "litres": "liːtɚz", "travelling": "tɹævəlɪŋ", "trekkers": "tɹɛkɚz", "Ncell": "ɛnsɛl",
}


def names():
    for w, want in ENGLISH.items():
        got = "".join(p for p, _ in english.word(w))
        check("%s in English" % w, got == want, "" if got == want else "said %s, not %s" % (got, want))
    listed = [l.split("\t") for l in (HERE.parent / "tools/names.txt").read_text(encoding="utf-8").splitlines() if l and l[0] != "#"]
    more = "Thamserku Jhilmil Ujjwal Dhangra Rajmarga Barahakshetra Subekshya Prasiddha Yamuna Chhaling Tansenpur Bandipur Sukhadi Baneshworma Nagoya".split()
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "in.json").write_text(json.dumps([[w for w, _ in listed], more]))
        subprocess.run(["node", str(HERE / "site_text.cjs"), d + "/in.json", d + "/out.json"], check=True)
        ne, en = json.loads((Path(d) / "out.json").read_text())[:2]
    diff = [w for (w, _), s in zip(listed, ne) if " ".join(p for p, _ in T._nepali_phones(T.roman.to_devanagari(w))) != s]
    check("names in English letters say what the website says", not diff, "%d names, different: %s" % (len(listed), diff[:5]))
    diff = [w for w, s in zip(more, en) if " ".join(p for p, _ in english.word(w)) != s]
    check("and those nobody listed", not diff, "different: %s" % diff)
    check("a name in a Nepali sentence", said("Shrestha ले भने") == said("श्रेष्ठ ले भने"), said("Shrestha ले भने"))
    # the letter rules are for words nobody listed; no dictionary word may go through them
    check("listed words keep their dictionary sound", all(english.known(w) for w in "pizza banana china russia india menu umbrella".split()))


def letters():
    for c in "कठझnews":
        p, = T.characters(c)
        check("%s is said in a sentence of which only it is heard" % c, p.letter and p.phones and p.after and (p.lang == "ne" or p.before[-1] == (".", 0)), p.phones)
    ne, en = T.pieces(["नमस्ते", "hello"])[0]
    check("a lone English word has a lead-in, a Nepali one does not", not ne.before and en.before and en.after and not (ne.letter or en.letter))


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
    for sym in "@/\\+-=%&#*_~^|<>()[]{}:;,.?!'\"`$€£₹":
        if not T.characters(sym, True, "ne") or not T.characters(sym, True, "en"):
            check("symbol " + sym, False)
    bi_syms = set(json.loads((HERE.parent / "addon/synthDrivers/sakhiya/voices/bi81.json").read_text(encoding="utf-8")))
    for sample in (
        "नमस्ते! आजको meeting 5:30 PM मा start हुन्छ?",
        "नमस्ते! आजको meeting तीन बजे start हुन्छ, कृपया समयमै join गर्नुहोला।",
        "cap A, a file, Are you ready?",
        "Hello, world! Turn on the server and check the password.",
        "१२३ @ # %",
    ):
        bi_pieces, _ = T.pieces([sample], bilingual=True)
        ok_bi = bool(bi_pieces) and all(p.lang == "bi81" and set(p.phones) <= bi_syms and len(p.phones) == len(p.stress) for p in bi_pieces)
        check("bi81 pieces: " + sample, ok_bi, repr(bi_pieces))
    # ER (ɜː) maps to rhotic 'ɜ ɹ' in bi81, matching the bilingual frontend
    hello_world = [p for pc in T.pieces(["Hello, world!"], bilingual=True)[0] for p in pc.phones]
    check("bi81 ER rhotic: Hello, world!", hello_world == "h ə l oʊ , w ɜ ɹ l d̪ !".split(), " ".join(hello_world))
    for w in ("world", "first", "third", "her", "were", "work", "learn", "server", "password"):
        wp = [p for p, _ in english.bi81_phones(english.word(w))]
        has_er = any(wp[i:i + 2] == ["ɜ", "ɹ"] for i in range(len(wp) - 1))
        check("bi81 ER word: " + w, has_er and set(wp) <= bi_syms, " ".join(wp))
    # All 23 double-r lexicon words plus putting, kinda, mic, tissue, and ma must match canonical bi81 output
    snap_regs = json.loads((HERE.parent.parent / "eval/fixtures/g2p_parity_snapshot.json").read_text(encoding="utf-8"))["bilingual_en_regressions"]
    double_r_words = (
        "deterrent", "fleuri", "jerris", "mcelmurry", "obeirne",
        "perra", "perras", "perren", "perret", "perrett",
        "perri", "perritt", "perro", "perrodin", "perrot",
        "perrow", "perryman", "perryn", "sirs", "urick",
        "worrall", "worrel", "worrell",
    )
    override_words = ("putting", "kinda", "mic", "tissue", "ma")
    for w in double_r_words + override_words:
        got_bi = english.bi81_phones(english.word(w))
        got_sym = [p for p, _ in got_bi]
        got_st = [s for _, s in got_bi]
        exp_sym = snap_regs[w]["sym"][1:-1]
        exp_st = snap_regs[w]["stress"][1:-1]
        no_double_r = not any(got_sym[i:i + 3] == ["ɜ", "ɹ", "ɹ"] for i in range(len(got_sym) - 2))
        check(
            "bi81 regression: " + w,
            got_sym == exp_sym and got_st == exp_st and no_double_r and set(got_sym) <= bi_syms,
            "got=%s exp=%s" % (" ".join(got_sym), " ".join(exp_sym)),
        )
    # All 23 ɜː ɹ words in en_lexicon.v2.bin.gz emit no doubled ɹ ɹ after ɜ
    en76_syms = json.loads((DOCS / "models/sakhiya-laya-en/config.json").read_text(encoding="utf-8"))["symbols"]
    slx_rows = gzip.decompress((DOCS / "data/en_lexicon.v2.bin.gz").read_bytes())[5:].splitlines()
    er_r_bad = []
    er_r_count = 0
    for row in slx_rows:
        if b"\t" not in row:
            continue
        wb, cb = row.split(b"\t", 1)
        seq = [(en76_syms[17 + ((b - 32) % 60)], (b - 32) // 60) for b in cb]
        phs = [p for p, _ in seq]
        if any(phs[i:i + 2] == ["ɜː", "ɹ"] for i in range(len(phs) - 1)):
            er_r_count += 1
            bp = [p for p, _ in english.bi81_phones(seq)]
            if any(bp[i:i + 3] == ["ɜ", "ɹ", "ɹ"] for i in range(len(bp) - 2)):
                er_r_bad.append((wb.decode("ascii"), " ".join(bp)))
    check("bi81 all ɜː ɹ SLX1 words deduped", er_r_count == 23 and not er_r_bad, f"{er_r_count} words, bad={er_r_bad[:5]}")
    # "and" is said in full by the bilingual voice; the English voice keeps its weak form
    for sample in ("And if you mix them?", "चिया and coffee", "Save the file, and close it.", "black and white"):
        words = " ".join(p for pc in T.pieces([sample], bilingual=True)[0] for p in pc.phones + ["|"]).replace(",", "|").split("|")
        words = [w.strip() for w in words]
        check("bi81 full and: " + sample, "æ n d̪" in words and "ə n d̪" not in words, " | ".join(words))
    weak = [p for pc in T.pieces(["black and white"])[0] for p in pc.phones]
    check("English voice keeps weak and", "æ n d" not in " ".join(weak).split(" <sp> "), " ".join(weak))
    # Mixed-clause comma is retained in bi81 mode
    mixed_comma = T.pieces(["नमस्ते! आजको meeting तीन बजे start हुन्छ, कृपया समयमै join गर्नुहोला।"], bilingual=True)[0]
    check("bi81 mixed-clause comma retained", len(mixed_comma) == 3 and mixed_comma[1].phones[-1] == ",", repr(mixed_comma))
    for ch in "कaAZ09@/?":
        ch_pieces = T.characters(ch, True, "en", bilingual=True)
        ok_ch = bool(ch_pieces) and all(p.lang == "bi81" and set(p.phones) <= bi_syms for p in ch_pieces)
        check("bi81 char: " + ch, ok_ch, repr(ch_pieces))
    ne_sym = {s: "".join(p for p, _ in T._nepali_phones(w)) for s, w in (("@", "एट"), ("#", "ह्यास"), ("\\", "ब्याकस्ल्याश"), ("/", "स्ल्याश"), (".", "डट"))}
    en_sym = {s: "".join(p for p, _ in english.phonemize(w)) for s, w in (("\\", "backslash"), ("/", "slash"), (".", "dot"))}
    bi_en_sym = {s: "".join(p for p, _ in english.bi81_phones(english.phonemize(w))) for s, w in (("\\", "backslash"), ("/", "slash"), (".", "dot"))}
    for bi in (False, True):
        mode = "bi81" if bi else "ne"
        email_pieces, _ = T.pieces(["मेरो email user@gmail.com हो"], bilingual=bi)
        email_str = "".join(p for piece in email_pieces for p in piece.phones)
        check("inline email symbols (%s)" % mode, ne_sym["@"] in email_str and ne_sym["."] in email_str and (not bi or all(set(p.phones) <= bi_syms for p in email_pieces)), email_str)
        tags_pieces, _ = T.pieces(["१२३ @ # %"], bilingual=bi)
        tags_str = "".join(p for piece in tags_pieces for p in piece.phones)
        check("inline @ and # (%s)" % mode, ne_sym["@"] in tags_str and ne_sym["#"] in tags_str and (not bi or all(set(p.phones) <= bi_syms for p in tags_pieces)), tags_str)
    for ev, bi, want_sym, label in (
        (False, False, ne_sym, "ne"),
        (True, False, en_sym, "ne+en"),
        (True, True, bi_en_sym, "bi81"),
    ):
        path_pieces, _ = T.pieces(["फाइल C:\\Users\\test/file.txt मा छ"], english_voice=ev, bilingual=bi)
        path_str = "".join(p for piece in path_pieces for p in piece.phones)
        ok_path = all(want_sym[s] in path_str for s in ("\\", "/", ".")) and (not bi or all(set(p.phones) <= bi_syms for p in path_pieces))
        check("inline path symbols (%s)" % label, ok_path, path_str)
    check("Nepali compound slash stays clean", said("नेपाल/भारत") == said("नेपाल भारत"), said("नेपाल/भारत"))
    check("5 km/h in Nepali voice", said("5 km/h", english_voice=False) == said("५ किलोमिटर प्रति घण्टा", english_voice=False), said("5 km/h", english_voice=False))
    check("NVDA nepali_text keeps v2.0.1 intact", T.nepali_text("v2.0.1") == "v दुई डट शून्य डट एक", T.nepali_text("v2.0.1"))
    check("NVDA english.normalize reads v2.0.1 cleanly", english.normalize("v2.0.1") == "v two point zero point one", english.normalize("v2.0.1"))
    check("NVDA nepali_text omits spoken dot in Hello.world test", "डट" not in T.nepali_text("Hello.world test"), T.nepali_text("Hello.world test"))
    check("NVDA english.normalize omits spoken dot in Hello.world test", "dot" not in english.normalize("Hello.world test"), english.normalize("Hello.world test"))
    check("NVDA nepali_text keeps domain dot in ME@SITE.COM", "एट" in T.nepali_text("ME@SITE.COM") and "डट" in T.nepali_text("ME@SITE.COM"), T.nepali_text("ME@SITE.COM"))
    check("NVDA english.normalize keeps domain dot in ME@SITE.COM", "at" in english.normalize("ME@SITE.COM") and "dot" in english.normalize("ME@SITE.COM"), english.normalize("ME@SITE.COM"))

    # Shared spellSigns parity with docs/voca_frontend.js & eval/test_signs.mjs
    tidy_sign = lambda s, nepali=False: " ".join(T.spell_signs(s, nepali).split())  # noqa: E731
    for raw_s, both_s, ne_s in (
        ("Salt & pepper", "Salt and pepper", "Salt एन्ड pepper"),
        ("Q&A", "Q and A", "Q एन्ड A"),
        ("&", "and", "र"),
        ("राम & सीता", "राम र सीता", "राम र सीता"),
        ("राम&सीता", "राम र सीता", "राम र सीता"),
        ("Tom &amp; Jerry", "Tom and Jerry", "Tom एन्ड Jerry"),
        ("Tom &#38; Jerry", "Tom and Jerry", "Tom एन्ड Jerry"),
        ("a+b=c", "a plus b equals c", "a प्लस b बराबर c"),
        ("५ + ३", "५ प्लस ३", "५ प्लस ३"),
        ("3 × 4", "3 times 4", "3 गुणा 4"),
        ("५ × ३", "५ गुणा ३", "५ गुणा ३"),
        ("me@site.com", "me at site dot com", "me एट site डट com"),
        ("e.g. this. That.", "e.g. this. That.", "e.g. this. That."),
        ("+977", "+977", "+977"),
        ("== heading ==", "== heading ==", "== heading =="),
    ):
        check("spellSigns (bi): " + raw_s, tidy_sign(raw_s) == both_s, tidy_sign(raw_s))
        check("spellSigns (ne): " + raw_s, tidy_sign(raw_s, True) == ne_s, tidy_sign(raw_s, True))
    check("English × reads as times", "times" in english.normalize("3 × 4").split(), english.normalize("3 × 4"))
    check("English &amp; reads as and", "and" in english.normalize("Tom &amp; Jerry").split(), english.normalize("Tom &amp; Jerry"))
    check("English +977 does not read plus", "plus" not in english.normalize("+977").split(), english.normalize("+977"))
    check("English == heading == does not read equals", "equals" not in english.normalize("== heading ==").split(), english.normalize("== heading =="))
    check("Nepali +977 does not read प्लस", "प्लस" not in T.nepali_text("+977").split(), T.nepali_text("+977"))
    check("Nepali == heading == does not read बराबर", "बराबर" not in T.nepali_text("== heading ==").split(), T.nepali_text("== heading =="))

    # bi81 short English lead-in framing and source_lang preservation
    bi_settings, = T.pieces(["Settings"], bilingual=True)[0]
    bi_before_syms = {p for p, _ in bi_settings.before}
    bi_after_syms = {p for p, _ in bi_settings.after}
    check(
        "bi81 short English UI label is said on its own, with a full stop",
        bi_settings.lang == "bi81"
        and bi_settings.source_lang == "en"
        and not bi_settings.before
        and bi_settings.after == ((".", 0),)
        and bi_before_syms <= bi_syms
        and bi_after_syms <= bi_syms,
        repr((bi_settings.before, bi_settings.after)),
    )
    bi_two, = T.pieces(["Save file"], bilingual=True)[0]
    check(
        "bi81 two-word English label is said on its own, with a full stop",
        bi_two.source_lang == "en" and bi_two.phones.count("|") == 1 and not bi_two.before and bi_two.after == ((".", 0),),
        repr((bi_two.phones, bi_two.before, bi_two.after)),
    )
    bi_long, = T.pieces(["No next heading"], bilingual=True)[0]
    check(
        "bi81 multi-word English phrase gets comma lead-in",
        bi_long.source_lang == "en" and bi_long.phones.count("|") >= 2 and bi_long.before[-1] == (",", 0) and not bi_long.after,
        repr((bi_long.before, bi_long.after)),
    )
    bi_ne, bi_en = T.pieces(["नमस्ते", "Settings"], bilingual=True)[0]
    check(
        "bi81 Nepali piece and a following English word have no lead-in",
        bi_ne.source_lang == "ne" and not bi_ne.before and not bi_ne.after and bi_en.source_lang == "en" and not bi_en.before and bi_en.after == ((".", 0),),
        repr((bi_ne.before, bi_en.before, bi_en.after)),
    )
    vowels_default = {w: "".join(T.pieces([w], bilingual=True)[0][0].phones) for w in ("home", "phone", "scale", "roll", "Home button")}
    check(
        "by default (retrained checkpoints), diphthongs are preserved without two-part vowel rewriting",
        "oʊm" in vowels_default["home"] and "oʊn" in vowels_default["phone"] and "eɪl" in vowels_default["scale"] and "oʊl" in vowels_default["roll"] and "oʊm" in vowels_default["Home button"],
        vowels_default,
    )
    vowels_legacy = {w: "".join(T.pieces([w], bilingual=True, legacy_two_part_vowels=True)[0][0].phones) for w in ("home", "phone", "scale", "roll", "Home button")}
    check(
        "with legacy_two_part_vowels=True, a long vowel before m, n or l is spelled in two parts, in a word on its own only",
        "ʌum" in vowels_legacy["home"] and "ʌun" in vowels_legacy["phone"] and "eɪil" in vowels_legacy["scale"] and "oʊl" in vowels_legacy["roll"] and "oʊm" in vowels_legacy["Home button"],
        vowels_legacy,
    )
    marked, = T.pieces(["home"], bilingual=True, legacy_two_part_vowels=True)[0]
    check("and its stress stays on the first part", len(marked.phones) == len(marked.stress) and marked.stress[marked.phones.index("ʌ")] == 1, marked)
    clean_word, = T.pieces(["home"], bilingual=True, eval_clean=True, legacy_two_part_vowels=True)[0]
    clean_letter, = T.characters("A", True, "en", bilingual=True, eval_clean=True)
    check(
        "eval_clean=True bypasses lead-in, trailing period, and legacy vowel splitting",
        not clean_word.before and not clean_word.after and "oʊm" in "".join(clean_word.phones) and not clean_letter.before and not clean_letter.after,
        repr((clean_word, clean_letter)),
    )
    bi_ne_en, = T.pieces(["Settings"], english_voice=False, bilingual=True)[0]
    check(
        "bi81 honors english_voice=False for Nepali-accented reading",
        bi_ne_en.lang == "bi81" and bi_ne_en.source_lang == "ne" and not bi_ne_en.before and set(bi_ne_en.phones) <= bi_syms,
        repr(bi_ne_en),
    )
    bi_ch_ne, = T.characters("a", english_voice=False, bilingual=True)
    check(
        "bi81 characters honor english_voice=False",
        bi_ch_ne.lang == "bi81" and bi_ch_ne.source_lang == "ne" and set(bi_ch_ne.phones) <= bi_syms and {p for p, _ in bi_ch_ne.before} <= bi_syms,
        repr(bi_ch_ne),
    )


def numbers():
    """Money, commas after numbers, units, decades: the website's eval/test_sdk.mjs reads the same list."""
    want = json.loads((HERE.parent.parent / "eval/fixtures/number_reading.json").read_text(encoding="utf-8"))
    for lang, read in (("en", english.normalize), ("ne", lambda x: T.nepali_text(T.tidy(x)))):
        wrong = [(x, " ".join(read(x).split()), w) for x, w in want[lang] if re.sub(r",\s*", ", ", " ".join(read(x).split())).lower() != re.sub(r",\s*", ", ", w).lower()]
        check("numbers and money, " + lang, not wrong, "%d texts, wrong: %s" % (len(want[lang]), wrong))
    # Gregorian (< 2050) vs Bikram Sambat (>= 2050) ISO dates, plural acronyms, English ordinals (1st..21st), and Latin abbreviations
    ne_cases = [
        ("2026-12-24", "दुई हजार छब्बिस डिसेम्बर चौबिस"),
        ("2024-07-04", "दुई हजार चौबिस जुलाई चार"),
        ("2082-01-15", "दुई हजार बयासी साल बैशाख पन्ध्र गते"),
        ("२०८२-०१-१५", "दुई हजार बयासी साल बैशाख पन्ध्र गते"),
        ("APIs", "ए पी आईज"),
        ("GPUs", "जी पी युज"),
        ("CPUs", "सी पी युज"),
        ("URLs", "यु आर एलज"),
        ("PDFs", "पी डी एफज"),
        ("1st", "पहिलो"), ("2nd", "दोस्रो"), ("3rd", "तेस्रो"), ("4th", "चौथो"), ("5th", "पाँचौँ"),
        ("6th", "छैटौँ"), ("7th", "सातौँ"), ("8th", "आठौँ"), ("9th", "नवौँ"), ("10th", "दशौँ"),
        ("11th", "एघारौँ"), ("12th", "बाह्रौँ"), ("13th", "तेह्रौँ"), ("14th", "चौधौँ"), ("15th", "पन्ध्रौँ"),
        ("16th", "सोह्रौँ"), ("17th", "सत्रौँ"), ("18th", "अठारौँ"), ("19th", "उन्नाइसौँ"), ("20th", "बिसौँ"),
        ("21st", "एक्काइसौँ"),
        ("No. 5", "नम्बर पाँच"),
        ("I said no.", "I said no."),
        ("Dr. Sharma", "डाक्टर Sharma"),
        ("St. Xavier", "सेन्ट Xavier"),
        ("Main St.", "Main St."),
        ("A.St. Xavier", "A.St. Xavier"),
    ]
    wrong_ne = [(x, " ".join(T.nepali_text(T.tidy(x)).split()), w) for x, w in ne_cases if " ".join(T.nepali_text(T.tidy(x)).split()) != w]
    check("dates, plural acronyms, ordinals, and Latin abbreviations", not wrong_ne, "%d cases, wrong: %s" % (len(ne_cases), wrong_ne))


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


def english_in_nepali():
    """English words and letters in the Nepali voices are said alike by the website and the add-on."""
    want = {"b": "bi", "w": "ɖʌbʌlju", "x": "eks", "Facebook": "pʰesbuk", "file": "pʰail", "Google": "gugʌl", "Lite": "laiʈ", "news": "njudz", "NVDA": "enbʱiɖie", "police": "pulis"}
    words = list(want) + "computer settings folder data camera application notification download keyboard password internet menu account language PDF USB YouTube online printer digital".split() + list("acdefghijklmnopqrstuvyz")
    roman = ["timi kasto chau", "k garne", "xa", "ma ghar jaanchhu", "namaste", "bazar", "khana khayau"]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "in.json").write_text(json.dumps([[], [], words, roman]))
        subprocess.run(["node", str(HERE / "site_text.cjs"), d + "/in.json", d + "/out.json"], check=True)
        site, left = json.loads((Path(d) / "out.json").read_text())[3:]
    ours = ["".join(p for p, _ in english.nepali_word(w)) for w in words]
    diff = [(w, a, b) for w, a, b in zip(words, ours, site) if a != b or want.get(w, a) != a]
    check("English in the Nepali voices", not diff, "%d words, different: %s" % (len(words), diff[:5]))
    check("Nepali in English letters is not taken for English", left == roman, left)


speed()
english_in_nepali()
if len(sys.argv) > 1:
    gold()
website()
joined()
names()
meant()
letters()
behaviour()
numbers()
marks_and_noise()
sys.exit(1 if bad else 0)

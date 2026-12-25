"""Nepali typed in English letters ("timi kasto chau"), as people write it in chats."""
import os
import re

from . import english, names

_CONS = {"chh": "छ", "ch": "च", "kh": "ख", "gh": "घ", "jh": "झ", "th": "थ", "dh": "ध", "ph": "फ", "bh": "भ", "sh": "श", "k": "क", "g": "ग", "c": "क", "j": "ज",
         "t": "त", "d": "द", "n": "न", "p": "प", "b": "ब", "m": "म", "y": "य", "r": "र", "l": "ल", "w": "व", "v": "भ", "s": "स", "h": "ह", "f": "फ", "z": "ज", "q": "क", "x": "छ"}
_VOW = {"aa": ("आ", "ा"), "ai": ("ऐ", "ै"), "au": ("औ", "ौ"), "ee": ("ई", "ी"), "ii": ("ई", "ी"), "oo": ("ऊ", "ू"), "uu": ("ऊ", "ू"), "a": ("अ", ""), "i": ("इ", "ि"),
        "u": ("उ", "ु"), "e": ("ए", "े"), "o": ("ओ", "ो")}
_SPLIT = re.compile("|".join(sorted(list(_CONS) + list(_VOW), key=len, reverse=True)))
_ENDINGS = (("sanga", "सँग"), ("haru", "हरू"), ("bata", "बाट"), ("lai", "लाई"), ("ma", "मा"), ("ko", "को"), ("ka", "का"), ("ki", "की"), ("le", "ले"))

# words that are Nepali and not English; two of them, or one in a short text, mark the text as Nepali
_SURE = frozenset("""chha chhu chu chhan chau chhau xa xu xau hoina haina chhaina chaina hunxa hunchha huncha hudaina garchhu garchu garne garnu gareko garyo garxu
mero hamro timro timi tapai tapain hajur sathi ghar gaun thau namaste dhanyabad dhanyabaad lai bata sanga pani tara kina kasto kata kahile kasari kati bholi aaja
hijo bihana ramro ramrai mitho ekdam dherai thulo naya purano kura vayo bhayo thiyo hola huncha hunu gara garnus aunu aau janu gako gayo aayo khana khanu khayo
malai timilai usle maile tyo yesto testo yo ani kei kehi bhane bhanne chaina hernu hera didi bhai dai bahini aama buwa nepali""".split())
_SURE |= frozenset("xan xas xaun xoro xora xori xito xata janchha janchhu garchha dinchha".split())
_WEAK = frozenset("ho ma ko le ke ra ta na ni la ka ki ya hai cha chan tar u aba sab k".split())
# English words that turn up in Nepali chats and keep their English sound there
_ENGLISH = frozenset("""file files folder phone mobile wifi internet message messages meeting office computer laptop screen email mail link password account video photo
photos picture call online offline network data app update download upload school college class exam result bus ticket bank time date free busy sorry please thanks okay
yes no good nice love happy birthday game team match movie music song send reply check open close save delete problem system website page button menu settings""".split())

# छ is written x, chh or ch; the verb endings made with it
_CHA = {"xa": "छ", "xu": "छु", "xau": "छौ", "xaun": "छौँ", "xan": "छन्", "xas": "छस्", "xin": "छिन्"}
_FORMS = {"xaina": "छैन", "xainan": "छैनन्", "xainau": "छैनौ", "xainas": "छैनस्", "xaaina": "छैन", "xito": "छिटो", "xoro": "छोरो", "xora": "छोरा", "xori": "छोरी",
          "xata": "छाता", "xaati": "छाती", "xati": "छाती", "paxi": "पछि", "paxadi": "पछाडि", "maxa": "माछा", "xuti": "छुट्टी", "xutti": "छुट्टी"}
_STEMS = {"jan": "जान्", "jaan": "जान्", "aun": "आउँ", "aaun": "आउँ", "au": "आउँ", "aau": "आउँ", "hun": "हुन्", "khan": "खान्", "khaan": "खान्", "gar": "गर्", "din": "दिन्", "lin": "लिन्",
          "bas": "बस्", "lag": "लाग्", "laag": "लाग्", "bhan": "भन्", "van": "भन्", "par": "पर्", "sak": "सक्", "her": "हेर्", "sun": "सुन्", "man": "मान्", "rakh": "राख्",
          "padh": "पढ्", "pad": "पढ्", "lekh": "लेख्", "khel": "खेल्", "bol": "बोल्", "sut": "सुत्", "dekh": "देख्", "paun": "पाउँ", "pau": "पाउँ", "chahan": "चाहन्", "sik": "सिक्",
          "sod": "सोध्", "sodh": "सोध्", "aai": "आइ", "ra": "रह", "bujh": "बुझ्", "kin": "किन्", "hin": "हिँड्", "hid": "हिँड्", "hind": "हिँड्", "chalau": "चलाउँ", "pathau": "पठाउँ"}
_ENDING = re.compile("(" + "|".join(sorted(_CHA, key=len, reverse=True)) + ")$")
_FOREIGN = re.compile("xi[ao]|xm|xb|xp|xender")
_words = None


def _cha_word(w):
    """Devanagari of a word made with छ (xaina, garxu, janchhan), or None."""
    x = w.replace("chh", "x")
    if x in _FORMS or x in _CHA:
        return _FORMS.get(x) or _CHA[x]
    m = _ENDING.search(x)
    if m and x[:m.start()] in _STEMS:
        return _STEMS[x[:m.start()]] + _CHA[m.group(1)]
    return None


def _is_sure(w):
    if w in _SURE or ("x" in w or "chh" in w) and _cha_word(w):
        return True
    # an x before a vowel at the start, or a verb ending, in a word English does not have
    return bool("x" in w and (re.match("x[aeiou]", w) or len(w) > 3 and _ENDING.search(w)) and not _FOREIGN.match(w) and english.look_up(w) is None)


def is_nepali(words):
    sure = sum(_is_sure(w) for w in words)
    known = sure + sum(w in _WEAK for w in words)
    return sure >= 1 and known * 2 >= len(words) or sure >= 2 and known * 3 >= len(words)


def _load():
    global _words
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "roman.tsv"), encoding="utf-8") as f:
        _words = dict(line.rstrip("\n").split("\t") for line in f)


def is_english(word):
    return word.lower() in _ENGLISH


def to_devanagari(word):
    if _words is None:
        _load()
    w = re.sub("[^a-z]", "", word.lower())
    if w in _words:
        return _words[w]
    name = names.devanagari(w)
    if name:
        return name
    cha = _cha_word(w)
    if cha:
        return cha
    for end, deva in _ENDINGS:
        if w.endswith(end) and w[:-len(end)] in _words:
            return _words[w[:-len(end)]] + deva
    out, after = [], False
    parts = _SPLIT.findall(w)
    for i, p in enumerate(parts):
        if p in _CONS:
            out.append(("्" if after else "") + _CONS[p])
            after = True
        else:
            if p == "a" and i == len(parts) - 1 and i and not (i > 1 and parts[i - 1] in ("x", "chh")):
                p = "aa"  # a written final a is a spoken one (khana, didima), but not in a verb (garxa)
            out.append(_VOW[p][after])
            after = False
    return "".join(out)

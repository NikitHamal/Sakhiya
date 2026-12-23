"""Nepali typed in English letters ("timi kasto chau"), as people write it in chats."""
import os
import re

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
_WEAK = frozenset("ho ma ko le ke ra ta na ni la ka ki ya hai cha chan tar u aba sab".split())
_words = None


def is_nepali(words):
    sure = sum(w in _SURE for w in words)
    known = sure + sum(w in _WEAK for w in words)
    return sure >= 1 and known * 2 >= len(words) or sure >= 2 and known * 3 >= len(words)


def _load():
    global _words
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "roman.tsv"), encoding="utf-8") as f:
        _words = dict(line.rstrip("\n").split("\t") for line in f)


def to_devanagari(word):
    if _words is None:
        _load()
    w = re.sub("[^a-z]", "", word.lower())
    if w in _words:
        return _words[w]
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
            if p == "a" and i == len(parts) - 1 and i:
                p = "aa"  # a written final a is a spoken one: khana, didima
            out.append(_VOW[p][after])
            after = False
    return "".join(out)

"""Nepali names and words in English letters: Shrestha, Adhikari, Chitwan. An English reader mangles them.

names.tsv has the common ones with their Nepali spelling. Others are read letter by letter the way Nepali is romanised.
"""
import os
import re
import unicodedata

_CONS = {
    "t̪": "t", "t̪ʰ": "t", "d̪": "d", "d̪ʱ": "d", "ʈ": "t", "ʈʰ": "t", "ɖ": "d", "ɖʱ": "d", "ɽ": "ɹ", "ɽʱ": "ɹ", "k": "k", "kʰ": "k", "g": "ɡ", "gʱ": "ɡ", "p": "p", "pʰ": "f", "b": "b", "bʱ": "b",
    "ts": "tʃ", "tsʰ": "tʃ", "dz": "dʒ", "dzʱ": "dʒ", "ŋ": "ŋ", "ɲ": "n", "ɳ": "n", "n": "n", "m": "m", "j": "j", "r": "ɹ", "l": "l", "w": "w", "v": "v", "ʃ": "ʃ", "s": "s", "z": "z", "h": "h",
}
_BEFORE_R = {"a": "ɑːɹ", "i": "ɪɹ", "u": "ʊɹ", "e": "ɛɹ", "o": "ɔːɹ"}
_V = ("a", "ʌ", "i", "u", "e", "o")
# sounds that Nepali spelling tells apart in another way than English letters do: the letters win
_ALIKE = (
    (re.compile("bh|b|v|w"), {"b": "b", "bʱ": "b", "w": "w"}, {"bh": "b"}),
    (re.compile("sh|s"), {"s": "s", "ʃ": "ʃ"}, {"sh": "ʃ"}),
    (re.compile("jh|j|z"), {"dz": "dz", "dzʱ": "dz"}, {"jh": "dz", "j": "dz"}),
)


def anglicise(phones, spelling):
    """Nepali phones in those of the English voice: [(phone, stress)]"""
    src = [unicodedata.normalize("NFD", p) for p in phones if p != "|"]
    ps = []
    for i, p in enumerate(src):
        nasal = "\u0303" in p
        p = p.replace("\u0303", "")
        if ps and ps[-1] == p or p == "n" and ps and ps[-1] in ("ŋ", "ɲ", "ɳ"):
            continue
        ps.append(p)
        if nasal and "n" in spelling and not (i + 1 < len(src) and ("\u0303" in src[i + 1] or src[i + 1] in ("n", "ŋ", "ɲ", "ɳ", "m"))):
            ps.append("n")
    if spelling[-1] == "a" and ps[-1] not in _V:
        ps.append("ʌ")
    elif spelling[-1] not in "aeiouy" and len(ps) > 3 and ps[-1] == "ʌ":
        ps.pop()
    for rx, sounds, letters in _ALIKE:
        at = [i for i, p in enumerate(ps) if p in sounds]
        written = rx.findall(spelling)
        if len(at) == len(written):
            for i, x in zip(at, written):
                ps[i] = letters.get(x, x)
    out, i, n = [], 0, len(ps)  # [phone, is a vowel, is long]
    while i < n:
        p, nxt, after = ps[i], ps[i + 1] if i + 1 < n else "", ps[i + 2] if i + 2 < n else ""
        if p in _CONS:
            out.append([_CONS[p], 0, 0])
        elif p in ("a", "ʌ") and nxt in ("i", "u"):
            out.append(["aɪ" if nxt == "i" else "aʊ", 1, 1])
            i += 1
        elif p == "ʌ" and nxt == "j" and not after:
            out.append(["eɪ", 1, 0])
            i += 1
        elif nxt == "r" and after not in _V:
            out.append([_BEFORE_R.get(p, "ʌɹ"), 1, int(p in ("a", "e", "o"))])
            i += 1
        else:
            shut = nxt in _CONS and after not in _V and after not in ("j", "r")
            out.append([p + ("c" if shut else "o"), 1, int(p in ("a", "e", "o"))])
        i += 1
    vowels = [k for k, x in enumerate(out) if x[1]]
    if not vowels:
        return ()
    strong = last = vowels[-1]
    if len(vowels) > 1 and not ((last < len(out) - 1 or out[last][0] in ("aɪ", "aʊ")) and out[last][2] and not out[vowels[-2]][2]):
        strong = vowels[-2]
        if len(vowels) > 2 and out[strong][0] in ("ʌo", "io", "uo") and out[vowels[-3]][2]:
            strong = vowels[-3]
    res = []
    for k, (p, vowel, _) in enumerate(out):
        hit, end = k == strong, k == len(out) - 1
        if p == "ʌɹ":
            p = "ɑːɹ" if hit else "ɚ"
        elif vowel and p[0] in _V and p[1] in "co":
            shut = p[1] == "c"
            p = {"a": "ə" if end and not hit else "ɑː", "ʌ": "ʌ" if hit else "ə", "i": ("ɪ" if shut else "iː") if hit else "i" if end else "ɪ",
                 "u": "uː" if (hit and not shut) or end else "ʊ", "e": "ɛ" if shut else "eɪ", "o": "oʊ"}[p[0]]
        res.append((p, int(hit)))
    return tuple(res)


# ---- names nobody listed ----

_LOOKS = re.compile("bh|dh|jh|kh|chh|gh(?=[aeiou])|aa|shr|[aiu]$|(?:pur|nagar|ganj|gunj|gaun|wal|esh|nath|raj|dev|kot|gadh)$")
_SOUNDS = {
    "chh": "tsʰ", "ch": "ts", "sh": "ʃ", "th": "t̪ʰ", "dh": "d̪ʱ", "bh": "bʱ", "kh": "kʰ", "gh": "gʱ", "jh": "dzʱ", "ph": "pʰ", "ck": "k", "aa": "a", "ee": "i", "oo": "u", "ng": "ŋ",
    "b": "b", "c": "k", "d": "d̪", "f": "pʰ", "g": "g", "h": "h", "j": "dz", "k": "k", "l": "l", "m": "m", "n": "n", "p": "p", "q": "k", "r": "r", "s": "s", "t": "t̪", "v": "w", "w": "w", "z": "dz",
    "a": "ʌ", "e": "e", "i": "i", "o": "o", "u": "u",
}
_LETTERS = re.compile("chh|ch|sh|th|dh|bh|kh|gh|jh|ph|ck|aa|ee|oo|ng(?![aeiou])|[a-z]")


def looks_nepali(w):
    return len(w) > 3 and w.isalpha() and _LOOKS.search(w) is not None


def by_letters(w):
    ps, tokens = [], _LETTERS.findall(w)
    for i, t in enumerate(tokens):
        if t == "y":
            ps.append("j" if i + 1 < len(tokens) and tokens[i + 1][0] in "aeiou" else "i")
        elif t == "x":
            ps += ["k", "s"]
        else:
            ps.append(_SOUNDS[t])
    # a written a is a long one where it ends the last syllable but one: Adhikari, Thapa
    at = [i for i, p in enumerate(ps) if p in _V]
    if len(at) > 1 and ps[at[-2]] == "ʌ" and at[-1] == at[-2] + 2:
        ps[at[-2]] = "a"
    return ps


def english(w):
    """A name in the phones of the English voice, by its letters."""
    return anglicise(by_letters(w), w)


# ---- the listed ones ----

_names = None


def devanagari(w):
    """The Nepali spelling of a listed name, or None."""
    global _names
    if _names is None:
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "names.tsv"), "rb") as f:
            _names = f.read()
    key = b"\n" + w.encode("ascii", "replace") + b"\t"
    at = _names.find(key)
    return _names[at + len(key):_names.index(b"\n", at + 1)].decode("utf-8") if at >= 0 else None

"""English text -> phonemes, for the English voice and, mapped to Nepali sounds, for English words inside Nepali text."""
import bisect
import os
import re

from . import names

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = ["", ""] + "twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINALS = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


# ---- numbers and abbreviations ----


def int_words(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")
    for size, name in ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            return int_words(n // size) + " " + name + (" " + int_words(n % size) if n % size else "")


def digit_words(s):
    return " ".join(ONES[int(c)] for c in s)


def number_words(s):
    s = s.replace(",", "")
    whole, _, rest = s.partition(".")
    if len(whole) > 15 or (len(whole) > 1 and whole[0] == "0"):
        out = digit_words(whole)
    else:
        out = int_words(int(whole or 0))
    return out + (" point " + digit_words(rest) if rest else "")


def ordinal_words(n):
    words = int_words(n).split()
    last = words[-1]
    words[-1] = ORDINALS.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " ".join(words)


def year_words(y):
    if 2000 <= y < 2010 or y % 1000 == 0:
        return int_words(y)
    high, low = divmod(y, 100)
    return int_words(high) + (" hundred" if not low else " oh " + ONES[low] if low < 10 else " " + int_words(low))


UNITS = {
    "khz": "kilohertz", "mhz": "megahertz", "ghz": "gigahertz", "hz": "hertz", "kb": "kilobytes", "mb": "megabytes", "gb": "gigabytes",
    "tb": "terabytes", "ms": "milliseconds", "km": "kilometers", "cm": "centimeters", "mm": "millimeters", "kg": "kilograms",
    "mg": "milligrams", "ml": "milliliters", "km/h": "kilometers per hour",
}
_SHORT = {
    "dr": "doctor", "mr": "mister", "mrs": "missus", "ms": "miz", "prof": "professor", "st": "saint", "jr": "junior", "sr": "senior",
    "vs": "versus", "etc": "et cetera", "e.g": "for example", "i.e": "that is", "inc": "incorporated", "ltd": "limited", "corp": "corporation",
    "dept": "department", "approx": "approximately", "avg": "average", "jan": "January", "feb": "February", "apr": "April", "aug": "August",
    "sep": "September", "sept": "September", "oct": "October", "nov": "November", "dec": "December",
}
# commas belong to a number only when they group its digits (1,500 or 5,00,000, but not "1,2,3" or "May 5, 2026")
_NUM = r"(?:\d+(?:,\d{2,3})*,\d{3}(?!\d)|\d+)(?:\.\d+)?"
_SCALE = r"(?:\s*(thousand|million|billion|trillion|lakhs?|crores?|mn|bn|tn)\b|([kmb])\b)?"
_SCALES = {"k": "thousand", "m": "million", "mn": "million", "b": "billion", "bn": "billion", "tn": "trillion"}
_MONEY = {"$": ("dollar", "dollars", "cent", "cents"), "€": ("euro", "euros", "cent", "cents"), "£": ("pound", "pounds", "penny", "pence"), "₹": ("rupee", "rupees", "", "")}
_RULES = [
    (re.compile(r"(?:(?<=\d)\s*([ap])\.?m\b\.?(?!\w)|\b([ap])\.m\.)", re.I), lambda m: " " + (m[1] or m[2]).upper() + "M"),
    (re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(_SHORT, key=len, reverse=True)) + r")\.(?=[\s,;:)]|$)", re.I), lambda m: _SHORT[m[1].lower()]),
    (re.compile(r"\b[Nn]o\.(?=\s*\d)"), lambda m: "number "),
    (re.compile(r"\b([Mm]in|[Mm]ax)\.(?=\s*[\da-z])"), lambda m: "minute" if m[1].lower() == "min" else "maximum"),
    (re.compile(r"\b(?:[A-Za-z]\.){2,}"), lambda m: " ".join(m[0].replace(".", ""))),
]
_DIGIT_RULES = [
    (re.compile(r"(?:(?<=\d)\s*([ap])\.?m\b\.?(?!\w)|\b([ap])\.m\.)", re.I), lambda m: " " + (m[1] or m[2]).upper() + "M"),
    (re.compile(r"(^|[\s(=:])[-−](?=[$€£₹]?\d)"), lambda m: m[1] + "minus "),
    (re.compile(r"(" + _NUM + r")\s*(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")\b", re.I), lambda m: number_words(m[1]) + " " + _unit(m[1], UNITS[m[2].lower()])),
    (re.compile(r"([$€£₹])\s*(" + _NUM + ")" + _SCALE, re.I), lambda m: _money(m[1], m[2], m[3] or m[4])),
    (re.compile(r"\b(?:Rs\.?|NPR)\s*(" + _NUM + ")" + _SCALE + "(?:/-)?", re.I), lambda m: _money("₹", m[1], m[2] or m[3])),
    (re.compile(r"(" + _NUM + r")\s*%"), lambda m: number_words(m[1]) + " percent"),
    (re.compile(r"(" + _NUM + r")\s*°(?:\s*([CF])\b)?"), lambda m: number_words(m[1]) + _unit(m[1], " degrees") + {"C": " celsius", "F": " fahrenheit", None: ""}[m[2]]),
    (re.compile(r"\b(\d{1,2}):(\d\d):(\d\d)\b"), lambda m: " ".join(int_words(int(m[i])) for i in (1, 2, 3))),
    (re.compile(r"\b(\d{1,2}):(\d\d)\b(?=(\s*[AP]M)?)"), lambda m: _time(int(m[1]), int(m[2]), m[3])),
    (re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.I), lambda m: ordinal_words(int(m[1]))),
    (re.compile(r"(\d)\s*[–]\s*(?=\d)"), lambda m: m[1] + " to "),
    (re.compile(r"(^|[\s(=:])[-−]\s*(?=\d)"), lambda m: m[1] + "minus "),
    (re.compile(r"\b(1[1-9]\d0|20\d0)'?s\b"), lambda m: _many(year_words(int(m[1])))),
    (re.compile(r"(?<![\d.,])'?([2-9]0)'?s\b"), lambda m: _many(int_words(int(m[1])))),
    (re.compile(r"(?<![\d.,])(1[1-9]\d\d|20\d\d)(?![.,]?\d)"), lambda m: year_words(int(m[1]))),
    (re.compile(r"(?<!\d)\+?(\d{9,})(?!\d)"), lambda m: digit_words(m[1])),
    (re.compile(r"([A-Za-z])?(\d+\.\d+(?:\.\d+)+)"), lambda m: (m[1] + " " if m[1] else "") + " point ".join(int_words(int(p)) if len(p) < 7 else digit_words(p) for p in m[2].split("."))),
    (re.compile(_NUM), lambda m: " " + number_words(m[0]) + " "),
    (re.compile(r" +(?=[,.;:?!](?:\s|$))"), lambda m: ""),
]
_HAS_DIGIT = re.compile(r"\d").search


def _money(sign, n, scale=None):
    """$2.5 million -> two point five million dollars; $3.50 -> three dollars and fifty cents"""
    one, many, cent, cents = _MONEY[sign]
    if scale:
        return number_words(n) + " " + _SCALES.get(scale.lower(), scale.lower()) + " " + many
    whole, _, part = n.replace(",", "").partition(".")
    out = number_words(whole) + " " + (one if int(whole) == 1 else many)
    if not part or not int(part):
        return out
    if len(part) != 2 or not cent:
        return number_words(n) + " " + many
    small = int_words(int(part)) + " " + (cent if int(part) == 1 else cents)
    return out + " and " + small if int(whole) else small


def _unit(n, name):
    return re.sub(r"s(?= per|$)", "", name) if n == "1" else name


def _many(words):
    return words[:-1] + "ies" if words.endswith("y") else words + "s"


def _time(h, m, half):
    if not m:
        return int_words(h) + ("" if half else " o'clock")
    return int_words(h) + (" oh " if m < 10 else " ") + int_words(m)


_PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'", "\u201c": '"', "\u201d": '"', "\u2013": "–", "_": " "})
_CAMEL = re.compile(r"(?<=[a-z]{2})(?=[A-Z][a-z])")
_CAMEL_WORD = re.compile(r"[A-Za-z]*[a-z]{2}[A-Z][a-z][A-Za-z]*")
_DOMAIN_OR_EXT = (
    r"com|org|net|edu|gov|io|ai|co|app|dev|info|biz|tv|gg|xyz|np|uk|ca|au|de|fr|jp|cn|ru|ch|nl|se|eu|int|mil"
    r"|tech|site|online|store|cloud|news|media|wiki"
    r"|html?|txt|pdf|docx?|xlsx?|pptx?|csv|tsv|json|xml|ya?ml|toml|ini|cfg|conf|log|md|rtf|epub"
    r"|jsx?|tsx?|mjs|cjs|py|cpp|hpp|cc|cs|java|kt|rs|go|rb|php|swift|sh|bat|ps1|sql|css|scss|less|vue|svelte|lua|pl"
    r"|png|jpe?g|gif|svg|webp|ico|bmp|tiff?|mp3|mp4|wav|flac|ogg|webm|mkv|mov|avi|m4a"
    r"|zip|gz|tar|tgz|rar|7z|iso|dmg|deb|rpm|msi|exe|dll|so|apk|ipa|wasm|onnx|gguf|bin|bak|tmp|env"
)
_INNER_DOT = re.compile(
    r"(?<=[A-Za-z0-9])\.(?=(?:[A-Za-z0-9-]+\.)*(?:" + _DOMAIN_OR_EXT + r")(?![A-Za-z0-9]))"
    r"|(?<=\bwww)\.(?=[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)"
    r"|(?<=[A-Za-z])\.(?=\d)",
    re.IGNORECASE,
)

_SIGN_WORDS = {
    "&": ("and", "र", "एन्ड"),
    "@": ("at", "एट", "एट"),
    "+": ("plus", "प्लस", "प्लस"),
    "=": ("equals", "बराबर", "बराबर"),
    "×": ("times", "गुणा", "गुणा"),
}
_AMP_ENTITY = re.compile(r"&(?:amp|#38);", re.I)
_SIGN_CHAR = re.compile(r"[&@+=×]")
_SIGN_BEFORE = re.compile(r"[A-Za-z0-9\u0900-\u0963\u0966-\u097F)%]\s*$")
_SIGN_AFTER = re.compile(r"^\s*[A-Za-z0-9\u0900-\u0963\u0966-\u097F(]")
_SIGN_NEAR_BEFORE = re.compile(r"[A-Za-z\u0900-\u097F](?=[^A-Za-z\u0900-\u097F]*$)")
_SIGN_NEAR_AFTER = re.compile(r"[A-Za-z\u0900-\u097F]")


def spell_signs(text, nepali=False):
    """Expand &, @, +, =, × and domain dots matching docs/voca_frontend.js spellSigns()."""
    t = _AMP_ENTITY.sub("&", str(text or ""))
    t = _INNER_DOT.sub(" डट " if nepali else " dot ", t)

    def _sub(m):
        c = m.group(0)
        at = m.start()
        before, after = t[:at], t[at + 1:]
        if c != "&" and not (_SIGN_BEFORE.search(before) and _SIGN_AFTER.search(after)):
            return c
        near_m = _SIGN_NEAR_BEFORE.search(before) or _SIGN_NEAR_AFTER.search(after)
        near = near_m.group(0) if near_m else ""
        latin = bool(re.match(r"[A-Za-z]", near)) if near else (not nepali)
        idx = (2 if nepali else 0) if latin else 1
        return " " + _SIGN_WORDS[c][idx] + " "

    return _SIGN_CHAR.sub(_sub, t)


def normalize(text):
    text = re.sub(r"\bA\.I\.(?!\w)", "AI", text)
    text = spell_signs(text, nepali=False)
    t = text.translate(_PLAIN).replace("--", "—").replace("...", "…")
    for rx, by in _RULES:
        t = rx.sub(by, t)
    t = _INNER_DOT.sub(" dot ", t)
    t = _CAMEL_WORD.sub(lambda m: m[0] if look_up(m[0].lower()) else _CAMEL.sub(" ", m[0]), t)
    if _HAS_DIGIT(t):
        for rx, by in _DIGIT_RULES:
            t = rx.sub(by, t)
    return t.replace("#", " hash ").replace("\\", " backslash ").replace("/", " slash ")


# ---- words ----


def _spec(s):
    return tuple((t.lstrip("ˈˌ"), 1 if t[0] == "ˈ" else 2 if t[0] == "ˌ" else 0) for t in s.split())


LETTERS = {k: _spec(v) for k, v in {
    "a": "ˈeɪ", "b": "b ˈiː", "c": "s ˈiː", "d": "d ˈiː", "e": "ˈiː", "f": "ˈɛ f", "g": "dʒ ˈiː", "h": "ˈeɪ tʃ", "i": "ˈaɪ", "j": "dʒ ˈeɪ", "k": "k ˈeɪ",
    "l": "ˈɛ l", "m": "ˈɛ m", "n": "ˈɛ n", "o": "ˈoʊ", "p": "p ˈiː", "q": "k j ˈuː", "r": "ˈɑːɹ", "s": "ˈɛ s", "t": "t ˈiː", "u": "j ˈuː", "v": "v ˈiː",
    "w": "d ˈʌ b əl j uː", "x": "ˈɛ k s", "y": "w ˈaɪ", "z": "z ˈɛ d",
}.items()}

# words a screen reader says that the lexicon lacks, or says the American way
EXTRA = {k: _spec(v) for k, v in {
    "nepal": "n ə p ˈɑː l", "nepali": "n ə p ˈɑː l i", "kathmandu": "k ˌɑː t m ɑː n d ˈuː", "pokhara": "p ˈoʊ k ə ɹ ə", "lalitpur": "l ə l ˈɪ t p ʊɹ",
    "bhaktapur": "b ˈʌ k t ə p ʊɹ", "lumbini": "l ˈuː m b ɪ n i", "devanagari": "d ˌeɪ v ə n ˈɑː ɡ ə ɹ i", "tiktok": "t ˈɪ k t ˌɑː k",
    "clickable": "k l ˈɪ k ə b əl", "wi": "w ˈaɪ", "fi": "f ˈaɪ", "esewa": "ˈiː s ˌeɪ w ə", "khalti": "k ˈɑː l t i", "ok": "oʊ k ˈeɪ", "https": "ˌeɪ tʃ t iː t iː p iː ˈɛ s",
    "ctrl": "k ə n t ɹ ˈoʊ l", "esc": "ɪ s k ˈeɪ p", "btn": "b ˈʌ t ə n", "msg": "m ˈɛ s ɪ dʒ", "pgup": "p eɪ dʒ ˈʌ p", "pgdn": "p eɪ dʒ d ˈaʊ n",
    "read": "ɹ ˈiː d", "read2": "ɹ ˈɛ d", "use": "j ˈuː z", "use2": "j ˈuː s", "live": "l ˈaɪ v", "live2": "l ˈɪ v", "lead": "l ˈiː d", "wind": "w ˈɪ n d", "wind2": "w ˈaɪ n d",
    "http": "ˌeɪ tʃ t iː t iː p ˈiː", "gui": "dʒ iː j uː ˈaɪ", "exe": "ˌiː ɛ k s ˈiː", "docx": "d ˈɑː k ɛ k s", "xlsx": "ˌɛ k s ɛ l ɛ s ˈɛ k s",
    "putting": "p ˈʊ t ɪ ŋ", "kinda": "k ˈaɪ n d ə", "mic": "m ˈaɪ k", "tissue": "t ˈɪ ʃ uː", "ma": "m ˈɑː",
}.items()}
# said as words even in capitals
_CAPITAL_WORDS = frozenset("RAM ROM GIF JPEG NASA NATO WIFI UNESCO UNICEF COVID SIM PIN LAN WAN SAARC PABSON".split())
_COMMON_CAPS = frozenset("IT US UN AM PM ID TV PC CD AI UI OS IP HR PR VP EU UK IE ALT DEL ESC".split()) - {"ALT", "DEL", "ESC"}

_PAGE = 4096
_lexicon = None  # file, the first word of every page, what the letters of a pronunciation stand for


def _load():
    global _lexicon
    f = open(os.path.join(_HERE, "data", "english.lex"), "rb", 0)
    phones = f.read(_PAGE).partition(b"\n")[0].decode("utf-8").split()
    first, at = [], 0
    while True:
        f.seek(at)
        page = f.read(_PAGE)
        if not page:
            break
        first.append(page[page.find(b"\n") + 1:].partition(b"\t")[0])
        at += _PAGE
    _lexicon = (f, first, {0x21 + i + s * len(phones): (p, s) for s in range(3) for i, p in enumerate(phones)})


def look_up(word):
    """Pronunciation from the lexicon, or None. The file is sorted, and only the page a word is on is read, so the 2 MB are never in memory."""
    if word in EXTRA:
        return EXTRA[word]
    try:
        key = word.encode("ascii")
    except UnicodeEncodeError:
        return None
    if _lexicon is None:
        _load()
    f, first, codes = _lexicon
    f.seek(max(0, bisect.bisect_right(first, key) - 1) * _PAGE)
    page = f.read(_PAGE + 256)  # the last word of a page may end in the next
    at = page.find(b"\n" + key + b"\t")
    if at < 0:
        return None
    at += len(key) + 2
    return tuple(codes[c] for c in page[at:page.index(b"\n", at)])


_HISS = ("s", "z", "ʃ", "ʒ", "tʃ", "dʒ")
_HARD = ("p", "t", "k", "f", "θ")


def _plural(base):
    last = base[-1][0]
    return base + ((("ɪ", 0), ("z", 0)) if last in _HISS else (("s", 0),) if last in _HARD else (("z", 0),))


def _derived(w):
    """Regular endings and compounds of words the lexicon has."""
    n = len(w)

    def stem(cut, add="e"):
        s = w[:-cut]
        return look_up(s) or (add and look_up(s + add)) or (len(s) > 3 and s[-1] == s[-2] and look_up(s[:-1])) or None

    if n > 2 and w.endswith("'s"):
        return _plural(word(w[:-2]))
    if n > 4 and w.endswith("ies"):
        base = look_up(w[:-3] + "y")
        if base:
            return _plural(base)
    if n > 3 and w.endswith("s") and not w.endswith("ss"):
        base = look_up(w[:-1]) or _derived(w[:-1])
        if base:
            return _plural(base)
    if n > 5 and w.endswith("ing"):
        base = stem(3)
        if base:
            return base + (("ɪ", 0), ("ŋ", 0))
    if n > 4 and w.endswith("ed"):
        base = stem(2)
        if base:
            last = base[-1][0]
            return base + ((("ɪ", 0), ("d", 0)) if last in ("t", "d") else (("t", 0),) if last in _HARD + _HISS[:1] + ("ʃ", "tʃ") else (("d", 0),))
    for end, add in (("ly", "l i"), ("er", "ɚ"), ("able", "ə b əl"), ("ness", "n ə s"), ("ment", "m ə n t"), ("less", "l ə s")):
        if n > len(end) + 2 and w.endswith(end):
            base = stem(len(end))
            if base:
                return base + _spec(add)
    return None


_PREFIXES = {k: _spec(v) for k, v in {"un": "ʌ n", "re": "ɹ iː", "sub": "s ˈʌ b", "non": "n ˈɑː n", "pre": "p ɹ iː", "dis": "d ɪ s", "multi": "m ˈʌ l t i", "auto": "ˈɔː t oʊ"}.items()}


def _compound(w):
    for p, spec in _PREFIXES.items():
        if w.startswith(p) and len(w) > len(p) + 2:
            rest = look_up(w[len(p):])
            if rest:
                return spec + rest
    best = None
    for i in range(3, len(w) - 2):  # checkbox, taskbar: the most even split wins
        if best is None or abs(2 * i - len(w)) < best[0]:
            a = look_up(w[:i])
            b = a and look_up(w[i:])
            if b:
                best = (abs(2 * i - len(w)), a + tuple((p, 2 if s == 1 else s) for p, s in b))
    return best and best[1]


def spell(w):
    out = ()
    for c in w.lower():
        seq = LETTERS.get(c, ())
        out += seq
    last = max((i for i, (_, s) in enumerate(out) if s == 1), default=-1)
    return tuple((p, 2 if s == 1 and i != last else s) for i, (p, s) in enumerate(out))


def known(w):
    return bool(look_up(w) or _derived(w))


_cache = {}


def word(raw):
    """[(phone, stress)] for one English word in the English voice's phones."""
    hit = _cache.get(raw)
    if hit is None:
        if len(_cache) > 5000:
            _cache.clear()
        hit = _cache[raw] = _word(raw)
    return hit


def _word(raw):
    w = raw.lower().strip("'-")
    if not w:
        return ()
    if len(w) == 1:
        return LETTERS[w]
    if "-" in w:
        return look_up(w) or tuple(x for p in raw.split("-") if p for x in word(p))
    letters = raw.strip("'")
    if letters == "RAM":  # the name is said otherwise
        return _spec("ɹ ˈæ m")
    if letters.endswith("s") and letters[:-1].isupper() and 2 <= len(letters) - 1 <= 5 and letters[:-1] not in _CAPITAL_WORDS:
        return _plural(spell(letters[:-1]))
    if letters.isupper() and 2 <= len(letters) <= 5 and letters not in _CAPITAL_WORDS:
        if letters in _COMMON_CAPS or not re.search("[AEIOUY]", letters) or look_up(w) is None:
            return EXTRA.get(w) or spell(w)
    hit = look_up(w)
    if hit:
        return hit
    if len(w) <= 5 and not re.search("[aeiouy]", w):
        return spell(w)
    hit = _derived(w)
    if hit:
        return hit
    if names.looks_nepali(w):
        return names.english(w)
    return _compound(w) or _by_rule(w)


# ---- letter-to-sound rules, for names and words nobody listed ----

_CHUNKS = [(k, v.split()) for k, v in (
    ("tion", "ʃ ə n"), ("sion", "ʒ ə n"), ("ture", "tʃ ɚ"), ("igh", "aɪ"), ("tch", "tʃ"), ("dge", "dʒ"), ("chh", "tʃ"), ("sch", "s k"), ("shr", "ʃ ɹ"),
    ("qu", "k w"), ("ph", "f"), ("sh", "ʃ"), ("ch", "tʃ"), ("th", "θ"), ("bh", "b"), ("dh", "d"), ("kh", "k"), ("gh", "ɡ"), ("jh", "dʒ"), ("ck", "k"),
    ("ng", "ŋ"), ("ee", "iː"), ("ea", "iː"), ("oo", "uː"), ("aa", "ɑː"), ("ai", "eɪ"), ("ay", "eɪ"), ("ei", "eɪ"), ("ey", "i"), ("ie", "iː"), ("oa", "oʊ"),
    ("ow", "oʊ"), ("ou", "aʊ"), ("oi", "ɔɪ"), ("oy", "ɔɪ"), ("au", "ɔː"), ("aw", "ɔː"), ("eu", "j uː"), ("ew", "j uː"),
)]
_CONS = {c: c for c in "bfhklmnpstvwz"}
_CONS.update({"d": "d", "g": "ɡ", "r": "ɹ", "j": "dʒ", "q": "k"})
_VOWEL = {"a": "æ", "e": "ɛ", "i": "ɪ", "o": "ɑː", "u": "ʌ"}
_LONG = {"a": "eɪ", "e": "iː", "i": "aɪ", "o": "oʊ", "u": "uː"}
_FINAL = {"a": "ə", "e": "i", "i": "i", "o": "oʊ", "u": "uː"}
VOWELS = frozenset("ə ɐ ɚ ᵻ ɪ i iː ɛ æ ʌ ɑː ɔ ɔː ʊ uː ɜː eɪ aɪ ɔɪ oʊ aʊ iə oː ɑːɹ ɔːɹ oːɹ ɪɹ ɛɹ ʊɹ aɪɚ aɪə əl n̩".split())


def _by_rule(w):
    w = re.sub(r"[^a-z]", "", w)
    out, i, n = [], 0, len(w)
    silent = n >= 4 and w[-1] == "e" and w[-2] not in "aeiouy" and w[-3] in "aeiou"
    end = n - 1 if silent else n
    if w[:2] in ("kn", "gn", "wr", "ps"):
        i = 1
    while i < end:
        for k, v in _CHUNKS:
            if w.startswith(k, i, end):
                out += v
                i += len(k)
                break
        else:
            c, nxt = w[i], w[i + 1] if i + 1 < end else ""
            if c in "aeiou" and nxt == "r" and (i + 2 >= end or w[i + 2] not in "aeiour"):
                out.append({"a": "ɑːɹ", "o": "ɔːɹ", "u": "ɜː", "i": "ɜː", "e": "ɚ" if i else "ɜː"}[c])
                i += 2
                continue
            if c in "aeiou":
                long_ = silent and i == end - 2
                out.append(_LONG[c] if long_ else _FINAL[c] if not nxt and any(p in VOWELS for p in out) else _VOWEL[c])
            elif c == "y":
                out.append("j" if i == 0 else "i" if i == end - 1 and any(p in VOWELS for p in out) else "aɪ" if i == end - 1 else "ɪ")
            elif c == "c":
                out.append("s" if nxt and nxt in "eiy" else "k")
            elif c == "g" and nxt and nxt in "ey" and i:
                out.append("dʒ")
            elif c == "x":
                out += ["z"] if i == 0 else ["k", "s"]
            elif not (i and w[i - 1] == c):
                out.append(_CONS[c])
            i += 1
    first = next((k for k, p in enumerate(out) if p in VOWELS and p not in ("ə", "ɚ")), next((k for k, p in enumerate(out) if p in VOWELS), -1))
    return tuple((p, int(k == first)) for k, p in enumerate(out))


# ---- the English voice ----

PUNCTUATION = frozenset(",.?!;:—…")
_TOKENS = re.compile(r"[A-Za-z]+(?:['\-][A-Za-z]+)*|[,.?!;:—…]")


# Words written one way and said two: "read" is said reed, "have read" red. The words beside it decide.
_SENSE_AFTER = {k: frozenset(v.split()) for k, v in {'read': "have has had having i've we've you've they've is are was were be been being already", 'use': 'the of in for no any its this their your my our his her every daily personal single public common current heavy make made making', 'live': "to i we you they who people can will would could should still not don't didn't", 'wind': 'to'}.items()}
_SENSE_BEFORE = {k: frozenset(v.split()) for k, v in {'live': 'in with together near alone here there among without', 'wind': 'up down', 'read': 'by'}.items()}
_STAYS_LIVE = frozenset('go goes going went is are was were be'.split())


def sense(word, prev="", after=""):
    """The word, or the key of its other pronunciation: read2, use2, live2, wind2."""
    w, p, n = word.lower(), prev.lower(), after.lower()
    if w not in _SENSE_AFTER or (w == "live" and p in _STAYS_LIVE):
        return word
    return w + "2" if p in _SENSE_AFTER[w] or n in _SENSE_BEFORE.get(w, ()) else word


def phonemize(text):
    """-> [(phone, stress)] without the edges; words are joined with <sp>."""
    out, spaced = [], True
    tokens = _TOKENS.findall(normalize(text))
    for i, t in enumerate(tokens):
        if t in PUNCTUATION:
            if out and out[-1][0] not in PUNCTUATION:
                out.append((t, 0))
            spaced = True
            continue
        if t in ("a", "A") and tokens[i + 1:] and tokens[i + 1] not in PUNCTUATION and (t == "a" or not i or tokens[i - 1] in PUNCTUATION):
            seq = (("ə", 0),)  # an article; anywhere else it is the letter
        else:
            seq = word(sense(t, tokens[i - 1] if i else "", tokens[i + 1] if tokens[i + 1:] else ""))
        if seq:
            if not spaced:
                out.append(("<sp>", 0))
            out += seq
            spaced = False
    return out


# ---- English phones projected into the unified 79-symbol bilingual (bi81) voice ----

_TO_BI81 = {k: v.split() for k, v in {
    "<sp>": "|", "t": "t̪", "d": "d̪", "ɡ": "g", "ɾ": "r", "ʔ": "t̪",
    "ɐ": "ʌ", "ɚ": "ə ɹ", "ᵻ": "ɪ", "iː": "i", "ɑː": "ɑ", "ɔː": "ɔ", "uː": "u", "ɜː": "ɜ ɹ", "ɜ": "ɜ ɹ",
    "iə": "ɪ ə", "oː": "o", "ɑːɹ": "ɑ ɹ", "ɔːɹ": "ɔ ɹ", "oːɹ": "o ɹ",
    "ɪɹ": "ɪ ɹ", "ɛɹ": "ɛ ɹ", "ʊɹ": "ʊ ɹ", "aɪɚ": "aɪ ə ɹ", "aɪə": "aɪ ə",
    "əl": "ə l", "n̩": "ə n", ":": ",", "—": ",", "…": ".",
}.items()}


def bi81_phones(seq):
    """Map [(phone, stress)] from en.json inventory into the 79-symbol bi81 inventory."""
    seq, out = list(seq), []
    phones = ["<sp>"] + [p for p, _ in seq] + ["<sp>"]
    for i, (p, s) in enumerate(seq):
        # this voice learned "and" in full; the weak form comes out as अण्ड
        if phones[i + 1:i + 4] == ["ə", "n", "d"] and all(q == "<sp>" or q in PUNCTUATION for q in (phones[i], phones[i + 4])):
            p, s = "æ", 1
        mapped = _TO_BI81.get(p, [p])
        if mapped and mapped[0] == "ɹ" and len(out) > 1 and out[-1][0] == "ɹ" and out[-2][0] == "ɜ":
            continue  # deterrent: one r
        for k, q in enumerate(mapped):
            out.append((q, s if k == 0 else 0))
    return out


# ---- English words in the Nepali voice, the way they are said (and written) in Nepali ----

_TO_NEPALI = {k: v.split() for k, v in {
    "t": "ʈ", "ɾ": "ʈ", "d": "ɖ", "ɡ": "g", "f": "pʰ", "v": "bʱ", "θ": "t̪ʰ", "ð": "d̪", "z": "dz", "ʒ": "dz", "ɹ": "r", "tʃ": "ts", "dʒ": "dz", "ʔ": "",
    "ə": "ʌ", "ɐ": "ʌ", "ɚ": "ʌ r", "ᵻ": "i", "ɪ": "i", "iː": "i", "ɛ": "e", "æ": "j a", "ɑː": "a", "ɔː": "ʌ", "ɔ": "ʌ", "ʊ": "u", "uː": "u", "ɜː": "ʌ r",
    "eɪ": "e", "aɪ": "a i", "ɔɪ": "ʌ i", "oʊ": "o", "aʊ": "a u", "iə": "i j a", "oː": "o", "ɑːɹ": "a r", "ɔːɹ": "o r", "oːɹ": "o r", "ɪɹ": "i j ʌ r",
    "ɛɹ": "e r", "ʊɹ": "u r", "aɪɚ": "a j ʌ r", "aɪə": "a j ʌ", "əl": "ʌ l", "n̩": "ʌ n",
}.items()}


# words with a Nepali form of their own
_NEPALI_FORM = {"data": "डाटा", "police": "पुलिस", "engineer": "इन्जिनियर", "menu": "मेनु", "account": "एकाउन्ट", "language": "ल्याङ्ग्वेज"}
_WRITTEN_VOWELS = re.compile("[aeiouy]+(?!$)|[aiouy]+$")


def nepali_word(raw):
    """The same word in the Nepali voice's phones."""
    form = _NEPALI_FORM.get(raw.lower())
    if form:
        from . import joints
        said = joints.say(form)
        first = next(i for i, p in enumerate(said) if p[0] in "ʌaiueo")
        return [(p, int(i == first)) for i, p in enumerate(said)]
    out, phones = [], word(raw)
    vowels = [i for i, (p, _) in enumerate(phones) if p in VOWELS]
    written = _WRITTEN_VOWELS.findall(raw.lower())
    # a weak vowel written i is said i: application, notification
    weak = {i for i, w in zip(vowels, written) if w == "i" and phones[i][0] == "ə"} if len(vowels) == len(written) else ()
    for i, (p, s) in enumerate(phones):
        seq = ["i"] if i in weak else _TO_NEPALI.get(p, [p])
        if p == "æ" and (not out or out[-1][0] in ("j", "r", "l", "w")):
            seq = ["e"] if not out else ["a"] if out[-1][0] == "j" else seq
        if p == "ə" and 0 < i == len(phones) - 1 and raw[-1] in "aA":  # camera
            seq = ["a"]
        if p == "uː" and out and out[-1][0] == "n" and re.search("ne?[uw]", raw, re.I):  # news
            seq = ["j", "u"]
        out += [(q, 1 if s and k == 0 else 0) for k, q in enumerate(seq)]
    return out

"""Turns what NVDA wants said into short pieces of phonemes, each for the Nepali or the English voice."""
import re
import unicodedata

from . import english, names, roman
from .joints import say
from .nepali import NASV, VOW, context_phones
from .numbers import expand_numbers
from .tidy import tidy

_VOWELS = frozenset(VOW) | frozenset(NASV)
MAX_WORDS = 24
SENTENCE, CLAUSE, NONE = 2, 1, 0  # what follows a piece, for the pause after it


class Piece(object):
    """phones and stress for one voice; marks are (index, number of phones said before it).
    before, after: (phone, stress) said with it but not heard. letter: a character on its own."""

    __slots__ = ("lang", "phones", "stress", "marks", "end", "before", "after", "letter", "source_lang")

    def __init__(self, lang, end, source_lang=None):
        self.lang, self.end = lang, end
        self.source_lang = source_lang or lang
        self.phones, self.stress, self.marks, self.before, self.after, self.letter = [], [], [], (), (), False

    def __repr__(self):
        return "<%s %s %s %s>" % (self.lang, " ".join(self.phones), self.marks, self.end)


# ---- single characters, as when typing or moving letter by letter ----

_SIGNS = {
    "ा": "आकार", "ि": "ह्रस्व इकार", "ी": "दीर्घ ईकार", "ु": "ह्रस्व उकार", "ू": "दीर्घ ऊकार", "ृ": "ऋकार", "े": "एकार", "ै": "ऐकार", "ो": "ओकार", "ौ": "औकार",
    "ॉ": "अकार चन्द्र", "ं": "शिरबिन्दु", "ँ": "चन्द्रबिन्दु", "ः": "विसर्ग", "्": "हलन्त", "़": "नुक्ता", "ऽ": "अवग्रह", "।": "पूर्णविराम", "॥": "दोहोरो पूर्णविराम", "ॐ": "ओम्",
    "ई": "दीर्घ ई", "इ": "ह्रस्व इ", "ऊ": "दीर्घ ऊ", "उ": "ह्रस्व उ", "ऋ": "ऋ", "श": "तालव्य श", "ष": "मूर्धन्य ष", "\u200d": "जोइनर", "\u200c": "नन जोइनर", "॰": "लाघव चिन्ह",
}
_ALONE = {"व": ["w", "ʌ"], "ङ": ["ŋ", "ʌ"], "ञ": ["ɲ", "ʌ"], "ण": ["ɳ", "ʌ"], "ऐ": ["ʌ", "i"], "औ": ["ʌ", "u"]}
_SYMBOLS_NE = {
    "@": "एट", "/": "स्ल्याश", "\\": "ब्याकस्ल्याश", "+": "प्लस", "-": "हाइफन", "=": "बराबर",
    "%": "प्रतिशत", "&": "एन्ड", "#": "ह्यास", "*": "स्टार", "_": "अन्डरस्कोर", "~": "टिल्डा",
    "^": "क्यारेट", "|": "पाइप", "<": "कम", ">": "बढी", "(": "बायाँ कोष्ठक", ")": "दायाँ कोष्ठक",
    "[": "बायाँ वर्ग कोष्ठक", "]": "दायाँ वर्ग कोष्ठक", "{": "बायाँ घुमाउरो कोष्ठक", "}": "दायाँ घुमाउरो कोष्ठक",
    ":": "कोलन", ";": "सेमिकोलन", ",": "अल्पविराम", ".": "डट", "?": "प्रश्न चिन्ह", "!": "विस्मय चिन्ह",
    "'": "एपोस्ट्रोफी", '"': "उद्धरण चिन्ह", "`": "ब्याकटिक",
    "$": "डलर", "€": "युरो", "£": "पाउन्ड", "₹": "रुपैयाँ",
}
_SYMBOLS_EN = {
    "@": "at", "/": "slash", "\\": "backslash", "+": "plus", "-": "hyphen", "=": "equals",
    "%": "percent", "&": "and", "#": "hash", "*": "star", "_": "underscore", "~": "tilde",
    "^": "caret", "|": "bar", "<": "less than", ">": "greater than", "(": "left paren", ")": "right paren",
    "[": "left bracket", "]": "right bracket", "{": "left brace", "}": "right brace",
    ":": "colon", ";": "semicolon", ",": "comma", ".": "dot", "?": "question mark", "!": "exclamation mark",
    "'": "apostrophe", '"': "quote", "`": "backtick",
    "$": "dollar", "€": "euro", "£": "pound", "₹": "rupee",
}


# ---- words ----

_LATIN = re.compile(r"[A-Za-z]")
_DEVA = re.compile(r"[\u0900-\u0963\u0970-\u097F]")
_DEVA_DIGIT = re.compile("[०-९]")
_ITEM = re.compile(r"[A-Za-z]+(?:['\-][A-Za-z]+)*|[\u0900-\u0963\u0970-\u097F]+")
_JOIN = re.compile(r"(?<=[\u0900-\u097F])[-\u2010\u2011/](?=[\u0900-\u097F])")
_ABBREVIATIONS = tuple((re.compile(r"(?<![\u0900-\u097F])" + a), b) for a, b in (
    (r"प्रा\.", "प्राध्यापक"), (r"प्रो\.", "प्रोफेसर"), (r"रु\.", "रुपैयाँ"), (r"स्व\.", "स्वर्गीय"), (r"पं\.", "पण्डित"), (r"ई\.", "इन्जिनियर"), (r"कि\.\s*मि\.", "किलोमिटर"),
))

_DOTTED = re.compile(r"(?<![\u0900-\u097F.])(?:[\u0900-\u0963]{1,5}\.){2,}[\u0900-\u0963]{0,5}(?![\u0900-\u097F])")  # एस.एल.सी., ने.क.पा.

_said = {}


def _nepali_word(w):
    hit = _said.get(w)
    if hit is None:
        if len(_said) > 5000:
            _said.clear()
        hit = _said[w] = tuple(_ALONE[w] if w in _ALONE else say(w))
    return hit


def _stressed(phones):
    out, seen = [], False
    for i, p in enumerate(phones):
        s = 0
        if p in _VOWELS:
            if "\u0303" in p:
                s = 2
            elif not seen or phones[i + 2:i + 3] == ["ʈ"] and phones[i + 1] in ("p", "pʰ"):  # हेलिकप्टर, इजिप्ट: without it the voices lose the p
                s, seen = 1, True
        elif phones[i + 1:i + 2] == [p]:
            s = 2
        out.append((p, s))
    return out


_BI_EN_DIGIT = re.compile(r"[0-9]")
_BI_NE_UNITS = {
    "km/h": "किलोमिटर प्रति घण्टा", "m/s": "मिटर प्रति सेकेन्ड",
    "mg": "मिलिग्राम", "kg": "किलोग्राम", "g": "ग्राम", "ml": "मिलिलिटर",
    "km": "किलोमिटर", "cm": "सेन्टिमिटर", "mm": "मिलिमिटर",
    "tb": "टिबी", "gb": "जिबी", "mb": "एमबी", "kb": "केबी",
    "ghz": "गिगाहर्ज", "mhz": "मेगाहर्ज", "khz": "किलोहर्ज", "hz": "हर्ज",
}
_BI_NE_UNIT_RX = re.compile(
    r"([0-9०-९][0-9०-९.,]*)\s*(km/h|m/s|ghz|mhz|khz|hz|mg|kg|ml|km|cm|mm|tb|gb|mb|kb|g)(?![A-Za-z0-9])",
    re.I,
)
_LATIN_SLASH = re.compile(r"(?<![\\/.:])\b([A-Za-z]+)/([A-Za-z]+)\b(?![/.:])")
_LATIN_AMP = re.compile(r"(?<=[A-Za-z])\s*&\s*(?=[A-Za-z])")


def _expand_bi_numbers(text):
    """Expand numbers in bilingual text: English stretches via english.normalize, Nepali via expand_numbers."""
    if not _BI_EN_DIGIT.search(text) or not _LATIN.search(text):
        return expand_numbers(text)

    def _ne_unit_repl(m):
        n, unit = m.group(1), m.group(2)
        before = re.search(r"[A-Za-z\u0900-\u097F][^\sA-Za-z\u0900-\u097F]*\s*$", text[:m.start()])
        nepali = bool(_DEVA_DIGIT.search(n)) or (bool(_DEVA.search(before.group(0))) if before else bool(_DEVA.search(text)))
        return (n + " " + _BI_NE_UNITS[unit.lower()]) if (nepali and unit != "G") else m.group(0)

    toks = _BI_NE_UNIT_RX.sub(_ne_unit_repl, text).split()
    kinds = []
    for tok in toks:
        has_deva = bool(_DEVA.search(tok) or _DEVA_DIGIT.search(tok))
        lat = re.findall(r"[A-Za-z][A-Za-z'\-]*", tok)
        has_ne = has_deva or any(roman.is_nepali([w.lower()]) for w in lat)
        has_en = any(not roman.is_nepali([w.lower()]) and (english.known(w.lower()) or bool(re.fullmatch(r"[A-Z]{2,5}(?:'s|s)?", w))) for w in lat)
        if has_en and not has_ne:
            kinds.append("en")
        elif has_ne and not has_en:
            kinds.append("ne")
        elif has_en and has_ne:
            kinds.append("ne" if has_deva else "en")
        else:
            kinds.append("")
    assigned = []
    for i, k in enumerate(kinds):
        if k:
            assigned.append(k)
            continue
        best, best_d = "", 10**9
        for j, kj in enumerate(kinds):
            if kj and abs(j - i) < best_d:
                best, best_d = kj, abs(j - i)
        assigned.append(best or "ne")
    out, i = [], 0
    while i < len(toks):
        j = i
        while j < len(toks) and assigned[j] == assigned[i]:
            j += 1
        seg = " ".join(toks[i:j])
        if assigned[i] == "en" and _BI_EN_DIGIT.search(seg):
            seg = english.normalize(seg)
        else:
            seg = expand_numbers(seg)
        out.append(seg)
        i = j
    return " ".join(out)


def nepali_text(text, bilingual=False):
    """Digits, signs and abbreviations written out."""
    t = text.replace("\u200d", "").replace("\u200c", "").replace("\u2212", "-")
    t = _expand_bi_numbers(t) if bilingual else expand_numbers(t)
    if "." in t:
        for rx, by in _ABBREVIATIONS:
            t = rx.sub(by + " ", t)
        t = _DOTTED.sub(lambda m: m.group(0).replace(".", ""), t)
        t = english._INNER_DOT.sub(" डट ", t)
    t = _JOIN.sub(" ", t)
    t = _LATIN_SLASH.sub(r"\1 \2", t)
    if bilingual:
        t = _LATIN_AMP.sub(" and ", t)
    return (
        t.replace("%", " प्रतिशत ")
        .replace("&", " र ")
        .replace("+", " प्लस ")
        .replace("=", " बराबर ")
        .replace("@", " एट ")
        .replace("#", " ह्यास ")
        .replace("\\", " ब्याकस्ल्याश ")
        .replace("/", " स्ल्याश ")
    )


def _latin_name(w):
    """Shrestha, Chitwan in a Nepali sentence: said as the Nepali words they are."""
    low = w.lower()
    if w.isupper() or not low.isalpha():
        return None
    deva = names.devanagari(low)
    if deva:
        return _stressed(list(_nepali_word(deva)))
    return _stressed(names.by_letters(low)) if names.looks_nepali(low) and not english.known(low) else None


def _nepali_phones(text, latin_is_nepali=False, bilingual=False):
    """[(phone, stress)] of a clause in the Nepali or unified bi81 voice, words joined with |."""
    text = nepali_text(text, bilingual=bilingual)
    items = [(m.group(0), m.start(), m.end()) for m in _ITEM.finditer(text)]
    words = ["" if _LATIN.match(w) else w for w, _, _ in items]
    out = []
    for i, (w, start, _) in enumerate(items):
        glued = i and items[i - 1][2] == start  # Facebookमा
        said = w if words[i] else english.sense(w, items[i - 1][0] if i else "", items[i + 1][0] if items[i + 1:] else "")
        if words[i]:
            near = [words[j] if 0 <= j < len(words) else "" for j in (i - 1, i + 1, i - 2, i + 2)]
            seqs = [_stressed(context_phones(w, list(_nepali_word(w)), *near))]
        elif latin_is_nepali and not roman.is_english(w):
            seqs = [_stressed(list(_nepali_word(roman.to_devanagari(w))))]
        elif bilingual:
            name_seq = _latin_name(w)
            if name_seq:
                seqs = [name_seq]
            elif "-" in w and not english.look_up(w.lower()):
                seqs = [english.bi81_phones(english.word(p)) for p in w.split("-") if p]
            else:
                seqs = [english.bi81_phones(english.word(said))]
        else:
            seqs = [_latin_name(w) or english.nepali_word(said)]
        for k, seq in enumerate(seqs):
            if not seq:
                continue
            if out and not (glued and k == 0):
                out.append(("|", 0))
            out += seq
    return out


# ---- cutting text into pieces ----

# (end of a sentence) or (end of a clause); a dot counts only before a space or the end
_CUT = re.compile(r"([।॥?!…]+|\.{2,}|(?<![A-Za-z]\.[A-Za-z])\.(?=[\s\"')\]]|$)|\n+)|([,;:](?=\s|$)|[—–](?=\s)|[()\[\]{}|•·\"“”«»])")
_ABBREVIATED = re.compile(r"(?:^|[\s(])(?:(?:[\u0900-\u0963]{1,5}\.)+[\u0900-\u0963]{1,4}|[A-Za-z]|Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|etc|No|Rs|Inc|Ltd|Fig|डा|प्रा|प्रो|श्री|रु|रू|नं|वि|सं|ई|कि|मि|से|ग्रा|लि|जि|प्र|का|म|स्व|पं|ने|इ|बि)$")
_RUN = re.compile(r"[^\u0900-\u097F]*[A-Za-z][^\u0900-\u097F]*")
_LONG_RUN = 5  # this many English words in a row inside Nepali go to the English voice


def _clauses(text, seams=()):
    """-> [(start, end, punctuation, kind)]"""
    out, start = [], 0
    for m in _CUT.finditer(text):
        if m.group(0) == "." and _ABBREVIATED.search(text, start, m.start()) and text[m.end():].strip():
            continue
        c = m.group(0)[0]
        if m.group(1):
            tone, kind = {"?": "?", "!": "!"}.get(c, "."), SENTENCE
        else:
            tone, kind = ",", CLAUSE
        out.append((start, m.start(), tone, kind))
        start = m.end()
    out.append((start, len(text), "", NONE))
    for at in seams:
        for i, (a, b, tone, kind) in enumerate(out):
            if a < at < b:
                out[i:i + 1] = [(a, at, "", NONE), (at, b, tone, kind)]
                break
    return out


def _split_scripts(text, start, end):
    """Long English runs inside Nepali text become their own clause."""
    cuts = [start]
    for m in _RUN.finditer(text, start, end):
        if len(re.findall(r"[A-Za-z]+", m.group(0))) >= _LONG_RUN:
            cuts += [m.start(), m.end()]
    cuts.append(end)
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def _cut_long(text, start, end):
    words = [m.end() for m in re.finditer(r"\S+", text[start:end])]
    if len(words) <= MAX_WORDS + 6:
        return [(start, end)]
    cuts = [start] + [start + words[i - 1] for i in range(MAX_WORDS, len(words) - 5, MAX_WORDS)] + [end]
    return list(zip(cuts, cuts[1:]))


def _language(text, english_voice):
    """'ne', 'en', 'roman' or None when there is no letter to tell."""
    if _DEVA.search(text) or _DEVA_DIGIT.search(text):
        return "ne"
    words = re.findall(r"[A-Za-z]+", text)
    if not words:
        return None
    if roman.is_nepali([w.lower() for w in words]):
        return "roman"
    return "en" if english_voice else "ne"


def pieces(parts, english_voice=True, fallback="ne", bilingual=False, english_lang="en"):
    """parts: text and index marks (ints) in order. fallback: the language of text that is only digits.

    English commas stay inside a piece, since the English voice phrases them itself; the Nepali voice was made to be fed clause by clause.
    When bilingual=True, emits unified 79-symbol bi81 pieces without switching between separate voices.
    english_lang: "bi81" when the bilingual voice says the English pieces for a voice that knows only Nepali.
    """
    text, marks, seams, script = "", [], [], None
    for p in parts:
        if isinstance(p, int):
            marks.append((p, len(text)))
        else:
            p = tidy(unicodedata.normalize("NFC", p))
            text += " " if text and not text[-1].isspace() else ""
            now = "ne" if _DEVA.search(p) else "en" if _LATIN.search(p) else None
            if now and script and now != script:
                seams.append(len(text))  # "नमस्ते", "link": two things, not one clause
            script = now or script
            text += p
    spans = []
    for start, end, tone, kind in _clauses(text, seams):
        scripts = _split_scripts(text, start, end) if _DEVA.search(text, start, end) else [(start, end)]
        cut = [c for a, b in scripts for c in _cut_long(text, a, b)]
        for a, b in cut:
            last = b == end
            spans.append([a, b, _language(text[a:b], english_voice), tone if last else "", kind if last else NONE])
    # digits on their own take the language around them
    known = [s[2] for s in spans if s[2]]
    before = known[0] if known else fallback if english_voice or fallback == "ne" else "ne"
    for s in spans:
        if s[2] is None:
            s[2] = "ne" if before == "roman" else before
        before = s[2]
    # English clauses of one sentence belong together
    joined = []
    for s in spans:
        p = joined[-1] if joined else None
        if p and s[2] == p[2] == "en" and p[4] == CLAUSE and len(text[p[0]:s[1]].split()) <= MAX_WORDS and len(text[p[0]:p[1]].split()) < 12:
            p[1], p[3], p[4] = s[1], s[3], s[4]
        else:
            joined.append(s)
    out, waiting, k = [], [], 0
    for n, (a, b, lang, tone, kind) in enumerate(joined):
        piece_lang = "bi81" if bilingual else (english_lang if lang == "en" else "ne")
        source_lang = "en" if lang == "en" else "ne"
        piece = Piece(piece_lang, kind, source_lang=source_lang)
        gap = "<sp>" if piece_lang == "en" else "|"
        inside = []
        while k < len(marks) and (marks[k][1] < b or n == len(joined) - 1):
            inside.append(marks[k])
            k += 1
        at = a
        seqs = []
        for index, pos in inside + [(None, b)]:
            pos = min(max(pos, at), b)
            seqs.append((_phones(text[at:pos], lang, bilingual=piece_lang == "bi81" and english_voice), index))
            at = pos
        body = []
        for seq, index in seqs:
            if seq:
                if body and body[-1][0] not in english.PUNCTUATION:
                    body.append((gap, 0))
                body += seq
            if index is not None:
                piece.marks.append((index, len(body)))
        if not any(p not in english.PUNCTUATION for p, _ in body):
            waiting += [i for i, _ in piece.marks]
            if out and kind > out[-1].end:
                out[-1].end = kind
            continue
        if tone and (tone != "," or lang == "en" or bilingual) and body[-1][0] not in english.PUNCTUATION:
            body.append((tone, 0))
        piece.phones = [p for p, _ in body]
        piece.stress = [s for _, s in body]
        piece.marks = [(i, 0) for i in waiting] + piece.marks
        waiting = []
        out.append(piece)
    for i, piece in enumerate(out):
        if piece.source_lang == "en":
            _lead_in(piece, i == len(out) - 1 or out[i + 1].source_lang != "en")
    return out, waiting


# ---- what is said with a piece but not heard ----
# The voices learned from whole sentences, and swallow a word or a letter that stands alone. So they are given a sentence, of
# which only the part that was asked for is heard. Which words help most was measured with speech recognisers (tests/listen.py).

_hidden = {}


def _quiet(lang, words, end):
    key = (lang, words, end)
    if key not in _hidden:
        if lang == "en":
            seq = english.phonemize(words)
        elif lang == "bi81":
            seq = english.bi81_phones(english.phonemize(words))
        else:
            seq = _nepali_phones(words)
        _hidden[key] = tuple(seq) + ((end, 0),)
    return _hidden[key]


def _lead_in(piece, last):
    """For English pieces (en or bi81): "The word. Settings." and "The word, no next heading" """
    gap = "<sp>" if piece.lang == "en" else "|"
    if piece.phones.count(gap) < 2:
        piece.before = _quiet(piece.lang, "the word", ".")
        if last and piece.phones[-1] not in english.PUNCTUATION:
            piece.after = ((".", 0),)
    else:
        piece.before = _quiet(piece.lang, "the word", ",")


def _phones(text, lang, bilingual=False):
    if not text.strip():
        return []
    if lang == "en":
        seq = english.phonemize(text)
        return english.bi81_phones(seq) if bilingual else seq
    return _nepali_phones(text, lang == "roman", bilingual=bilingual)


def _letter(piece, seq, latin):
    """In English "The letter. B."; in Nepali the letter is said again after the one that is heard."""
    seq, again = tuple(seq), (("|", 0),) + tuple(seq)
    piece.phones, piece.stress, piece.letter = [p for p, _ in seq], [s for _, s in seq], True
    if piece.lang == "en":
        piece.before, piece.after = _quiet("en", "the letter", "."), ((".", 0),)
    elif piece.lang == "bi81" and latin and piece.source_lang == "en":
        piece.before, piece.after = _quiet("bi81", "the letter", "."), ((".", 0),)
    elif latin:
        piece.before, piece.after = _quiet("ne", "अक्षर", "|"), again
    else:
        piece.after = again + again


def characters(text, english_voice=True, fallback="ne", bilingual=False, english_lang="en"):
    """A character on its own, by name. Anything longer is spelled."""
    out = []
    ne_lang = "bi81" if bilingual else "ne"
    en_lang = "bi81" if bilingual else english_lang
    for c in unicodedata.normalize("NFC", text):
        if c.isspace():
            continue
        alone = False
        if c in _SIGNS:
            body = _nepali_phones(_SIGNS[c])
        elif "\u0904" <= c <= "\u0939" or "\u0958" <= c <= "\u0961":
            body = _stressed(list(_nepali_word(c)))
            alone = len(body) <= 2
        elif c in "०१२३४५६७८९" or c in "0123456789" and not (english_voice and fallback == "en"):
            body = _nepali_phones(c)
        elif c in "0123456789":
            out += pieces([c], english_voice=english_voice, fallback="en", bilingual=bilingual, english_lang=english_lang)[0]
            continue
        elif c.lower() in english.LETTERS:
            piece = Piece(en_lang if english_voice else ne_lang, NONE, source_lang="en" if english_voice else "ne")
            if english_voice:
                seq = english.bi81_phones(english.LETTERS[c.lower()]) if en_lang == "bi81" else english.LETTERS[c.lower()]
            else:
                seq = english.nepali_word(c)
            _letter(piece, seq, True)
            out.append(piece)
            continue
        elif c in _SYMBOLS_EN and english_voice and fallback == "en":
            out += pieces([_SYMBOLS_EN[c]], english_voice=english_voice, fallback="en", bilingual=bilingual, english_lang=english_lang)[0]
            continue
        elif c in _SYMBOLS_NE:
            body = _nepali_phones(_SYMBOLS_NE[c])
        else:
            continue
        if body:
            piece = Piece(ne_lang, NONE)
            if alone:
                _letter(piece, body + [(body[-1][0], 0)], False)  # with the vowel held
            else:
                piece.phones, piece.stress = [p for p, _ in body], [s for _, s in body]
            out.append(piece)
    return out

"""Numbers, dates, times, money and units in Nepali text -> Devanagari words."""
import re

_U = ("शून्य एक दुई तीन चार पाँच छ सात आठ नौ दश एघार बाह्र तेह्र चौध पन्ध्र सोह्र सत्र अठार उन्नाइस "
      "बिस एक्काइस बाइस तेइस चौबिस पच्चिस छब्बिस सत्ताइस अट्ठाइस उनन्तिस तिस "
      "एकतिस बत्तिस तेत्तिस चौँतिस पैँतिस छत्तिस सैँतिस अठतिस उनन्चालिस चालिस "
      "एकचालिस बयालिस त्रिचालिस चवालिस पैँतालिस छयालिस सतचालिस अठचालिस उनन्चास पचास "
      "एकाउन्न बाउन्न त्रिपन्न चौवन्न पचपन्न छपन्न सन्ताउन्न अन्ठाउन्न उनान्साठी साठी "
      "एकसट्ठी बैसट्ठी त्रिसट्ठी चौँसट्ठी पैँसट्ठी छैसट्ठी सतसट्ठी अठसट्ठी उनान्सत्तरी सत्तरी "
      "एकहत्तर बहत्तर त्रिहत्तर चौहत्तर पचहत्तर छयाहत्तर सतहत्तर अठहत्तर उनासी असी "
      "एकासी बयासी त्रियासी चौरासी पचासी छयासी सतासी अठासी उनान्नब्बे नब्बे "
      "एकान्नब्बे बयान्नब्बे त्रियान्नब्बे चौरान्नब्बे पन्चान्नब्बे छयान्नब्बे सन्तान्नब्बे अन्ठान्नब्बे उनान्सय").split()
assert len(_U) == 100, len(_U)
_BIG = [(10**11, "खर्ब"), (10**9, "अर्ब"), (10**7, "करोड"), (10**5, "लाख"), (1000, "हजार"), (100, "सय")]
MONTHS = "बैशाख जेठ असार श्रावण भदौ असोज कात्तिक मंसिर पौष माघ फागुन चैत".split()
AD_MONTHS = "जनवरी फेब्रुअरी मार्च अप्रिल मे जुन जुलाई अगस्ट सेप्टेम्बर अक्टोबर नोभेम्बर डिसेम्बर".split()
_LETTERS = {
    "a": "ए", "b": "बी", "c": "सी", "d": "डी", "e": "इ", "f": "एफ", "g": "जी", "h": "एच", "i": "आई", "j": "जे",
    "k": "के", "l": "एल", "m": "एम", "n": "एन", "o": "ओ", "p": "पी", "q": "क्यु", "r": "आर", "s": "एस", "t": "टी",
    "u": "यु", "v": "भी", "w": "डब्लु", "x": "एक्स", "y": "वाई", "z": "जेड",
}
_EN_ORD_IRREG = {1: "पहिलो", 2: "दोस्रो", 3: "तेस्रो", 4: "चौथो", 6: "छैटौँ", 9: "नवौँ"}
_DIG = str.maketrans("०१२३४५६७८९", "0123456789")



def num_words(n):
    if n < 100:
        return _U[n]
    for v, w in _BIG:
        if n >= v:
            q, r = divmod(n, v)
            head = num_words(q) + " " + w
            return head + (" " + num_words(r) if r else "")
    return ""


def digits_words(s):
    return " ".join(_U[int(c)] for c in s)


def _year(y):
    h, r = divmod(y, 100)
    return num_words(h) + " सय" + (" " + num_words(r) if r else "")


def _number(tok):
    tok = tok.replace(",", "")
    if "." in tok:
        a, b = tok.split(".", 1)
        return num_words(int(a or 0)) + " दशमलव " + digits_words(b)
    if len(tok) == 3 and tok[0] == "0" and tok[1] != "0":  # the year ०८१
        return _U[0] + " " + num_words(int(tok))
    if len(tok) > 1 and tok[0] == "0":
        return digits_words(tok)
    if len(tok) > 13:
        return digits_words(tok)
    return num_words(int(tok))


# Standard Nepali abbreviations, read as words. The abbreviation must start a word and end on its own '.' (not '..').
_W = r"(^|[^\u0900-\u097F])"
_NE_ABBREVS = [(re.compile(_W + pat + r"(?!\.)"), rep) for pat, rep in (
    (r"जि\.\s*प्र\.\s*का\.", "जिल्ला प्रशासन कार्यालय"),
    (r"प्रा\.\s*डा\.", "प्राध्यापक डाक्टर"),
    (r"डा\.", "डाक्टर"),
    (r"प्र\.\s*म\.", "प्रधानमन्त्री"),
    (r"[वब]ि\.\s*सं\.", "विक्रम संवत्"),
    (r"[ईइ]\.\s*सं\.", "ईस्वी संवत्"),
    (r"कि\.\s*ग्रा\.", "किलोग्राम"),
    (r"से\.\s*म[िी]\.", "सेन्टिमिटर"),
    (r"मि\.\s*म[िी]\.", "मिलिमिटर"),
    (r"मि\.\s*लि\.", "मिलिलिटर"),
    (r"नं\.", "नम्बर"),
    (r"मे\.\s*वा\.", "मेगावाट"),
    (r"कि\.\s*वा\.", "किलोवाट"),
    (r"त्रि\.\s*वि\.", "त्रिभुवन विश्वविद्यालय"),
    (r"उ\.\s*म\.\s*न\.\s*पा\.", "उपमहानगरपालिका"),
    (r"म\.\s*न\.\s*पा\.", "महानगरपालिका"),
    (r"न\.\s*पा\.", "नगरपालिका"),
    (r"गा\.\s*पा\.", "गाउँपालिका"),
    (r"प्र\.\s*जि\.\s*अ\.", "प्रमुख जिल्ला अधिकारी"),
    (r"क्र\.\s*सं\.", "क्रम संख्या"),
    (r"फो\.\s*नं\.", "फोन नम्बर"),
    (r"मो\.\s*नं\.", "मोबाइल नम्बर"),
)]


def _ordinal(num, suffix):
    """२६औँ -> छब्बिसौँ (the vowel joins the number word; no 'छब्बिस-औँ' hiatus)."""
    w = _number(num)
    if w and "\u0915" <= w[-1] <= "\u0939":
        return w + "\u094c" + ("\u0901" if "ँ" in suffix else "\u0902")
    return w + suffix


def _en_ordinal(num):
    return _EN_ORD_IRREG.get(int(num)) or _ordinal(num, "औँ")


def _range(m):
    a, b = (float(x.replace(",", "") or 0) for x in m.group(2, 3))
    return m[1] + _number(m[2]) + (" देखि " if b > a + 1 else " ") + _number(m[3])


UNITS = {
    "km/h": "किलोमिटर प्रति घण्टा", "kmph": "किलोमिटर प्रति घण्टा", "m/s": "मिटर प्रति सेकेन्ड", "mg": "मिलिग्राम", "g": "ग्राम", "gm": "ग्राम",
    "kg": "किलोग्राम", "µg": "माइक्रोग्राम", "mcg": "माइक्रोग्राम", "l": "लिटर", "ml": "मिलिलिटर", "cm": "सेन्टिमिटर", "mm": "मिलिमिटर",
    "hr": "घण्टा", "hz": "हर्ज", "khz": "किलोहर्ज", "mhz": "मेगाहर्ज", "ghz": "गिगाहर्ज",
    "kb": "केबी", "mb": "एमबी", "gb": "जीबी", "tb": "टीबी",
}
# commas belong to a number only when they group its digits (१,५०० or ५,००,०००, but not १,२,३)
_NUM = r"(?:\d+(?:,\d{2,3})*,\d{3}(?!\d)|\d+)(?:\.\d+)?"
# रु 2.5 करोड -> दुई दशमलव पाँच करोड रुपैयाँ: the money word comes after लाख and करोड, and takes their ending (करोडको -> करोड रुपैयाँको)
_SCALES = {"हजार": "हजार", "लाख": "लाख", "करोड": "करोड", "अर्ब": "अर्ब", "खर्ब": "खर्ब", "मिलियन": "मिलियन", "बिलियन": "बिलियन", "ट्रिलियन": "ट्रिलियन", "thousand": "हजार", "lakhs": "लाख", "lakh": "लाख", "crores": "करोड", "crore": "करोड", "million": "मिलियन", "billion": "बिलियन", "trillion": "ट्रिलियन", "mn": "मिलियन", "bn": "बिलियन"}
_SCALE = "(?:" + "|".join(_SCALES) + ")"
_AMOUNT = (rf"({_NUM})(?:((?:\s*{_SCALE}\s+{_NUM})*\s*{_SCALE})(को|का|की|मा|ले|लाई|बाट|सम्म|भन्दा|देखि|सहित|बराबर)?(?![\u0900-\u097FA-Za-z])"
           r"(?:\s*(?:रुपैयाँ|डलर)(?!ँ))?)?")


def _money(n, scale, ending, word):
    out = _number(n)
    if scale:
        scale = re.sub(_SCALE, lambda m: " " + _SCALES[m[0].lower()] + " ", scale, flags=re.I)
        out += " " + " ".join(re.sub(_NUM, lambda m: _number(m[0]), scale).split())
    return out + " " + word + (ending or "")


_UNIT_RE = re.compile(r"(" + _NUM + r")\s*(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r"|μg)(?![\u0900-\u097FA-Za-z/])", re.I)
_HAS_DIGIT = re.compile(r"\d").search


def expand_numbers(text):
    t = text.translate(_DIG)
    for pat, word in _NE_ABBREVS:
        t = pat.sub(lambda m: m[1] + word, t)
    t = re.sub(r"(^|[^A-Za-z.])No\.\s*(?=\d)", r"\1नम्बर ", t, flags=re.IGNORECASE)
    t = re.sub(r"(^|[^A-Za-z.])Dr\.(?!\.)\s*(?=[\u0900-\u097FA-Za-z])", r"\1डाक्टर ", t, flags=re.IGNORECASE)
    t = re.sub(r"(^|[^A-Za-z.])St\.(?!\.)\s+(?=[\u0900-\u097FA-Za-z])", r"\1सेन्ट ", t)
    t = re.sub(r"\b([A-Z]{2,5})(?:'s|s)\b", lambda m: " ".join(_LETTERS[c] for c in m[1].lower()) + "ज", t)
    if not _HAS_DIGIT(t):
        return t
    t = re.sub(r"₹\s*(?=\d)", "रु ", t)
    # ९ः३० typed with a visarga, and ९.३० बजे
    t = re.sub(r"(^|[^\d.:])(\d{1,2})ः([0-5]\d)(?!\d)", r"\1\2:\3", t)
    t = re.sub(r"(^|[^\d.:])(\d{1,2})\.([0-5]\d)(?=\s*बजे)", r"\1\2:\3", t)
    # a sign, but not the dash of a date, a range or a phone number
    t = re.sub(r"(^|[\s(=:])[-−](?=\d)", r"\1माइनस ", t)
    t = re.sub(r"(^|[\s(+\-])\.(\d+)", r"\g<1>0.\2", t)
    # dates: YYYY-MM-DD or YYYY/MM/DD (Gregorian for years < 2050, Bikram Sambat for >= 2050)
    def date(m):
        y, mo, d = int(m[1]), int(m[2]), int(m[3])
        if 1 <= mo <= 12:
            if y < 2050 and 1 <= d <= 31:
                return f"{num_words(y)} {AD_MONTHS[mo-1]} {num_words(d)}"
            if y >= 2050 and 1 <= d <= 32:
                return f"{num_words(y)} साल {MONTHS[mo-1]} {num_words(d)} गते"
        return m[0]
    t = re.sub(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", date, t)
    # 8:30 / 8:30 बजे -> "आठ बजेर तिस मिनेट" (a following बजे is absorbed, never doubled)
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b(?:\s*(?:बजे|baje\b))?", lambda m: num_words(int(m[1])) + " बजेर " + num_words(int(m[2])) + " मिनेट"
               if int(m[2]) else num_words(int(m[1])) + " बजे", t)
    _num = _NUM
    t = re.sub(rf"(^|[^\u0900-\u097FA-Za-z])ने\.\s*(?:रु|रू)\.?\s*{_AMOUNT}", lambda m: m[1] + _money(m[2], m[3], m[4], "नेपाली रुपैयाँ"), t, flags=re.IGNORECASE)
    t = re.sub(rf"(^|[^\u0900-\u097FA-Za-z])(?:रु\.?|रू\.?|rs\.?|npr|nrs)\s*{_AMOUNT}", lambda m: m[1] + _money(m[2], m[3], m[4], "रुपैयाँ"), t, flags=re.IGNORECASE)
    t = re.sub(rf"({_num})\s*(?:(?:रु|रू)\.?|rs\.?|npr|nrs)(?![\u0900-\u097FA-Za-z])", lambda m: _number(m[1]) + " रुपैयाँ", t, flags=re.IGNORECASE)
    t = re.sub(rf"(?:(^|[^\u0900-\u097FA-Za-z])usd|\$)\s*{_AMOUNT}", lambda m: (m[1] or "") + _money(m[2], m[3], m[4], "डलर"), t, flags=re.IGNORECASE)
    t = re.sub(rf"([€£])\s*{_AMOUNT}", lambda m: _money(m[2], m[3], m[4], "युरो" if m[1] == "€" else "पाउन्ड"), t, flags=re.IGNORECASE)
    t = re.sub(rf"({_num})\s*usd(?![\u0900-\u097FA-Za-z])", lambda m: _number(m[1]) + " डलर", t, flags=re.IGNORECASE)
    # Nepali mobile numbers are read digit by digit, as are country codes and landlines (01-4412345)
    t = re.sub(r"(^|\D)(9[678]\d{8})(?!\d)", lambda m: m[1] + digits_words(m[2]), t)
    t = re.sub(r"\+\s*(\d{1,4})(?=[\s\-]|$)", lambda m: digits_words(m[1]), t)
    t = re.sub(r"(^|\D)(0\d{1,2})[-\s]?(\d{6,8})(?!\d)", lambda m: m[1] + digits_words(m[2]) + ", " + digits_words(m[3]), t)
    # years 1100-1999 the way people say them: सन् १९९० -> उन्नाइस सय नब्बे
    t = re.sub(r"(सन्\s*)(1[1-9]\d\d)(?!\d)", lambda m: m[1] + _year(int(m[2])), t)
    t = re.sub(r"(^|\D)(1[1-9]\d\d)(?=\s*(?:साल|ई\.|मा(?![\u0900-\u097F])|को\s+दशक))", lambda m: m[1] + _year(int(m[2])), t)
    t = re.sub(rf"({_num})\s*%", lambda m: _number(m[1]) + " प्रतिशत", t)
    t = re.sub(rf"({_num})\s*(?:कि\.?\s*मि\.?|किमी(?![\u0900-\u097F])|km(?![\u0900-\u097FA-Za-z/]))", lambda m: _number(m[1]) + " किलोमिटर", t, flags=re.IGNORECASE)
    t = _UNIT_RE.sub(lambda m: _number(m[1]) + " " + UNITS[m[2].lower().replace("μ", "µ")], t)
    t = re.sub(rf"({_num})\s*(?:°\s*[Cc]|℃)", lambda m: _number(m[1]) + " डिग्री सेल्सियस", t)
    t = re.sub(rf"({_num})\s*(?:°\s*[Ff]|℉)", lambda m: _number(m[1]) + " डिग्री फरेनहाइट", t)
    t = re.sub(rf"({_num})\s*°", lambda m: _number(m[1]) + " डिग्री", t)
    # ordinals: २६औँ / २६औं -> छब्बिसौँ; 1st..21st -> पहिलो..एक्काइसौँ
    t = re.sub(rf"({_num})\s*(औँ|औं)", lambda m: _ordinal(m[1], m[2]), t)
    t = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: _en_ordinal(m[1]), t, flags=re.IGNORECASE)
    # the second half of a year: २०८१/०८२
    t = re.sub(r"(\d{2})[/÷\\](0)([1-9]\d)(?!\d)", r"\1/\3", t)
    # ranges: २८-३० -> अट्ठाइस देखि तिस; but not in a score (३-१), a year (२०३५-३६) or a guess (१५-१६ जना)
    t = re.sub(rf"(^|[^\d/\-.,:])((?=[1-9]){_num})\s*[-–]\s*((?=[1-9]){_num})(?![\d/\-–])", _range, t)
    t = re.sub(_num, lambda m: _number(m[0]), t)
    return t


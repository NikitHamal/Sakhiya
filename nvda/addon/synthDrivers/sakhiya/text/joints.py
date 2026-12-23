"""Where one written word is really two: नेपालबीच, राजनीतिको, मोटरसाइकल.

The rules in nepali.py read such a word as one and keep the vowel at the seam (nepal-a-bich). Here the word is cut at
the seam first, and each half is said the way it is said alone. The website uses the same tables: tools/build_text.py
copies them into docs/voca_frontend.js, and tests/test_text.py checks that both say the same.
"""
import re

from .nepali import C, G2P_LEX, LOAN_W_ROOTS, _split_acronym_word, g2p_v4_word

# endings of a noun; what comes before is always a word of its own
CASES = """को का की कै ले लाई लाइ मा मै बाट बाटै सँग संग सँगै संगै हरू हरु सम्म सम्मै देखि देखी पछि पछी भन्दा द्वारा भित्र भित्रै बाहिर तिर तिरै
तर्फ नजिक पनि नै समेत जस्तो जस्ता जस्ती जस्तै चाहिँ चाहिं""".split()
# words written onto the noun before them
AFTER = """आमा अनुसार अन्तर्गत अनुरूप अनुकूल अघि अगाडि पछाडि बिच बीच मध्ये बिना विना मुनि माथि सामु समक्ष बाहेक बमोजिम बारे विपरीत विरुद्ध विरूद्ध बिरुद्ध
मार्फत लगायत सम्बन्धी सहित रहित साथ सित वश निकट लगत्तै भरि भरी भर पटक पल्ट वटा वटै ओटा ओटै जना जनै दिने दिवसीय वर्षीय वर्षे पन""".split()
# second halves of names
NAMES = """बहादुर प्रसाद कुमार कुमारी सिंह शमशेर शम्शेर सम्शेर समशेर नारायण नाथ देवी देव राज लाल चन्द्र चन्द कृष्ण मणि माया मोहन दास दत्त राम वीर बीर जङ्ग जंग गोपाल""".split()
# second halves of longer nouns; after a short stem of two bare letters (जनशक्ति, पदयात्रा) the vowel does stay
NOUNS = """वाद वादी वाचक विहीन हीन शास्त्र शास्त्री शास्त्रीय मुक्त योग्य मय बद्ध मैत्री कर्मी विरोधी क्षेत्र विद् विज्ञान काल कालीन कालिन स्तर स्तरीय स्वरूप
शक्ति शैली प्रधान सेवा सेवी जीवन यात्रा वर्ष भूमि रेखा कार कथा गीत चित्र माला पानी डाँडा गाउँ पोखरी टार गृह मार्ग खण्ड प्रिय भक्त भक्ति गञ्ज
परिवार दरबार दरवार पत्र पत्रिका दूत संस्था स्थित झगडा धनी धुरी पालुवा खर्च काम बारी बजार बास मैदान सम्पन्न सम्बद्ध प्रेमी नायक धारा दाता धारी ध्वज पालिका बालिका समय""".split()
# second halves of borrowed words
LOANS = """ल्यान्ड ल्याण्ड साइकल वर्क वर्ड फाइनल नेसनल नेशनल टबल कप कम होम लेट सिप शिप अप आउट अफ पोर्ट टाइम वेयर बोर्ड कार्ड बक्स रुम सेट लिस्ट""".split()
BREAK = frozenset("अनुसार अन्तर्गत अनुरूप अनुकूल अघि अगाडि मार्फत विरुद्ध विरूद्ध बिरुद्ध सम्बन्धी लगायत सहित".split())  # said as a word of its own
NATIVE = frozenset("घर एक छ".split())  # short, and still loses the vowel
STAYS = frozenset("गुण".split())
KEEPS = frozenset("रण नर नव अप उप अव".split())  # keeps it before a name too
WHOLE = re.compile("^(?:.*विकसित|.*[पव]स्थित|.*पकार|गणतन्त्र|ज[बव]रजस्ती|.*[ािीुूेो]समय)$")  # only looks joined
SPELL = (
    (re.compile("ऱ"), "र"),
    (re.compile("^(आइत|आईत|सोम|मङ्गल|मंगल|बुध|बिही|शुक्र|शनि|दर|तर)वार"), r"\1बार"),
    (re.compile("गञ्ज$"), "गन्ज"),
    (re.compile("(.[रटनकसचडमपगवभय]ि)ङ्ग$"), r"\1ङ"),
    (re.compile("गुरुङ्ग"), "गुरुङ"),
    (re.compile("^संग्राम"), "सङ्ग्राम"),
)
# the vowel a consonant at the end is not to have
BARE = re.compile("(?:शेर|(?:[ीिूो]|रा|पा|सम|्)तल|खातिर|"
                  "(?:्या|े|उ|ब्रा|फ|ग्रा|ो)ण्ड|(?:[^घ]ण्ट)|(?:म्युनि|ग|पो|टे|ट्र|रे|गे|बे|ओइ|फा|को)ष्ट|[^त]्स|(?:ट|मेलब|य|पो|ड)र्न|(?:फ|फा|ला|आ|टो|ट)र्म|"
                  "[म्सनटडज]बर्ग|[^प]ल्ट|(?:ा|ो|ह|ज)र्ज|[^क]म्प|(?:ि|ह|ो|फ)ल्क|(?:हे|प)ल्प|फिल्द|(?:शा|को|क)र्प|स्टर्ब|(?:ले|ना|सि)न्थ|"
                  "(?:फो|ब)र्थ|(?:ल|इ|फ्रे|लि|ब्रा|बे)ञ्च|ट्च)$")
NOT_BARE = re.compile("^(?:तलतल)$")
BARE_WORDS = frozenset("शेर सेर कुबेर कुवेर अजमेर जाहेर मुंगेर सफ्टवेर आमेर हेरफेर पित्तल चित्तल सत्तल मित्तल सन्तल शाकुन्तल नर्थ लिष्ट प्लेलिष्ट टाउन डाउन ब्राउन क्राउन साउन केपटाउन डाउनटाउन लकडाउन स्म्याकडाउन कुलडाउन शटडाउन".split())
# and the vowel it is to have
FULL = re.compile("(?:न्दर्भ|गर्भ|^तर्क|वितर्क|कुतर्क|म्पर्क|(?:^अ|या|ा|ल|ट|स|श|प)ङ्क)$")
NOT_FULL = re.compile("(?:बै|बैं|^ब्या|^ट्या|^थ्या|फ्रा|फ्रया|फ्र्या|ब्ला|प्ला)ङ्क$")

_ALL = {}
for _kind, _list in (("n", NOUNS), ("l", LOANS), ("m", NAMES), ("a", AFTER), ("c", CASES)):
    for _w in _list:
        _ALL[_w] = _kind
_LONGEST = max(map(len, _ALL))
# two vowels meet at the seam: without a break between the halves the voices run them together, and यसअघि comes out as यसरी
OPEN = re.compile("^(?:.+?[क-ह](?=[अआ].)|.{2,}?[क-हा-ौँं](?=औषध|आमा|आए|आइरह|आइस|आवासीय|अधिकार|अध्यक्ष|अधिवेशन|अभियान|अभिभावक|अर्थी|अल्पत|अन्तर|अगावै|अलि|आलोचना|आयोग|आयोजना|आयाम|आस्था|आधुनिक|आजा|आधी|अवरोध|अनुदान))")
LONG = re.compile("^(ते|सो)ह्र")  # the h is not said, the vowel is long instead
SHORT = re.compile("^(?:[क-ह]्)*(?:[क-ह]|[अइउ])[क-ह]?$")


def seam(w):
    """(length of the first half, second half) or None."""
    if w in G2P_LEX or w in LOAN_W_ROOTS or WHOLE.match(w):
        return None
    for n in range(min(_LONGEST, len(w) - 2), 1, -1):
        end = w[-n:]
        kind = _ALL.get(end)
        if kind is None:
            continue
        stem = w[:-n]
        last = stem[-1]
        if kind == "c":
            if last == "ं" and stem[-2] in C:  # कलंकी, शंका
                return None
            return len(stem), end
        if last not in C:
            if kind == "a" and end[0] in "अआऔ" and last != "्":
                return len(stem), end
            continue
        if kind == "m" and stem in KEEPS or kind == "n" and (stem in STAYS or SHORT.match(stem) and stem not in NATIVE):
            continue
        return len(stem), end
    m = OPEN.match(w)  # मानवअधिकार
    return (m.end(), w[m.end():]) if m and _split_acronym_word(w) is None else None


def _loan(w, ph):
    return ["w"] + ph[1:] if w[0] == "व" and ph[0] == "b" else ph


def say(w):
    """The phones of one word."""
    for rx, by in SPELL:
        w = rx.sub(by, w)
    cut = seam(w)
    if cut:
        stem, end = w[:cut[0]], cut[1]
        a, b = say(stem), say(end)
        if _ALL.get(end) == "l":
            a, b = _loan(stem, a), _loan(end, b)
        return a + (["|"] if end in BREAK or end[0] in "अआऔ" and _ALL.get(end) != "l" else []) + b
    ph = list(g2p_v4_word(w))
    if LONG.match(w):
        ph.insert(1, ph[1])
    if ph and ph[-1] == "ʌ" and len(ph) > 2 and (w in BARE_WORDS or BARE.search(w) and not NOT_BARE.match(w)):
        ph.pop()
    elif ph and w[-1] in C and ph[-1] != "ʌ" and FULL.search(w) and not NOT_FULL.search(w):
        ph.append("ʌ")
    return ph

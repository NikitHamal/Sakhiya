"""Listens to the add-on: says words and sentences through the driver at the default rate, lets speech recognisers write down
what they hear, and lists the words they got wrong. Run it before a release; it fails when the voices got harder to understand.

    python3 tests/listen.py NEPALI_MODEL ENGLISH_MODEL

Both are folders with a NeMo CTC model for onnx-asr (pip install onnx-asr onnxruntime): IndicConformer Nepali and Parakeet CTC.
A recogniser makes mistakes of its own, so compare the numbers with the ones before a change, and look for a sound that is wrong
in many words rather than at single words. LIMITS are what version 0.9.0 got, with room for one or two chance mistakes.
"""
import difflib
import os
import re
import sys
import threading
from pathlib import Path

import numpy as np
import onnx_asr
import onnxruntime

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fake_nvda  # noqa: E402

fake_nvda.install(None)
sys.path.insert(0, str(HERE.parent / "addon/synthDrivers"))
os.environ.setdefault("SAKHIYA_LIB", str(HERE.parent / "build/libsakhiya.so"))
import sakhiya  # noqa: E402
import synthDriverHandler  # noqa: E402
from speech.commands import CharacterModeCommand  # noqa: E402
from sakhiya import text  # noqa: E402

EN_WORDS = """Settings|Open|Close|Cancel|Desktop|Chrome|Downloads|Recycle Bin|Google Chrome|Edit|Button|Password edit|Link|List|Next|Previous|Save|Delete|Rename|Paste|Refresh
|Microsoft Edge|File Explorer|Notifications|Volume|Reply|Search|Menu|Check box|Heading|Graphic|Visited link|Minimize|Maximize|Window|Folder|Documents|Pictures|Music|Videos
|Network|Bluetooth|Battery|Language|Restart|Shut down|Sleep|Sign out|Properties|New folder|Print|Help|About|Yes|No|Apply|Continue|Laya|Lite|Cut|File|Home|End|Up|Space|Tab|Undo
|Donate|Exit|Braille|Curtain|Tools|Cell|View|Row|Create|Audio|Shutdown""".replace("\n", "").split("|")
EN_PHRASES = """No next heading|Report spelling errors|Pan the view to the left|Move the mouse to the current object|Reset the configuration to factory defaults|Loading the page, please wait
|Unable to open the file|Show the list of links|Turn off the screen curtain|Notify me when updates are ready|Restart the computer now|Update the selected files|Browse mode is on
|Remove this item from the list|Left aligned text in the table|Speak typed characters|No suggestions were found|Copy the address to the clipboard|Enable touch support|Last changed yesterday
|Read the current line|Say all from here|Select a voice from the list|Automatic language switching|Your message was sent|New mail from Sunita|Play the next song|Folder view with twelve items
|Close all other windows|Report the time and date""".replace("\n", "").split("|")
NE_WORDS = """नमस्ते|खोल्नुहोस्|बन्द|सेटिङ|फाइल|नेपाल|काठमाडौँ|शीर्षक|बटन|सूची|अर्को|अघिल्लो|मेटाउनुहोस्|सुरक्षित|रद्द|खोज्नुहोस्|सन्देश|समाचार|मौसम|मिति|समय|आज|भोलि|हिजो|घर|विद्यालय|पुस्तक
|किताब|पानी|खाना|राम्रो|ठूलो|सानो|नयाँ|पुरानो|गीत|चित्र|भिडियो|फोन|जवाफ|पठाउनुहोस्|लेख्नुहोस्|पढ्नुहोस्|रोक्नुहोस्|सुरु|अन्त्य|मद्दत|भाषा|आवाज|छिटो|बिस्तारै|हो|होइन|धन्यवाद""".replace("\n", "").split("|")
NE_PHRASES = """यसअघि दुई पटक बैठक बसेको थियो|वर्षअघि बनेको बाटो भत्कियो|मानवअधिकार आयोगले विज्ञप्ति निकाल्यो|नियमअनुसार काम गर्नुपर्छ|बाबुआमाले छोरीलाई विद्यालय पठाए|हेलिकप्टरमार्फत उद्धार गरियो
|प्रहरीले तीन जनालाई पक्राउ गर्‍यो|आज बिहानदेखि पानी परिरहेको छ|सरकारले नयाँ बजेट ल्यायो|किसानले धान रोपे|नेपाली टोलीले खेल जित्यो|जम्मा तेह्र रुपैयाँ तिरे|कक्षामा सोह्र जना थिए|बैठक साढे तीन बजे सुरु हुन्छ
|मन्त्रीले प्रश्नको जवाफ दिए|उनीहरू गाउँ फर्किए|दुर्घटनामा दुई जना घाइते भए|अस्पतालमा उपचार भइरहेको छ|विद्यार्थीले पुरस्कार पाए|राजनीतिक दलहरू छलफलमा जुटे|काठमाडौँको मौसम सफा छ|बजारमा तरकारीको भाउ बढ्यो
|मलाई नेपाली गीत मन पर्छ|फोनको ब्याट्री सकियो|नयाँ सन्देश आएको छ|कृपया केही समय पर्खनुहोस्|चुनावको मिति घोषणा भयो|पहाडमा हिउँ परेको छ|हामी भोलि पोखरा जान्छौँ|उनले पुस्तक लेखेकी छन्""".replace("\n", "").split("|")
SETS = (("english words", "bilingual", EN_WORDS), ("english phrases", "bilingual", EN_PHRASES), ("bilingual words", "bilingual", NE_WORDS), ("bilingual phrases", "bilingual", NE_PHRASES), ("lite words", "lite", NE_WORDS), ("lite phrases", "lite", NE_PHRASES))
# a letter is said after "the letter is", as nobody and no recogniser can tell one short sound without anything around it
LETTERS = {"a": "a ay eh hey", "b": "b be bee", "c": "c see sea", "d": "d dee", "e": "e ee he", "f": "f ef eff", "g": "g gee", "h": "h aitch", "i": "i eye", "j": "j jay", "k": "k kay okay", "l": "l el ell", "m": "m em",
           "n": "n en", "o": "o oh", "p": "p pee pea", "q": "q queue cue", "r": "r are", "s": "s es ess", "t": "t tea tee", "u": "u you", "v": "v vee we", "w": "w", "x": "x ex", "y": "y why", "z": "z zed said"}
NE_LETTERS = "अआइउएऐओऔकखगघचछजझटठडढतथदधनपफबभमयरलवशसह"
LETTERS_LIMIT = 6
LIMITS = {"english words": 3, "english phrases": 13, "bilingual words": 3, "bilingual phrases": 5, "lite words": 5, "lite phrases": 5}


def record():
    done = threading.Event()
    heard = lambda synth=None: done.set()  # noqa: E731
    synthDriverHandler.synthDoneSpeaking.register(heard)
    fake_nvda.WavePlayer.SPEED = 1e6
    synth, out = sakhiya.SynthDriver(), {}
    say = lambda x: [CharacterModeCommand(True), x, CharacterModeCommand(False)] if len(x) == 1 else [x]  # noqa: E731
    player = fake_nvda.WavePlayer.last
    for name, voice, lines in SETS + (("letters", "bilingual", ["the letter is"] + sorted(LETTERS)), ("bilingual letters", "bilingual", list(NE_LETTERS)), ("lite letters", "lite", list(NE_LETTERS))):
        synth.voice = voice
        out[name] = []
        for line in lines:
            del player.heard[:]
            done.clear()
            synth.speak(say(line))
            assert done.wait(20), line
            out[name].append(np.frombuffer(b"".join(player.heard), np.int16).astype(np.float32) / 32767)
    synth.terminate()
    return out


def to_16k(x):
    n = len(x) // 3 * 3
    y = np.fft.irfft(np.fft.rfft(x[:n])[: n // 3 + 1] * (2 / 3), n * 2 // 3)
    return np.concatenate([np.zeros(2400), y, np.zeros(2400)]).astype(np.float32)


def words(line, english):
    """What counts is the sound, not the spelling: Nepali is compared as phones, without the vowel people write and do not say."""
    if english:
        return [re.sub(r"(.)\1+", r"\1", w) for w in re.findall("[a-z]+", text.english.normalize(line).lower())]
    same = str.maketrans({"ʃ": "s", "w": "b", "ŋ": "n", "ɳ": "n", "ɲ": "n", "ʌ": "", "j": "", "|": "", "\u0303": ""})
    return [re.sub(r"(.)\1+", r"\1", "".join(p for p, _ in text._nepali_phones(w)).translate(same)) for w in re.findall("[\u0900-\u0963]+", line)]


def same(said, got):
    """The same word, or the same with a stutter of the recogniser in it (prerevious)."""
    if said == got:
        return True
    return any(got[:i] + got[i + n:] == said and got[i:i + n] in (got[i + n:i + 2 * n], got[max(0, i - n):i]) for n in range(1, len(got) // 2 + 1) for i in range(len(got) - n + 1))


def misheard(a, b):
    if same("".join(a), "".join(b)):  # only written together or apart
        return set()
    bad = set()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, False).get_opcodes():
        if op == "replace" and i2 - i1 == j2 - j1:
            bad |= {i for i, j in zip(range(i1, i2), range(j1, j2)) if not same(a[i], b[j])}
        elif op != "equal":
            bad |= set(range(i1, i2))
    return bad


def main():
    sounds, bad = record(), 0
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    judges = [onnx_asr.load_model("nemo-conformer-ctc", p, quantization="int8", sess_options=options, providers=["CPUExecutionProvider"]) for p in sys.argv[1:3]]
    for name, _, lines in SETS:
        english = name.startswith("english")
        total = wrong = first = 0
        notes = []
        order, heard = sorted(range(len(lines)), key=lambda i: len(sounds[name][i])), {}
        after = {}
        for at in range(0, len(order), 8):  # alike in length, which is quicker
            some = order[at:at + 8]
            heard.update(zip(some, judges[english].recognize([to_16k(sounds[name][i]) for i in some], sample_rate=16000)))
            if english:  # a recogniser stumbles over a sound without anything before it, so it also hears each line after some words
                after.update(zip(some, judges[1].recognize([to_16k(np.concatenate([sounds["letters"][0], np.zeros(4200), sounds[name][i]])) for i in some], sample_rate=16000)))
        for i, line in enumerate(lines):
            got = heard[i]
            a = words(line, english)
            missed = misheard(a, words(got, english))
            if missed and english:
                missed &= {k - 3 for k in misheard(["the", "leter", "is"] + a, words(after[i], True))}
            total, wrong, first = total + len(a), wrong + len(missed), first + (0 in missed)
            if missed:
                notes.append("%s > %s" % (line, got))
        fine = wrong <= LIMITS.get(name, total)
        bad += not fine
        print("%s %s: %d of %d words misheard (at most %s), %d of %d at the start" % ("ok  " if fine else "FAIL", name, wrong, total, LIMITS.get(name), first, len(lines)))
        if "-v" in sys.argv or not fine:
            print("     " + "\n     ".join(notes))
    carrier, *clips = sounds["letters"]
    heard = judges[1].recognize([to_16k(np.concatenate([carrier, np.zeros(4200), x])) for x in clips], sample_rate=16000)
    wrong = ["%s > %s" % (c, h) for c, h in zip(sorted(LETTERS), heard) if (re.findall("[a-z]+", h.lower()) or [""])[-1] not in LETTERS[c].split()]
    bad += len(wrong) > LETTERS_LIMIT
    print("%s letters: %d of 26 misheard (at most %d) %s" % ("ok  " if len(wrong) <= LETTERS_LIMIT else "FAIL", len(wrong), LETTERS_LIMIT, wrong))
    for name, xs in (("letters", clips), ("bilingual letters", sounds["bilingual letters"]), ("lite letters", sounds["lite letters"])):
        long = [np.sum(np.sqrt(np.mean(x[: len(x) // 240 * 240].reshape(-1, 240) ** 2, 1)) > 0.02) / 100.0 for x in xs]
        loud = [20 * np.log10(np.sqrt(np.mean(x[np.abs(x) > 0.02] ** 2))) for x in xs]
        fine = min(long) >= 0.2 and min(loud) > -20 and max(loud) - min(loud) < 5
        bad += not fine
        print("%s %s can be heard: %.2f to %.2f s, %.0f to %.0f dB" % ("ok  " if fine else "FAIL", name, min(long), max(long), min(loud), max(loud)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

"""Drives the add-on as NVDA does: python test_driver.py [NVDA's source folder]

On Linux set SAKHIYA_LIB to build/libsakhiya.so; on Windows the add-on's DLL is used.
"""
import os
import random
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fake_nvda  # noqa: E402

source = sys.argv[1] if len(sys.argv) > 1 and sys.version_info >= (3, 14) else None
log = fake_nvda.install(source)
sys.path.insert(0, os.path.join(os.environ.get("SAKHIYA_ADDON") or os.path.join(HERE, "..", "addon"), "synthDrivers"))
import sakhiya  # noqa: E402
import synthDriverHandler as H  # noqa: E402
from speech.commands import BreakCommand, CharacterModeCommand, IndexCommand, LangChangeCommand, PitchCommand, RateCommand, VolumeCommand  # noqa: E402

bad, events, done = 0, [], threading.Event()


def check(name, ok, note=""):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", name, note)
    sys.stdout.flush()


def on_index(synth=None, index=None):
    events.append(index)


def on_done(synth=None):
    events.append("done")
    done.set()


H.synthIndexReached.register(on_index)
H.synthDoneSpeaking.register(on_done)
player_type = fake_nvda.WavePlayer
player_type.SPEED = 8.0


def speak(seq, wait=20):
    """-> (events, seconds of sound heard, ms to the first sound)"""
    p = player_type.last
    del events[:]
    del p.heard[:]
    done.clear()
    p.first_fed = None
    t = time.perf_counter()
    synth.speak(seq)
    if wait:
        assert done.wait(wait), "never finished"
    return list(events), sum(map(len, p.heard)) / 48000.0, 1e3 * ((p.first_fed or t) - t)


check("available", sakhiya.SynthDriver.check())
t = time.perf_counter()
synth = sakhiya.SynthDriver()
print("     started in %.0f ms, Python %s" % (1e3 * (time.perf_counter() - t), sys.version.split()[0]))
H._curSynth = synth
synth.initSettings()
if source:
    import config

    c = config.conf["speech"]["sakhiya"]
    check("settings saved", c.get("voice") == "bilingual" and c.get("rate") == 50 and c.get("englishVoice") is True, dict(c))
speak(["नमस्ते hello"])

got, secs, ms = speak([IndexCommand(1), "नमस्ते, म सखिया हुँ।", IndexCommand(2), "Settings button", IndexCommand(3)])
check("index marks in order, then done", got == [1, 2, 3, "done"], got)
check("sound", 1.5 < secs < 6, "%.2f s" % secs)
# Say-All: back-to-back queued speak() calls share one idle() and one trailing done
p = player_type.last
del events[:]
del p.heard[:]
done.clear()
idles = p.idles
synth.speak([IndexCommand(10), "नमस्ते, म सखिया हुँ।", IndexCommand(11)])
synth.speak([IndexCommand(12), "Settings button", IndexCommand(13)])
synth.speak([IndexCommand(14), "आज मौसम रमाइलो छ।", IndexCommand(15)])
assert done.wait(20), "queued say-all never finished"
check("say-all index marks in order, one done", events == [10, 11, 12, 13, 14, 15, "done"], list(events))
check("say-all single idle", p.idles - idles == 1, "%d idles" % (p.idles - idles))
# Trailing empty and index-only utterances queued behind spoken audio still drain once and finish
del events[:]
del p.heard[:]
done.clear()
idles = p.idles
synth.speak([IndexCommand(20), "नमस्ते", IndexCommand(21)])
synth.speak([IndexCommand(22)])
synth.speak([])
assert done.wait(20), "trailing empty queued utterances never finished"
check("trailing empty queued utterances finish cleanly", events == [20, 21, 22, "done"] and not p.playing, list(events))
check("trailing empty queued utterances single idle", p.idles - idles == 1, "%d idles" % (p.idles - idles))
for seq in ([], [""], ["  "], [IndexCommand(5)], ["😀", IndexCommand(6)], [IndexCommand(7), "..."]):
    got, _, _ = speak(seq)
    check("nothing to say still finishes: %r" % (seq,), got == [i.index for i in seq if isinstance(i, IndexCommand)] + ["done"], got)
got, _, _ = speak([CharacterModeCommand(True), "क", IndexCommand(1), "a", IndexCommand(2), "ि", CharacterModeCommand(False), IndexCommand(3)])
check("characters", got == [1, 2, 3, "done"], got)
dispatched = []
_orig_speak = synth._speaker.speak
synth._speaker.speak = lambda items: (dispatched.append(list(items)), _orig_speak(items))
try:
    for seq in (
        [LangChangeCommand("en"), "Settings", LangChangeCommand("ne"), "."],
        ["Click here", BreakCommand(100), "."],
        [PitchCommand(offset=30), "Settings", PitchCommand(), "?"],
        [RateCommand(offset=10), "Settings", RateCommand(), "!"],
        [VolumeCommand(offset=-10), "Settings", VolumeCommand(), ","],
    ):
        dispatched.clear()
        got, _, _ = speak(seq)
        kinds = [it[0] for it in dispatched[-1]]
        check("no character-mode flush for trailing punctuation: %r" % (seq,), "characters" not in kinds and got == ["done"], (kinds, got))
    for sym in (".", "?"):
        dispatched.clear()
        got, secs, _ = speak([CharacterModeCommand(True), sym])
        kinds = [it[0] for it in dispatched[-1]]
        check("explicit character mode speaks %r" % (sym,), kinds == ["characters"] and secs > 0 and got == ["done"], (kinds, secs, got))
    dispatched.clear()
    got, secs, _ = speak(["."])
    kinds = [it[0] for it in dispatched[-1]]
    check("standalone punctuation stays silent in text mode", kinds == ["text"] and secs == 0 and got == ["done"], (kinds, secs, got))
    dispatched.clear()
    got, secs, _ = speak(["a"])
    kinds = [it[0] for it in dispatched[-1]]
    check("standalone letter routes to characters", kinds == ["characters"] and secs > 0 and got == ["done"], (kinds, secs, got))
    for seq, want in (
        ([PitchCommand(offset=30), "A", PitchCommand()], ["done"]),
        ([LangChangeCommand("en"), "a"], ["done"]),
        ([IndexCommand(1), PitchCommand(offset=30), "A", PitchCommand(), IndexCommand(2)], [1, 2, "done"]),
    ):
        dispatched.clear()
        got, secs, _ = speak(seq)
        kinds = [it[0] for it in dispatched[-1]]
        check("command-wrapped letter routes to characters: %r" % (seq,), "characters" in kinds and secs > 0 and got == want, (kinds, secs, got))
finally:
    synth._speaker.speak = _orig_speak
for c in "कठnews":  # typed letters: heard at once, long enough to tell, and not said three times
    secs = speak([CharacterModeCommand(True), c])[1]
    x = memoryview(b"".join(player_type.last.heard)).cast("h")
    quiet = next(i for i, v in enumerate(x) if abs(v) > 160) / 24.0
    check("letter " + c, 0.15 < secs < 0.95 and quiet < 10, "%.2f s, %.0f ms of silence first" % (secs, quiet))
a = speak(["घर"])[1]
b = speak(["घर", BreakCommand(500), "घर"])[1]
check("break", 0.45 < b - 2 * a < 0.7, "%.2f s" % (b - 2 * a))


def pitch_of(data):
    import array

    x = array.array("h")
    x.frombytes(b"".join(data))
    x = [float(v) for v in x[len(x) // 3: len(x) // 3 + 2400]]
    best = max(range(50, 200), key=lambda k: sum(x[i] * x[i + k] for i in range(0, 2000, 2)))
    return 24000.0 / best


speak([CharacterModeCommand(True), "a"])
low = pitch_of(player_type.last.heard)
speak([CharacterModeCommand(True), PitchCommand(offset=30), "a"])
high = pitch_of(player_type.last.heard)
check("capitals are said higher", 1.1 < high / low < 1.6, "%.0f Hz, %.0f Hz" % (low, high))

for voice in ("lite", "bilingual"):
    synth.voice = voice
    text = "आज मौसम निकै रमाइलो र शान्त छ"
    lengths = []
    for rate, boost in ((0, False), (50, False), (100, False), (100, True)):
        synth.rate, synth.rateBoost = rate, boost
        lengths.append(speak([text])[1])
    synth.rate, synth.rateBoost = 50, False
    check("%s: faster is shorter" % voice, all(x > 1.25 * y for x, y in zip(lengths, lengths[1:])), " ".join("%.2f s" % x for x in lengths))
    words = "घर फाइल सेटिङ पानी बत्ती स्कुल किताब कलम ढोका झ्याल Desktop Settings Chrome Volume Network Printer".split()
    for w in words:  # each once, so nothing comes from the store
        time.sleep(0.01)
    ms = sorted(speak([w + " " + voice[0]])[2] for w in words)
    print("     %s: first sound after %.0f ms (middle), %.0f ms (slowest) for short words" % (voice, ms[len(ms) // 2], ms[-1]))
    long_ = speak(["नेपालको राजधानी काठमाडौँ हिमालको काखमा रहेको एउटा ऐतिहासिक सहर हो।"])[2]
    again = [speak(["घर"])[2] for _ in range(3)][-1]
    print("     %s: %.0f ms for a sentence of ten words, %.1f ms for a word said before" % (voice, long_, again))
synth.voice = "laya"
check("a voice saved by an earlier version becomes the bilingual one", synth.voice == "bilingual" and list(synth.availableVoices) == ["bilingual", "lite"], synth.voice)
synth.voice = "lite"
said = []
_orig_say = synth._speaker._play
synth._speaker._play = lambda turn, piece, ends, blocks: (said.append((piece.lang, piece.source_lang)), _orig_say(turn, piece, ends, blocks))[1]
speak(["नमस्ते", "Save file"])
check("the English voice reads English for Lite", said == [("ne", "ne"), ("en", "en")], said)
del said[:]
speak([CharacterModeCommand(True), "a", "क"])
check("and its letters", [a for a, _ in said] == ["en", "ne"], said)
synth.voice = "bilingual"
del said[:]
speak(["Donate"])
check("bilingual routes standalone English UI command to english.skv", said == [("en", "en")], said)
del said[:]
speak([CharacterModeCommand(True), "a", "क"])
check("bilingual routes English letters to english.skv and Nepali letters to bilingual.skv", [a for a, _ in said] == ["en", "ne"], said)
del said[:]
speak(["आजको server update पछि, everything works cleanly."])
check("bilingual keeps mixed Nepali-English sentence on bilingual.skv", said and all(lang == "bi81" for lang, _ in said), said)
synth._speaker._play = _orig_say
synth.voice = "lite"
synth.englishVoice = False
check("Nepali voice reads English", speak(["Save file"])[0] == ["done"])
synth.englishVoice = True
synth.voice = "bilingual"
try:
    synth.voice = "nobody"
    check("unknown voice refused", False)
except ValueError:
    check("unknown voice refused", True)

# cancel: silence at once, nothing from before is heard afterwards, no late index or done
player = player_type.last
player_type.SPEED = 1.0
long_text = ["नेपालको राजधानी काठमाडौँ हिमालको काखमा रहेको एउटा ऐतिहासिक सहर हो। " * 6, IndexCommand(99)]
rnd, worst, late = random.Random(1), 0.0, 0
for n in range(60):
    speak(long_text, wait=0)
    time.sleep(rnd.random() * 0.06)
    t = time.perf_counter()
    synth.cancel()
    worst = max(worst, time.perf_counter() - t)
    del events[:]
    time.sleep(0.03)
    fed = player.fed
    time.sleep(0.02)
    late += bool(player.playing) or player.fed != fed or bool(events)
check("cancel is instant", worst < 0.05, "%.1f ms at worst" % (worst * 1e3))
check("nothing is heard after cancel", late <= 0, "%d of 60" % late)
# Cancelling back-to-back queued utterances drops all queued chunks cleanly
del events[:]
done.clear()
synth.speak(long_text)
synth.speak(long_text)
synth.speak([IndexCommand(101), "अन्तिम", IndexCommand(102)])
time.sleep(0.05)
synth.cancel()
del events[:]
time.sleep(0.03)
fed = player.fed
time.sleep(0.02)
check("queued say-all cancels cleanly", not player.playing and player.fed == fed and not events, list(events))
player_type.SPEED = 8.0
for n in range(150):  # arrowing quickly through a list
    synth.speak([rnd.choice(["Settings", "फाइल", "घर जाऔँ", "Volume 50", "x"]), IndexCommand(n)])
    if rnd.random() < 0.9:
        synth.cancel()
got = speak(["अन्तिम", IndexCommand(1000)])[0]
check("still speaking after 150 quick cancels", got[-2:] == [1000, "done"], got[-3:])
synth.speak(long_text)
time.sleep(0.1)
synth.pause(True)
time.sleep(0.1)
held = len(player.heard)
time.sleep(0.2)
check("pause holds", len(player.heard) == held)
synth.pause(False)
time.sleep(0.2)
check("resume goes on", len(player.heard) > held)
synth.cancel()


# End-to-end bilingual voice test
check("bilingual voice available", "bilingual" in synth.availableVoices)
synth.voice = "bilingual"
got, secs, _ = speak([IndexCommand(10), "नमस्ते! आजको meeting तीन बजे start हुन्छ,", IndexCommand(11), "Hello, world!", IndexCommand(12)])
check("bilingual: index marks in order, then done", got == [10, 11, 12, "done"], got)
check("bilingual: sound", 1.0 < secs < 10.0, "%.2f s" % secs)
got, _, _ = speak([CharacterModeCommand(True), "क", IndexCommand(21), "a", IndexCommand(22), CharacterModeCommand(False), IndexCommand(23)])
check("bilingual: character mode", got == [21, 22, 23, "done"], got)
lengths = []
for rate, boost in ((0, False), (50, False), (100, False), (100, True)):
    synth.rate, synth.rateBoost = rate, boost
    lengths.append(speak(["आजको server update पछि, everything works cleanly."])[1])
synth.rate, synth.rateBoost = 50, False
check("bilingual: faster is shorter", all(x > 1.2 * y for x, y in zip(lengths, lengths[1:])), " ".join("%.2f s" % x for x in lengths))
player = player_type.last
player_type.SPEED = 1.0
bi_long = ["नमस्ते! आजको meeting तीन बजे start हुन्छ, कृपया समयमै join गर्नुहोला। " * 4, IndexCommand(199)]
bi_worst, bi_late = 0.0, 0
for _ in range(20):
    speak(bi_long, wait=0)
    time.sleep(0.02)
    t = time.perf_counter()
    synth.cancel()
    bi_worst = max(bi_worst, time.perf_counter() - t)
    del events[:]
    time.sleep(0.03)
    fed = player.fed
    time.sleep(0.02)
    bi_late += bool(player.playing) or player.fed != fed or bool(events)
player_type.SPEED = 8.0
check("bilingual: cancel is instant", bi_worst < 0.05, "%.1f ms at worst" % (bi_worst * 1e3))
check("bilingual: nothing heard after cancel", bi_late <= 0, "%d of 20" % bi_late)
got = speak(["अन्तिम test", IndexCommand(200)])[0]
check("bilingual: speaks cleanly after cancel", got == [200, "done"], got)

t = time.perf_counter()
synth.terminate()
check("closes quickly while speaking", time.perf_counter() - t < 1.0 and not synth._speaker._thread.is_alive(), "%.0f ms" % (1e3 * (time.perf_counter() - t)))

# ---- bilingual-only startup, voice availability check, conditional warmup, and bi81 SHORT slowdown ----
from sakhiya import engine as sakhiya_engine, speaker as sakhiya_speaker, text as sakhiya_text  # noqa: E402

real_voice_path = sakhiya_engine.voice_path
with tempfile.TemporaryDirectory() as empty_dir:
    try:
        sakhiya_engine.voice_path = lambda name: os.path.join(empty_dir, name + ".skv")
        sakhiya_speaker.voice_path = sakhiya_engine.voice_path
        check("check() is False when zero .skv files exist", not sakhiya.SynthDriver.check())
    finally:
        sakhiya_engine.voice_path = real_voice_path
        sakhiya_speaker.voice_path = real_voice_path

if os.path.isfile(real_voice_path("bilingual")):
    with tempfile.TemporaryDirectory() as missing_dir:
        def only_bilingual(name):
            return real_voice_path(name) if name == "bilingual" else os.path.join(missing_dir, name + ".skv")

        try:
            sakhiya_engine.voice_path = only_bilingual
            sakhiya_speaker.voice_path = only_bilingual
            check("check() is True with only bilingual.skv", sakhiya.SynthDriver.check())
            bi_synth = sakhiya.SynthDriver()
            check("bilingual-only startup selects bilingual", bi_synth.voice == "bilingual" and list(bi_synth.availableVoices) == ["bilingual"], bi_synth.voice)
            synth = bi_synth
            got, secs, _ = speak(["Settings"])
            check("bilingual-only speaks short English UI label", got == ["done"] and secs > 0.1, (got, "%.2f s" % secs))
            got, secs, _ = speak(["नमस्ते"])
            check("bilingual-only speaks Nepali", got == ["done"] and secs > 0.1, (got, "%.2f s" % secs))
            check("the bilingual voice needs no other", list(bi_synth._speaker._voices) == ["bilingual"], list(bi_synth._speaker._voices))
            bi_synth.terminate()
        finally:
            sakhiya_engine.voice_path = real_voice_path
            sakhiya_speaker.voice_path = real_voice_path

with tempfile.TemporaryDirectory() as missing_dir:
    def only_lite(name):
        return real_voice_path(name) if name == "lite" else os.path.join(missing_dir, name + ".skv")

    try:
        sakhiya_engine.voice_path = only_lite
        sakhiya_speaker.voice_path = only_lite
        synth = sakhiya.SynthDriver()
        got, secs, _ = speak(["Settings"])
        check("Lite on its own reads English too", synth.voice == "lite" and got == ["done"] and secs > 0.1 and list(synth._speaker._voices) == ["lite"], (got, "%.2f s" % secs))
        synth.terminate()
        # a Lite that knows English, as the next one will: nothing is handed to another voice when english.skv is absent
        sakhiya_engine.voice_path = sakhiya_speaker.voice_path = lambda name: real_voice_path("bilingual") if name == "lite" else os.path.join(missing_dir, name + ".skv")
        synth = sakhiya.SynthDriver()
        got, secs, _ = speak(["नमस्ते! आजको meeting", "Settings", CharacterModeCommand(True), "a"])
        check("a bilingual Lite says English itself", got == ["done"] and secs > 1 and list(synth._speaker._voices) == ["lite"], (got, list(synth._speaker._voices)))
        synth.terminate()
    finally:
        sakhiya_engine.voice_path = real_voice_path
        sakhiya_speaker.voice_path = real_voice_path

# Verify Speaker._say applies SHORT slowdown to short English bi81 pieces (and en) and one Nepali word, but not to longer text
class _SpyVoice(object):
    def __init__(self, bilingual):
        self.bilingual = bilingual
        self.calls = []

    def start(self, phones, stress, speed, squeeze_from, pitch, expression, gain, opening=0, before=(), after=(), *rest):
        self.calls.append((list(phones), speed, before, after))
        return [256 * (i + 1) for i in range(len(phones))]

    def read(self, n):
        return b""

    def cancel(self):
        pass

    def close(self):
        pass


spy_bi, spy_lite, spy_en = _SpyVoice(True), _SpyVoice(False), _SpyVoice(False)
dummy_speaker = object.__new__(sakhiya_speaker.Speaker)
dummy_speaker._voices = {"bilingual": spy_bi, "lite": spy_lite, "english": spy_en}
dummy_speaker._kept, dummy_speaker._kept_bytes = sakhiya_speaker.collections.OrderedDict(), 0
dummy_speaker._turn = 0
dummy_speaker._player = player_type.last
dummy_speaker._on_index = lambda i: None
dummy_speaker._play = lambda turn, piece, ends, blocks: True
how_bi = sakhiya_speaker.Settings("bilingual", True, "en", 1.3, 1.0, 1.0, 1.0)
how_lite = sakhiya_speaker.Settings("lite", True, "en", 1.3, 1.0, 1.0, 1.0)

dummy_speaker._say(0, sakhiya_text.pieces(["Settings"], bilingual=True)[0][0], how_bi)
dummy_speaker._say(0, sakhiya_text.pieces(["नमस्ते"], bilingual=True)[0][0], how_bi)
dummy_speaker._say(0, sakhiya_text.pieces(["No next heading"], bilingual=True)[0][0], how_bi)
dummy_speaker._kept.clear()
dummy_speaker._say(0, sakhiya_text.pieces(["Settings"], english_lang="en")[0][0], how_lite)
dummy_speaker._kept.clear()
dummy_speaker._say(0, sakhiya_text.pieces(["Settings"], english_lang="en")[0][0], how_bi)
dummy_speaker._say(0, sakhiya_text.pieces(["मेरो नाम राम हो"], bilingual=True)[0][0], how_bi)

expected_short = how_bi.speed / sakhiya_speaker.SHORT
check(
    "Speaker._say applies SHORT slowdown to short English bi81 piece",
    abs(spy_bi.calls[0][1] - expected_short) < 1e-6 and not spy_bi.calls[0][2] and spy_bi.calls[0][3] == ((".", 0),),
    spy_bi.calls[0],
)
check(
    "Speaker._say gives one Nepali word more time, and a sentence the normal speed",
    abs(spy_bi.calls[1][1] - how_bi.speed / sakhiya_speaker.SHORT_NE) < 1e-6 and not spy_bi.calls[1][2] and abs(spy_bi.calls[3][1] - how_bi.speed) < 1e-6,
    spy_bi.calls[1],
)
check(
    "Speaker._say keeps normal speed for 3+ word English bi81 piece",
    abs(spy_bi.calls[2][1] - how_bi.speed) < 1e-6 and spy_bi.calls[2][2][-1] == (",", 0),
    spy_bi.calls[2],
)
check(
    "Speaker._say gives Lite and bilingual standalone en pieces to english.skv with SHORT slowdown",
    not spy_lite.calls and len(spy_en.calls) == 2 and spy_en.calls[0] == spy_en.calls[1] and abs(spy_en.calls[0][1] - expected_short) < 1e-6,
    spy_en.calls,
)
ne_word_piece = sakhiya_text.pieces(["नमस्ते"], bilingual=True)[0][0]
for sp, want in ((0.8, 0.8), (1.0, 1.0), (1.1, 1.0), (1.15, 1.0), (1.2961, 1.2961 / sakhiya_speaker.SHORT_NE)):
    dummy_speaker._kept.clear()
    spy_bi.calls.clear()
    dummy_speaker._say(0, ne_word_piece, sakhiya_speaker.Settings("bilingual", True, "en", sp, 1.0, 1.0, 1.0))
    got_sp = spy_bi.calls[0][1]
    check(
        "Speaker._say clamps SHORT_NE at 1.0x for speed %.4f" % sp,
        abs(got_sp - want) < 1e-6,
        "got %.6f, want %.6f" % (got_sp, want),
    )

check("nothing in NVDA's log", not log.errors, "\n".join(log.errors[:3]))
os._exit(1 if bad else 0)

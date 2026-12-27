"""The thread that speaks: takes utterances, makes the sound and feeds it to the player as it is made."""
import array
import collections
import os
import queue
import threading


from . import text
from .engine import Voice, load_library, voice_path

SAMPLE_RATE = 24000
SQUEEZE_FROM = 1.25  # beyond this speed finished sound is shortened, which stays clearer than a hurried network
GAPS = {text.NONE: 0, text.CLAUSE: 75, text.SENTENCE: 170}  # ms after a piece, at normal speed
BLOCK = 2400  # samples; making the first takes about 1 ms, and less than this can run out on a busy computer before the next is there
LETTER = {"ne": 1.0, "en": 0.8}  # English and Nepali letters on their own are said this much slower than words
# so many vowels at the start of a longer piece are not hurried. Lite slurs the first word otherwise; the bilingual voice does not, and is better left alone
OPENING = {"lite": 2}
ENGLISH = "english"  # says standalone English pieces and English for a voice that knows only Nepali
COMMA = ((",", 0),)
SHORT = 1.1  # one or two English words on their own are said this much slower
SHORT_NE = 1.15  # so is one Nepali word by a bilingual voice, which hurries it otherwise
LETTER_LEAST = 40  # frames of 10.7 ms that a letter lasts at least, at normal speed
NORMAL = 1.3  # how.speed at the default rate
LETTER_LEVEL = 5900  # how loud letters are: some come out four times softer than others
HEARD = 160  # nothing softer than this is heard
SILENT = 60  # the first sound of a word can be soft, so only what is below this is cut from its start
QUIET = 650  # softer than this does not count for the level
KEEP_BYTES = 3000000  # short things said again (letters, "button") are kept


class Settings(object):
    """How a stretch of speech is to sound."""

    __slots__ = ("voice", "english_voice", "fallback", "speed", "pitch", "expression", "gain")

    def __init__(self, voice, english_voice, fallback, speed, pitch, expression, gain):
        self.voice, self.english_voice, self.fallback = voice, english_voice, fallback
        self.speed, self.pitch, self.expression, self.gain = speed, pitch, expression, gain


def silence(ms):
    return b"\0\0" * int(SAMPLE_RATE * ms / 1000)


def _from_sound(data, gain):
    """Without the silence at its start, which is only a wait."""
    for i, s in enumerate(array.array("h", data)):
        if s > SILENT * gain or s < -SILENT * gain:
            return data[2 * max(0, i - 120):]
    return data


def _letter(read, gain):
    """The sound of a letter: heard at once, and as loud as every other letter."""
    got = b""
    while True:
        data = read(BLOCK)
        if not data:
            break
        got += data
    sound = array.array("h", got)
    loud = [s * s for s in sound[::4] if s > QUIET * gain or s < -QUIET * gain]
    if not loud:
        return got
    by = min(LETTER_LEVEL * gain / (sum(loud) / float(len(loud))) ** 0.5, 5.0, 31000.0 / max(max(sound), -min(sound)))
    start = next(i for i, s in enumerate(sound) if s > HEARD * gain or s < -HEARD * gain)  # there is one: some are loud
    return array.array("h", [int(s * by) for s in sound[max(0, start - 120):]]).tobytes()


class Speaker(object):
    """player: an nvwave.WavePlayer. on_index(index) and on_done() are called as the sound is heard."""

    _keep_bytes = None
    _raw_model = False

    def __init__(self, player, on_index, on_done, on_error, voice, keep_bytes=None, raw_model=False):
        self._player, self._on_index, self._on_done, self._on_error = player, on_index, on_done, on_error
        self._keep_bytes = None if keep_bytes is None else max(0, int(keep_bytes))
        self._raw_model = bool(raw_model)
        self._lib = load_library()
        self._voices = {voice: Voice(self._lib, voice)}
        self._kept, self._kept_bytes = collections.OrderedDict(), 0
        self._jobs = queue.Queue()
        self._turn = 0  # goes up at every cancel; work from an earlier turn is dropped
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="sakhiya")
        self._thread.daemon = True
        self._thread.start()
        self._jobs.put((0, "warm", voice))

    # ---- called by NVDA's main thread ----

    def speak(self, items):
        """items: ("text", parts, Settings), ("characters", parts, Settings) or ("break", ms)"""
        self._jobs.put((self._turn, "speak", items))

    def cancel(self):
        with self._lock:
            self._turn += 1
            for v in self._voices.values():
                v.cancel()
        self._player.stop()

    def pause(self, switch):
        self._player.pause(switch)

    def close(self):
        self.cancel()
        self._jobs.put((None, "quit", None))
        self._thread.join(5)
        if not self._thread.is_alive():
            for v in self._voices.values():
                v.close()
        self._player.close()

    # ---- the thread ----

    def _run(self):
        while True:
            turn, what, items = self._jobs.get()
            if what == "quit":
                return
            try:
                if what == "warm":
                    bilingual = self._voice(items).bilingual
                    if os.path.isfile(voice_path(ENGLISH)):
                        self._voice(ENGLISH)
                    text.pieces(["नमस्ते hello"], bilingual=bilingual)
                elif turn == self._turn:
                    self._speak(turn, items)
            except Exception:
                self._on_error()
                if what == "speak" and turn == self._turn and self._jobs.empty():
                    self._on_done()  # or "say all" would wait for ever

    def _voice(self, name):
        v = self._voices.get(name)
        if v is None:
            v = Voice(self._lib, name)
            with self._lock:  # cancel() goes through the voices from another thread
                self._voices[name] = v
        return v

    def _feed(self, turn, data, index=None):
        """-> False when cancelled. The index is reported once the data has been heard."""
        if turn != self._turn:
            return False
        if index is None:
            self._player.feed(data)
        else:
            self._player.feed(data, onDone=lambda: turn == self._turn and self._on_index(index))
        if turn != self._turn:  # cancelled in between: what was just fed must not be heard
            self._player.stop()
            return False
        return True

    def _speak(self, turn, items):
        gap = 0
        for item in items:
            if item[0] == "break":
                gap += item[1]
                continue
            kind, parts, how = item
            bilingual = self._voice(how.voice).bilingual
            has_english = (not self._raw_model) and os.path.isfile(voice_path(ENGLISH))
            english_voice = how.english_voice and (bilingual or has_english)
            use_english = has_english and english_voice
            has_nepali = any(isinstance(p, str) and (text._DEVA.search(p) or text._DEVA_DIGIT.search(p)) for p in parts)
            use_bilingual = bilingual and (has_nepali or not use_english)
            en_lang = "en" if use_english else "bi81"
            waiting = []
            if kind == "characters":
                out = []
                for p in parts:
                    if isinstance(p, int):
                        if out:
                            out[-1].marks.append((p, len(out[-1].phones)))
                        else:
                            waiting.append(p)
                    else:
                        out += text.characters(p, english_voice, how.fallback, bilingual=bilingual and not use_english, english_lang=en_lang, eval_clean=self._raw_model)
                pieces, left = out, []
            else:
                pieces, left = text.pieces(parts, english_voice, how.fallback, bilingual=use_bilingual, english_lang=en_lang, eval_clean=self._raw_model)
            for index in waiting:
                if not self._feed(turn, silence(1), index):
                    return
            for piece in pieces:
                if gap and not self._feed(turn, silence(gap)):
                    return
                if not self._say(turn, piece, how):
                    return
                gap = GAPS[piece.end] / max(how.speed, 0.5)
            for index in left:
                if not self._feed(turn, silence(1), index):
                    return
        if gap >= 1 and items[-1][0] == "break" and not self._feed(turn, silence(gap)):
            return
        if turn == self._turn and self._jobs.empty():
            self._player.idle()  # waits until everything has been heard
            if turn == self._turn and self._jobs.empty():
                self._on_done()

    def _say(self, turn, piece, how):
        name = how.voice if self._raw_model else (ENGLISH if piece.lang == "en" else how.voice if piece.lang == "ne" or self._voice(how.voice).bilingual else ENGLISH)
        keep_limit = KEEP_BYTES if self._keep_bytes is None else self._keep_bytes
        key = None
        if keep_limit > 0 and (len(piece.phones) <= 14 or piece.letter):
            key = (name, tuple(piece.phones), tuple(piece.stress), piece.before, piece.after, how.speed, how.pitch, how.expression, how.gain)
            hit = self._kept.pop(key, None)
            if hit:
                self._kept[key] = hit
                return self._play(turn, piece, hit[0], iter([hit[1]]))
        voice = self._voice(name)
        if self._raw_model:
            ends = voice.start(piece.phones, piece.stress, how.speed, 0.0, how.pitch, how.expression, how.gain, 0, (), (), 0, 1)
        elif piece.letter:
            pace = how.speed if how.speed < NORMAL else (NORMAL * how.speed) ** 0.5  # at a fast rate letters hurry less than sentences
            speed = pace * LETTER["en" if piece.source_lang == "en" else "ne"]
            ends = voice.start(piece.phones, piece.stress, speed, SQUEEZE_FROM, how.pitch, how.expression, how.gain, 0, piece.before, piece.after, int(LETTER_LEAST / max(pace, 0.8)), 0, 2)
        else:
            opening, short = OPENING.get(name, 0), piece.phones.count("<sp>") + piece.phones.count("|") < 2
            short_en = short and piece.source_lang == "en"
            short_ne = piece.lang == "bi81" and piece.source_lang == "ne" and "|" not in piece.phones
            speed = how.speed / SHORT if short_en else min(how.speed, max(1.0, how.speed / SHORT_NE)) if short_ne else how.speed
            if short_en:
                opening = 0
            before = piece.before or (COMMA if opening and not short else ())
            ends = voice.start(piece.phones, piece.stress, speed, SQUEEZE_FROM, how.pitch, how.expression, how.gain, opening, before, piece.after, 0, 2 if opening else 1)
        if ends is None:
            return turn == self._turn
        if turn != self._turn:
            return False
        whole = []

        def blocks():
            if piece.letter and not self._raw_model:
                data = _letter(voice.read, how.gain)
                if data:
                    whole.append(data)
                    yield data
                return
            first = True
            while True:
                data = voice.read(BLOCK)
                if not data:
                    return
                if first and not self._raw_model:
                    data, first = _from_sound(data, how.gain), False
                else:
                    first = False
                if key:
                    whole.append(data)
                yield data

        if not self._play(turn, piece, ends, blocks()):
            return False
        if key:
            data = b"".join(whole)
            self._kept[key] = (ends, data)
            self._kept_bytes += len(data)
            while self._kept_bytes > keep_limit:
                self._kept_bytes -= len(self._kept.popitem(last=False)[1][1])
        return True

    def _play(self, turn, piece, ends, blocks):
        marks = [(2 * ends[at - 1] if at else 0, index) for index, at in piece.marks]
        done = 0
        for data in blocks:
            start = 0
            while marks and marks[0][0] <= done + len(data):
                at, index = marks.pop(0)
                cut = max(at - done, start)
                if not self._feed(turn, data[start:cut] or silence(1), index):
                    return False
                start = cut
            if start < len(data) and not self._feed(turn, data[start:]):
                return False
            done += len(data)
        for _, index in marks:
            if not self._feed(turn, silence(1), index):
                return False
        return turn == self._turn

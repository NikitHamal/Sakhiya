"""The speech engine (sakhiya64.dll or sakhiya32.dll, built from nvda/engine) seen from Python."""
import ctypes as C
import json
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
BITS = struct.calcsize("P") * 8
LIBRARY = os.environ.get("SAKHIYA_LIB") or os.path.join(HERE, "sakhiya%d.dll" % BITS)
FRAME = 256  # samples
ONSET = 1.3
EDGES = {"ne": ("<s>", "</s>"), "en": ("<bos>", "<eos>"), "bi81": ("<s>", "</s>")}
SYMBOLS = {}  # what the voices can say: "ne" for Nepali only, "en" for English only, "bi81" for Nepali and English
for _lang in ("ne", "en", "bi81"):
    with open(os.path.join(HERE, "voices", _lang + ".json"), "rb") as _f:
        SYMBOLS[_lang] = json.loads(_f.read().decode("utf-8"))


class Params(C.Structure):
    _fields_ = [
        ("speed", C.c_float),
        ("squeeze_from", C.c_float),
        ("pitch", C.c_float),
        ("expression", C.c_float),
        ("gain", C.c_float),
        ("pause", C.c_float),
        ("onset", C.c_float),
        ("opening", C.c_int32),
        ("max_lead", C.c_int32),
        ("max_trail", C.c_int32),
        ("hidden", C.c_int32),
        ("hidden_end", C.c_int32),
        ("least", C.c_int32),
        ("seed", C.c_uint32),
        ("raw", C.c_int32),
    ]


def load_library():
    lib = C.CDLL(LIBRARY)
    lib.sk_load.restype = C.c_void_p
    lib.sk_load.argtypes = [C.c_char_p, C.c_size_t]
    lib.sk_start.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.POINTER(Params), C.c_void_p]
    lib.sk_read.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
    lib.sk_symbols.argtypes = [C.c_void_p]
    lib.sk_free.argtypes = lib.sk_cancel.argtypes = [C.c_void_p]
    lib.sk_free.restype = lib.sk_cancel.restype = None
    lib.sk_cpu.restype = C.c_char_p
    return lib


def voice_path(name):
    gguf = os.path.join(HERE, "voices", name + ".gguf")
    if os.path.isfile(gguf):
        return gguf
    return os.path.join(HERE, "voices", name + ".skv")


class Voice(object):
    BLOCK = 4800

    def __init__(self, lib, name):
        with open(voice_path(name), "rb") as f:
            data = f.read()
        self._lib = lib
        self._handle = lib.sk_load(data, len(data))
        if not self._handle:
            raise RuntimeError("The voice file %s could not be read" % name)
        count = lib.sk_symbols(self._handle)
        lang = next((k for k, symbols in SYMBOLS.items() if len(symbols) == count), None)
        if not lang:
            self.close()
            raise RuntimeError("The voice file %s has %d symbols, which this version does not know" % (name, count))
        self.lang = lang
        self.bilingual = lang == "bi81"
        self._edges = EDGES[lang]
        self._ids = {s: i for i, s in enumerate(SYMBOLS[lang])}
        self._buffer = (C.c_int16 * self.BLOCK)()

    def start(self, phones, stress, speed, squeeze_from, pitch, expression, gain, opening=0, before=(), after=(), least=0, max_lead=1, max_trail=3):
        """Prepares a piece. -> for each phone, the sample where it ends; None if cancelled.

        The voices learned from whole sentences, and swallow a word or a letter that stands alone. before, after: (phone, stress)
        said with it but not heard, so that it sounds as it does in a sentence. opening: the sounds up to this many vowels are not
        hurried. least: what is heard lasts at least this many frames.
        """
        n = len(before) + len(phones) + len(after) + 2
        ids = (C.c_int32 * n)(*[self._ids[p] for p in [self._edges[0]] + [x for x, _ in before] + list(phones) + [x for x, _ in after] + [self._edges[1]]])
        marks = (C.c_int32 * n)(*([0] + [s for _, s in before] + list(stress) + [s for _, s in after]))
        ends = (C.c_int32 * n)()
        p = Params(speed, squeeze_from, pitch, expression, gain, 1.0, ONSET, opening, max_lead, max_trail, len(before), len(after), least, 42, 0)
        total = self._lib.sk_start(self._handle, ids, marks, n, C.byref(p), ends)
        if total < 0:
            raise RuntimeError("sk_start returned %d for %s" % (total, " ".join(phones)))
        at = 1 + len(before)
        return list(ends)[at:at + len(phones)] if total else None

    def read(self, most):
        """The next samples as bytes; empty at the end or when cancelled."""
        n = self._lib.sk_read(self._handle, self._buffer, min(most, self.BLOCK))
        return C.string_at(self._buffer, n * 2) if n > 0 else b""

    def cancel(self):
        """May be called from any thread."""
        if self._handle:
            self._lib.sk_cancel(self._handle)

    def close(self):
        if self._handle:
            handle, self._handle = self._handle, None
            self._lib.sk_free(handle)

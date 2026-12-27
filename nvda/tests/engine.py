"""ctypes binding used by the tests and tools (the add-on has its own in synthDrivers/sakhiya/engine.py)."""
import ctypes as C
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VOICES = ROOT / "addon/synthDrivers/sakhiya/voices"


class Params(C.Structure):
    _fields_ = [("speed", C.c_float), ("squeeze_from", C.c_float), ("pitch", C.c_float), ("expression", C.c_float), ("gain", C.c_float), ("pause", C.c_float),
                ("onset", C.c_float), ("opening", C.c_int32), ("max_lead", C.c_int32), ("max_trail", C.c_int32), ("hidden", C.c_int32), ("hidden_end", C.c_int32), ("least", C.c_int32), ("seed", C.c_uint32), ("raw", C.c_int32)]


def library():
    lib = C.CDLL(str(ROOT / "build/libsakhiya.so"))
    lib.sk_load.restype = C.c_void_p
    lib.sk_load.argtypes = [C.c_char_p, C.c_size_t]
    lib.sk_start.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.POINTER(Params), C.c_void_p]
    lib.sk_read.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
    lib.sk_debug.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p, C.c_int]
    lib.sk_symbols.argtypes = [C.c_void_p]
    lib.sk_free.argtypes = lib.sk_cancel.argtypes = [C.c_void_p]
    lib.sk_cpu.restype = C.c_char_p
    return lib


class Voice:
    def __init__(self, name, lib=None):
        self.lib = lib or library()
        path = VOICES / f"{name}.gguf"
        if not path.is_file():
            path = VOICES / f"{name}.skv"
        data = path.read_bytes()
        self.h = self.lib.sk_load(data, len(data))
        assert self.h, name

    def start(self, ids, stress, speed=1.0, squeeze_from=0.0, pitch=1.0, expression=1.0, gain=1.0, pause=1.0, lead=-1, trail=-1, seed=42, raw=0, onset=0.0, opening=0, hidden=0, hidden_end=0, least=0):
        a, b = np.asarray(ids, np.int32), np.asarray(stress, np.int32)
        self.ends = np.zeros(len(a), np.int32)
        p = Params(speed, squeeze_from, pitch, expression, gain, pause, onset, opening, lead, trail, hidden, hidden_end, least, seed, raw)
        n = self.lib.sk_start(self.h, a.ctypes.data, b.ctypes.data, len(a), C.byref(p), self.ends.ctypes.data)
        assert n >= 0, n
        return n

    def read(self, n):
        buf = np.zeros(n, np.int16)
        return buf[: self.lib.sk_read(self.h, buf.ctypes.data, n)]

    def say(self, ids, stress, block=1024, **kw):
        self.start(ids, stress, **kw)
        out = []
        while len(x := self.read(block)):
            out.append(x)
        return np.concatenate(out).astype(np.float32) / 32767 if out else np.zeros(0, np.float32)

    def debug(self, what):
        buf = np.zeros(4_000_000, np.float32)
        return buf[: self.lib.sk_debug(self.h, what.encode(), buf.ctypes.data, len(buf))].copy()

"""How long until the first sound, and how much faster than real time. With several cores and with one."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from engine import Voice, library
from test_engine import MODELS, PHRASES, VOICES
import json

lib = library()
for cpu, threads in ((None, 0), (None, 1), (b"sse2", 0), (b"sse2", 1)):
    lib.sk_force_cpu(cpu)
    lib.sk_threads(threads)
    for name, folder in VOICES.items():
        c = json.loads((MODELS / folder / "config.json").read_text())
        sym = {s: i for i, s in enumerate(c["symbols"])}
        e = [c["symbols"][i] for i in c["edge_ids"]]
        t0 = time.perf_counter()
        v = Voice(name, lib)
        load = time.perf_counter() - t0
        for text in PHRASES["en" if name == "english" else "ne"][:3]:
            ids = [sym[t] for t in [e[0], *text.split(), e[1]]]
            first, full = [], []
            for _ in range(25):
                t0 = time.perf_counter()
                n = v.start(ids, [0] * len(ids), lead=2, trail=3)
                v.read(480)
                first.append(time.perf_counter() - t0)
                while len(v.read(2400)):
                    pass
                full.append(time.perf_counter() - t0)
            a, b = np.median(first) * 1e3, np.median(full) * 1e3
            print(f"{lib.sk_cpu().decode()} {'1 core ' if threads else 'cores  '}{name:8} load {load * 1e3:4.0f} ms | {n / 24000:4.2f} s of speech: first sound {a:5.1f} ms, all {b:5.1f} ms, {n / 24 / b:4.0f}x real time")

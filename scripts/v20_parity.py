#!/usr/bin/env python3
"""Compare browser G2P dump (scripts/js_parity_dump.js) with sakhiya.voca.frontend.phonemize_bilingual (run on the box). usage: v20_parity.py js_par.json"""
import json, os, sys
sys.path.insert(0, os.environ.get("TTS_REPO", "/work/tts_repo"))
from sakhiya.voca.frontend import phonemize_bilingual
d = json.load(open(sys.argv[1])); bad = 0
for r in d:
    sym, ids, st, _ = phonemize_bilingual(r["text"], lang="auto", v_mode="kathmandu", vocab="bi81")
    ok = sym == r["sym"] and st == r["stress"]
    bad += not ok
    print("OK " if ok else "DIFF", r["text"][:60])
    if not ok:
        print("  py:", " ".join(sym)); print("  js:", " ".join(r["sym"]))
print("PARITY_DIFFS", bad, "of", len(d))

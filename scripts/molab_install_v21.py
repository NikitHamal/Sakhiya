#!/usr/bin/env python3
"""Upload monitor/cards_v21.py to the MoLab box, install the live cards into the notebook, report BAD cells (must be 0).
env: MOLAB_URL, MOLAB_TOKEN_FILE"""
import base64, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import molab_exec as M
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
b = base64.b64encode(open(os.path.join(root, "monitor/cards_v21.py"), "rb").read()).decode()
b20 = base64.b64encode(open(os.path.join(root, "monitor/cards_v20.py"), "rb").read()).decode()
CODE = f'''
import base64, os
os.makedirs("/work/tts/repo/monitor", exist_ok=True)
open("/work/tts/repo/monitor/cards_v20.py", "wb").write(base64.b64decode({b20!r}))
open("/work/tts/repo/monitor/cards_v21.py", "wb").write(base64.b64decode({b!r}))
import sys, importlib.util as u, time
s = u.spec_from_file_location("cards_v21", "/work/tts/repo/monitor/cards_v21.py"); k = u.module_from_spec(s); s.loader.exec_module(k)
await k.install()
time.sleep(10)
import marimo._code_mode as cm
async with cm.get_context() as ctx:
    bad = 0
    for c in ctx.cells.values():
        errs = [str(e)[:300] for e in (c.errors or [])]
        d = str(getattr(c.output, "data", ""))
        isbad = bool(errs) or "Traceback" in d or "error" in str(c.status).lower()
        bad += isbad
        print(c.name, c.status, len(d), "ERR" if isbad else "ok", errs)
    print("CELLS", len(ctx.cells), "BAD", bad)
'''
for ev, j in M.execute(CODE, timeout=300):
    if ev in ("stdout", "stderr"):
        sys.stdout.write(j["data"])
    elif ev == "done" and not j.get("success", True):
        print("[FAILED]", str(j)[:2000])

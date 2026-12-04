#!/usr/bin/env python3
"""Copy a local file onto the MoLab box:  molab_put.py LOCAL REMOTE  (needs MOLAB_URL / MOLAB_TOKEN_FILE)."""
import base64, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import molab_exec as M
src, dst = sys.argv[1], sys.argv[2]
b = base64.b64encode(open(src, "rb").read()).decode()
code = f"import base64,os;os.makedirs(os.path.dirname({dst!r}),exist_ok=True);open({dst!r},'wb').write(base64.b64decode({b!r}));print('wrote',{dst!r},os.path.getsize({dst!r}))"
for ev, j in M.execute(code):
    if ev == "stdout": print(j["data"], end="")

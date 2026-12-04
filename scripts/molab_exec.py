#!/usr/bin/env python3
"""Run code in a live MoLab / marimo kernel via REST (/api/kernel/execute, SSE).

Env:
  MOLAB_URL         e.g. https://sb-xxxx.sb.molab.run
  MOLAB_TOKEN_FILE  file holding the access token (never commit it)
Usage:
  python3 scripts/molab_exec.py 'print(1+1)'
  python3 scripts/molab_exec.py -f job.py
  echo 'print(2)' | python3 scripts/molab_exec.py -
Long jobs: launch detached (setsid nohup ... &) from the cell and return at once.
"""
import json
import os
import sys
import urllib.request


UA = "curl/8.5.0"


def _cfg():
    url = os.environ["MOLAB_URL"].rstrip("/")
    tok = open(os.environ["MOLAB_TOKEN_FILE"]).read().strip()
    return url, tok


def session_id(url, tok):
    req = urllib.request.Request(url + "/api/sessions", headers={"Authorization": "Bearer " + tok, "User-Agent": UA})
    d = json.load(urllib.request.urlopen(req, timeout=30))
    return next(iter(d.keys()))


def execute(code, timeout=600):
    url, tok = _cfg()
    sid = session_id(url, tok)
    req = urllib.request.Request(
        url + "/api/kernel/execute",
        data=json.dumps({"code": code}).encode(),
        headers={
            "Authorization": "Bearer " + tok,
            "Marimo-Session-Id": sid,
            "Content-Type": "application/json",
            "User-Agent": UA,
        },
        method="POST",
    )
    out = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ev = None
        for raw in r:
            line = raw.decode("utf-8", "replace").rstrip("\n")
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
                try:
                    j = json.loads(data)
                except Exception:
                    j = data
                out.append((ev, j))
    return out


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == "-f":
        code = open(a[1]).read()
    elif a[0] == "-":
        code = sys.stdin.read()
    else:
        code = a[0]
    for ev, j in execute(code):
        if ev in ("stdout", "stderr"):
            sys.stdout.write(j["data"] if isinstance(j, dict) else str(j))
        elif ev == "done":
            if not j.get("success", True):
                print("[FAILED]", json.dumps(j)[:3000])
            elif j.get("output", {}).get("data"):
                print("[result]", j["output"]["data"][:3000])
        else:
            print(f"[{ev}] {json.dumps(j)[:2000]}")


if __name__ == "__main__":
    main()

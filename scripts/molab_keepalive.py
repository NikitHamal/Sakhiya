#!/usr/bin/env python3
"""Idle-timeout prevention for a MoLab box.

Pings /api/status (HTTP activity) every 45 s and runs a trivial kernel cell every
4 min (kernel activity). Safe to run detached:

  MOLAB_URL=https://sb-xxxx.sb.molab.run MOLAB_TOKEN_FILE=/tmp/molab_cpu_token \
    setsid nohup python3 scripts/molab_keepalive.py > /tmp/keepalive.log 2>&1 < /dev/null &

Stops by itself on HTTP 410 (sandbox terminated). The token is read from a file, never logged.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import molab_exec as mx  # noqa: E402


def ping():
    url, tok = mx._cfg()
    req = urllib.request.Request(url + "/api/status", headers={"Authorization": "Bearer " + tok, "User-Agent": mx.UA})
    return json.load(urllib.request.urlopen(req, timeout=30)).get("status")


def main():
    n = 0
    while True:
        try:
            st = ping()
            if n % 5 == 0:
                mx.execute("import time; _ka = time.time()", timeout=60)
            print(time.strftime("%H:%M:%S"), "ok", st, flush=True)
        except urllib.error.HTTPError as e:
            print(time.strftime("%H:%M:%S"), "http", e.code, flush=True)
            if e.code == 410:
                return
        except Exception as e:  # noqa: BLE001
            print(time.strftime("%H:%M:%S"), "err", type(e).__name__, flush=True)
        n += 1
        time.sleep(45)


if __name__ == "__main__":
    main()

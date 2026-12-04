import re, os
R = "/work/tts/repo/scripts/"
def tr(s):
    for k in ("voca_v22_nano250", "voca_v22_femto100"): s = s.replace(k, k.replace("v22", "@@"))
    s = s.replace("v22", "v23").replace("@@", "v22"); return s
# ---- package: AST tag eval; laugh/chuckle chips only when the model's standalone <laugh> scores as laughter
p = tr(open(R + "v22/v22_package.py", encoding="utf8").read())
p = p.replace("def main():", '''def tag_eval(m):
    """Render every tag standalone + in a sentence; AudioSet-AST event scores (laugh / sigh / speech) of what the MODEL produces."""
    import tempfile, soundfile as sf
    sys.path.insert(0, "/work/tts/repo/scripts/v23"); import v23_ast as A
    dev = "cuda" if torch.cuda.is_available() else "cpu"; fe, am, idx = A.load_model(dev)
    ctx = {t: [t, f"तिमीले त मलाई हँसाइहाल्यौ {t} ल अब काममा लागौं।", f"{t} हो, यस्तै हो।"] for t in TAG_SYMBOLS}; out = {}
    for t, texts in ctx.items():
        sc = []
        for x in texts:
            _, ids, st = phonemize_with_tags(x)
            with torch.no_grad(): w, _ = m.synthesize(torch.tensor([ids]), torch.tensor([st]), speaker=2, speed=1.0)
            w = w[0].float().numpy(); pth = tempfile.mktemp(suffix=".wav"); sf.write(pth, w, SR); sc.append(A.score([pth], fe, am, idx, dev)[0]); os.remove(pth)
        out[t] = dict(standalone={k: round(v, 3) for k, v in sc[0].items() if k in ("laugh", "sigh", "speech", "gasp", "music")}, in_sentence_laugh=round(max(s["laugh"] for s in sc[1:]), 3))
    return out


def main():''', 1)
p = p.replace("    if not ok: sys.exit(3)", '''    if not ok: sys.exit(3)
    teval = {}
    if tags:
        try: teval = tag_eval(m); print("TAG_EVAL", json.dumps(teval), flush=True)
        except Exception as e: print("tag_eval failed", repr(e)[:200], flush=True)''', 1)
p = p.replace("tags=list(TAG_SYMBOLS) if tags else [],", "tags=[t for t in TAG_SYMBOLS if not (t in (\"<laugh>\", \"<chuckle>\") and teval and teval.get(\"<laugh>\", {}).get(\"standalone\", {}).get(\"laugh\", 1) < 0.08 and teval.get(\"<laugh>\", {}).get(\"in_sentence_laugh\", 1) < 0.08)] if tags else [],", 1)
p = p.replace("gate=rep)", "gate=rep, tag_eval=teval)", 1)
open(R + "v23/v23_package.py", "w", encoding="utf8").write(p)
# ---- ship / kaggle: mechanical rename (students keep their v22_ run names)
for a, b in (("v22/v22_ship.sh", "v23/v23_ship.sh"), ("v22_kaggle.py", "v23/v23_kaggle.py")):
    s = tr(open(R + a, encoding="utf8").read()); open(R + b, "w", encoding="utf8").write(s)
sh = open(R + "v23/v23_ship.sh", encoding="utf8").read()
sh = sh.replace("sed -i 's/tier: \"sakhiya_new_v2b\"/tier: \"sakhiya_v23\"/' docs/app.js", "sed -i 's/tier: \"sakhiya_new_v2b\"/tier: \"sakhiya_v23\"/; s/tier: \"sakhiya_v22\"/tier: \"sakhiya_v23\"/' docs/app.js")
sh = sh.replace("(9.7M · tags: laugh, sigh, hmm…)", "(9.7M · clean tags: laugh, sigh, hmm…)")
open(R + "v23/v23_ship.sh", "w", encoding="utf8").write(sh)
fin = r'''#!/bin/bash
# Autonomous tail of the v23 job. 1) wait for v23_t, 2) interim gated ship at teacher step >= 12000, 3) wait for all runs, 4) final gated ship -> Kaggle -> HF/GitHub-release flush.
set -u
R=/work/tts/repo; L=/work/tts/logs; PY=python3
export HF_HOME=/work/hf_cache HF_TOKEN=$(cat /tmp/hf_token) GIT_ASKPASS=/tmp/gitenv.sh GIT_TERMINAL_PROMPT=0 PYTHONPATH=$R TTS_REPO=$R
ts() { echo "[final23 $(date +%T)] $*"; }
step() { grep -o '"step": [0-9]*' $L/$1.log 2>/dev/null | tail -1 | grep -o '[0-9]*'; }
alive() { pgrep -f "^$1 -u" > /dev/null; }
until alive v23_t; do sleep 30; done; ts "v23_t is running"
INTERIM=0
while alive v23_t || alive v22_nano250 || alive v22_femto100; do
  s=$(step voca_v23_t); s=${s:-0}
  if [ $INTERIM -eq 0 ] && [ "$s" -ge 12000 ]; then ts "interim ship (teacher step $s)"; bash $R/scripts/v23/v23_ship.sh >> $L/v23_ship.log 2>&1; tail -2 $L/v23_ship.log; INTERIM=1; fi
  sleep 120
done
ts "all runs finished: teacher $(step voca_v23_t) nano $(step voca_v22_nano250) femto $(step voca_v22_femto100)"
bash $R/scripts/v23/v23_ship.sh >> $L/v23_ship.log 2>&1; tail -3 $L/v23_ship.log
export KAGGLE_API_TOKEN=$(cat /tmp/kaggle_token)
$PY $R/scripts/v23/v23_kaggle.py "v23 final" >> $L/v23_kaggle.log 2>&1; tail -2 $L/v23_kaggle.log
sleep 420; tail -2 $L/hf_backup_v22.log | cut -c1-200
ts "FINALIZE DONE"
'''
open(R + "v23/v23_finalize.sh", "w", encoding="utf8").write(fin)
print("written", os.listdir(R + "v23"))

#!/bin/bash
# Ship stage: package the finished v23 runs (gated), render listening clips, update the public site repo (NikitHamal/Sakhiya docs/), push.
# A tier that fails its gate is NOT published (logged).  Safe to re-run.
set -u
R=/work/tts/repo; L=/work/tts/logs; CK=/work/tts/s4/checkpoints; P=/work/pub; PY=python3
export HF_HOME=/work/hf_cache HF_TOKEN=$(cat /tmp/hf_token) GIT_ASKPASS=/tmp/gitenv.sh GIT_TERMINAL_PROMPT=0 PYTHONPATH=$R TTS_REPO=$R
ts() { echo "[ship $(date +%T)] $*"; }
[ -d $P/.git ] || git clone -q https://github.com/NikitHamal/Sakhiya.git $P
cd $P && git config user.name Sakhiya && git config user.email sakhiya@example.com && git pull -q --rebase origin main
cd $R
declare -A DIRS=( [sakhiya_v23]=models_sakhiya_v23 [sakhiya_250kb_v23]=models_sakhiya_nano250_v23 [sakhiya_100kb_v23]=models_sakhiya_femto100_v23 )
declare -A RUNS=( [sakhiya_v23]=voca_v23_t [sakhiya_250kb_v23]=voca_v22_nano250 [sakhiya_100kb_v23]=voca_v22_femto100 )
declare -A LABEL=( [sakhiya_v23]="Sakhiya-New v23 (9.7M · clean tags: laugh, sigh, hmm…)" [sakhiya_250kb_v23]="Sakhiya-250KB v23" [sakhiya_100kb_v23]="Sakhiya-100KB v23" )
OK=""
for t in sakhiya_v23 sakhiya_250kb_v23 sakhiya_100kb_v23; do
  ck=$CK/${RUNS[$t]}/inference_ema.pt; [ -f $ck ] || { ts "$t: no checkpoint"; continue; }
  extra=""; [ $t = sakhiya_100kb_v23 ] && extra="--compact"
  if $PY scripts/v23/v23_package.py --ckpt $ck --out $P/docs/${DIRS[$t]} --tier-id $t --template $P/docs/models_sakhiya_new2c/config.json $extra > $L/v23_package_$t.log 2>&1; then
    ts "$t packaged"; OK="$OK $t"
    $PY - <<PY >> $L/v23_ship.log 2>&1
import sys, torch, os; sys.path.insert(0, "/work/tts/repo/scripts/v23")
import v23_snapshot_render as S
print(S.render_ckpt("$ck", "$P/docs/v23/$t", torch, 6))
PY
  else ts "$t FAILED its gate/package (see v23_package_$t.log) - not published"; fi
done
[ -n "$OK" ] || { ts "nothing to publish"; exit 1; }
$PY - <<PY
import json, os, glob
P = "$P"; ok = "$OK".split()
tj = json.load(open(f"{P}/docs/tiers.json")); tiers = tj["tiers"]
dirs = {"sakhiya_v23": "models_sakhiya_v23/", "sakhiya_250kb_v23": "models_sakhiya_nano250_v23/", "sakhiya_100kb_v23": "models_sakhiya_femto100_v23/"}
labels = {"sakhiya_v23": "Sakhiya-New v23 (9.7M, expressive + tags)", "sakhiya_250kb_v23": "Sakhiya-250KB v23", "sakhiya_100kb_v23": "Sakhiya-100KB v23"}
for t in ok:
    sz = json.load(open(f"{P}/docs/{dirs[t]}size.json")); cfg = json.load(open(f"{P}/docs/{dirs[t]}config.json"))
    ent = dict(id=t, label=labels[t], prec="int8", dir=dirs[t], variant="tiny", mb=sz["int8_total_mb"], rtf=sz["export"].get("rtf_1t_cpu"), ready=True, onnx_mb=sz["int8_total_mb"], rtf_onnx=sz["export"].get("rtf_1t_cpu"),
               desc=f"{labels[t]} · {cfg['params']/1e6:.2f}M params · step {cfg['ckpt_step']} · Sakhiya only · gated before publishing" + (" · tags: " + " ".join(cfg["tags"]) if cfg.get("tags") else ""), utmos=None, ne_pcer=None, sa_pcer=None)
    tiers = [x for x in tiers if x["id"] != t]; tiers.insert(0 if t == "sakhiya_v23" else 1, ent)
tj["tiers"] = tiers; json.dump(tj, open(f"{P}/docs/tiers.json", "w"), ensure_ascii=False, indent=1)
# listening page
rows = ""
for t in ok:
    for d in sorted(glob.glob(f"{P}/docs/v23/{t}/step*") + glob.glob(f"{P}/docs/v23/{t}/latest")) or [f"{P}/docs/v23/{t}"]:
        ix = os.path.join(d, "index.json")
        if not os.path.exists(ix): continue
        for c in json.load(open(ix))["clips"]:
            rows += f"<tr><td>{labels[t]}</td><td>{c['kind']}</td><td lang='ne'>{c['text']}</td><td><audio controls preload='none' src='v23/{t}/{os.path.relpath(d, P+'/docs/v23/'+t) if d != P+'/docs/v23/'+t else '.'}/{c['id']}.mp3'></audio></td></tr>"
open(f"{P}/docs/v23.html", "w", encoding="utf-8").write("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Sakhiya v23</title><style>body{font:16px system-ui;margin:24px auto;max-width:1000px;padding:0 12px}td,th{padding:6px;border-bottom:1px solid #ddd;text-align:left;vertical-align:middle}</style><h1>Sakhiya v23 listening page</h1><p>Expressive 9.7M with tags (&lt;laugh&gt; &lt;chuckle&gt; &lt;sigh&gt; &lt;hmm&gt; &lt;uhhuh&gt; &lt;surprise&gt; &lt;huh&gt;), plus 250 KB and 100 KB students. Clips are straight from the published INT8-source checkpoints (polish chain only).</p><table><tr><th>Build</th><th>Set</th><th>Text</th><th>Audio</th></tr>" + rows + "</table>")
print("tiers", [x["id"] for x in tiers][:5])
PY
cd $P && sed -i 's/tier: "sakhiya_new_v2b"/tier: "sakhiya_v23"/; s/tier: "sakhiya_v22"/tier: "sakhiya_v23"/' docs/app.js && git add -A docs && git commit -qm "v23: gated tiers ($OK), expressive tags in tts.js/Studio, listening page" && git pull -q --rebase origin main && git push -q origin HEAD:main && ts "PUSHED $OK" || ts "push failed"

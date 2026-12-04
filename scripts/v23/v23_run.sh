#!/bin/bash
# v23 turnkey (GPU box): wait for banks -> select (real laughs/sighs + acoustic-selected interjections) -> tag splice -> re-init tag rows -> 9.7M teacher v23_t
set -u
R=/work/tts/repo; L=/work/tts/logs; V=/work/sn/v22; S=/work/sn/v23; CK=/work/tts/s4/checkpoints; PY=python3
export HF_HOME=/work/hf_cache HF_TOKEN=$(cat /tmp/hf_token) GIT_ASKPASS=/tmp/gitenv.sh GIT_TERMINAL_PROMPT=0 PYTHONPATH=$R
ts() { echo "[v23 $(date +%T)] $*"; }
cd $R
while pgrep -f "[v]23_bank_gen|[v]23_laugh_gen" >/dev/null; do sleep 20; done
ts "banks done -> select"; $PY scripts/v23/v23_select.py > $L/v23_select.log 2>&1 || { ts "select FAILED"; exit 1; }
$PY - <<'PY' || exit 3
import json, collections
c = collections.Counter(json.loads(l)["tag"] for l in open("/work/sn/v23/bank_sel/manifest_sel.jsonl"))
print("bank", dict(c)); bad = [t for t in ("<laugh>", "<chuckle>", "<sigh>", "<hmm>", "<uhhuh>", "<surprise>", "<huh>") if c[t] < 40]
assert not bad, f"too few clips for {bad}"
PY
ts "tags"; $PY scripts/v23/v23_tags.py --bank $S/bank_sel --pool $V/data_conv $V/data_shortold $V/data_numtech --out $S/data_tags > $L/v23_tags.log 2>&1 || { ts "tags FAILED"; exit 4; }
tail -3 $L/v23_tags.log
# retire the v22 teacher (its tag data was wrong) and the v22 ship/finalize chain (exact PIDs); students keep running
for p in $(pgrep -f "^bash scripts/v22_finalize.sh|^bash scripts/v22/v22_pipeline.sh"); do ts "stop chain pid $p"; kill $p; done
TP=$(pgrep -f "^v22_t -u" | head -1); [ -n "$TP" ] && { ts "stop v22 teacher pid $TP"; kill -TERM $TP; sleep 20; kill -0 $TP 2>/dev/null && kill -KILL $TP; }
cp $CK/voca_v22_t/inference_ema.pt $S/v22_teacher_final_ema.pt
$PY - <<'PY'
import torch
c = torch.load("/work/sn/v23/v22_teacher_final_ema.pt", map_location="cpu", weights_only=False)
print("v22 teacher final step", c.get("step"))
w = c["model"]["tokens.weight"]; g = torch.Generator().manual_seed(11)
for r in range(61, 68): w[r] = w[45:53].mean(0) + 0.05 * w[:61].std() * torch.randn(w.shape[1], generator=g)   # tag rows were trained on the wrong bank: reset
torch.save(c, "/work/sn/v23/init_t.pt"); print("init ckpt written")
PY
ts "teacher v23_t"
S4_JOB_TAG=v23_t bash -c 'exec -a v23_t '$PY' -u scripts/train_sakhiya_voca_gpu.py --variant t10_2v --vocab-size 68 --run-name voca_v23_t --n-speakers 3 --data-dir '$V'/data_wiki --min-prob 0.45 --min-vowel-voiced 0.50 --more-data numtech:'$V'/data_numtech:0:2:0.45 --more-data conv:'$V'/data_conv:0:3:0.40 --more-data tags:'$S'/data_tags:0:3:0.30 --more-data longold:'$V'/data_longold:0:1:0.45 --more-data shortold:'$V'/data_shortold:0:1:0.35 --spk-weights 0,0,1 --styles neutral --init-from '$S'/init_t.pt --sib-crest-weight 0.8 --low-f0-weight 1.5 --mod-loss 0.5 --ending-loss 0.5 --tempo-loss 0.5 --short-frac 0.2 --batch-size 32 --steps '${V23_STEPS:-26000}' --lr 1.2e-4 --lr-half-life 9000 --warmup 300 --teacher-hold 600 --teacher-ramp 1500 --gan-start 800 --gan-ramp 1000 --gan-ratio 0.65 --log-every 25 --save-every 1000 --snap-every 2000 --resume' >> $L/voca_v23_t.log 2>&1 < /dev/null &
sleep 5; ts "v23_t launched"

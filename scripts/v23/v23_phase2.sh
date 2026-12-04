#!/bin/bash
# v23 phase 2 (GPU box, fully autonomous, launched detached once, safe to re-run: every stage checks for its own marker).
#   A. when the v23 9.7M teacher (v23_t) ends  -> keep a copy of its final EMA, then continue it 6,000 more steps as voca_v23b_t (lower LR, same data).
#   B. when the stage-1 students end           -> stage-2 students (voca_v23_nano250 / voca_v23_femto100): init from stage 1, online KD from the BEST v23_t snapshot
#                                                 (stage 1 distilled from a v22 step-4000 teacher), 10,000 steps each.
#   C. at the hard deadline (default 04:35 UTC) or when all stage-2 runs end -> stop trainers by exact PID, gated v23b ship (tiers *_v23b, docs/v23b.html),
#                                                 Kaggle version, backup flush.
#   DEADLINE: stage-1 runs that are still alive at the deadline are stopped too, so finalize (which waits for them) can ship; override with /work/tts/phase2_deadline (epoch s).
# Nothing here is claimed to sound better: v23 stays the default tier; v23b is listed next to it for A/B listening.
set -u
R=/work/tts/repo; L=/work/tts/logs; CK=/work/tts/s4/checkpoints; S=/work/sn/v23; V=/work/sn/v22; PY=python3; M=/work/tts/phase2; mkdir -p $M
export HF_HOME=/work/hf_cache HF_TOKEN=$(cat /tmp/hf_token) GIT_ASKPASS=/tmp/gitenv.sh GIT_TERMINAL_PROMPT=0 PYTHONPATH=$R TTS_REPO=$R
DEADLINE=$(date -u -d "2026-12-03 04:35:00" +%s); [ -f /work/tts/phase2_deadline ] && DEADLINE=$(cat /work/tts/phase2_deadline)
ts() { echo "[phase2 $(date -u +%T)] $*"; }
alive() { pgrep -f "^$1 -u" > /dev/null; }
past() { [ "$(date +%s)" -ge "$DEADLINE" ]; }
step() { grep -o '"step": [0-9]*' $L/$1.log 2>/dev/null | tail -1 | grep -o '[0-9]*'; }
stop_run() { for p in $(pgrep -f "^$1 -u"); do ts "stop $1 pid $p"; kill -TERM $p; done; }
cd $R
until alive v23_t || [ -f $M/A_done ]; do sleep 30; done
ts "start: v23_t step $(step voca_v23_t); deadline $(date -u -d @$DEADLINE +%T)"

COMMON_T="--variant t10_2v --vocab-size 68 --n-speakers 3 --data-dir $V/data_wiki --min-prob 0.45 --min-vowel-voiced 0.50 --more-data numtech:$V/data_numtech:0:2:0.45 --more-data conv:$V/data_conv:0:3:0.40 --more-data tags:$S/data_tags:0:3:0.30 --more-data longold:$V/data_longold:0:1:0.45 --more-data shortold:$V/data_shortold:0:1:0.35 --spk-weights 0,0,1 --styles neutral --sib-crest-weight 0.8 --low-f0-weight 1.5 --mod-loss 0.5 --ending-loss 0.5 --tempo-loss 0.5 --short-frac 0.2 --batch-size 32 --gan-start 800 --gan-ramp 1000 --gan-ratio 0.65 --log-every 25 --save-every 1000 --snap-every 2000"
COMMON_S="--n-speakers 3 --vocab-size 63 --data-dir $V/data_wiki --min-prob 0.45 --min-vowel-voiced 0.50 --more-data numtech:$V/data_numtech:0:2:0.45 --more-data conv:$V/data_conv:0:3:0.40 --more-data longold:$V/data_longold:0:1:0.45 --more-data shortold:$V/data_shortold:0:1:0.35 --spk-weights 0,0,1 --styles neutral --kd-weight 2.5 --sib-crest-weight 0.8 --low-f0-weight 1.5 --mod-loss 0.5 --ending-loss 0.5 --tempo-loss 0.5 --short-frac 0.2 --batch-size 32 --teacher-hold 0 --teacher-ramp 1500 --gan-start 1000 --gan-ramp 1500 --gan-ratio 0.5 --log-every 50 --save-every 1000 --snap-every 2000"

A_DONE=0; B_DONE=0
[ -f $M/A_done ] && A_DONE=1; [ -f $M/B_done ] && B_DONE=1
while true; do
  if past; then ts "DEADLINE reached"; for r in v23_t v23b_t v22_nano250 v22_femto100 v23_nano250 v23_femto100; do stop_run $r; done; sleep 20; break; fi
  # ---- stage B: stage-2 students (start as soon as stage-1 students are done) ----
  if [ $B_DONE -eq 0 ] && ! alive v22_nano250 && ! alive v22_femto100 && [ -f $CK/voca_v22_nano250/inference_ema.pt ]; then
    TS=$(ls -1 $CK/voca_v23_t/inference_ema_step*.pt 2>/dev/null | sed 's/.*step\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
    [ -z "$TS" ] && TS=$CK/voca_v23_t/inference_ema.pt
    ts "stage-2 students, KD teacher $TS"; echo "$TS" > $M/kd_teacher.txt
    cp $CK/voca_v22_nano250/inference_ema.pt $S/nano250_s1.pt; cp $CK/voca_v22_femto100/inference_ema.pt $S/femto100_s1.pt
    S4_JOB_TAG=v23_nano250 bash -c 'exec -a v23_nano250 '$PY' -u scripts/train_sakhiya_voca_gpu.py --variant nano_250k --run-name voca_v23_nano250 '"$COMMON_S"' --teacher-ckpt '$TS' --init-from '$S'/nano250_s1.pt --steps 10000 --lr 2e-4 --lr-half-life 6000 --resume' >> $L/voca_v23_nano250.log 2>&1 < /dev/null &
    S4_JOB_TAG=v23_femto100 bash -c 'exec -a v23_femto100 '$PY' -u scripts/train_sakhiya_voca_gpu.py --variant femto_100k --run-name voca_v23_femto100 '"$COMMON_S"' --compact-export --teacher-ckpt '$TS' --init-from '$S'/femto100_s1.pt --steps 10000 --lr 3e-4 --lr-half-life 6000 --resume' >> $L/voca_v23_femto100.log 2>&1 < /dev/null &
    touch $M/B_done; B_DONE=1; sleep 10
  fi
  # ---- stage A: continue the teacher once v23_t has ended ----
  if [ $A_DONE -eq 0 ] && ! alive v23_t; then
    s=$(step voca_v23_t); ts "v23_t ended at step ${s:-?}"
    if [ "${s:-0}" -ge 25000 ] && [ -f $CK/voca_v23_t/last.pt ]; then
      cp $CK/voca_v23_t/inference_ema.pt $S/t26k_ema.pt
      [ -f $CK/voca_v23_t/inference_ema_step26000.pt ] || cp $S/t26k_ema.pt $CK/voca_v23_t/inference_ema_step26000.pt
      mkdir -p $CK/voca_v23b_t; cp $CK/voca_v23_t/last.pt $CK/voca_v23b_t/last.pt
      S4_JOB_TAG=v23b_t bash -c 'exec -a v23b_t '$PY' -u scripts/train_sakhiya_voca_gpu.py '"$COMMON_T"' --run-name voca_v23b_t --steps 32000 --lr 3.8e-4 --lr-half-life 8000 --warmup 1 --teacher-hold 0 --teacher-ramp 1 --resume' >> $L/voca_v23b_t.log 2>&1 < /dev/null &
      ts "v23b_t (teacher continuation 26000 -> 32000) launched"
    else ts "v23_t did not reach 25000 steps; no teacher continuation"; fi
    touch $M/A_done; A_DONE=1; sleep 10
  fi
  # ---- stage C trigger: everything finished ----
  if [ $A_DONE -eq 1 ] && [ $B_DONE -eq 1 ] && ! alive v23b_t && ! alive v23_nano250 && ! alive v23_femto100 && ! alive v22_nano250 && ! alive v22_femto100; then ts "all phase-2 runs ended"; break; fi
  sleep 60
done
ts "ship v23b: teacher $(step voca_v23b_t) nano $(step voca_v23_nano250) femto $(step voca_v23_femto100)"
bash $R/scripts/v23/v23b_ship.sh >> $L/v23b_ship.log 2>&1; tail -3 $L/v23b_ship.log
export KAGGLE_API_TOKEN=$(cat /tmp/kaggle_token)
$PY $R/scripts/v23/v23b_kaggle.py "v23b final" >> $L/v23b_kaggle.log 2>&1; tail -2 $L/v23b_kaggle.log
sleep 420; tail -2 $L/hf_backup_v22.log | cut -c1-200
ts "PHASE2 DONE"

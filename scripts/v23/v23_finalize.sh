#!/bin/bash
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

#!/bin/bash
# Autonomous tail of the v22 job (replaces v22_after.sh's watcher loop). Stages:
#  1. interim ship (gated) once the teacher passes step 12000 (so the Studio has v22 early),
#  2. wait for teacher + both students to finish,
#  3. final ship (gated) -> Kaggle backup -> wait for the HF/GitHub-release daemon to flush -> FINALIZE DONE.
# env: KAGGLE_API_TOKEN must be exported by the launcher (never stored in git).
set -u
R=/work/tts/repo; L=/work/tts/logs; CK=/work/tts/s4/checkpoints; PY=python3
export HF_HOME=/work/hf_cache HF_TOKEN=$(cat /tmp/hf_token) GIT_ASKPASS=/tmp/gitenv.sh GIT_TERMINAL_PROMPT=0 PYTHONPATH=$R TTS_REPO=$R
ts() { echo "[final $(date +%T)] $*"; }
step() { grep -o '"step": [0-9]*' $L/voca_v22_$1.log 2>/dev/null | tail -1 | grep -o '[0-9]*'; }
alive() { pgrep -f "^v22_$1 -u" > /dev/null; }
ts "start"
INTERIM=0
while alive t || alive nano250 || alive femto100; do
  s=$(step t); s=${s:-0}
  if [ $INTERIM -eq 0 ] && [ "$s" -ge 12000 ]; then ts "interim ship (teacher step $s)"; bash $R/scripts/v22/v22_ship.sh >> $L/v22_ship.log 2>&1; tail -2 $L/v22_ship.log; INTERIM=1; fi
  sleep 120
done
ts "all runs finished: teacher $(step t) nano $(step nano250) femto $(step femto100)"
bash $R/scripts/v22/v22_ship.sh >> $L/v22_ship.log 2>&1; tail -3 $L/v22_ship.log
$PY $R/scripts/v22_kaggle.py "v22 final" >> $L/v22_kaggle.log 2>&1; tail -2 $L/v22_kaggle.log
sleep 420   # let hf_backup_deep (5 min cycle) flush the last checkpoints + onnx to HF and the GitHub release
tail -2 $L/hf_backup_v22.log | cut -c1-200
ts "FINALIZE DONE"

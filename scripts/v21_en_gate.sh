#!/bin/bash
# Waits for the v21 English-only run to finish, then runs the promotion gates on the final EMA checkpoint:
# raw G1 air/sibilance probe, English WER (Whisper-small.en), WavLM speaker identity (does Sakhiya stay Sakhiya?).
# Results land in /work/tts/s4 (g1_render_en9m_final.json, bi_wer_en9m_final.json, spk_sim_en9m_final.json) and /work/v21/gates_en9m.json.
#   setsid nohup bash /work/tts/scripts/v21_en_gate.sh > /work/tts/logs/v21_gate.log 2>&1 < /dev/null &
set -u
R=${R:-/work/tts_repo}; PY=/tmp/uv-venv/bin/python3; S4=/work/tts/s4; T=$S4/checkpoints/voca_en9m
export HF_HOME=/work/hf_cache HF_TOKEN=$(cat /tmp/hf_token) PYTHONPATH=$R:/tmp/uv-venv/lib/python3.13/site-packages OMP_NUM_THREADS=20
cd $R
until [ -f $T/DONE ]; do sleep 120; done
mkdir -p /work/v21
TC=$T/inference_ema.pt
$PY scripts/g1_probe.py --render $TC en9m_final
$PY scripts/eval_bilingual_wer.py $TC --speakers 2,1,0 --tag en9m_final
$PY scripts/spk_sim.py --eval-dir $S4/bi_eval/en9m_final --out $S4/spk_sim_en9m_final.json
$PY - <<'PY'
import json, glob, os
out = {}
for k, p in (("g1", "/work/tts/s4/g1_render_en9m_final.json"), ("wer", "/work/tts/s4/bi_wer_en9m_final.json"), ("spk", "/work/tts/s4/spk_sim_en9m_final.json")):
    try: out[k] = json.load(open(p))
    except Exception as e: out[k] = {"error": str(e)}
json.dump(out, open("/work/v21/gates_en9m.json", "w"), indent=1)
print("GATES_WRITTEN")
PY

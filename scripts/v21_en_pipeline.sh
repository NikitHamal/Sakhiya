#!/bin/bash
# v21 CPU pipeline (MoLab CPU box, 20 cores / 160 GB, no GPU): English-only 9.7M Sakhiya, warm-started from the bilingual teacher
# (release v18-ckpt, voca_t13_bi81) with the WavLM SpeakerIdentityGuard on, so Sakhiya's timbre stays HERS in English.
# Idempotent: every phase skips when its output exists; re-running resumes (trainer --resume).
#   setsid nohup bash /work/tts/scripts/v21_en_pipeline.sh > /work/tts/logs/v21_en.log 2>&1 < /dev/null &
# Needs /tmp/hf_token on the box (never committed). Tunables via env: LJ_N, SAK_N, STEPS, BS.
set -u
R=${R:-/work/tts_repo}; L=/work/tts/logs; PY=${PY:-/tmp/uv-venv/bin/python3}; S4=/work/tts/s4; SN=/work/sn; V18=/work/v18
LJ_N=${LJ_N:-2400}; SAK_N=${SAK_N:-900}; STEPS=${STEPS:-1500}; BS=${BS:-8}
mkdir -p $L $S4/checkpoints $SN/long $SN/en /work/hf_cache
export HF_HOME=/work/hf_cache HF_TOKEN=$(cat /tmp/hf_token) PYTHONPATH=$R:/tmp/uv-venv/lib/python3.13/site-packages OMP_NUM_THREADS=${OMP_NUM_THREADS:-20} MKL_NUM_THREADS=${OMP_NUM_THREADS:-20}
ts() { echo "[v21 $(date +%T)] $*"; }
cd $R

if [ ! -f $L/.v21_boot ]; then
  ts deps
  uv pip install -q --python $PY pyworld jiwer librosa soundfile praat-parselmouth onnx onnxscript scikit-learn pyarrow pandas scipy sentencepiece pyloudnorm > $L/v21_pip.log 2>&1
  ts downloads
  ( cd $SN/en && [ -f LJSpeech-1.1/metadata.csv ] || (curl -sL --retry 5 -o lj.tar.bz2 https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2 && tar -xjf lj.tar.bz2 && rm -f lj.tar.bz2) ) > $L/v21_dl_en.log 2>&1 &
  $PY - <<'PY' > $L/v21_dl_hf.log 2>&1
from huggingface_hub import hf_hub_download
tok = open('/tmp/hf_token').read().strip()
for f in ['box7_sn2/corpus/long_teacher_wavs.tar']:
    print('got', hf_hub_download('NikitHamal/sakhiya-v1-train', f, token=tok, local_dir='/work/sn/hf'), flush=True)
PY
  wait
  mkdir -p $SN/long/teacher_wavs && tar -xf $SN/hf/box7_sn2/corpus/long_teacher_wavs.tar -C $SN/long/teacher_wavs
  $PY - <<'PY'
import json, os, random
random.seed(7)
base = "/work/sn/long/teacher_wavs"; out = []
for l in open(f"{base}/all.jsonl"):
    r = json.loads(l); w = os.path.join(base, "wavs", os.path.basename(r["wav"]))
    if os.path.exists(w): r["wav"] = w; out.append(r)
random.shuffle(out); n = int(os.environ.get("SAK_N", 900))
open("/work/sn/long/sub.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out[:n])); print("sakhiya", len(out), "->", n)
rows = []
for l in open('/work/sn/en/LJSpeech-1.1/metadata.csv', encoding='utf8'):
    p = l.rstrip('\n').split('|')
    if len(p) >= 3: rows.append({'id': p[0], 'text': p[2], 'wav': f'/work/sn/en/LJSpeech-1.1/wavs/{p[0]}.wav'})
random.shuffle(rows); n = int(os.environ.get("LJ_N", 2400))
open('/work/sn/en/lj_sub.jsonl', 'w', encoding='utf8').write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows[:n])); print('lj', len(rows), '->', n)
PY
  touch $L/.v21_boot
fi

if [ ! -f $SN/data_sakhiya_bi/summary.json ]; then
  ts prep sakhiya
  PREP_MIN_SEC=1.1 PREP_MIN_TOK=3 $PY scripts/prepare_rasa_voca_gpu.py --vocab bi81 --wav-manifest $SN/long/sub.jsonl --speaker-id 2 --batch-size 16 --out-dir $SN/data_sakhiya_bi > $L/v21_prep_sakhiya.log 2>&1
fi
if [ ! -f $SN/data_ljspeech_bi/summary.json ]; then
  ts prep ljspeech
  $PY scripts/prepare_rasa_voca_gpu.py --vocab bi81 --lang en --wav-manifest $SN/en/lj_sub.jsonl --speaker-id 3 --batch-size 16 --out-dir $SN/data_ljspeech_bi > $L/v21_prep_lj.log 2>&1
fi
for d in $SN/data_sakhiya_bi $SN/data_ljspeech_bi; do ts "cache $d: $(head -c 160 $d/summary.json 2>/dev/null | tr -d '\n ')"; done

T=$S4/checkpoints/voca_en9m
mkdir -p $T
[ -f $T/init.pt ] || cp $V18/checkpoints__voca_t13_bi81__inference_ema.pt $T/init.pt
if [ ! -f $T/DONE ]; then
  ts train english-only
  $PY -u scripts/train_sakhiya_voca_gpu.py --variant t10_bi81 --run-name voca_en9m --out-dir $T --n-speakers 4 \
    --data-dir $SN/data_ljspeech_bi --min-prob 0.40 --init-from $T/init.pt --styles neutral \
    --spk-id-weight 6 --sib-crest-weight 0.8 --low-f0-weight 1.5 --mod-loss 0.5 --ending-loss 0.5 --tempo-loss 0.5 \
    --batch-size $BS --steps $STEPS --lr 1.2e-4 --lr-half-life $((STEPS*4/5)) --warmup 100 --teacher-hold $((STEPS/10)) --teacher-ramp $((STEPS*3/10)) \
    --gan-start $((STEPS*2/5)) --gan-ramp $((STEPS/5)) --gan-ratio 0.6 --log-every 10 --save-every 250 --snap-every 250 --resume
  touch $T/DONE
fi
ts "ALL DONE"

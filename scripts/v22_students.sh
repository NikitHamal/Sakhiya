#!/bin/bash
# v22 students launcher (250KB / 100KB), fixes the ${n} download bug of v22_pipeline.sh (checkpoints fetched by scripts in the box notebook).
set -u
R=/work/tts/repo; L=/work/tts/logs; V=/work/sn/v22; SN=/work/sn; CK=/work/tts/s4/checkpoints; PY=python3; SP=$SN/hf_students
export HF_HOME=/work/hf_cache HF_TOKEN=$(cat /tmp/hf_token) PYTHONPATH=$R
cd $R
TC=${V22_TEACHER_CKPT:-$CK/voca_v22_t/inference_ema_step4000.pt}
COMMON="--n-speakers 3 --vocab-size 63 --data-dir $V/data_wiki --min-prob 0.45 --min-vowel-voiced 0.50 --more-data numtech:$V/data_numtech:0:2:0.45 --more-data conv:$V/data_conv:0:3:0.40 --more-data longold:$V/data_longold:0:1:0.45 --more-data shortold:$V/data_shortold:0:1:0.35 --spk-weights 0,0,1 --styles neutral --teacher-ckpt $TC --kd-weight 2.5 --sib-crest-weight 0.8 --low-f0-weight 1.5 --mod-loss 0.5 --ending-loss 0.5 --tempo-loss 0.5 --short-frac 0.2 --batch-size 32 --teacher-hold 800 --teacher-ramp 3000 --gan-start 3000 --gan-ramp 2000 --gan-ratio 0.5 --log-every 50 --save-every 1000 --snap-every 4000 --resume"
S4_JOB_TAG=v22_nano250 bash -c 'exec -a v22_nano250 '$PY' -u scripts/train_sakhiya_voca_gpu.py --variant nano_250k --run-name voca_v22_nano250 '"$COMMON"' --init-from '$SP'/nano250_ne.pt --steps '${V_STU_STEPS:-30000}' --lr 4e-4 --lr-half-life '${V_SHL:-12000} >> $L/voca_v22_nano250.log 2>&1 < /dev/null &
S4_JOB_TAG=v22_femto100 bash -c 'exec -a v22_femto100 '$PY' -u scripts/train_sakhiya_voca_gpu.py --variant femto_100k --run-name voca_v22_femto100 '"$COMMON"' --init-from '$SP'/femto100_ne.pt --compact-export --steps '${V_STU_STEPS:-30000}' --lr 5e-4 --lr-half-life '${V_SHL:-12000} >> $L/voca_v22_femto100.log 2>&1 < /dev/null &

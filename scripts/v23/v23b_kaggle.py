#!/usr/bin/env python3
"""Back up the v23 checkpoints (EMA .pt + INT8/FP16 ONNX) to a private Kaggle dataset (creates it, else pushes a new version).
Token comes from env KAGGLE_API_TOKEN only (never written to disk/git)."""
import glob, json, os, shutil, sys
from kaggle.api.kaggle_api_extended import KaggleApi
a = KaggleApi(); a.authenticate(); user = a.get_config_value("username")
d = "/work/kaggle_v23b"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
CK = "/work/tts/s4/checkpoints"
for run in ("voca_v23b_t", "voca_v23_nano250", "voca_v23_femto100"):
    for pat in ("inference_ema.pt", "onnx/model.int8.onnx", "onnx/model.fp16.onnx", "inference_ema_step*.pt"):
        for f in glob.glob(f"{CK}/{run}/{pat}"):
            if "step" in os.path.basename(f) and not f.endswith(("step8000.pt", "step16000.pt", "step24000.pt", "step32000.pt", "step10000.pt")): continue
            shutil.copy(f, f"{d}/{run}__{os.path.relpath(f, CK + '/' + run).replace('/', '__')}")
json.dump(dict(title="Sakhiya v23b checkpoints", id=f"{user}/sakhiya-v23b-ckpt", licenses=[dict(name="other")]), open(f"{d}/dataset-metadata.json", "w"))
note = sys.argv[1] if len(sys.argv) > 1 else "v23 update"
try: a.dataset_create_new(d, dir_mode="zip", quiet=True); print("kaggle dataset created", sorted(os.listdir(d)))
except Exception as e:
    print("create failed -> new version:", repr(e)[:200]); a.dataset_create_version(d, note, dir_mode="zip", quiet=True); print("kaggle version ok", sorted(os.listdir(d)))

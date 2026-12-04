#!/usr/bin/env python3
"""Package one v23 run as a browser tier: air shelf -> ONNX (fp16 + int8) -> config.json (+tags) -> size.json, with a hard output gate.
  v23_package.py --ckpt run/inference_ema.pt --out docs/models_x --tier-id sakhiya_v23 --template docs/models_sakhiya_new2c/config.json [--compact]"""
import argparse, copy, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.environ.get("TTS_REPO", "/work/tts/repo"))
from sakhiya.symbols import SYMBOLS, SYMBOLS_TAG, TAG_SYMBOLS  # noqa: E402
from sakhiya.voca import SakhiyaVoca, SakhiyaVocaConfig, apply_cepstral_air_shelf, export_onnx_models  # noqa: E402
from sakhiya.voca.frontend import phonemize_with_tags  # noqa: E402
from sakhiya.voca.render import SR, polish  # noqa: E402


def gate(m, tags):
    """finite, non-silent, plausible duration; tags must produce 0.3-4.5 s of non-silent sound."""
    rep = {}; ok = True
    tests = [("news", "नेपाल विद्युत प्राधिकरणले ४५० मेगावाट बिजुली निर्यात गर्ने सम्झौता गरेको छ।"), ("tech", "च्याट जीपीटी र क्यूआर कोड प्रयोग गर्नुहोस्।")]
    if tags: tests += [("laugh", "<laugh>"), ("laugh_ctx", "तिमीले त मलाई हँसाइहाल्यौ <laugh> ल अब काममा लागौं।"), ("sigh", "<sigh>"), ("surprise", "<surprise>")]
    for name, t in tests:
        _, ids, st = phonemize_with_tags(t) if tags else (None,) + tuple(__import__("sakhiya.voca.frontend", fromlist=["x"]).phonemize_utterance(t, lang="ne", v_mode="kathmandu")[1:])
        with torch.no_grad(): w, _ = m.synthesize(torch.tensor([ids]), torch.tensor([st]), speaker=2, speed=1.0)
        w = w[0].float().numpy(); dur = len(w) / SR; rms = float(np.sqrt(np.mean(w ** 2) + 1e-12)); fin = bool(np.isfinite(w).all())
        lo, hi = (0.3, 4.5) if name in ("laugh", "sigh", "surprise") else (1.0, 14.0)
        good = fin and rms > 0.004 and lo <= dur <= hi; ok &= good; rep[name] = dict(dur=round(dur, 2), rms=round(rms, 4), ok=good)
    return ok, rep


def tag_eval(m):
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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tier-id", required=True)
    ap.add_argument("--template", required=True); ap.add_argument("--label", default=""); ap.add_argument("--compact", action="store_true"); ap.add_argument("--air-db", type=float, default=3.2)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    st = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg = SakhiyaVocaConfig.from_dict(st["config"])
    m = SakhiyaVoca(cfg); m.load_state_dict(st.get("ema_model") or st["model"], strict=False); m.eval()
    tags = cfg.vocab_size >= 68
    if a.air_db > 0: apply_cepstral_air_shelf(m, gain_db=a.air_db)
    ok, rep = gate(m, tags); print("GATE", ok, json.dumps(rep), flush=True)
    if not ok: sys.exit(3)
    teval = {}
    if tags:
        try: teval = tag_eval(m); print("TAG_EVAL", json.dumps(teval), flush=True)
        except Exception as e: print("tag_eval failed", repr(e)[:200], flush=True)
    exp = export_onnx_models(copy.deepcopy(m), a.out, prefix="model", compact=True if a.compact else None)
    for ext in ("fp32", ):   # keep the repo small: only fp16 + int8 ship
        p = os.path.join(a.out, f"model.{ext}.onnx")
        if os.path.exists(p): os.remove(p)
    c = json.load(open(a.template)); n = sum(p.numel() for p in m.parameters())
    c.update(tier=a.tier_id, version="v23", ckpt_step=int(st.get("step", 0)), params=n, symbols=list(SYMBOLS_TAG if tags else SYMBOLS), arch="sakhiya-new-voca-v23",
             speakers=[s for s in c.get("speakers", []) if s.get("id") == 2] or c.get("speakers"), default_spk=2, default_speaker="sakhiya", bilingual=False, single_graph=True,
             tags=[t for t in TAG_SYMBOLS if not (t in ("<laugh>", "<chuckle>") and teval and teval.get("<laugh>", {}).get("standalone", {}).get("laugh", 1) < 0.08 and teval.get("<laugh>", {}).get("in_sentence_laugh", 1) < 0.08)] if tags else [], air_shelf_db=a.air_db)
    c.pop("lang2id", None)
    json.dump(c, open(os.path.join(a.out, "config.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(dict(tier=a.tier_id, params_total=n, int8_total_mb=exp["int8_mb"], fp16_total_mb=exp["fp16_mb"], ckpt_step=int(st.get("step", 0)), export=exp, gate=rep, tag_eval=teval),
              open(os.path.join(a.out, "size.json"), "w"), indent=1)
    print("PACKAGED", a.out, exp["int8_mb"], "MB int8", flush=True)


if __name__ == "__main__":
    main()

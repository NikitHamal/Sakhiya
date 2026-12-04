import re
s = open("/work/tts/repo/scripts/v22/v22_tags.py", encoding="utf8").read()
def rep(a, b, n=1):
    global s
    assert a in s, a[:60]; s = s.replace(a, b, n)
rep('def tag_features(wav_paths, device):', 'def tag_features(wav_paths, device, target_rms=None):')
rep('w = (0.92 * w / max(1e-3, float(np.abs(w).max()))).astype(np.float32)',
    'act = np.abs(w) > 0.04 * max(1e-3, float(np.abs(w).max())); rms = float(np.sqrt(np.mean(w[act] ** 2))) if act.any() else 0.05\n        g = (target_rms / max(rms, 1e-4)) if target_rms else (0.92 / max(1e-3, float(np.abs(w).max())))   # v23: tag loudness matched to the speech around it\n        w = w * g; w = (w * min(1.0, 0.95 / max(1e-3, float(np.abs(w).max())))).astype(np.float32)')
rep('print("[tags] bank", {k: len(v) for k, v in bank.items()}, "pool", len(pool), flush=True)',
    'print("[tags] bank", {k: len(v) for k, v in bank.items()}, "pool", len(pool), flush=True)\n    _pw = [it["wave"].float().numpy() for it in pool[:300]]\n    POOL_RMS = float(np.mean([np.sqrt(np.mean(x[np.abs(x) > 0.04 * np.abs(x).max()] ** 2)) for x in _pw]))\n    GAIN = {"<laugh>": 1.0, "<chuckle>": 0.9, "<sigh>": 0.6, "<hmm>": 0.8, "<uhhuh>": 0.85, "<surprise>": 1.05, "<huh>": 0.9}; print("[tags] pool active RMS", round(POOL_RMS, 4), flush=True)')
rep('fe = tag_features([r["wav"] for r in rs], dev)', 'fe = tag_features([r["wav"] for r in rs], dev, GAIN.get(tag, 0.9) * POOL_RMS)')
rep('        if tag == "<laugh>":\n            def _bursts', '        if False:\n            def _bursts')
rep('if tag == "<laugh>":     # short laughs double as the <chuckle> bank', 'if False:')
rep('default=380', 'default=450'); rep('default=1500', 'default=1800')
open("/work/tts/repo/scripts/v23/v23_tags.py", "w", encoding="utf8").write(s); print("patched v23_tags.py")

"""The native engine must give the same durations, spectrum and sound as the ONNX models with the website's vocoder."""
import ctypes as C
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import convert_voice  # noqa: E402
from engine import ROOT, Params, Voice, library  # noqa: E402

MODELS = ROOT.parent / "docs/models"
VOICES = {"bilingual": "sakhiya-laya-bi", "lite": "micro-am2", "english": "sakhiya-laya-en"}
PHRASES = {
    "ne": ["n ʌ m ʌ s t̪ e | , | m e r o | n a m | s ʌ kʰ i j a | h o | .", "a m a", "k", "n e p a l | s u n d̪ ʌ r | d̪ e s | h o | ; | ts ʌ l ʌ n u | dz a u | ?"],
    "en": ["h ə l oʊ , <sp> w ɜː l d .", "s t ɑːɹ t <sp> m ɛ n j uː", "b"],
    "bi81": ["n ʌ m ʌ s t̪ e ! a dz ʌ k o | m i t̪ ɪ ŋ | s t̪ ɑ ɹ t̪ | h u n tsʰ ʌ .", "h ə l oʊ , w ɜ ɹ l d̪ !"],
}


def read_skv_cfg(path):
    """Read cfg.* F32 tensors from an SKV1 binary."""
    data = Path(path).read_bytes()
    assert data[:4] == b"SKV1", data[:4]
    (count,) = struct.unpack_from("<I", data, 4)
    pos, out = 8, {}
    for _ in range(count):
        nlen, dtype, nd = struct.unpack_from("<HBB", data, pos)
        pos += 4
        name = data[pos : pos + nlen].decode("ascii")
        pos += nlen
        dims = struct.unpack_from(f"<{nd}I", data, pos)
        pos += 4 * nd
        size = int(np.prod(dims))
        rows = dims[0]
        cols = size // rows
        need = size * 4 if dtype == 0 else size + rows * 8 if dtype == 1 else size * 2 if dtype == 2 else size + cols * 4
        if name.startswith("cfg.") and dtype == 0:
            arr = np.frombuffer(data[pos : pos + need], dtype="<f4").reshape(dims).copy()
            out[name[4:]] = float(arr.item()) if size == 1 else arr
        pos += need
    return out


def strip_skv_tensors(src_path, dst_path, drop_names):
    """Copy an SKV1 binary while removing named tensors (to simulate legacy .skv files)."""
    data = Path(src_path).read_bytes()
    assert data[:4] == b"SKV1", data[:4]
    (count,) = struct.unpack_from("<I", data, 4)
    pos, kept = 8, []
    for _ in range(count):
        start = pos
        nlen, dtype, nd = struct.unpack_from("<HBB", data, pos)
        pos += 4
        name = data[pos : pos + nlen].decode("ascii")
        pos += nlen
        dims = struct.unpack_from(f"<{nd}I", data, pos)
        pos += 4 * nd
        size = int(np.prod(dims))
        rows = dims[0]
        cols = size // rows
        need = size * 4 if dtype == 0 else size + rows * 8 if dtype == 1 else size * 2 if dtype == 2 else size + cols * 4
        pos += need
        if name not in drop_names:
            kept.append(data[start:pos])
    Path(dst_path).write_bytes(b"SKV1" + struct.pack("<I", len(kept)) + b"".join(kept))


def dur_skv(lib, skv_path, ids, stress, hidden=0, hidden_end=0):
    data = Path(skv_path).read_bytes()
    h = lib.sk_load(data, len(data))
    assert h, skv_path
    try:
        a, b = np.asarray(ids, np.int32), np.asarray(stress, np.int32)
        ends = np.zeros(len(a), np.int32)
        p = Params(1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0, -1, -1, hidden, hidden_end, 0, 42, 1)
        assert lib.sk_start(h, a.ctypes.data, b.ctypes.data, len(a), C.byref(p), ends.ctypes.data) > 0
        buf = np.zeros(len(a) + 16, np.float32)
        n = lib.sk_debug(h, b"dur", buf.ctypes.data, len(buf))
        return [int(x) for x in buf[:n]]
    finally:
        lib.sk_free(h)


def say_skv(lib, skv_path, ids, stress, raw=0):
    data = Path(skv_path).read_bytes()
    h = lib.sk_load(data, len(data))
    assert h, skv_path
    try:
        a, b = np.asarray(ids, np.int32), np.asarray(stress, np.int32)
        ends = np.zeros(len(a), np.int32)
        p = Params(1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0, -1, -1, 0, 0, 0, 42, raw)
        assert lib.sk_start(h, a.ctypes.data, b.ctypes.data, len(a), C.byref(p), ends.ctypes.data) > 0
        out, buf = [], np.zeros(4096, np.int16)
        while (n := lib.sk_read(h, buf.ctypes.data, len(buf))) > 0:
            out.append(buf[:n].copy())
        return np.concatenate(out).astype(np.float32) / 32767 if out else np.zeros(0, np.float32)
    finally:
        lib.sk_free(h)


def tame_pre_comma_f0(f0, ids, dur, c):
    """In-place nonlinear tanh pre-comma pitch-spike tamer matching sakhiya.c, sakhiya_laya.hpp, and docs/tts.js."""
    comma_id = c.get("comma_id", -1)
    T = len(f0)
    if comma_id is None or comma_id < 0 or T == 0:
        return f0
    out = np.array(f0, dtype=np.float32, copy=True)
    phones, vowels = set(c["phone_ids"]), set(c["vowel_ids"])
    tok_start = np.zeros(len(ids) + 1, dtype=np.int32)
    np.cumsum(dur, out=tok_start[1:])
    f0_lo = max(1.0, float(c.get("f0_min", 50.0)))
    f0_hi = float(c.get("f0_max", 0.0))
    max_up, max_dn = 0.085, 0.12
    for ci in range(1, len(ids) - 1):
        if ids[ci] != comma_id:
            continue
        vi, steps = ci - 1, 0
        while vi > 0 and steps < 5 and ids[vi] not in vowels:
            if ids[vi] not in phones:
                vi = -1
                break
            vi -= 1
            steps += 1
        if vi <= 0 or ids[vi] not in vowels:
            continue
        syl_start = int(tok_start[vi])
        syl_end = int(tok_start[ci])
        comma_end = min(T, int(tok_start[ci + 1]))
        if syl_start >= syl_end or syl_start >= T:
            continue
        ref = float(np.log(max(f0_lo, float(out[syl_start]))))
        for t in range(syl_start, comma_end):
            wt = 1.0 - (t - syl_end) / (comma_end - syl_end) if (t >= syl_end and comma_end > syl_end) else 1.0
            d_lf = float(np.log(max(f0_lo, float(out[t])))) - ref
            if d_lf > 0.0:
                d_new = max_up * float(np.tanh(d_lf / (max_up * 2.2)))
            elif d_lf < 0.0:
                d_new = -max_dn * float(np.tanh((-d_lf) / (max_dn * 2.0)))
            else:
                d_new = 0.0
            val = float(np.exp(ref + (1.0 - wt) * d_lf + wt * d_new))
            if val < f0_lo:
                val = f0_lo
            if f0_hi > 0.0 and val > f0_hi:
                val = f0_hi
            out[t] = np.float32(val)
    return out


def reference(folder, ids, stress):
    c = json.loads((folder / "config.json").read_text())
    enc, dec = (ort.InferenceSession(str(folder / c[k])) for k in ("enc_file", "dec_file"))
    feeds = {"tokens": np.int64([ids]), "stress": np.int64([stress])}
    hid, dlog, plog = enc.run(["hidden", "dur_log", "pause_logit"], feeds)
    phones, edges, vowels = set(c["phone_ids"]), set(c["edge_ids"]), set(c["vowel_ids"])
    dur = []
    for i, t in enumerate(ids):
        fr = max(1, int(np.floor(np.expm1(np.clip(dlog[0, i], 0, np.log1p(400))) + 0.5)))
        if not (t in phones or t in edges or plog[0, i] > 0):
            fr = 0
        if t == c["comma_id"] and 0 < i < len(ids) - 2:
            fr = max(fr, max(14, c["comma_min_frames"]))
        dur.append(fr)
    if "tsʰ" in c["symbols"] and "ʌ" in c["symbols"]:
        chh, short = c["symbols"].index("tsʰ"), c["symbols"].index("ʌ")
        fc = c.get("final_chha")
        by = float(fc) if isinstance(fc, (int, float)) and not isinstance(fc, bool) else 0.86
        for i in range(len(ids) - 1):
            if ids[i] == chh and ids[i + 1] == short and not (i + 2 < len(ids) and ids[i + 2] in phones):
                for k in (i, i + 1):
                    dur[k] = max(1, int(np.floor(dur[k] * by + 0.5)))
    rep = np.repeat(np.arange(len(ids)), dur)
    rel = np.concatenate([(np.arange(d) + 0.5) / d for d in dur if d])
    ff = np.stack([rel, 1 - rel, np.log1p(np.array(dur)[rep]) / 4], -1).astype(np.float32)
    vm = np.float32([ids[i] in vowels for i in rep])
    dec_out_names = [o.name for o in dec.get_outputs()]
    out = dec.run(dec_out_names, {"expanded_hidden": hid[:, rep], "frame_feat": ff[None], "vowel_mask": vm[None], "pitch_range": np.array(1, np.float32)})
    mvf = None
    kinds = (c.get("sound_kinds") or c.get("sound_kind")) if c.get("split_band") else None
    if kinds:
        vf = out[dec_out_names.index("voiced_f")].reshape(-1) if "voiced_f" in dec_out_names else None
        mvf = []
        for t, i in enumerate(rep):
            x = kinds[ids[i]]
            voiced = True if vf is None else (vf[t] > 0.5)
            if x in (0, 3) or not voiced:
                mvf.append(0.0)
            elif x == 1:
                mvf.append(c["open_limit"])
            elif x in (2, 4):
                mvf.append(c["consonant_limit"])
            else:
                mvf.append(12000.0)
        for i, end in enumerate(np.cumsum(dur)):
            if ids[i] in vowels and not (i + 1 < len(ids) and ids[i + 1] in phones):   # a vowel that ends a word
                for left in range(1, min(8, dur[i]) + 1):
                    mvf[end - left] = min(mvf[end - left], 7800.0 + (2000.0 - 7800.0) * (1 - (left - 1) / 8))
    h, n, f0 = (x.reshape(-1) for x in out[:3])
    f0 = tame_pre_comma_f0(f0, ids, dur, c)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "in.json").write_text(json.dumps(dict(h=h.tolist(), n=n.tolist(), f0=f0.tolist(), T=len(rep), lead=dur[0], trail=dur[-1], vm=vm.tolist(), mvf=mvf)))
        subprocess.run(["node", str(ROOT / "tests/vocode.cjs"), str(folder / "config.json"), str(d / "in.json"), str(d / "out")], check=True)
        wav = np.fromfile(d / "out", np.float32)
    return dur, h, n, f0, wav


def test_skv_dsp_config():
    """Verify singular sound_kind, lifter_slope_k, clear_speech, and has_voiced_f conversion & vocoder behavior."""
    bad = 0
    lib = library()
    lib.sk_force_cpu(None)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # 1. Singular sound_kind + lifter_slope_k=8.0 + clear_speech=False
        src_en = MODELS / "sakhiya-laya-en"
        cfg_en = json.loads((src_en / "config.json").read_text(encoding="utf-8"))
        mod_dir = d / "en_singular"
        mod_dir.mkdir()
        for key in ("enc_file", "dec_file"):
            (mod_dir / cfg_en[key]).symlink_to(src_en / cfg_en[key])
        cfg_bi = dict(cfg_en)
        cfg_bi["sound_kind"] = cfg_bi.pop("sound_kinds")
        cfg_bi["lifter_slope_k"] = 8.0
        cfg_bi["clear_speech"] = False
        (mod_dir / "config.json").write_text(json.dumps(cfg_bi), encoding="utf-8")
        skv_bi = d / "bi_cfg.skv"
        convert_voice.main(mod_dir, skv_bi)
        got = read_skv_cfg(skv_bi)
        ok_cfg = got["split_band"] == 1.0 and got["lifter_slope_k"] == 8.0 and got["clear_speech"] == 0.0 and got["has_voiced_f"] == 0.0
        bad += not ok_cfg
        print("ok " if ok_cfg else "BAD", f"singular sound_kind + lsk=8 + clear=False: split={got['split_band']} lsk={got['lifter_slope_k']} clear={got['clear_speech']}")

        # 2. Shipped config & omitted clear_speech default to (lifter_slope_k=4.0, clear_speech=0.0)
        skv_en = d / "en.skv"
        convert_voice.main(src_en, skv_en)
        leg_cfg = read_skv_cfg(skv_en)
        ok_leg = leg_cfg["split_band"] == 1.0 and leg_cfg["lifter_slope_k"] == 4.0 and leg_cfg["clear_speech"] == 0.0
        bad += not ok_leg
        print("ok " if ok_leg else "BAD", f"shipped en defaults: split={leg_cfg['split_band']} lsk={leg_cfg['lifter_slope_k']} clear={leg_cfg['clear_speech']}")

        cfg_omit = dict(cfg_en)
        cfg_omit.pop("clear_speech", None)
        omit_dir = d / "en_omit"
        omit_dir.mkdir()
        for key in ("enc_file", "dec_file"):
            (omit_dir / cfg_en[key]).symlink_to(src_en / cfg_en[key])
        (omit_dir / "config.json").write_text(json.dumps(cfg_omit), encoding="utf-8")
        skv_omit = d / "en_omit.skv"
        convert_voice.main(omit_dir, skv_omit)
        omit_cfg = read_skv_cfg(skv_omit)
        ok_omit = omit_cfg["split_band"] == 1.0 and omit_cfg["lifter_slope_k"] == 4.0 and omit_cfg["clear_speech"] == 0.0
        bad += not ok_omit
        print("ok " if ok_omit else "BAD", f"omitted clear_speech defaults to 0.0: clear={omit_cfg['clear_speech']}")

        # 3. Verify lifter_slope_k=8.0 and explicit clear_speech=True actually change C vocoder output,
        #    while legacy .skv without cfg.clear_speech matches clear_speech=False (no stacked clearer()).
        sym = {s: i for i, s in enumerate(cfg_en["symbols"])}
        ids = [sym[t] for t in ["<bos>"] + "h ə l oʊ , <sp> w ɜː l d .".split() + ["<eos>"]]
        st = [1 if i in cfg_en["vowel_ids"] else 0 for i in ids]
        w_lsk4_raw = say_skv(lib, skv_en, ids, st, raw=1)
        w_lsk8_raw = say_skv(lib, skv_bi, ids, st, raw=1)
        ok_lsk = len(w_lsk4_raw) == len(w_lsk8_raw) > 0 and not np.allclose(w_lsk4_raw, w_lsk8_raw, atol=1e-3)
        bad += not ok_lsk
        print("ok " if ok_lsk else "BAD", f"lifter_slope_k=8.0 changes raw vocoder output: max_diff={np.abs(w_lsk4_raw - w_lsk8_raw).max():.4f}")

        # Same lifter_slope_k=4.0, toggle clear_speech=True explicitly -> verify clarity shelf is gated
        cfg_cl = dict(cfg_en)
        cfg_cl["clear_speech"] = True
        cl_dir = d / "en_clear"
        cl_dir.mkdir()
        for key in ("enc_file", "dec_file"):
            (cl_dir / cfg_en[key]).symlink_to(src_en / cfg_en[key])
        (cl_dir / "config.json").write_text(json.dumps(cfg_cl), encoding="utf-8")
        skv_cl = d / "en_cl.skv"
        convert_voice.main(cl_dir, skv_cl)
        cl_cfg = read_skv_cfg(skv_cl)
        ok_cl_meta = cl_cfg["clear_speech"] == 1.0
        bad += not ok_cl_meta
        w_clear = say_skv(lib, skv_cl, ids, st, raw=0)
        w_noclear = say_skv(lib, skv_en, ids, st, raw=0)
        ok_clear = len(w_clear) == len(w_noclear) > 0 and not np.allclose(w_clear, w_noclear, atol=1e-3)
        bad += not ok_clear
        print("ok " if ok_clear else "BAD", f"explicit clear_speech=True enables clarity shelf: max_diff={np.abs(w_clear - w_noclear).max():.4f}")

        # Legacy .skv without cfg.clear_speech tensor must default to disabled (identical to clear_speech=False)
        skv_legacy_nc = d / "en_legacy_noclear.skv"
        strip_skv_tensors(skv_en, skv_legacy_nc, {"cfg.clear_speech"})
        w_legacy_nc = say_skv(lib, skv_legacy_nc, ids, st, raw=0)
        ok_legacy_nc = np.array_equal(w_legacy_nc, w_noclear)
        bad += not ok_legacy_nc
        print("ok " if ok_legacy_nc else "BAD", f"legacy .skv omitting cfg.clear_speech disables clearer(): exact={ok_legacy_nc}")

        # 4. Verify has_voiced_f detection on sakhiya-laya-v2 (singular sound_kind + voiced_f decoder output)
        v2_dir = MODELS / "sakhiya-laya-v2"
        if (v2_dir / "config.json").is_file():
            skv_v2 = d / "laya_v2.skv"
            convert_voice.main(v2_dir, skv_v2)
            v2_cfg = read_skv_cfg(skv_v2)
            ok_v2 = v2_cfg["split_band"] == 1.0 and v2_cfg["has_voiced_f"] == 1.0 and v2_cfg["clear_speech"] == 0.0
            bad += not ok_v2
            print("ok " if ok_v2 else "BAD", f"laya-v2 metadata: split={v2_cfg['split_band']} voiced_f={v2_cfg['has_voiced_f']} clear={v2_cfg['clear_speech']}")

        # 5. Verify final-chha metadata export, default/custom scaling, non-final, hidden-carrier skip, and legacy fallback
        en_schwa = float(cfg_en["symbols"].index("ʌ")) if "ʌ" in cfg_en["symbols"] else -1.0
        ok_en_fc = abs(leg_cfg["final_chha"] - 0.86) < 1e-6 and leg_cfg["chha_id"] == -1.0 and leg_cfg["schwa_id"] == en_schwa
        bad += not ok_en_fc
        print("ok " if ok_en_fc else "BAD", f"en final_chha metadata: fc={leg_cfg['final_chha']:.2f} chha={leg_cfg['chha_id']} schwa={leg_cfg['schwa_id']}")

        src_bi = MODELS / "sakhiya-laya-bi"
        cfg_bi_src = json.loads((src_bi / "config.json").read_text(encoding="utf-8"))
        bi_sym = {s: i for i, s in enumerate(cfg_bi_src["symbols"])}
        bi_skvs = {}
        for label, fc_val in (("default", None), ("one", 1.0), ("custom", 0.5)):
            m_dir = d / f"bi_{label}"
            m_dir.mkdir()
            for key in ("enc_file", "dec_file"):
                (m_dir / cfg_bi_src[key]).symlink_to(src_bi / cfg_bi_src[key])
            c_mod = dict(cfg_bi_src)
            if fc_val is None:
                c_mod.pop("final_chha", None)
            else:
                c_mod["final_chha"] = fc_val
            (m_dir / "config.json").write_text(json.dumps(c_mod), encoding="utf-8")
            out_skv = d / f"bi_{label}.skv"
            convert_voice.main(m_dir, out_skv)
            bi_skvs[label] = out_skv

        bi_meta = read_skv_cfg(bi_skvs["default"])
        bi_custom_meta = read_skv_cfg(bi_skvs["custom"])
        ok_bi_meta = (
            abs(bi_meta["final_chha"] - 0.86) < 1e-6
            and bi_meta["chha_id"] == float(bi_sym["tsʰ"])
            and bi_meta["schwa_id"] == float(bi_sym["ʌ"])
            and abs(bi_custom_meta["final_chha"] - 0.5) < 1e-6
        )
        bad += not ok_bi_meta
        print("ok " if ok_bi_meta else "BAD", f"bi final_chha metadata: default={bi_meta['final_chha']:.2f} custom={bi_custom_meta['final_chha']:.2f} chha={bi_meta['chha_id']} schwa={bi_meta['schwa_id']}")

        # Word-ending छ: g ʌ r tsʰ ʌ
        end_toks = ["<s>", "g", "ʌ", "r", "tsʰ", "ʌ", "</s>"]
        end_ids = [bi_sym[t] for t in end_toks]
        end_st = [1 if i in cfg_bi_src["vowel_ids"] else 0 for i in end_ids]
        d_one = dur_skv(lib, bi_skvs["one"], end_ids, end_st)
        d_def = dur_skv(lib, bi_skvs["default"], end_ids, end_st)
        d_cus = dur_skv(lib, bi_skvs["custom"], end_ids, end_st)
        exp_def = list(d_one)
        exp_cus = list(d_one)
        for k in (4, 5):
            exp_def[k] = max(1, int(np.floor(d_one[k] * np.float32(0.86) + np.float32(0.5))))
            exp_cus[k] = max(1, int(np.floor(d_one[k] * np.float32(0.5) + np.float32(0.5))))
        ok_scale = d_def == exp_def and d_cus == exp_cus and sum(d_cus) < sum(d_def) < sum(d_one)
        bad += not ok_scale
        print("ok " if ok_scale else "BAD", f"final_chha scaling on word-ending छ: 1.0={d_one} 0.86={d_def} 0.5={d_cus}")

        # Non-final tsʰ ʌ followed by a phone: tsʰ ʌ n
        nf_toks = ["<s>", "tsʰ", "ʌ", "n", "</s>"]
        nf_ids = [bi_sym[t] for t in nf_toks]
        nf_st = [1 if i in cfg_bi_src["vowel_ids"] else 0 for i in nf_ids]
        ok_nf = dur_skv(lib, bi_skvs["default"], nf_ids, nf_st) == dur_skv(lib, bi_skvs["one"], nf_ids, nf_st) == dur_skv(lib, bi_skvs["custom"], nf_ids, nf_st)
        bad += not ok_nf
        print("ok " if ok_nf else "BAD", f"non-final tsʰ ʌ unchanged: {ok_nf}")

        # Hidden-carrier skip (hidden > 0 and hidden_end > 0)
        ok_hid_start = dur_skv(lib, bi_skvs["default"], end_ids, end_st, hidden=1) == dur_skv(lib, bi_skvs["one"], end_ids, end_st, hidden=1)
        ok_hid_end = dur_skv(lib, bi_skvs["default"], end_ids, end_st, hidden_end=1) == dur_skv(lib, bi_skvs["one"], end_ids, end_st, hidden_end=1)
        ok_hid = ok_hid_start and ok_hid_end
        bad += not ok_hid
        print("ok " if ok_hid else "BAD", f"hidden-carrier skip: hidden={ok_hid_start} hidden_end={ok_hid_end}")

        # Legacy .skv without cfg.final_chha / cfg.chha_id / cfg.schwa_id defaults IDs to -1 (no shortening on छ or pad token 0)
        legacy_skv = d / "bi_legacy.skv"
        strip_skv_tensors(bi_skvs["default"], legacy_skv, {"cfg.final_chha", "cfg.chha_id", "cfg.schwa_id"})
        d_leg_chha = dur_skv(lib, legacy_skv, end_ids, end_st)
        pad_ids = [bi_sym["<s>"], 0, 0, bi_sym["g"], bi_sym["ʌ"], bi_sym["</s>"]]
        pad_st = [1 if i in cfg_bi_src["vowel_ids"] else 0 for i in pad_ids]
        d_leg_pad = dur_skv(lib, legacy_skv, pad_ids, pad_st)
        d_one_pad = dur_skv(lib, bi_skvs["one"], pad_ids, pad_st)
        ok_legacy = d_leg_chha == d_one and d_leg_pad == d_one_pad
        bad += not ok_legacy
        print("ok " if ok_legacy else "BAD", f"legacy .skv fallback: chha={d_leg_chha == d_one} pad={d_leg_pad == d_one_pad}")
    return bad


def built_in(c, width):
    """A decoder made for a lifter slope other than 4 has the difference in its numbers; the engine has the slope itself."""
    i = np.concatenate([np.arange(c["cep_causal"]), 1 + np.arange(c["cep_anti"])])
    by = np.ones(width, np.float32)
    by[: len(i)] = (1 + i / (c.get("lifter_slope_k") or 4.0)) / (1 + i / 4.0)
    return by[None]


def snr(ref, x):
    return 10 * np.log10(np.sum(ref**2) / max(np.sum((ref - x) ** 2), 1e-20))


def hiss(x):
    """Loudest 10 ms with more above 3.5 kHz than below, against the loudest 10 ms, in dB."""
    f = x[: len(x) // 240 * 240].reshape(-1, 240)
    e = np.abs(np.fft.rfft(f * np.hanning(240))) ** 2
    high = e[:, 35:].sum(1)
    return 10 * np.log10(high[high > e[:, :35].sum(1)].max() / e.sum(1).max())


def main():
    bad = 0
    for cpu in (None, b"sse2"):
        lib = library()
        lib.sk_force_cpu(cpu)
        for name, folder in VOICES.items():
            c = json.loads((MODELS / folder / "config.json").read_text())
            sym = {s: i for i, s in enumerate(c["symbols"])}
            edge = [c["symbols"][i] for i in c["edge_ids"]]
            v = Voice(name, lib)
            n_syms = v.lib.sk_symbols(v.h)
            for text in PHRASES["ne" if n_syms == 61 else "en" if n_syms == 76 else "bi81"]:
                toks = [edge[0]] + text.split() + [edge[1]]
                ids = [sym[t] for t in toks]
                st = [1 if i in c["vowel_ids"] else 0 for i in ids]
                dur, h, n, f0, wav = reference(MODELS / folder, ids, st)
                mine = v.say(ids, st, raw=1)
                peak = max(1e-9, np.abs(mine).max())
                same = dur == [int(x) for x in v.debug("dur")]
                eh, en, ef = np.abs(v.debug("h") - (h.reshape(len(f0), -1) * built_in(c, len(h) // len(f0))).reshape(-1)).max(), np.abs(v.debug("n") - n).max(), np.abs(v.debug("f0") / f0 - 1).max()
                s = snr(wav, mine * np.dot(wav, mine) / np.dot(mine, mine))
                # the breath gate of the English voice is normalised by its average, not by the finished utterance, hence the lower limit
                ok = same and eh < 5e-3 and en < 5e-3 and ef < 1e-3 and s > (25 if name == "english" else 45)
                bad += not ok
                print(f"{'ok ' if ok else 'BAD'} {lib.sk_cpu().decode()} {name:8} T={sum(dur):4} dur={same} h={eh:.1e} n={en:.1e} f0={ef:.1e} audio={s:.1f} dB peak={peak:.2f}")
    # reading in odd block sizes must not change a single sample
    v = Voice("lite")
    ids, st = [2, 28, 45, 33, 45, 39, 24, 49, 3], [0, 0, 1, 0, 0, 0, 0, 1, 0]
    same = np.array_equal(v.say(ids, st, block=100000), v.say(ids, st, block=77))
    print("block size does not matter:", same)
    # a word that ends in a hiss must not end in scraps of what was said before it
    for name in ("bilingual", "lite"):
        c = json.loads((MODELS / VOICES[name] / "config.json").read_text())
        sym = c["symbols"].index
        line = lambda text: ([sym(t) for t in ["<s>"] + text.split() + ["</s>"]], [int(t in "aeiouʌ") for t in ["<s>"] + text.split() + ["</s>"]])  # noqa: E731
        for word in ("s a s", "r a i s", "b a ts", "k ʌ ʃ"):
            alone, after = Voice(name), Voice(name)
            for text in ("a m a l e | b a b a l a i | b o l a u n u | bʱ ʌ j o .", "g a u | g a u | g a u | g a u ."):
                after.say(*line(text))
            same_end = np.array_equal(alone.say(*line(word), trail=0, block=2400), after.say(*line(word), trail=0, block=2400))
            bad += not same_end
            print("ok " if same_end else "BAD", f"{word}, {name}: the same after other speech")
    # the level control must not turn up the hiss of छ against its vowel
    for name in ("bilingual", "lite"):
        c = json.loads((MODELS / VOICES[name] / "config.json").read_text())
        sym = c["symbols"].index
        for word in ("tsʰ ʌ", "tsʰ u", "ts i", "s a", "g ʌ r tsʰ ʌ", "b ʌ s"):
            ids = [sym(t) for t in ["<s>"] + word.split() + ["</s>"]]
            v = Voice(name)
            up = hiss(v.say(ids, [int(i in c["vowel_ids"]) for i in ids])) - hiss(v.say(ids, [int(i in c["vowel_ids"]) for i in ids], raw=1))
            bad += up > 2
            print("ok " if up <= 2 else "BAD", f"hiss of {word}, {name}: {up:+.1f} dB against the vowel")
    bad += test_skv_dsp_config()
    assert Voice("lite").lib.sk_load(b"SKV1garbage", 11) is None
    return int(bad + (not same))


if __name__ == "__main__":
    sys.exit(main())

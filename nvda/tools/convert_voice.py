"""DEPRECATED: Turn a Laya-style ONNX pair (laya_enc / laya_dec) into a legacy .skv file for SAKHIYA_ENGINE=c.

The default C++17 engine (SAKHIYA_ENGINE=cpp) loads docs/models/<voice>/model.q8_0.gguf directly via nvda/build.py.
This converter is retained only for the legacy SAKHIYA_ENGINE=c rollback path.

    python tools/convert_voice.py ../docs/models/sakhiya-laya-bi addon/synthDrivers/sakhiya/voices/bilingual.skv
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

MAGIC = b"SKV1"
HISS = {"s", "ʃ", "ts", "tsʰ", "tʃ"}
F32, I8, F16, I8_COL = 0, 1, 2, 3
CFG = [
    "sample_rate", "hop", "synth_fft", "synth_hop", "noise_fft", "noise_hop", "cep_causal", "cep_anti", "noise_cep", "harmonic_limit",
    "f0_min", "f0_max", "adaptive_lifter", "noise_cap_db", "sharpen", "sharpen_from", "sharpen_to", "noise_scale", "open_limit",
    "consonant_limit", "jitter", "shimmer", "breath_depth", "breath_kappa", "comma_min_frames", "comma_id",
    "phase_noise", "phase_noise_start", "phase_noise_full",
]


def norm_before_gelu(path):
    """The duration predictor is conv, gelu, norm in some exports and conv, norm, gelu in others."""
    order = [n.op_type for n in onnx.load(str(path)).graph.node if n.name.startswith("/duration/") and n.op_type in ("Erf", "Sigmoid", "LayerNormalization")]
    return order[0] == "LayerNormalization"


def gelu_blocks(path):
    """True when the convolution blocks use GELU (Sakhiya 2 Lite Bilingual); the older small voices use SiLU."""
    nodes = [n for n in onnx.load(str(path)).graph.node if n.name.startswith("/encoder/blocks.0/")]
    return any(n.name.startswith("/encoder/blocks.0/pw1/") for n in nodes) and any(n.op_type == "Erf" for n in nodes)


def has_voiced_f(path):
    """True when the decoder ONNX graph exports a voiced_f output for split-band voicing gating."""
    return any(o.name == "voiced_f" for o in onnx.load(str(path)).graph.output)


def attack_and_glide(path):
    """What newer decoders do to a voiced sound: how much softer its first 5 frames are, and the 5 weights that smooth the pitch.

    The attack is the only plain negative numbers the decoder adds to anything. -> {} for voices without them
    """
    g = onnx.load(str(path)).graph
    constant = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant" and n.attribute[0].name == "value"}
    init = {i.name: i for i in g.initializer}
    added = [constant[i] for n in g.node if n.op_type == "Add" for i in n.input if i in constant]
    attack = [float(a.reshape(-1)[0]) for a in added if a.dtype.kind == "f" and a.size == 1 and a.reshape(-1)[0] < 0]
    glide = [init[n.input[1]] for n in g.node if n.op_type == "Conv" and n.input[1] in init and list(init[n.input[1]].dims) == [1, 1, 5]]
    out = {"attack": np.float32(attack), "glide": numpy_helper.to_array(glide[0]).astype(np.float32).reshape(-1) if glide else np.zeros(0, np.float32)}
    return {k: v for k, v in out.items() if v.size == 5}


def read_graph(path):
    """-> {layer name: ('f32', array) | ('i8', int8 array, scale per row, zero point per row)} and conv dilations."""
    g = onnx.load(str(path)).graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    made = {o: n for n in g.node for o in n.output}

    def resolve(name):
        if name in init:
            a = init[name]
            return ("f32", a.astype(np.float32)) if a.dtype.kind == "f" else ("raw", a)
        n = made.get(name)
        if n is None:
            return None
        if n.op_type == "DequantizeLinear":
            q, s, z = (init[i] for i in n.input)
            return ("i8", q, s.astype(np.float32).reshape(-1), z.astype(np.float32).reshape(-1))
        if n.op_type == "Cast" and n.input[0] in init:
            return ("f16" if init[n.input[0]].dtype == np.float16 else "raw", init[n.input[0]])
        if n.op_type == "Mul":
            a, b = resolve(n.input[0]), resolve(n.input[1])
            if a and b and a[0] == "raw" and a[1].dtype == np.int8:
                s = b[1].astype(np.float32)
                if a[1].ndim == 2 and s.shape == (1, a[1].shape[1]):
                    return ("i8col", a[1], s.reshape(-1))
                assert s.size == a[1].shape[0], s.shape
                return ("i8", a[1], s.reshape(-1), np.zeros(s.size, np.float32))
        if n.op_type in ("Unsqueeze", "Gather", "Identity") and n.input[0] in init | made:
            r = resolve(n.input[0])
            return r
        return None

    out, dil = {}, {}
    for n in g.node:
        base = "model." + n.name.strip("/").replace("/", ".")
        if n.op_type == "MatMul":
            w = resolve(n.input[1])
            if w and w[0] != "raw":
                out[base[: -len(".MatMul")] + ".weight"] = w
        elif n.op_type == "Conv":
            dil[base[: -len(".Conv")]] = next(list(a.ints)[0] for a in n.attribute if a.name == "dilations")
    for name in list(init):
        plain = name
        for suf in ("_i8", "_int8", "_fp16", "_scale", "_scale16", "_zp"):
            if plain.endswith(suf):
                plain = plain[: -len(suf)]
        if plain.startswith("model.") and plain not in out:
            w = resolve(plain) or resolve(plain + "_dq")
            if w and w[0] != "raw":
                out[plain] = w
    # the speaker bias is an unnamed constant in some exports
    for n in g.node:
        if n.op_type == "Add" and n.name in ("/Add", "/Add_1", "/Add_3"):
            for i in n.input:
                w = resolve(i)
                if w and w[0] == "f32" and w[1].size == w[1].shape[-1] and w[1].size > 1:
                    out.setdefault("model.voices.weight", w)
    return out, dil


def write_tensor(f, name, dtype, dims, *blobs):
    b = name.encode()
    f.write(struct.pack("<HBB", len(b), dtype, len(dims)) + b + struct.pack(f"<{len(dims)}I", *dims))
    for x in blobs:
        f.write(x.tobytes())


def main(src, dst):
    src = Path(src)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    tensors, dil = {}, {}
    for part, key in (("enc", "enc_file"), ("dec", "dec_file")):
        t, d = read_graph(src / cfg[key])
        for k, v in t.items():
            k = k[len("model."):].replace("vocoder.", "")
            if k != "frame_voices.weight":  # same vector as voices.weight
                tensors[part + "." + k] = v
        dil.update({part + "." + k[len("model."):]: v for k, v in d.items()})
    shapes = attack_and_glide(src / cfg["dec_file"])
    n = len(cfg["symbols"])
    kinds = (cfg.get("sound_kinds") or cfg.get("sound_kind")) if cfg.get("split_band") else None
    table = np.zeros((n, 4), np.float32)  # phone, edge, vowel, sound kind (5: a hiss, which has no pitch and must not be turned up)
    table[cfg["phone_ids"], 0] = 1
    table[cfg["edge_ids"], 1] = 1
    table[cfg["vowel_ids"], 2] = 1
    if kinds:
        table[:, 3] = kinds
    for i, s in enumerate(cfg["symbols"]):
        if s in HISS:
            table[i, 3] = 5
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    gelu = gelu_blocks(src / cfg["enc_file"])
    syms = cfg["symbols"]
    chha_id = float(syms.index("tsʰ")) if "tsʰ" in syms else -1.0
    schwa_id = float(syms.index("ʌ")) if "ʌ" in syms else -1.0
    fc = cfg.get("final_chha")
    final_chha = float(fc) if isinstance(fc, (int, float)) and not isinstance(fc, bool) else 0.86
    with open(dst, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(tensors) + len(CFG) + 10 + gelu + len(shapes) + len(dil)))
        for k in CFG:
            write_tensor(f, "cfg." + k, F32, (1,), np.float32([cfg.get(k, 0.0)]))
        write_tensor(f, "cfg.final_chha", F32, (1,), np.float32([final_chha]))
        write_tensor(f, "cfg.chha_id", F32, (1,), np.float32([chha_id]))
        write_tensor(f, "cfg.schwa_id", F32, (1,), np.float32([schwa_id]))
        write_tensor(f, "cfg.lifter_slope_k", F32, (1,), np.float32([float(cfg.get("lifter_slope_k") or 4.0)]))
        write_tensor(f, "cfg.clear_speech", F32, (1,), np.float32([0.0 if cfg.get("clear_speech") is False else 1.0]))
        write_tensor(f, "cfg.split_band", F32, (1,), np.float32([1.0 if kinds else 0.0]))
        write_tensor(f, "cfg.has_voiced_f", F32, (1,), np.float32([1.0 if has_voiced_f(src / cfg["dec_file"]) else 0.0]))
        if gelu:  # only said when true, so that the files of the other voices stay as they were
            write_tensor(f, "cfg.convnext_gelu", F32, (1,), np.float32([1.0]))
        write_tensor(f, "cfg.fold", F32, (1,), np.float32([bool(cfg.get("min_phase_folded"))]))
        write_tensor(f, "cfg.dur_norm_first", F32, (1,), np.float32([norm_before_gelu(src / cfg["enc_file"])]))
        for k, v in shapes.items():
            write_tensor(f, "cfg." + k, F32, v.shape, v)
        write_tensor(f, "cfg.table", F32, table.shape, table)
        for k, v in dil.items():
            write_tensor(f, k + ".dilation", F32, (1,), np.float32([v]))
        for k, w in tensors.items():
            if w[0] == "i8":
                rows = w[1].shape[0]
                s = np.broadcast_to(w[2], (rows,)).astype("<f4")
                z = np.broadcast_to(w[3], (rows,)).astype("<f4")
                write_tensor(f, k, I8, w[1].shape, s, z, w[1])
            elif w[0] == "i8col":
                write_tensor(f, k, I8_COL, w[1].shape, w[2].astype("<f4"), w[1])
            elif w[0] == "f16":
                write_tensor(f, k, F16, w[1].shape, w[1].astype("<f2"))
            else:
                write_tensor(f, k, F32, w[1].shape, w[1].astype("<f4"))
    size = Path(dst).stat().st_size
    print(f"{dst}: {len(tensors)} weights, {size / 1e6:.2f} MB")
    return tensors


if __name__ == "__main__":
    main(*sys.argv[1:3])

# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Package an HF Whisper checkpoint as a FastFlowLM NPU2 Whisper model folder.

    model.q4nx             safetensors: every Linear weight of the encoder and decoder layers,
                           plus lm_head, as q41 blocks (32 rows x 128 cols, 2560 B, int8 blob
                           [n_blocks, 2560]); every other tensor bf16 under its HF name
    config.json            the HF config.json, plus "flm_version" when --flm-version is given
    tokenizer.json         copied from the HF folder
    tokenizer_config.json  the HF file plus the integer eos_token_id / bos_token_id FastFlowLM
                           needs, read from generation_config.json

    python package_whisper.py --hf DIR --out DIR [--quant minmax|refined] [--tables bf16|q41]
                              [--flm-version X.Y.Z]

--quant minmax   ggml Q4_1: min/max per 32 weights, codes from the fp32 scale, scale and min
                 stored as fp16 then bf16. The recipe of the shipped Whisper-V3-Turbo-NPU2.
--quant refined  q41_npu.quantize_q41: bf16 scale/min chosen first, then least-squares refit.
--tables bf16    embed_tokens and both embed_positions as plain bf16 of the HF weights.
--tables q41     those three tables rounded through minmax Q4_1 first, as in the shipped turbo
                 package (only useful to rebuild that package bit for bit).

lm_head is always quantized from the packaged embed_tokens table. embed_tokens and lm_head are
zero-padded to a whole row block; the encoder positions are zero-padded to the encoder's row
tile. Every model dimension is read from config.json.
"""
import argparse
import glob
import json
import os
import re
import shutil
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from q4nx.model_converter import __Q4NX_Converter as Q4NXConverter
from q4nx.q41_npu import quantize_q41
from q4nx.utils import round_up_to_multiple

GROUP = 32
BLOCK = SimpleNamespace(row_block_size=32, col_block_size=128, parallel_size=16,
                        keep_block_in_2D=False)
ENCODER_ROW_TILE = 256
LINEAR = re.compile(r"model\.(encoder|decoder)\.layers\.\d+\.((self_attn|encoder_attn)\.)?"
                    r"(q_proj|k_proj|v_proj|out_proj|fc1|fc2)\.weight")
CONV = ("model.encoder.conv1.weight", "model.encoder.conv2.weight")
EMBED_TOKENS = "model.decoder.embed_tokens.weight"
DECODER_POSITIONS = "model.decoder.embed_positions.weight"
ENCODER_POSITIONS = "model.encoder.embed_positions.weight"
TIED_OUTPUT = "proj_out.weight"
HF_FILES = ("tokenizer.json",)


def quantize_minmax(w: torch.Tensor):
    x = w.float().reshape(w.shape[0], -1, GROUP)
    lo = x.amin(-1)
    hi = x.amax(-1)
    d = (hi - lo) / 15.0
    inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = ((x - lo[..., None]) * inv[..., None] + 0.5).to(torch.int8).clamp(max=15)
    d16 = d.half().float()
    m16 = lo.half().float()
    return d16, m16, q.reshape(w.shape).to(torch.uint8)


QUANTIZERS = {"minmax": quantize_minmax, "refined": quantize_q41}


def dequantize(d, m, q):
    rows, cols = q.shape
    x = q.float().reshape(rows, -1, GROUP) * d[..., None] + m[..., None]
    return x.reshape(rows, cols)


def pack(d, m, q):
    return Q4NXConverter._pack_q4nx(BLOCK, d, m, q)


def pad_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    pad = torch.zeros((rows - t.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype)
    return torch.cat([t, pad]).contiguous()


def load_hf(hf_dir):
    files = sorted(glob.glob(os.path.join(hf_dir, "model*.safetensors")))
    if not files:
        raise SystemExit(f"no model*.safetensors in {hf_dir}")
    state = {}
    for path in files:
        with safe_open(path, "pt") as f:
            for name in f.keys():
                state[name] = f.get_tensor(name)
    return state


def check_shapes(cfg, state):
    d_model = cfg["d_model"]
    expect = {
        EMBED_TOKENS: (cfg["vocab_size"], d_model),
        DECODER_POSITIONS: (cfg["max_target_positions"], d_model),
        ENCODER_POSITIONS: (cfg["max_source_positions"], d_model),
        CONV[0]: (d_model, cfg["num_mel_bins"], 3),
    }
    for name, shape in expect.items():
        if tuple(state[name].shape) != shape:
            raise SystemExit(f"{name}: shape {tuple(state[name].shape)}, config says {shape}")
    for side in ("encoder", "decoder"):
        layers = {int(n.split(".")[3]) for n in state if n.startswith(f"model.{side}.layers.")}
        if layers != set(range(cfg[f"{side}_layers"])):
            raise SystemExit(f"{side}: layers {sorted(layers)} != {side}_layers {cfg[f'{side}_layers']}")


def table_to_bf16(w, tables):
    if tables == "q41":
        w = dequantize(*quantize_minmax(w))
    return w.float().to(torch.bfloat16)


def build_tensors(cfg, state, quant, tables):
    quantize = QUANTIZERS[quant]
    vocab_rows = round_up_to_multiple(cfg["vocab_size"], BLOCK.row_block_size)
    encoder_rows = round_up_to_multiple(cfg["max_source_positions"], ENCODER_ROW_TILE)
    rows_of = {EMBED_TOKENS: vocab_rows, ENCODER_POSITIONS: encoder_rows,
               DECODER_POSITIONS: cfg["max_target_positions"]}

    if TIED_OUTPUT in state:
        if not torch.equal(state.pop(TIED_OUTPUT), state[EMBED_TOKENS]):
            raise SystemExit(f"{TIED_OUTPUT} is not tied to {EMBED_TOKENS}")

    out = {}
    for name, w in state.items():
        if name in rows_of:
            out[name] = pad_rows(table_to_bf16(w, tables), rows_of[name])
        elif LINEAR.fullmatch(name):
            rows, cols = w.shape
            if rows % BLOCK.row_block_size or cols % BLOCK.col_block_size:
                raise SystemExit(f"{name}: {tuple(w.shape)} is not whole 32x128 blocks")
            out[name] = pack(*quantize(w))
        elif w.dim() >= 2 and name not in CONV:
            raise SystemExit(f"{name}: unexpected {w.dim()}-D tensor, no rule for it")
        else:
            out[name] = w.float().to(torch.bfloat16).contiguous()

    out["lm_head.weight"] = pack(*quantize(out[EMBED_TOKENS].float()))
    return out


def write_config(hf_dir, out_dir, flm_version):
    cfg = json.load(open(os.path.join(hf_dir, "config.json")))
    if flm_version:
        cfg["flm_version"] = flm_version
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def write_tokenizer_config(hf_dir, out_dir):
    gen = json.load(open(os.path.join(hf_dir, "generation_config.json")))
    eos = gen["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    tok = json.load(open(os.path.join(hf_dir, "tokenizer_config.json")))
    tok["eos_token_id"] = eos
    tok["bos_token_id"] = gen["bos_token_id"]
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w") as f:
        json.dump(tok, f, indent=2, ensure_ascii=False)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hf", required=True, help="HF Whisper folder (config.json, model*.safetensors)")
    ap.add_argument("--out", required=True, help="package folder to write")
    ap.add_argument("--quant", choices=sorted(QUANTIZERS), default="minmax")
    ap.add_argument("--tables", choices=("bf16", "q41"), default="bf16")
    ap.add_argument("--flm-version", default=None, help='written to config.json as "flm_version"')
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.hf, "config.json")))
    state = load_hf(args.hf)
    check_shapes(cfg, state)
    tensors = build_tensors(cfg, state, args.quant, args.tables)

    os.makedirs(args.out, exist_ok=True)
    save_file(tensors, os.path.join(args.out, "model.q4nx"))
    n_q = sum(t.dtype == torch.int8 for t in tensors.values())
    print(f"[INFO] model.q4nx: {len(tensors)} tensors, {n_q} q41 ({args.quant}), tables {args.tables}")

    write_config(args.hf, args.out, args.flm_version)
    if not args.flm_version:
        print("[WARN] config.json has no flm_version")
    write_tokenizer_config(args.hf, args.out)
    for fn in HF_FILES:
        shutil.copyfile(os.path.join(args.hf, fn), os.path.join(args.out, fn))
    print(f"[INFO] config.json, tokenizer.json, tokenizer_config.json <- {args.hf}")


if __name__ == "__main__":
    main()

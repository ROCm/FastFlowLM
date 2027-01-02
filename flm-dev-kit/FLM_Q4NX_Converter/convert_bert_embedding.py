#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Convert a HuggingFace BERT embedding checkpoint (384d or 768d) to an FLM bert_fused package.

Produces:
  - model.q4nx        (safetensors: embeddings.word, embeddings.position, embeddings.token_type, bert_fused.weights)
  - config.json       (HF config + pooling_mode, normalize_embeddings, flm_version)
  - tokenizer.json & tokenizer_config.json (copied from the HF directory)

Supported checkpoints include:
  - BAAI/bge-small-en-v1.5           (384d, 12L, cls)
  - sentence-transformers/all-MiniLM-L6-v2 (384d, 6L, mean)
  - BAAI/bge-base-en-v1.5            (768d, 12L, cls)
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np

FLM_VERSION = "1.0.18"
F32 = np.float32
PACKET = 4096
GROUPS = 4


def bf16_bits(v: np.ndarray) -> np.ndarray:
    u = np.asarray(v, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def quantize_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[N, K] fp32 -> int8 codes and bf16-exact row scales; sum(|codes|) < 2^15 per row."""
    w = np.asarray(w, F32)
    top = np.abs(w).max(1)
    scale = np.where(top > 0, top / 127.0, 1.0).astype(F32)
    bits = bf16_bits(scale).astype(np.uint32)
    bits += ((bits << 16).view(F32) < scale)
    while True:
        scale = (bits << 16).view(F32)
        codes = np.rint(w / scale[:, None])
        over = np.abs(codes).sum(1) >= (1 << 15)
        if not over.any():
            assert np.abs(codes).max() <= 127
            return codes.astype(np.int8), scale
        bits[over] += 1


def parameter_packet_narrow(weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Width-384 LayerNorm packet: gamma bf16 hi/lo at bytes 0 and 768, beta fp32 at 2048."""
    g = np.asarray(weight, F32)
    gh = bf16_bits(g)
    gl = bf16_bits(g - (gh.astype(np.uint32) << 16).view(F32))
    p = np.zeros(PACKET // 4, F32)
    p[512 : 512 + len(g)] = bias
    u = p.view(np.uint16)
    u[: len(g)] = gh
    u[len(g) : 2 * len(g)] = gl
    return p.view(np.uint8)


def parameter_pair_wide(weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Width-768 LayerNorm pair: gamma bf16 hi/lo in element 0, beta fp32 in element 1."""
    g = np.asarray(weight, F32)
    gh = bf16_bits(g)
    gl = bf16_bits(g - (gh.astype(np.uint32) << 16).view(F32))
    pair = np.zeros((2, PACKET), np.uint8)
    pair[0].view(np.uint16)[: 2 * len(g)] = np.concatenate([gh, gl])
    pair[1].view(F32)[: len(g)] = bias
    return pair


def weight_packets(codes: np.ndarray, scale: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Pack [D, D] int8 weights + bf16 scales + fp32 biases into 8-channel packets."""
    d = codes.shape[1]
    assert codes.shape == (d, d) and d in (384, 768)
    blocks = (
        codes.reshape(d // 8, 8, d // 8, 8)
        .transpose(0, 2, 3, 1)
        .reshape(d // 8, d * 8)
        .view(np.uint8)
    )
    wide = d > 384
    out = np.zeros((d // 8, 2 if wide else 1, PACKET), np.uint8)
    out[:, 0, : min(d * 8, PACKET)] = blocks[:, :PACKET]
    if wide:
        out[:, -1, : d * 8 - PACKET] = blocks[:, PACKET:]
    out[:, -1, 3072:3328] = (
        np.tile(np.asarray(bias, F32).reshape(d // 8, 1, 8), (1, 8, 1))
        .reshape(d // 8, 64)
        .view(np.uint8)
    )
    out[:, -1, 3328:3456] = (
        np.tile(bf16_bits(scale).reshape(d // 8, 1, 8), (1, 8, 1))
        .reshape(d // 8, 64)
        .view(np.uint8)
    )
    return out


def _read_safetensors(path: Path) -> dict[str, np.ndarray]:
    dtype_map = {
        "F32": np.float32,
        "F16": np.float16,
        "BF16": np.uint16,
        "I64": np.int64,
        "I32": np.int32,
        "I8": np.int8,
        "U8": np.uint8,
    }
    raw = path.read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    base = 8 + hlen
    out: dict[str, np.ndarray] = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        dt_name = meta["dtype"]
        start, end = meta["data_offsets"]
        arr = np.frombuffer(raw, dtype=dtype_map[dt_name], offset=base + start, count=(end - start) // np.dtype(dtype_map[dt_name]).itemsize)
        arr = arr.reshape(meta["shape"])
        if dt_name == "BF16":
            out[k] = (arr.astype(np.uint32) << 16).view(np.float32)
        else:
            out[k] = arr.astype(F32)
    return out


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str]) -> None:
    dtype_str = {np.dtype(np.float32): "F32", np.dtype(np.uint8): "U8", np.dtype(np.int8): "I8"}
    header: dict[str, object] = {"__metadata__": metadata}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        b = arr.tobytes()
        header[name] = {
            "dtype": dtype_str[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(b)],
        }
        chunks.append(b)
        offset += len(b)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def load_hf_tensors(hf_dir: Path) -> dict[str, np.ndarray]:
    st_path = hf_dir / "model.safetensors"
    if st_path.is_file():
        return _read_safetensors(st_path)
    bin_path = hf_dir / "pytorch_model.bin"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Neither model.safetensors nor pytorch_model.bin found in {hf_dir}")
    import torch
    sd = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    return {k: v.float().numpy() for k, v in sd.items()}


def pick(tensors: dict[str, np.ndarray], *candidates: str) -> np.ndarray:
    for c in candidates:
        if c in tensors:
            return tensors[c]
        if f"bert.{c}" in tensors:
            return tensors[f"bert.{c}"]
    raise KeyError(f"None of {candidates} found in checkpoint")


def detect_pooling(hf_dir: Path, override: str | None) -> str:
    if override:
        return override
    pool_cfg = hf_dir / "1_Pooling" / "config.json"
    if pool_cfg.is_file():
        pc = json.loads(pool_cfg.read_text(encoding="utf-8"))
        if pc.get("pooling_mode_cls_token", False):
            return "cls"
        if pc.get("pooling_mode_mean_tokens", False):
            return "mean"
    return "cls"


def build_weight_stream(tensors: dict[str, np.ndarray], d: int, layers: int) -> np.ndarray:
    wide = d == 768
    pad = np.zeros(PACKET, np.uint8)

    def pack_norm(w: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
        if wide:
            return [parameter_pair_wide(w, b)]
        return [parameter_packet_narrow(w, b), pad]

    parts: list[np.ndarray] = []
    parts += pack_norm(
        pick(tensors, "embeddings.LayerNorm.weight", "embeddings.LayerNorm.gamma"),
        pick(tensors, "embeddings.LayerNorm.bias", "embeddings.LayerNorm.beta"),
    )
    for i in range(layers):
        p = f"encoder.layer.{i}."
        q_w, q_b = pick(tensors, f"{p}attention.self.query.weight"), pick(tensors, f"{p}attention.self.query.bias")
        k_w, k_b = pick(tensors, f"{p}attention.self.key.weight"), pick(tensors, f"{p}attention.self.key.bias")
        v_w, v_b = pick(tensors, f"{p}attention.self.value.weight"), pick(tensors, f"{p}attention.self.value.bias")
        o_w, o_b = pick(tensors, f"{p}attention.output.dense.weight"), pick(tensors, f"{p}attention.output.dense.bias")
        n1_w = pick(tensors, f"{p}attention.output.LayerNorm.weight", f"{p}attention.output.LayerNorm.gamma")
        n1_b = pick(tensors, f"{p}attention.output.LayerNorm.bias", f"{p}attention.output.LayerNorm.beta")
        up_w, up_b = pick(tensors, f"{p}intermediate.dense.weight"), pick(tensors, f"{p}intermediate.dense.bias")
        dn_w, dn_b = pick(tensors, f"{p}output.dense.weight"), pick(tensors, f"{p}output.dense.bias")
        n2_w = pick(tensors, f"{p}output.LayerNorm.weight", f"{p}output.LayerNorm.gamma")
        n2_b = pick(tensors, f"{p}output.LayerNorm.bias", f"{p}output.LayerNorm.beta")

        assert up_w.shape == (4 * d, d) and dn_w.shape == (d, 4 * d)

        for w, b in ((k_w, k_b), (v_w, v_b), (q_w, q_b), (o_w, o_b)):
            codes, scale = quantize_rows(w)
            parts.append(weight_packets(codes, scale, b))
        parts += pack_norm(n1_w, n1_b)
        for g in range(GROUPS):
            sl = slice(g * d, (g + 1) * d)
            uc, us = quantize_rows(up_w[sl])
            parts.append(weight_packets(uc, us, up_b[sl]))
            dc, ds = quantize_rows(dn_w[:, sl])
            parts.append(weight_packets(dc, ds, dn_b if g == 0 else np.zeros(d, F32)))
        parts += pack_norm(n2_w, n2_b)

    return np.concatenate([arr.reshape(-1) for arr in parts])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hf_dir", type=Path, help="Path to HuggingFace BERT checkpoint directory")
    ap.add_argument("out_dir", type=Path, help="Destination FLM model directory")
    ap.add_argument("--pooling", choices=["cls", "mean"], default=None, help="Override pooling mode")
    args = ap.parse_args()

    for req_file in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (args.hf_dir / req_file).is_file():
            raise SystemExit(f"Missing required file {req_file} in {args.hf_dir}")

    cfg = json.loads((args.hf_dir / "config.json").read_text(encoding="utf-8"))
    model_type = cfg.get("model_type", "")
    if model_type != "bert":
        raise SystemExit(f"Unsupported model_type={model_type!r} (expected 'bert')")
    hidden_act = cfg.get("hidden_act", "gelu")
    if hidden_act != "gelu":
        raise SystemExit(f"Unsupported hidden_act={hidden_act!r} (expected 'gelu')")
    max_pos = int(cfg.get("max_position_embeddings", 512))
    if max_pos != 512:
        raise SystemExit(f"Unsupported max_position_embeddings={max_pos} (expected 512)")
    ln_eps = float(cfg.get("layer_norm_eps", 1e-12))
    if not (1e-13 <= ln_eps <= 1e-5):
        raise SystemExit(f"Unsupported layer_norm_eps={ln_eps} (expected BERT ~1e-12..1e-5)")
    d = int(cfg["hidden_size"])
    layers = int(cfg["num_hidden_layers"])
    heads = int(cfg["num_attention_heads"])
    if d not in (384, 768) or heads != 12:
        raise SystemExit(f"Unsupported BERT geometry: hidden_size={d}, num_attention_heads={heads} (expected 384/768, 12 heads)")

    tensors = load_hf_tensors(args.hf_dir)
    word = pick(tensors, "embeddings.word_embeddings.weight").astype(F32)
    pos = pick(tensors, "embeddings.position_embeddings.weight").astype(F32)
    tok_type = pick(tensors, "embeddings.token_type_embeddings.weight")[0].astype(F32)
    weights_u8 = build_weight_stream(tensors, d, layers)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_safetensors(
        args.out_dir / "model.q4nx",
        {
            "embeddings.word": np.ascontiguousarray(word),
            "embeddings.position": np.ascontiguousarray(pos),
            "embeddings.token_type": np.ascontiguousarray(tok_type),
            "bert_fused.weights": np.ascontiguousarray(weights_u8),
        },
        metadata={"format": "bert_fused_int8", "hidden_size": str(d), "num_hidden_layers": str(layers)},
    )

    cfg["pooling_mode"] = detect_pooling(args.hf_dir, args.pooling)
    cfg["normalize_embeddings"] = True
    cfg["flm_version"] = FLM_VERSION
    cfg["flm_format"] = "bert_fused_int8"
    sb_cfg = args.hf_dir / "sentence_bert_config.json"
    if sb_cfg.is_file():
        sb = json.loads(sb_cfg.read_text(encoding="utf-8"))
        if isinstance(sb.get("max_seq_length"), int) and sb["max_seq_length"] > 0:
            cfg["max_seq_length"] = min(max_pos, sb["max_seq_length"])
    cfg.setdefault("cls_token_id", 101)
    cfg.setdefault("sep_token_id", 102)
    cfg.setdefault("pad_token_id", 0)
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    for fname in ("tokenizer_config.json", "vocab.txt", "special_tokens_map.json"):
        src = args.hf_dir / fname
        if src.is_file():
            shutil.copy2(src, args.out_dir / fname)

    tok_src = args.hf_dir / "tokenizer.json"
    # Strip fixed-length padding/truncation baked into some HF checkpoints (e.g. all-MiniLM-L6-v2)
    # so FLM enforces max_position_embeddings and packs unpadded tokens cleanly.
    tok_cfg = json.loads(tok_src.read_text(encoding="utf-8"))
    tok_cfg["padding"] = None
    tok_cfg["truncation"] = None
    (args.out_dir / "tokenizer.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")

    print(
        f"[INFO] Converted {args.hf_dir.name} (d={d}, L={layers}, pooling={cfg['pooling_mode']}) -> {args.out_dir} "
        f"(weight_stream={len(weights_u8) / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()

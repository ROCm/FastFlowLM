#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Extract Qwen4-35B-A3B MTP head (blk.40.* / nextn.*) from a GGUF into a standalone mtp.q4nx."""

import argparse
import gc
import json
import os
import sys

import numpy as np
import torch
from einops import rearrange
from gguf import GGUFReader, GGMLQuantizationType, dequantize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4nx.gguf_tensor import GGUFTensor
from q4nx.models.qwen4_moe import QWEN4_A3B, _StreamingSafetensorsWriter


def _select_multilingual_draft_vocab(tokenizer_path: str, vocab_size: int, target_size: int = 65536) -> np.ndarray:
    """Select `target_size` (multiple of 1024) high-value multilingual token IDs covering:
       - All added/special/EOS/think tokens
       - First 2048 base/raw-byte tokens
       - All Portuguese/Spanish/French/German Latin-accented & math tokens across the full 248K vocab
       - Lowest-ID (highest BPE frequency) Latin/ASCII/code tokens up to `target_size`."""
    with open(tokenizer_path, "r", encoding="utf-8") as f:
        tok = json.load(f)
    vocab = tok["model"]["vocab"]
    added = [int(t["id"]) for t in tok.get("added_tokens", []) if int(t["id"]) < vocab_size]

    # GPT-2 byte-to-unicode inverse map (used by Qwen byte-level BPE)
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}

    def dec(s: str):
        try:
            return bytes([u2b[c] for c in s]).decode("utf-8")
        except Exception:
            return None

    selected = set(added)
    for vid in range(min(2048, vocab_size)):
        selected.add(vid)

    acc_chars = set("áàâãéêíóôõúüçñÁÀÂÃÉÊÍÓÔÕÚÜÇÑ×÷±√→←≤≥≠≈—–•")
    for s, vid in vocab.items():
        if vid >= vocab_size or vid in selected:
            continue
        d = dec(s)
        if d and any(c in acc_chars for c in d):
            if all(ord(ch) <= 0x024F or ch in acc_chars or 0x2000 <= ord(ch) < 0x2300 for ch in d):
                selected.add(int(vid))

    for s, vid in sorted(vocab.items(), key=lambda x: x[1]):
        if len(selected) >= target_size:
            break
        if vid >= vocab_size or vid in selected:
            continue
        d = dec(s)
        if d is not None and all(ord(ch) <= 0x024F or 0x2000 <= ord(ch) < 0x2300 for ch in d):
            selected.add(int(vid))

    # Top up with any lowest remaining IDs if needed
    vid = 0
    while len(selected) < target_size and vid < vocab_size:
        selected.add(vid)
        vid += 1

    ids = np.array(sorted(selected)[:target_size], dtype=np.int32)
    return ids


def extract_mtp(gguf_path: str, out_path: str, mtp_layer_idx: int = 40,
                tokenizer_path: str | None = None, draft_vocab_size: int = 65536):
    print(f"[INFO] Reading GGUF header from {gguf_path}...")
    reader = GGUFReader(gguf_path)

    prefix = f"blk.{mtp_layer_idx}."
    mtp_tensors: dict[str, GGUFTensor] = {}
    lm_head_tensor: GGUFTensor | None = None
    for t in reader.tensors:
        if t.name.startswith(prefix):
            mtp_tensors[t.name] = GGUFTensor(t.name, t.shape, t.data, t.tensor_type)
        elif t.name == "output.weight":
            lm_head_tensor = GGUFTensor(t.name, t.shape, t.data, t.tensor_type)

    if not mtp_tensors:
        raise RuntimeError(f"No MTP tensors found with prefix '{prefix}' in {gguf_path}")

    print(f"[INFO] Found {len(mtp_tensors)} MTP tensors for layer {mtp_layer_idx}")

    # Instantiate minimal QWEN4_A3B helper to reuse exact FLM Q4_K packing
    conv = object.__new__(QWEN4_A3B)
    conv.gguf_reader = reader
    conv.row_block_size = 32
    conv.col_block_size = 256
    conv.parallel_size = 32
    conv.group_size = 32
    conv.keep_block_in_2D = False
    conv.q4nx_tensors = {}
    conv._stream_writer = _StreamingSafetensorsWriter(out_path)

    attn_val_len = 256
    hc_count = 4
    hc_lowrank = 256

    def emit_q4k_2d(new_name: str, gt: GGUFTensor, deinterleave_q_gate: bool = False):
        cols = int(gt.shape[0])
        if gt.tensor_type == GGMLQuantizationType.Q4_K:
            t, u, q = gt.unpack_q4_k(gt.data, cols)
        else:
            w = dequantize(gt.data, gt.tensor_type).reshape(-1, cols)
            t, u, q = QWEN4_A3B._quantize_f32_to_q4k_parts(w)
        if deinterleave_q_gate:
            t = rearrange(t, "(g p h) c -> (p g h) c", p=2, h=attn_val_len).contiguous()
            u = rearrange(u, "(g p h) c -> (p g h) c", p=2, h=attn_val_len).contiguous()
            q = rearrange(q, "(g p h) c -> (p g h) c", p=2, h=attn_val_len).contiguous()
        packed = conv._pack_q4k(t, u, q)
        conv._emit_tensor(new_name, packed)

    def emit_bf16(new_name: str, gt: GGUFTensor, transpose: bool = False):
        w = dequantize(gt.data, gt.tensor_type)
        t = torch.from_numpy(np.array(w, copy=True)).to(torch.bfloat16)
        if transpose:
            t = t.clone().transpose(0, 1).contiguous()
        conv._emit_tensor(new_name, t)

    # 1. MTP fusion & head tensors (host BF16)
    emit_bf16("model.mtp.enorm.weight", mtp_tensors[f"{prefix}nextn.enorm.weight"])
    emit_bf16("model.mtp.hnorm.weight", mtp_tensors[f"{prefix}nextn.hnorm.weight"])
    emit_bf16("model.mtp.eh_proj.weight", mtp_tensors[f"{prefix}nextn.eh_proj.weight"])
    emit_bf16("model.mtp.hc_head.hc_norm.weight", mtp_tensors[f"{prefix}nextn.hc_head_norm.weight"])
    emit_bf16("model.mtp.hc_head.input_mix_weight_down.weight", mtp_tensors[f"{prefix}nextn.hc_head_down.weight"])
    emit_bf16("model.mtp.hc_head.input_mix_weight_up.weight", mtp_tensors[f"{prefix}nextn.hc_head_up.weight"])

    # 2. MTP layer Hyper-Connections (attn & mlp)
    for tag, dst_tag in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
        emit_bf16(f"model.mtp.layer.{dst_tag}.hc_norm.weight", mtp_tensors[f"{prefix}hc_{tag}_norm.weight"])
        emit_bf16(f"model.mtp.layer.{dst_tag}.input_mix_weight_up.weight", mtp_tensors[f"{prefix}hc_{tag}_up.weight"])
        fused_name = f"{prefix}hc_{tag}_down_inject.weight"
        if fused_name in mtp_tensors:
            w = dequantize(mtp_tensors[fused_name].data, mtp_tensors[fused_name].tensor_type)
            wt = torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)
            split_rank = hc_lowrank if wt.shape[0] == hc_lowrank + hc_count else wt.shape[0] - hc_count
            conv._emit_tensor(f"model.mtp.layer.{dst_tag}.input_mix_weight_down.weight", wt[:split_rank].contiguous())
            conv._emit_tensor(f"model.mtp.layer.{dst_tag}.block_inject_weight.weight", wt[split_rank:].contiguous())
        else:
            emit_bf16(f"model.mtp.layer.{dst_tag}.input_mix_weight_down.weight", mtp_tensors[f"{prefix}hc_{tag}_down.weight"])
            emit_bf16(f"model.mtp.layer.{dst_tag}.block_inject_weight.weight", mtp_tensors[f"{prefix}hc_{tag}_inject.weight"])

    # 3. MTP layer Full Attention (exact same Q4_K layout as trunk attn layers -> runs on layer.xclbin!)
    emit_q4k_2d("model.mtp.layer.self_attn.q_proj.weight", mtp_tensors[f"{prefix}attn_q.weight"], deinterleave_q_gate=True)
    emit_q4k_2d("model.mtp.layer.self_attn.k_proj.weight", mtp_tensors[f"{prefix}attn_k.weight"])
    emit_q4k_2d("model.mtp.layer.self_attn.v_proj.weight", mtp_tensors[f"{prefix}attn_v.weight"])
    emit_q4k_2d("model.mtp.layer.self_attn.o_proj.weight", mtp_tensors[f"{prefix}attn_output.weight"])
    emit_bf16("model.mtp.layer.self_attn.q_norm.weight", mtp_tensors[f"{prefix}attn_q_norm.weight"])
    emit_bf16("model.mtp.layer.self_attn.k_norm.weight", mtp_tensors[f"{prefix}attn_k_norm.weight"])

    # Optional QSA indexer weights (for long-context consistency)
    for src_s, dst_s in (
        ("indexer.q_proj.weight", "self_attn.indexer.q_proj.weight"),
        ("indexer.k_proj.weight", "self_attn.indexer.k_proj.weight"),
        ("indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight"),
        ("indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight"),
    ):
        if f"{prefix}{src_s}" in mtp_tensors:
            emit_bf16(f"model.mtp.layer.{dst_s}", mtp_tensors[f"{prefix}{src_s}"])

    # 4. MTP layer MoE (router, shared expert, 256 routed experts in Q4_K)
    emit_bf16("model.mtp.layer.moe_router.weight", mtp_tensors[f"{prefix}ffn_gate_inp.weight"], transpose=True)
    emit_bf16("model.mtp.layer.shared_expert_gate.weight", mtp_tensors[f"{prefix}ffn_gate_inp_shexp.weight"])
    emit_q4k_2d("model.mtp.layer.mlp.share_up_exps_proj.weight", mtp_tensors[f"{prefix}ffn_up_shexp.weight"])
    emit_q4k_2d("model.mtp.layer.mlp.share_gate_exps_proj.weight", mtp_tensors[f"{prefix}ffn_gate_shexp.weight"])
    emit_q4k_2d("model.mtp.layer.mlp.share_down_exps_proj.weight", mtp_tensors[f"{prefix}ffn_down_shexp.weight"])

    print("[INFO] Packing 256 routed MTP experts to FLM Q4_K...")
    conv._emit_q4k_chunked_3d("model.mtp.layer.mlp.up_exps_proj.weight", mtp_tensors[f"{prefix}ffn_up_exps.weight"], chunk_experts=16)
    conv._emit_q4k_chunked_3d("model.mtp.layer.mlp.gate_exps_proj.weight", mtp_tensors[f"{prefix}ffn_gate_exps.weight"], chunk_experts=16)
    conv._emit_q4k_chunked_3d("model.mtp.layer.mlp.down_exps_proj.weight", mtp_tensors[f"{prefix}ffn_down_exps.weight"], chunk_experts=16)

    # 5. Optional multilingual frequency-ordered draft LM head (65,536 rows Q4_K -> ~2.1 ms/draft vs 8.2 ms!)
    has_draft_lm = False
    if tokenizer_path and os.path.exists(tokenizer_path) and lm_head_tensor is not None and draft_vocab_size > 0:
        cols = int(lm_head_tensor.shape[0])
        rows = int(lm_head_tensor.shape[1])
        target_rows = ((min(draft_vocab_size, rows) // 1024) * 1024)
        print(f"[INFO] Building multilingual top-{target_rows} draft LM head from output.weight ({rows}x{cols}, {lm_head_tensor.tensor_type.name})...")
        sel_ids = _select_multilingual_draft_vocab(tokenizer_path, rows, target_rows)
        # Dequantize only selected rows in chunks to keep peak RAM tiny
        row_bytes = lm_head_tensor.data.nbytes // rows
        raw_u8 = lm_head_tensor.data.view(np.uint8).reshape(rows, row_bytes)
        sel_raw = np.ascontiguousarray(raw_u8[sel_ids])
        if lm_head_tensor.tensor_type == GGMLQuantizationType.Q4_K:
            t_s, u_s, q_s = lm_head_tensor.unpack_q4_k(sel_raw, cols)
        else:
            # Chunked dequantize -> Q4_K so peak RAM stays < 1 GB
            t_parts, u_parts, q_parts = [], [], []
            chunk = 8192
            for start in range(0, target_rows, chunk):
                end = min(target_rows, start + chunk)
                w_c = dequantize(sel_raw[start:end], lm_head_tensor.tensor_type).reshape(end - start, cols)
                tc, uc, qc = QWEN4_A3B._quantize_f32_to_q4k_parts(w_c)
                t_parts.append(tc); u_parts.append(uc); q_parts.append(qc)
            t_s = torch.cat(t_parts, dim=0)
            u_s = torch.cat(u_parts, dim=0)
            q_s = torch.cat(q_parts, dim=0)
        packed_draft_lm = conv._pack_q4k(t_s, u_s, q_s)
        conv._emit_tensor("model.mtp.draft_lm_head.weight", packed_draft_lm)
        conv._emit_tensor("model.mtp.draft_vocab_ids", torch.from_numpy(sel_ids))
        has_draft_lm = True
        print(f"[INFO] Emitted multilingual draft_lm_head ({target_rows} rows, {packed_draft_lm.numel() / (1024*1024):.1f} MiB)")

    meta = {
        "rms_norm_already_plus_one": "true",
        "mtp_layer_index": str(mtp_layer_idx),
        "mtp_num_hidden_layers": "1",
        "format": "flm_q4nx_qwen4_mtp_v2" if has_draft_lm else "flm_q4nx_qwen4_mtp_v1",
        "draft_vocab_size": str(draft_vocab_size) if has_draft_lm else "0",
    }
    conv._stream_writer.finalize(metadata=meta)
    gc.collect()
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[DONE] Wrote {out_path} ({size_mb:.1f} MiB, {len(conv._stream_writer._entries)} tensors)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=40)
    ap.add_argument("--tokenizer", default=None, help="Optional tokenizer.json to build multilingual top-K draft LM head")
    ap.add_argument("--draft-vocab", type=int, default=65536, help="Draft LM head subset size (multiple of 1024)")
    args = ap.parse_args()
    extract_mtp(args.gguf, args.out, args.layer, args.tokenizer, args.draft_vocab)

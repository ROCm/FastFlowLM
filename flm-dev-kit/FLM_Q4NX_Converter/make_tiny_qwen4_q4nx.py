#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Self-contained synthetic Qwen4-MoE tiny checkpoint + exact reference parity generator.

Runs with plain `python3` + `numpy` (no `torch`, `safetensors`, or `transformers` required).

Creates a deterministic tiny Qwen4-MoE checkpoint directory (default `/tmp/tiny_qwen4_test/`)
containing:
  - `config.json`           valid Qwen4 `text_config` (3 linear + 1 full QSA layer, PLE at layer 1)
  - `model.q4nx`            safetensors container with the exact tensor names from `configs/qwen4_a3b.json`
  - `reference_logits.json` exact forward-pass outputs (prefill + 2 decode steps, layer-by-layer
                            debug norms, PLE n-gram IDs, QSA selected indices, full logits, and
                            argmax token IDs) computed directly from the `modeling_qwen4_moe.py`
                            equations, plus a cached-vs-uncached self-consistency verification.

Usage:
    python3 make_tiny_qwen4_q4nx.py --out /tmp/tiny_qwen4_test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Pure-NumPy BF16 & Safetensors I/O
# ---------------------------------------------------------------------------

def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 (IEEE round-to-nearest-even) as uint16."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    # Round-to-nearest-even for finite numbers; preserve NaN payload.
    nan_mask = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    bf16 = (rounded >> np.uint32(16)).astype(np.uint16)
    if np.any(nan_mask):
        bf16 = np.where(nan_mask, ((u >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), bf16)
    return bf16


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert uint16 BF16 bit-patterns to float32."""
    u16 = np.ascontiguousarray(u16, dtype=np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def round_bf16(x: np.ndarray) -> np.ndarray:
    """Quantize float32 array to BF16 and return its exact float32 value."""
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def save_safetensors(
    path: str,
    tensors: dict[str, tuple[str, np.ndarray]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a spec-compliant safetensors file without requiring the `safetensors` package.

    Each entry in `tensors` maps `name -> (dtype_str, array)` where `dtype_str` is one of
    `"BF16"`, `"F32"`, `"I8"`, `"U8"`. For `"BF16"`, `array` is float32 and converted to uint16.
    """
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    raw_chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        dtype_str, arr = tensors[name]
        if dtype_str == "BF16":
            buf = np.ascontiguousarray(f32_to_bf16_u16(arr), dtype="<u2").tobytes()
            shape = list(arr.shape)
        elif dtype_str == "F32":
            buf = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            shape = list(arr.shape)
        elif dtype_str == "I8":
            buf = np.ascontiguousarray(arr, dtype=np.int8).tobytes()
            shape = list(arr.shape)
        elif dtype_str == "U8":
            buf = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
            shape = list(arr.shape)
        else:
            raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")

        end = offset + len(buf)
        header[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        raw_chunks.append(buf)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment with spaces (valid JSON, matches safetensors convention).
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in raw_chunks:
            f.write(chunk)


def read_safetensors_header(path: str) -> tuple[dict[str, Any], int]:
    """Read and parse the JSON header from a safetensors file."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        file_size = os.fstat(f.fileno()).st_size
    return header, file_size - 8 - header_len


# ---------------------------------------------------------------------------
# Qwen4-MoE Math Primitives (exact match to modeling_qwen4_moe.py)
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers: list[int] = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def compute_ple_table_geometry(tc: dict[str, Any], ple_layer_index: int = 0) -> dict[str, Any]:
    ngram_size = tc["ngram_size"]
    heads_per_ngram = tc["heads_per_ngram"]
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    base = tc["ngram_vocab_size_base"]
    divisor = tc["make_ngram_vocab_size_divisible_by"]
    head_vocab_sizes = []
    head_offsets = []
    total = 0
    for h in range(ngram_heads):
        global_h = ple_layer_index * ngram_heads + h
        sz = _find_nth_prime_after(base - 1, global_h + 1)
        head_vocab_sizes.append(sz)
        head_offsets.append(total)
        total += sz
    padded = math.ceil(total / divisor) * divisor
    multipliers = _build_layer_multipliers(tc["vocab_size"], ngram_size, ple_layer_index, tc.get("seed", 42))
    return {
        "ngram_heads": ngram_heads,
        "head_dim_per_ngram": tc["ple_embed_dim"] // ngram_heads,
        "head_vocab_sizes": head_vocab_sizes,
        "head_offsets": head_offsets,
        "total_vocab_size": total,
        "padded_vocab_size": padded,
        "layer_multipliers": multipliers,
    }


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x * sigmoid(x)).astype(np.float32)


def softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(np.float32(0.0), x.astype(np.float32)).astype(np.float32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x.astype(np.float32)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def rms_norm_1plus(x: np.ndarray, weight: np.ndarray, group_size: int | None = None, eps: float = 1e-6) -> np.ndarray:
    """Qwen4MoeTextRMSNorm: grouped RMSNorm with (1.0 + weight) scaling."""
    x_f = x.astype(np.float32)
    orig_shape = x_f.shape
    if group_size is not None:
        x_g = x_f.reshape(*orig_shape[:-1], -1, group_size)
        inv_rms = 1.0 / np.sqrt(np.mean(x_g * x_g, axis=-1, keepdims=True) + np.float32(eps))
        normed = (x_g * inv_rms).reshape(orig_shape)
    else:
        inv_rms = 1.0 / np.sqrt(np.mean(x_f * x_f, axis=-1, keepdims=True) + np.float32(eps))
        normed = x_f * inv_rms
    return (normed * (np.float32(1.0) + weight.astype(np.float32))).astype(np.float32)


def rms_norm_gated(
    x: np.ndarray,
    gate: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
    activation: str = "sigmoid",
) -> np.ndarray:
    """Qwen4MoeTextRMSNormGated: plain weight (no +1) times activation(gate)."""
    x_f = x.astype(np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x_f * x_f, axis=-1, keepdims=True) + np.float32(eps))
    normed = x_f * inv_rms * weight.astype(np.float32)
    act_fn = sigmoid if activation == "sigmoid" else silu
    return (normed * act_fn(gate.astype(np.float32))).astype(np.float32)


def l2norm(x: np.ndarray, axis: int = -1, eps: float = 1e-6) -> np.ndarray:
    x_f = x.astype(np.float32)
    return (x_f / np.sqrt(np.sum(x_f * x_f, axis=axis, keepdims=True) + np.float32(eps))).astype(np.float32)


def rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_partial_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply partial RoPE over the leading `rotary_dim = cos.shape[-1]` dims."""
    rotary_dim = cos.shape[-1]
    x_rope = x[..., :rotary_dim]
    x_nope = x[..., rotary_dim:]
    x_rot = x_rope * cos + rotate_half(x_rope) * sin
    return np.concatenate([x_rot, x_nope], axis=-1).astype(np.float32)


def compute_rope_cos_sin(positions: np.ndarray, head_dim: int, partial_rotary_factor: float, rope_theta: float) -> tuple[np.ndarray, np.ndarray]:
    rotary_dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / float(rotary_dim)))
    freqs = positions[:, None].astype(np.float32) * inv_freq[None, :]
    cos = np.cos(freqs).astype(np.float32)
    sin = np.sin(freqs).astype(np.float32)
    return np.concatenate([cos, cos], axis=-1), np.concatenate([sin, sin], axis=-1)


def causal_depthwise_conv1d(
    x: np.ndarray,
    weight: np.ndarray,
    dilation: int,
    state: np.ndarray | None,
    activation: str = "silu",
) -> tuple[np.ndarray, np.ndarray]:
    """Causal depthwise Conv1d matching `causal_conv1d_fn` + cache in `modeling_qwen4_moe.py`.

    Args:
        x:      [seq_len, channels]
        weight: [channels, kernel_size] (index 0 = oldest tap, index K-1 = newest tap)
        dilation: conv dilation (1 for GDN, ngram_size for PLE)
        state:  previous [state_len, channels] where state_len = (K - 1) * dilation, or None
    Returns:
        (out [seq_len, channels], new_state [state_len, channels])
    """
    seq_len, channels = x.shape
    kernel_size = weight.shape[1]
    state_len = (kernel_size - 1) * dilation

    if state is None:
        prefix = np.zeros((state_len, channels), dtype=np.float32)
    else:
        assert state.shape == (state_len, channels)
        prefix = state

    full = np.concatenate([prefix, x.astype(np.float32)], axis=0)  # [state_len + seq_len, channels]
    new_state = full[-state_len:].copy() if state_len > 0 else np.zeros((0, channels), dtype=np.float32)

    out = np.zeros((seq_len, channels), dtype=np.float32)
    for k in range(kernel_size):
        # Tap k reads position (t + k * dilation) inside `full` for t in 0..seq_len-1.
        start = k * dilation
        out += full[start : start + seq_len] * weight[:, k][None, :]

    if activation == "silu":
        out = silu(out)
    elif activation == "sigmoid":
        out = sigmoid(out)
    return out.astype(np.float32), new_state


def compute_ple_ngram_ids(
    input_ids: list[int],
    prev_context: list[int] | None,
    tc: dict[str, Any],
    geom: dict[str, Any],
) -> tuple[np.ndarray, list[int]]:
    """Exact port of `Qwen4MoeTextNGramEmbedding.forward` hashing & EOS-segment reset."""
    ngram_size = tc["ngram_size"]
    heads_per_ngram = tc["heads_per_ngram"]
    eos_id = tc["eos_token_id"]
    ctx_len = ngram_size - 1

    if prev_context is None:
        prev = [eos_id] * ctx_len
    else:
        prev = list(prev_context[-ctx_len:])
        if len(prev) < ctx_len:
            prev = [eos_id] * (ctx_len - len(prev)) + prev

    hist = prev + [int(t) for t in input_ids]
    new_context = hist[-ctx_len:] if ctx_len > 0 else []

    H = len(hist)
    seg_start = [0] * H
    last_eos = -1
    for i in range(H):
        seg_start[i] = last_eos + 1
        if hist[i] == eos_id:
            last_eos = i

    def shifted(pos: int, shift: int) -> int:
        if shift == 0:
            return hist[pos]
        pos_in_seg = pos - seg_start[pos]
        if pos_in_seg >= shift and pos - shift >= 0:
            return hist[pos - shift]
        return eos_id

    L = len(input_ids)
    ngram_heads = geom["ngram_heads"]
    mult = geom["layer_multipliers"]
    head_vs = geom["head_vocab_sizes"]
    head_off = geom["head_offsets"]

    out_ids = np.zeros((L, ngram_heads), dtype=np.int64)
    for t in range(L):
        pos = ctx_len + t
        for ngram in range(2, ngram_size + 1):
            mixed = shifted(pos, 0) * mult[0]
            for p in range(1, ngram):
                mixed ^= shifted(pos, p) * mult[p]
            start_h = (ngram - 2) * heads_per_ngram
            for h in range(heads_per_ngram):
                vs = head_vs[start_h + h]
                out_ids[t, start_h + h] = (mixed % vs) + head_off[start_h + h]

    return out_ids, new_context


def qsa_select_kv_indices(
    group_scores: np.ndarray,
    num_groups: int,
    q_pos: int,
    token_budget: int,
    group_size: int,
) -> list[int]:
    """Causal top-k compressed-block selection matching `select_compression_indices`."""
    query_count = q_pos + 1
    complete_groups = min(num_groups, query_count // group_size)
    group_budget = token_budget // group_size

    if complete_groups <= group_budget:
        chosen_groups = list(range(complete_groups))
    else:
        # Stable descending sort by score, tie-break by smaller group index
        order = sorted(range(complete_groups), key=lambda g: (-float(group_scores[g]), g))
        chosen_groups = sorted(order[:group_budget])

    kv_indices: list[int] = []
    for g in chosen_groups:
        base = g * group_size
        kv_indices.extend(range(base, base + group_size))

    # Append unfinished tail group (include_tail=True)
    tail_start = complete_groups * group_size
    for idx in range(tail_start, query_count):
        kv_indices.append(idx)
    return kv_indices


# ---------------------------------------------------------------------------
# Tiny Qwen4-MoE Config & Deterministic Weight Generation
# ---------------------------------------------------------------------------

def build_tiny_config() -> dict[str, Any]:
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "language_model_only": True,
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 1,
            "dtype": "bfloat16",
            "eos_token_id": 2,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 16,
            "head_dim": 32,
            "heads_per_ngram": 2,
            "hidden_act": "silu",
            "hidden_size": 64,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 16,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 2,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 16,
            "make_ngram_vocab_size_divisible_by": 16,
            "max_position_embeddings": 1024,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": 32,
            "ngram_size": 3,
            "ngram_vocab_size_base": 100,
            "norm_topk_prob": True,
            "num_attention_heads": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "num_hidden_layers": 4,
            "num_key_value_heads": 1,
            "output_gate_type": "sigmoid",
            "pad_token_id": None,
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 32,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "rope_theta": 10000000,
            "seed": 42,
            "shared_expert_intermediate_size": 32,
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": 256,
        },
    }


def generate_tiny_weights(
    cfg: dict[str, Any], seed: int = 12345
) -> tuple[dict[str, tuple[str, np.ndarray]], dict[str, np.ndarray]]:
    """Generate deterministic BF16/F32 weights matching `configs/qwen4_a3b.json` tensor names.

    Returns:
        - `st_tensors`: dict[name -> (dtype_str, array)] ready for `save_safetensors`
        - `f32_weights`: dict[name -> float32 array] holding the exact BF16-rounded values
    """
    tc = cfg["text_config"]
    rng = np.random.default_rng(seed)

    D = tc["hidden_size"]
    HC = tc["hc_count"]
    HC_D = HC * D
    LR = tc["hc_lowrank"]
    DH = tc["head_dim"]
    NH = tc["num_attention_heads"]
    NKV = tc["num_key_value_heads"]
    DQ = NH * DH
    DK = NKV * DH
    DV = NKV * DH

    L_KH = tc["linear_num_key_heads"]
    L_VH = tc["linear_num_value_heads"]
    L_KD = tc["linear_key_head_dim"]
    L_VD = tc["linear_value_head_dim"]
    L_DQ = L_KH * L_KD
    L_DK = L_KH * L_KD
    L_DV = L_VH * L_VD
    L_DQKV = L_DQ + L_DK + L_DV
    L_CONV_K = tc["linear_conv_kernel_dim"]

    N_EXP = tc["num_experts"]
    MOE_I = tc["moe_intermediate_size"]
    SH_I = tc["shared_expert_intermediate_size"]

    IDX_NH = tc["indexer_n_heads"]
    IDX_KVH = tc["indexer_kv_heads"]
    IDX_HD = tc["indexer_head_dim"]

    PLE_D = tc["ple_embed_dim"]
    PLE_K = tc["ple_conv_kernel_size"]
    VOCAB = tc["vocab_size"]

    st_tensors: dict[str, tuple[str, np.ndarray]] = {}
    f32_weights: dict[str, np.ndarray] = {}

    def add_bf16(name: str, arr: np.ndarray) -> None:
        rounded = round_bf16(arr.astype(np.float32))
        st_tensors[name] = ("BF16", rounded)
        f32_weights[name] = rounded

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        st_tensors[name] = ("F32", a)
        f32_weights[name] = a

    def randn(shape: tuple[int, ...], std: float = 0.15) -> np.ndarray:
        return (rng.standard_normal(shape) * std).astype(np.float32)

    # Global embeddings & LM head
    add_bf16("model.embed_tokens.weight", randn((VOCAB, D), 0.25))
    add_bf16("lm_head.weight", randn((VOCAB, D), 0.25))

    # Final Hyper-Connection mixer (replaces model.norm)
    add_bf16("model.hyper_connection_mixer.hc_norm.weight", randn((HC_D,), 0.1))
    add_bf16("model.hyper_connection_mixer.input_mix_weight_down.weight", randn((LR, HC_D), 0.15))
    add_bf16("model.hyper_connection_mixer.input_mix_weight_up.weight", randn((HC_D, LR), 0.15))

    # PLE N-gram table (raw row-wise BF16)
    if tc["ple_layer_ids"]:
        ple_geom = compute_ple_table_geometry(tc, ple_layer_index=0)
        add_bf16(
            "model.ple.ngram_embedding.weight",
            randn((ple_geom["padded_vocab_size"], ple_geom["head_dim_per_ngram"]), 0.25),
        )

    for layer_idx in range(tc["num_hidden_layers"]):
        lp = f"model.layer.{layer_idx}."
        kind = tc["layer_types"][layer_idx]

        # Attention & MLP Hyper-Connections
        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            add_bf16(lp + f"{hc_name}.hc_norm.weight", randn((HC_D,), 0.1))
            add_bf16(lp + f"{hc_name}.input_mix_weight_down.weight", randn((LR, HC_D), 0.15))
            add_bf16(lp + f"{hc_name}.input_mix_weight_up.weight", randn((HC_D, LR), 0.15))
            add_bf16(lp + f"{hc_name}.block_inject_weight.weight", randn((HC, HC_D), 0.15))

        # PLE layer projections (1-indexed ple_layer_ids: [2] -> layer_idx == 1)
        if (layer_idx + 1) in tc["ple_layer_ids"]:
            add_bf16(lp + "ple.key_proj.weight", randn((HC_D, PLE_D), 0.15))
            add_bf16(lp + "ple.value_proj.weight", randn((D, PLE_D), 0.15))
            add_bf16(lp + "ple.norm_key.weight", randn((HC_D,), 0.1))
            add_bf16(lp + "ple.norm_query.weight", randn((HC_D,), 0.1))
            add_bf16(lp + "ple.norm_conv.weight", randn((HC_D,), 0.1))
            # Non-zero conv1d weights so dilated causal conv1d is actively verified.
            add_bf16(lp + "ple.conv1d.weight", randn((HC_D, PLE_K), 0.15))

        if kind == "linear_attention":
            add_bf16(lp + "linear_attn.qkv_proj.weight", randn((L_DQKV, D), 0.15))
            add_bf16(lp + "self_attn.gate_proj.weight", randn((L_DV, D), 0.15))
            # Q4NX stores ssm_alpha_proj / ssm_beta_proj transposed as [D, linear_num_v_heads]
            add_bf16(lp + "linear_attn.ssm_alpha_proj.weight", randn((D, L_VH), 0.15))
            add_bf16(lp + "linear_attn.ssm_beta_proj.weight", randn((D, L_VH), 0.15))
            # Q4NX stores ssm_conv1d transposed as [conv_kernel_size, Linear_DQKV]
            add_bf16(lp + "linear_attn.ssm_conv1d.weight", randn((L_CONV_K, L_DQKV), 0.2))
            # Plain weight (no +1) for Qwen4MoeTextRMSNormGated
            add_bf16(lp + "linear_attn.ssm_norm.weight", (1.0 + randn((L_VD,), 0.1)))
            add_bf16(lp + "linear_attn.ssm_out_proj.weight", randn((D, L_DV), 0.15))
            # ssm_a = -exp(A_log) < 0, ssm_dt.bias > 0 (stored in F32)
            a_vals = -np.exp(rng.uniform(math.log(0.1), math.log(2.0), size=(L_VH,))).astype(np.float32)
            dt_vals = rng.uniform(0.1, 1.0, size=(L_VH,)).astype(np.float32)
            add_f32(lp + "linear_attn.ssm_a", a_vals)
            add_f32(lp + "linear_attn.ssm_dt.bias", dt_vals)
        else:
            # Q4NX stores full-attention q_proj de-interleaved as [all Q heads (DQ) | all Gate heads (DQ)]
            add_bf16(lp + "self_attn.q_proj.weight", randn((2 * DQ, D), 0.15))
            add_bf16(lp + "self_attn.k_proj.weight", randn((DK, D), 0.15))
            add_bf16(lp + "self_attn.v_proj.weight", randn((DV, D), 0.15))
            add_bf16(lp + "self_attn.o_proj.weight", randn((D, DQ), 0.15))
            add_bf16(lp + "self_attn.q_norm.weight", randn((DH,), 0.1))
            add_bf16(lp + "self_attn.k_norm.weight", randn((DH,), 0.1))
            # QSA Indexer
            add_bf16(lp + "self_attn.indexer.q_proj.weight", randn((IDX_NH * IDX_HD, D), 0.2))
            add_bf16(lp + "self_attn.indexer.k_proj.weight", randn((IDX_KVH * IDX_HD, D), 0.2))
            add_bf16(lp + "self_attn.indexer.q_layernorm.weight", randn((IDX_HD,), 0.1))
            add_bf16(lp + "self_attn.indexer.k_layernorm.weight", randn((IDX_HD,), 0.1))

        # Sparse MoE block (router transposed [D, num_experts] per Q4NX convention; experts stacked expert-major)
        add_bf16(lp + "moe_router.weight", randn((D, N_EXP), 0.25))
        add_bf16(lp + "shared_expert_gate.weight", randn((D,), 0.2))
        add_bf16(lp + "mlp.gate_exps_proj.weight", randn((N_EXP * MOE_I, D), 0.15))
        add_bf16(lp + "mlp.up_exps_proj.weight", randn((N_EXP * MOE_I, D), 0.15))
        add_bf16(lp + "mlp.down_exps_proj.weight", randn((N_EXP * D, MOE_I), 0.15))
        add_bf16(lp + "mlp.share_gate_exps_proj.weight", randn((SH_I, D), 0.15))
        add_bf16(lp + "mlp.share_up_exps_proj.weight", randn((SH_I, D), 0.15))
        add_bf16(lp + "mlp.share_down_exps_proj.weight", randn((D, SH_I), 0.15))

    return st_tensors, f32_weights


# ---------------------------------------------------------------------------
# Reference Forward Pass (exact Qwen4MoeForCausalLM equations)
# ---------------------------------------------------------------------------

class Qwen4ReferenceCache:
    """Stateful incremental cache for Qwen4-MoE prefill + autoregressive decode."""

    def __init__(self, tc: dict[str, Any]):
        self.seq_len = 0
        self.gdn_conv_state: dict[int, np.ndarray] = {}
        self.gdn_rec_state: dict[int, np.ndarray] = {}
        self.kv_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        # Indexer stores all past compressed keys + raw tail (k, cos, sin)
        self.idx_compressed_k: dict[int, np.ndarray] = {}
        self.idx_tail_k: dict[int, np.ndarray] = {}
        self.idx_tail_cos: dict[int, np.ndarray] = {}
        self.idx_tail_sin: dict[int, np.ndarray] = {}
        # PLE caches
        self.ple_token_ctx: dict[int, list[int]] = {}
        self.ple_conv_state: dict[int, np.ndarray] = {}


def _l2(x: np.ndarray) -> float:
    return float(np.linalg.norm(x.astype(np.float64)))


def _gated_residual_mix(
    hyper_input: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
    tc: dict[str, Any],
    use_combine: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    D = tc["hidden_size"]
    HC = tc["hc_count"]
    eps = tc["rms_norm_eps"]

    normed = rms_norm_1plus(hyper_input, w[prefix + "hc_norm.weight"], group_size=D, eps=eps)
    down = (normed @ w[prefix + "input_mix_weight_down.weight"].T) / np.float32(HC)
    low = silu(down)
    up = sigmoid(low @ w[prefix + "input_mix_weight_up.weight"].T)

    L = hyper_input.shape[0]
    mixed = np.mean(up.reshape(L, HC, D) * normed.reshape(L, HC, D), axis=1).astype(np.float32)

    if not use_combine:
        return mixed, None

    inject_logits = (normed @ w[prefix + "block_inject_weight.weight"].T) / np.float32(HC)
    inject_weights = (np.float32(2.0) * sigmoid(inject_logits)).astype(np.float32)
    return mixed, inject_weights


def _gated_residual_inject(hyper_input: np.ndarray, block_out: np.ndarray, inject_weights: np.ndarray) -> np.ndarray:
    L, HC = inject_weights.shape
    D = block_out.shape[-1]
    injection = block_out[:, None, :] * inject_weights[:, :, None]
    return (hyper_input + injection.reshape(L, HC * D)).astype(np.float32)


def forward_qwen4(
    input_ids: list[int],
    cfg: dict[str, Any],
    w: dict[str, np.ndarray],
    cache: Qwen4ReferenceCache,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run one forward step (prefill or decode) and return (logits [L, V], debug_info)."""
    tc = cfg["text_config"]
    D = tc["hidden_size"]
    HC = tc["hc_count"]
    DH = tc["head_dim"]
    NH = tc["num_attention_heads"]
    NKV = tc["num_key_value_heads"]
    DQ = NH * DH
    eps = tc["rms_norm_eps"]
    out_gate_act = tc.get("output_gate_type") or tc.get("hidden_act", "silu")

    L = len(input_ids)
    past_len = cache.seq_len
    positions = np.arange(past_len, past_len + L, dtype=np.int64)
    cos, sin = compute_rope_cos_sin(positions, DH, tc["partial_rotary_factor"], tc["rope_theta"])

    # 1. Token embeddings -> tile across hc_count streams
    embeds = w["model.embed_tokens.weight"][np.array(input_ids, dtype=np.int64)].astype(np.float32)  # [L, D]
    hidden = np.tile(embeds, (1, HC)).astype(np.float32)  # [L, HC * D]

    debug: dict[str, Any] = {
        "positions": positions.tolist(),
        "embed_l2": _l2(embeds),
        "layers": [],
    }

    for layer_idx in range(tc["num_hidden_layers"]):
        lp = f"model.layer.{layer_idx}."
        kind = tc["layer_types"][layer_idx]
        layer_dbg: dict[str, Any] = {"layer_idx": layer_idx, "type": kind}

        # --- Optional PLE injection ---
        if (layer_idx + 1) in tc["ple_layer_ids"]:
            ple_idx = tc["ple_layer_ids"].index(layer_idx + 1)
            geom = compute_ple_table_geometry(tc, ple_layer_index=ple_idx)
            ngram_ids, new_ctx = compute_ple_ngram_ids(
                input_ids, cache.ple_token_ctx.get(layer_idx), tc, geom
            )
            cache.ple_token_ctx[layer_idx] = new_ctx

            ngram_table = w["model.ple.ngram_embedding.weight"]  # [padded_vocab, head_dim_per_ngram]
            ple_emb = ngram_table[ngram_ids].reshape(L, tc["ple_embed_dim"]).astype(np.float32)

            k_proj = ple_emb @ w[lp + "ple.key_proj.weight"].T
            key_normed = rms_norm_1plus(k_proj, w[lp + "ple.norm_key.weight"], group_size=D, eps=eps).reshape(L, HC, D)
            value = (ple_emb @ w[lp + "ple.value_proj.weight"].T).astype(np.float32)  # [L, D]
            query_normed = rms_norm_1plus(hidden, w[lp + "ple.norm_query.weight"], group_size=D, eps=eps).reshape(L, HC, D)

            gate = np.sum(key_normed * query_normed, axis=-1, keepdims=True) / np.float32(math.sqrt(D))
            gate = np.sqrt(np.maximum(np.abs(gate), np.float32(1e-6))) * np.sign(gate)
            gated_val = (sigmoid(gate) * value[:, None, :]).reshape(L, HC * D).astype(np.float32)

            gated_val_normed = rms_norm_1plus(gated_val, w[lp + "ple.norm_conv.weight"], group_size=D, eps=eps)
            conv_out, new_ple_conv = causal_depthwise_conv1d(
                gated_val_normed,
                w[lp + "ple.conv1d.weight"],  # [HC*D, ple_conv_kernel_size]
                dilation=tc["ngram_size"],
                state=cache.ple_conv_state.get(layer_idx),
                activation="silu",
            )
            cache.ple_conv_state[layer_idx] = new_ple_conv
            ple_delta = (gated_val + conv_out).astype(np.float32)
            hidden = (hidden + ple_delta).astype(np.float32)

            layer_dbg["ple_ngram_ids"] = ngram_ids.tolist()
            layer_dbg["ple_delta_l2"] = _l2(ple_delta)
            layer_dbg["after_ple_l2"] = _l2(hidden)

        # --- Attention Hyper-Connection pre-mix ---
        mixed_attn, inject_attn = _gated_residual_mix(hidden, w, lp + "attn_hyper_connection.", tc, use_combine=True)
        layer_dbg["attn_mixed_l2"] = _l2(mixed_attn)

        # --- Sequence mixer: Gated DeltaNet or Full QSA Attention ---
        if kind == "linear_attention":
            L_KH = tc["linear_num_key_heads"]
            L_VH = tc["linear_num_value_heads"]
            L_KD = tc["linear_key_head_dim"]
            L_VD = tc["linear_value_head_dim"]
            L_DQ = L_KH * L_KD
            L_DK = L_KH * L_KD
            L_DV = L_VH * L_VD

            mixed_qkv = (mixed_attn @ w[lp + "linear_attn.qkv_proj.weight"].T).astype(np.float32)
            z = (mixed_attn @ w[lp + "self_attn.gate_proj.weight"].T).reshape(L, L_VH, L_VD).astype(np.float32)
            # Q4NX stores ssm_alpha_proj / ssm_beta_proj transposed as [D, L_VH]
            a = (mixed_attn @ w[lp + "linear_attn.ssm_alpha_proj.weight"]).astype(np.float32)
            b = (mixed_attn @ w[lp + "linear_attn.ssm_beta_proj.weight"]).astype(np.float32)

            # Q4NX stores ssm_conv1d as [K, DQKV]; transpose to [DQKV, K] for depthwise conv
            conv_w = w[lp + "linear_attn.ssm_conv1d.weight"].T
            mixed_qkv, new_conv = causal_depthwise_conv1d(
                mixed_qkv, conv_w, dilation=1, state=cache.gdn_conv_state.get(layer_idx), activation="silu"
            )
            cache.gdn_conv_state[layer_idx] = new_conv

            q = mixed_qkv[:, :L_DQ].reshape(L, L_KH, L_KD)
            k = mixed_qkv[:, L_DQ : L_DQ + L_DK].reshape(L, L_KH, L_KD)
            v = mixed_qkv[:, L_DQ + L_DK :].reshape(L, L_VH, L_VD)

            if L_KH != L_VH:
                rep = L_VH // L_KH
                q = np.repeat(q, rep, axis=1)
                k = np.repeat(k, rep, axis=1)

            q = l2norm(q, axis=-1, eps=1e-6) / np.float32(math.sqrt(L_KD))
            k = l2norm(k, axis=-1, eps=1e-6)
            beta = sigmoid(b)
            g = (w[lp + "linear_attn.ssm_a"][None, :] * softplus(a + w[lp + "linear_attn.ssm_dt.bias"][None, :])).astype(
                np.float32
            )

            S = cache.gdn_rec_state.get(layer_idx)
            if S is None:
                S = np.zeros((L_VH, L_KD, L_VD), dtype=np.float32)
            else:
                S = S.copy()

            core_out = np.zeros((L, L_VH, L_VD), dtype=np.float32)
            for t in range(L):
                S = S * np.exp(g[t])[:, None, None]
                kv_mem = np.sum(S * k[t][:, :, None], axis=1)  # [L_VH, L_VD]
                delta = (v[t] - kv_mem) * beta[t][:, None]
                S = S + k[t][:, :, None] * delta[:, None, :]
                core_out[t] = np.sum(S * q[t][:, :, None], axis=1)
            cache.gdn_rec_state[layer_idx] = S

            core_normed = rms_norm_gated(
                core_out.reshape(-1, L_VD),
                z.reshape(-1, L_VD),
                w[lp + "linear_attn.ssm_norm.weight"],
                eps=eps,
                activation=out_gate_act,
            ).reshape(L, L_DV)
            attn_out = (core_normed @ w[lp + "linear_attn.ssm_out_proj.weight"].T).astype(np.float32)
        else:
            # Full QSA Attention
            qg = (mixed_attn @ w[lp + "self_attn.q_proj.weight"].T).astype(np.float32)
            q_raw = qg[:, :DQ].reshape(L, NH, DH)
            gate = qg[:, DQ:]  # [L, DQ]

            k_raw = (mixed_attn @ w[lp + "self_attn.k_proj.weight"].T).reshape(L, NKV, DH).astype(np.float32)
            v_new = (mixed_attn @ w[lp + "self_attn.v_proj.weight"].T).reshape(L, NKV, DH).astype(np.float32)

            q_normed = rms_norm_1plus(q_raw, w[lp + "self_attn.q_norm.weight"], eps=eps)
            k_normed = rms_norm_1plus(k_raw, w[lp + "self_attn.k_norm.weight"], eps=eps)

            q_rot = apply_partial_rope(q_normed, cos[:, None, :], sin[:, None, :])  # [L, NH, DH]
            k_rot = apply_partial_rope(k_normed, cos[:, None, :], sin[:, None, :])  # [L, NKV, DH]

            if layer_idx in cache.kv_cache:
                k_prev, v_prev = cache.kv_cache[layer_idx]
                k_all = np.concatenate([k_prev, k_rot], axis=0)
                v_all = np.concatenate([v_prev, v_new], axis=0)
            else:
                k_all, v_all = k_rot, v_new
            cache.kv_cache[layer_idx] = (k_all, v_all)

            # --- QSA Indexer ---
            IDX_NH = tc["indexer_n_heads"]
            IDX_HD = tc["indexer_head_dim"]
            G_SZ = tc["indexer_compress_ratio"]
            BUDGET = tc["indexer_budget"]

            iq = (mixed_attn @ w[lp + "self_attn.indexer.q_proj.weight"].T).reshape(L, IDX_NH, IDX_HD).astype(np.float32)
            ik = (mixed_attn @ w[lp + "self_attn.indexer.k_proj.weight"].T).reshape(L, IDX_HD).astype(np.float32)
            iq = rms_norm_1plus(iq, w[lp + "self_attn.indexer.q_layernorm.weight"], eps=eps)
            iq = apply_partial_rope(iq, cos[:, None, :], sin[:, None, :])  # [L, IDX_NH, IDX_HD]

            # Combine previous tail with incoming (ik, cos, sin) and form new complete groups
            if layer_idx in cache.idx_tail_k:
                win_k = np.concatenate([cache.idx_tail_k[layer_idx], ik], axis=0)
                win_cos = np.concatenate([cache.idx_tail_cos[layer_idx], cos], axis=0)
                win_sin = np.concatenate([cache.idx_tail_sin[layer_idx], sin], axis=0)
            else:
                win_k, win_cos, win_sin = ik, cos, sin

            n_new_groups = win_k.shape[0] // G_SZ
            tail_start = n_new_groups * G_SZ
            cache.idx_tail_k[layer_idx] = win_k[tail_start:].copy()
            cache.idx_tail_cos[layer_idx] = win_cos[tail_start:].copy()
            cache.idx_tail_sin[layer_idx] = win_sin[tail_start:].copy()

            new_comp_list = []
            for g in range(n_new_groups):
                gk = np.mean(win_k[g * G_SZ : (g + 1) * G_SZ], axis=0)  # [IDX_HD]
                gk = rms_norm_1plus(gk, w[lp + "self_attn.indexer.k_layernorm.weight"], eps=eps)
                gk = apply_partial_rope(gk, win_cos[g * G_SZ], win_sin[g * G_SZ])
                new_comp_list.append(gk)

            prev_comp = cache.idx_compressed_k.get(layer_idx)
            if new_comp_list:
                new_comp = np.stack(new_comp_list, axis=0)  # [n_new_groups, IDX_HD]
                comp_k = np.concatenate([prev_comp, new_comp], axis=0) if prev_comp is not None else new_comp
            else:
                comp_k = prev_comp if prev_comp is not None else np.zeros((0, IDX_HD), dtype=np.float32)
            cache.idx_compressed_k[layer_idx] = comp_k

            num_groups = comp_k.shape[0]
            kv_rep = NH // NKV
            k_exp = np.repeat(k_all, kv_rep, axis=1)  # [kv_len, NH, DH]
            v_exp = np.repeat(v_all, kv_rep, axis=1)  # [kv_len, NH, DH]

            attn_ctx = np.zeros((L, NH, DH), dtype=np.float32)
            selected_per_q: list[list[int]] = []
            scale = np.float32(1.0 / math.sqrt(DH))
            idx_scale = np.float32(1.0 / math.sqrt(IDX_HD))

            for t in range(L):
                q_pos = past_len + t
                if num_groups > 0:
                    # [IDX_NH, num_groups]
                    raw_scores = iq[t] @ comp_k.T
                    group_scores = np.sum(np.maximum(raw_scores, np.float32(0.0)), axis=0) * idx_scale
                else:
                    group_scores = np.zeros((0,), dtype=np.float32)
                sel = qsa_select_kv_indices(group_scores, num_groups, q_pos, BUDGET, G_SZ)
                selected_per_q.append(sel)

                sel_arr = np.array(sel, dtype=np.int64)
                k_sel = k_exp[sel_arr]  # [S, NH, DH]
                v_sel = v_exp[sel_arr]  # [S, NH, DH]
                for h in range(NH):
                    scores = (q_rot[t, h] @ k_sel[:, h, :].T) * scale  # [S]
                    probs = softmax(scores, axis=-1)
                    attn_ctx[t, h] = probs @ v_sel[:, h, :]

            attn_flat = attn_ctx.reshape(L, DQ) * sigmoid(gate)
            attn_out = (attn_flat @ w[lp + "self_attn.o_proj.weight"].T).astype(np.float32)
            layer_dbg["qsa_selected_indices"] = selected_per_q

        hidden = _gated_residual_inject(hidden, attn_out, inject_attn)
        layer_dbg["attn_out_l2"] = _l2(attn_out)
        layer_dbg["after_attn_l2"] = _l2(hidden)

        # --- MLP Hyper-Connection pre-mix ---
        mixed_mlp, inject_mlp = _gated_residual_mix(hidden, w, lp + "mlp_hyper_connection.", tc, use_combine=True)
        layer_dbg["mlp_mixed_l2"] = _l2(mixed_mlp)

        # --- Sparse MoE + Shared Expert ---
        N_EXP = tc["num_experts"]
        TOP_K = tc["num_experts_per_tok"]
        MOE_I = tc["moe_intermediate_size"]

        # Q4NX stores moe_router.weight transposed as [D, N_EXP]
        router_logits = (mixed_mlp @ w[lp + "moe_router.weight"]).astype(np.float32)
        router_probs = softmax(router_logits, axis=-1)

        gate_exps = w[lp + "mlp.gate_exps_proj.weight"].reshape(N_EXP, MOE_I, D)
        up_exps = w[lp + "mlp.up_exps_proj.weight"].reshape(N_EXP, MOE_I, D)
        down_exps = w[lp + "mlp.down_exps_proj.weight"].reshape(N_EXP, D, MOE_I)

        routed_out = np.zeros((L, D), dtype=np.float32)
        top_experts_dbg: list[list[int]] = []
        for t in range(L):
            order = sorted(range(N_EXP), key=lambda e: (-float(router_probs[t, e]), e))[:TOP_K]
            top_experts_dbg.append(order)
            weights_k = np.array([router_probs[t, e] for e in order], dtype=np.float32)
            if tc.get("norm_topk_prob", True):
                weights_k = weights_k / np.sum(weights_k)
            for e, wk in zip(order, weights_k):
                g_e = mixed_mlp[t] @ gate_exps[e].T
                u_e = mixed_mlp[t] @ up_exps[e].T
                h_e = (silu(g_e) * u_e) @ down_exps[e].T
                routed_out[t] += wk * h_e

        sh_gate = mixed_mlp @ w[lp + "mlp.share_gate_exps_proj.weight"].T
        sh_up = mixed_mlp @ w[lp + "mlp.share_up_exps_proj.weight"].T
        sh_out = (silu(sh_gate) * sh_up) @ w[lp + "mlp.share_down_exps_proj.weight"].T
        sh_scale = sigmoid(mixed_mlp @ w[lp + "shared_expert_gate.weight"])[:, None]

        mlp_out = (routed_out + sh_scale * sh_out).astype(np.float32)
        hidden = _gated_residual_inject(hidden, mlp_out, inject_mlp)

        layer_dbg["moe_top_experts"] = top_experts_dbg
        layer_dbg["mlp_out_l2"] = _l2(mlp_out)
        layer_dbg["after_mlp_l2"] = _l2(hidden)
        debug["layers"].append(layer_dbg)

    # Final Hyper-Connection mixer (replaces final RMSNorm)
    final_hidden, _ = _gated_residual_mix(hidden, w, "model.hyper_connection_mixer.", tc, use_combine=False)
    logits = (final_hidden @ w["lm_head.weight"].T).astype(np.float32)

    cache.seq_len += L
    debug["final_hidden_l2"] = _l2(final_hidden)
    return logits, debug


def run_prefill_and_decode_trace(
    prompt_tokens: list[int],
    num_decode_steps: int,
    cfg: dict[str, Any],
    w: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Run prefill + greedy decode with cache, then cross-check against uncached full-seq forward."""
    tc = cfg["text_config"]
    cache = Qwen4ReferenceCache(tc)
    prefill_logits, prefill_dbg = forward_qwen4(prompt_tokens, cfg, w, cache)

    def summarize_logits(vec: np.ndarray) -> dict[str, Any]:
        top5_idx = np.argsort(-vec)[:5].tolist()
        return {
            "argmax_token_id": int(top5_idx[0]),
            "top5_token_ids": [int(i) for i in top5_idx],
            "top5_logits": [float(vec[i]) for i in top5_idx],
            "logits": [float(v) for v in vec.tolist()],
        }

    next_tok = int(np.argmax(prefill_logits[-1]))
    all_cached_logits = [prefill_logits]
    generated = [next_tok]
    decode_steps = []

    for step in range(num_decode_steps):
        step_logits, step_dbg = forward_qwen4([next_tok], cfg, w, cache)
        all_cached_logits.append(step_logits)
        summary = summarize_logits(step_logits[0])
        decode_steps.append(
            {
                "step": step,
                "input_token_id": next_tok,
                "debug": step_dbg,
                **summary,
            }
        )
        next_tok = summary["argmax_token_id"]
        generated.append(next_tok)

    # Self-consistency check: uncached single-pass forward on prompt + decode inputs
    full_input = list(prompt_tokens) + generated[:-1]
    full_cache = Qwen4ReferenceCache(tc)
    full_logits, _ = forward_qwen4(full_input, cfg, w, full_cache)
    cat_cached = np.concatenate(all_cached_logits, axis=0)
    max_abs_diff = float(np.max(np.abs(cat_cached - full_logits)))
    if max_abs_diff > 1e-4:
        raise AssertionError(f"Cached vs uncached mismatch: max_abs_diff={max_abs_diff:.6g}")

    return {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated,
        "cache_vs_full_max_abs_diff": max_abs_diff,
        "prefill": {
            "debug": prefill_dbg,
            "all_positions_logits_l2": [_l2(prefill_logits[t]) for t in range(len(prompt_tokens))],
            "last_token": summarize_logits(prefill_logits[-1]),
        },
        "decode_steps": decode_steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic tiny Qwen4-MoE Q4NX checkpoint and exact reference logits."
    )
    parser.add_argument("--out", default="/tmp/tiny_qwen4_test", help="Output directory (default: /tmp/tiny_qwen4_test)")
    parser.add_argument("--seed", type=int, default=12345, help="Deterministic RNG seed for synthetic weights")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cfg = build_tiny_config()
    st_tensors, f32_weights = generate_tiny_weights(cfg, seed=args.seed)

    # Write config.json
    cfg_path = os.path.join(args.out, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    # Write model.q4nx (safetensors container with exact qwen4_a3b.json tensor names)
    ple_geom = compute_ple_table_geometry(cfg["text_config"], ple_layer_index=0)
    metadata = {
        "format": "q4nx_bf16",
        "arch": "qwen4_moe",
        "norm_convention": "hf_1plus",
        "q_proj_layout": "split_q_gate",
        "ssm_conv1d_layout": "kernel_x_channels",
        "moe_router_layout": "D_x_E",
        "ssm_alpha_beta_layout": "D_x_Hv",
        "ple_ngram_ggml_type": "BF16",
        "ple_ngram_shape": str([ple_geom["padded_vocab_size"], ple_geom["head_dim_per_ngram"]]),
        "seed": str(args.seed),
    }
    q4nx_path = os.path.join(args.out, "model.q4nx")
    save_safetensors(q4nx_path, st_tensors, metadata=metadata)

    # Verify safetensors header & payload byte length
    header, payload_bytes = read_safetensors_header(q4nx_path)
    tensor_entries = {k: v for k, v in header.items() if k != "__metadata__"}
    assert len(tensor_entries) == len(st_tensors), "Tensor count mismatch in saved safetensors"
    max_end = max(v["data_offsets"][1] for v in tensor_entries.values())
    assert max_end == payload_bytes, f"Payload size mismatch: {max_end} != {payload_bytes}"

    # Compute exact reference forward traces
    # Primary trace: 6-token prompt (with eos_token_id=2 at pos 2 to test PLE segment reset) + 2 decode steps
    primary_trace = run_prefill_and_decode_trace(
        prompt_tokens=[10, 20, 2, 35, 47, 59],
        num_decode_steps=2,
        cfg=cfg,
        w=f32_weights,
    )
    # Secondary trace: 13-token prompt + 2 decode steps (complete_groups=3 > group_budget=2 -> exercises QSA top-k pruning)
    qsa_pruning_trace = run_prefill_and_decode_trace(
        prompt_tokens=[5, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61],
        num_decode_steps=2,
        cfg=cfg,
        w=f32_weights,
    )

    ref_doc = {
        "model": "tiny_qwen4_moe",
        "seed": args.seed,
        "tensor_count": len(st_tensors),
        "ple_table_geometry": ple_geom,
        "prefill_and_decode": primary_trace,
        "qsa_pruning_trace": qsa_pruning_trace,
    }
    ref_path = os.path.join(args.out, "reference_logits.json")
    with open(ref_path, "w", encoding="utf-8") as f:
        json.dump(ref_doc, f, indent=2)
        f.write("\n")

    print(f"[PASS] Wrote {cfg_path}")
    print(f"[PASS] Wrote {q4nx_path} ({len(st_tensors)} tensors, {os.path.getsize(q4nx_path)} bytes)")
    print(f"[PASS] Wrote {ref_path}")
    print(
        f"  PLE table: total_vocab={ple_geom['total_vocab_size']}, padded={ple_geom['padded_vocab_size']}, "
        f"head_vocab_sizes={ple_geom['head_vocab_sizes']}, multipliers={ple_geom['layer_multipliers']}"
    )
    print(
        f"  Primary trace (6 prefill + 2 decode): prompt={primary_trace['prompt_tokens']} -> "
        f"generated={primary_trace['generated_tokens']} "
        f"(cache_vs_full max|diff|={primary_trace['cache_vs_full_max_abs_diff']:.2e})"
    )
    print(
        f"  QSA pruning trace (13 prefill + 2 decode): last QSA selected indices="
        f"{qsa_pruning_trace['decode_steps'][-1]['debug']['layers'][3]['qsa_selected_indices'][0]}, "
        f"generated={qsa_pruning_trace['generated_tokens']} "
        f"(cache_vs_full max|diff|={qsa_pruning_trace['cache_vs_full_max_abs_diff']:.2e})"
    )


if __name__ == "__main__":
    main()

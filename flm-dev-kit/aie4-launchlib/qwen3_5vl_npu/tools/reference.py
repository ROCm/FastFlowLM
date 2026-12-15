# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Numpy reference of Qwen3.5-2B / 4B (transformers qwen3_5 @ main 46b887d9), one layer of each kind.

Copied from modeling_qwen3_5.py. Weights are given in HF's layout (W[out][in],
norms as HF stores them: the (1 + w) is applied here). `rnd` rounds to bf16 at
the points where a bf16 run of transformers rounds (module outputs); pass
rnd=None for fp32. check_reference.py runs these against transformers' own
classes.
The size comes from the environment: QWEN35_SIZE=2B (default) or 4B.

Layer kinds: linear_attention (Gated DeltaNet) and full_attention (gated GQA),
both followed by a SwiGLU MLP. Vision: ViT blocks + the patch merger.
"""
import os

import numpy as np

# Model numbers (config.json of Qwen/Qwen3.5-<size>): D, I, Q / KV heads, GDN qk / v heads, merger out.
SIZES = {"2B": (2048, 6144, 8, 2, 16, 16, 2048), "4B": (2560, 9216, 16, 4, 16, 32, 2560)}
SIZE = os.environ.get("QWEN35_SIZE", "2B")
D, I, Q_HEADS, KV_HEADS, LIN_QK_HEADS, LIN_V_HEADS, V_OUT = SIZES[SIZE]
EPS = 1e-6          # rms_norm_eps
VOCAB = 248320
HEAD_DIM = 256
ROPE_DIM = 64       # head_dim * partial_rotary_factor 0.25
THETA = 1e7
MROPE_SECTION = (11, 11, 10)   # interleaved: frequency j uses position (t, h, w)[j % 3]
DK, DV, TAPS = 128, 128, 4
QK_DIM, V_DIM = LIN_QK_HEADS * DK, LIN_V_HEADS * DV   # 2B 2048, 2048; 4B 2048, 4096
CONV_CH = 2 * QK_DIM + V_DIM                           # 2B 6144, 4B 8192
V_HID, V_HEADS, V_HEAD_DIM, V_I = 1024, 16, 64, 4096
PATCH, TPATCH, MERGE, V_THETA, V_POS = 16, 2, 2, 10000.0, 2304


def bf16(x):
    """Round fp32 to bf16 (round to nearest even), returned as fp32."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    out = u.astype(np.uint32).view(np.float32)
    return np.where(np.isnan(x), x, out)


def _r(rnd, x):
    return rnd(x) if rnd else x.astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


def rmsnorm(x, w, rnd, plus_one=True, eps=EPS):
    """Qwen3_5RMSNorm: fp32 norm, times (1 + w), one rounding at the end."""
    x = x.astype(np.float32)
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return _r(rnd, y * ((1.0 + w) if plus_one else w))


def linear(x, w, rnd, b=None):
    y = x.astype(np.float32) @ w.astype(np.float32).T
    if b is not None:
        y = y + b
    return _r(rnd, y)


# ---------------------------------------------------------------- rope tables

def rope_inv_freq():
    return (1.0 / (THETA ** (np.arange(0, ROPE_DIM, 2, dtype=np.float32) / ROPE_DIM))).astype(np.float32)


def rope_rows(pos_thw):
    """Rope rows for positions pos_thw [3][L] (t, h, w; all equal for text).

    Row = [cos F | sin F], F = 32 frequencies; frequency j uses (t, h, w)[j % 3]
    (mrope_interleaved, section 11/11/10 covers j < 32 exactly so). fp32 angle,
    then rounded to bf16 (transformers casts cos/sin to the activation dtype).
    """
    inv = rope_inv_freq()                                     # [32]
    pos_thw = np.asarray(pos_thw, dtype=np.float32)
    sel = np.array([j % 3 for j in range(ROPE_DIM // 2)])
    p = pos_thw[sel, :].T                                     # [L][32]
    ang = (p * inv[None, :]).astype(np.float32)
    return np.concatenate([np.cos(ang), np.sin(ang)], -1).astype(np.float32)   # [L][64]


def apply_rope(x, rows, rnd):
    """x [L][heads][HEAD_DIM]; rotate-half on dims 0..63: pairs (d, d + 32)."""
    c = _r(rnd, rows[:, None, :32])
    s = _r(rnd, rows[:, None, 32:])
    c = np.concatenate([c, c], -1)
    s = np.concatenate([s, s], -1)
    xr = x[..., :ROPE_DIM]
    rot = np.concatenate([-xr[..., 32:], xr[..., :32]], -1)
    out = x.copy()
    out[..., :ROPE_DIM] = _r(rnd, _r(rnd, xr * c) + _r(rnd, rot * s))
    return out


# ---------------------------------------------------------------- layers

def mlp(x, w, rnd):
    """SwiGLU: down(silu(gate x) * up x). w: gate [I][D], up [I][D], down [D][I]."""
    g = linear(x, w["gate"], rnd)
    u = linear(x, w["up"], rnd)
    return linear(_r(rnd, _r(rnd, silu(g)) * u), w["down"], rnd)


def full_attention(x, w, cache, pos, rope, rnd):
    """Gated GQA over L rows x [L][D] (already input-normed) at cache rows pos..pos+L-1.

    w: q [2 * Q_HEADS * 256][D] (HF row order: per head [q 256 | gate 256]),
       k, v [KV_HEADS * 256][D], o [D][Q_HEADS * 256], q_norm, k_norm [256] (HF w).
    cache: dict k, v [KV_HEADS][rows][256], updated in place. rope: [L][64] rows.
    """
    L = x.shape[0]
    qg = linear(x, w["q"], rnd).reshape(L, Q_HEADS, 2 * HEAD_DIM)
    q, gate = qg[..., :HEAD_DIM], qg[..., HEAD_DIM:].reshape(L, Q_HEADS * HEAD_DIM)
    q = rmsnorm(q, w["q_norm"], rnd)
    k = rmsnorm(linear(x, w["k"], rnd).reshape(L, KV_HEADS, HEAD_DIM), w["k_norm"], rnd)
    v = linear(x, w["v"], rnd).reshape(L, KV_HEADS, HEAD_DIM)
    q = apply_rope(q, rope, rnd)
    k = apply_rope(k, rope, rnd)
    cache["k"][:, pos:pos + L] = k.transpose(1, 0, 2)
    cache["v"][:, pos:pos + L] = v.transpose(1, 0, 2)
    K = cache["k"][:, :pos + L]
    V = cache["v"][:, :pos + L]
    out = np.zeros((L, Q_HEADS, HEAD_DIM), np.float32)
    group = Q_HEADS // KV_HEADS
    mask = np.arange(pos + L)[None, :] > (pos + np.arange(L))[:, None]
    for h in range(Q_HEADS):
        s = (q[:, h, :] @ K[h // group].T) * (HEAD_DIM ** -0.5)
        s = np.where(mask, -np.inf, s)
        p = np.exp(s - s.max(-1, keepdims=True))
        p = _r(rnd, p / p.sum(-1, keepdims=True))
        out[:, h, :] = _r(rnd, p @ V[h // group])
    out = out.reshape(L, Q_HEADS * HEAD_DIM)
    out = _r(rnd, out * _r(rnd, sigmoid(gate)))
    return linear(out, w["o"], rnd)


def gated_delta_net(x, w, state, rnd):
    """Gated DeltaNet over L rows x [L][D] (input-normed), recurrent form.

    w: qkv [QK_DIM + QK_DIM + V_DIM][D] (q | k | v, heads in order), z [V_DIM][D],
       a, b [NV][D], A_log [NV], dt_bias [NV], conv [CONV_CH][TAPS] (HF: [C][1][4] squeezed),
       norm [128] (used as is), out [D][V_DIM]; NV = LIN_V_HEADS.
    state: dict conv [TAPS-1][CONV_CH] (oldest first), S [NV][DK][DV] fp32; in place.
    v head h uses q, k head h // (NV / LIN_QK_HEADS) (HF repeat_interleave: grouped order).
    """
    L = x.shape[0]
    qkv = linear(x, w["qkv"], rnd)                                 # [L][CONV_CH]
    z = linear(x, w["z"], rnd).reshape(L, LIN_V_HEADS, DV)
    b = linear(x, w["b"], rnd)
    a = linear(x, w["a"], rnd)
    xs = np.concatenate([state["conv"], qkv], 0)                  # [TAPS-1+L][C]
    conv = np.zeros_like(qkv)
    for t in range(L):
        conv[t] = (xs[t:t + TAPS] * w["conv"].T).sum(0)
    state["conv"][:] = xs[-(TAPS - 1):]
    conv = _r(rnd, silu(conv))
    q = conv[:, :QK_DIM].reshape(L, LIN_QK_HEADS, DK)
    k = conv[:, QK_DIM:2 * QK_DIM].reshape(L, LIN_QK_HEADS, DK)
    v = conv[:, 2 * QK_DIM:].reshape(L, LIN_V_HEADS, DV)
    beta = sigmoid(b)
    g = -np.exp(w["A_log"].astype(np.float32)) * softplus(a + w["dt_bias"])
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    q = q * (DK ** -0.5)
    o = np.zeros((L, LIN_V_HEADS, DV), np.float32)
    group = LIN_V_HEADS // LIN_QK_HEADS
    S = state["S"]
    for t in range(L):
        for h in range(LIN_V_HEADS):
            kh, qh = k[t, h // group], q[t, h // group]
            S[h] *= np.exp(g[t, h])
            delta = (v[t, h] - kh @ S[h]) * beta[t, h]
            S[h] += np.outer(kh, delta)
            o[t, h] = qh @ S[h]
    o = _r(rnd, o)
    y = o / np.sqrt((o * o).mean(-1, keepdims=True) + EPS)
    y = _r(rnd, _r(rnd, y) * w["norm"])
    y = _r(rnd, y * silu(z.astype(np.float32)))
    return linear(y.reshape(L, LIN_V_HEADS * DV), w["out"], rnd)


def decoder_layer(h, w, kind, cache_or_state, pos, rope, rnd):
    """One decoder layer, L rows. kind: 'linear_attention' or 'full_attention'."""
    x = rmsnorm(h, w["input_norm"], rnd)
    if kind == "full_attention":
        r = full_attention(x, w["attn"], cache_or_state, pos, rope, rnd)
    else:
        r = gated_delta_net(x, w["attn"], cache_or_state, rnd)
    h = _r(rnd, h + r)
    x = rmsnorm(h, w["post_norm"], rnd)
    return _r(rnd, h + mlp(x, w["mlp"], rnd))


def head(h, final_norm, embed, rnd):
    """Final norm + tied lm_head: logits = rmsnorm(h)(1 + w) embed^T. No softcap, no scale."""
    return linear(rmsnorm(h, final_norm, rnd), embed, rnd)


# ---------------------------------------------------------------- vision

def layernorm(x, w, b, rnd, eps=1e-6):
    x = x.astype(np.float32)
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return _r(rnd, (x - m) / np.sqrt(v + eps) * w + b)


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def gelu_erf(x):
    from math import erf
    return 0.5 * x * (1.0 + np.vectorize(erf)(x / np.sqrt(2.0)).astype(np.float32))


def vision_rope(h_idx, w_idx):
    """Per patch cos, sin [S][32]: [16 h-frequencies | 16 w-frequencies], fp32.

    inv_freq_j = 1 / 10000^(2j / 32), j < 16. The head (64) rotates as
    rotate-half: x[d] with x[d + 32], angle index d % 32.
    """
    inv = (1.0 / (V_THETA ** (np.arange(0, 32, 2, dtype=np.float32) / 32))).astype(np.float32)
    ang = np.concatenate([np.outer(h_idx, inv), np.outer(w_idx, inv)], -1).astype(np.float32)
    return np.cos(ang), np.sin(ang)


def vision_positions(gh, gw):
    """(h, w) of each patch in merge-block order (2x2 blocks, row-major blocks)."""
    hh, ww = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    shp = (gh // MERGE, MERGE, gw // MERGE, MERGE)
    return (hh.reshape(shp).transpose(0, 2, 1, 3).ravel(),
            ww.reshape(shp).transpose(0, 2, 1, 3).ravel())


def vision_block(x, w, cos, sin, rnd):
    """One ViT block over the S patches of one image (non-causal). x [S][1024]."""
    S = x.shape[0]
    y = layernorm(x, w["n1_w"], w["n1_b"], rnd)
    qkv = linear(y, w["qkv_w"], rnd, w["qkv_b"]).reshape(S, 3, V_HEADS, V_HEAD_DIM)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    c = np.concatenate([cos, cos], -1)[:, None, :]
    s = np.concatenate([sin, sin], -1)[:, None, :]

    def rot(t):
        return _r(rnd, t * c + np.concatenate([-t[..., 32:], t[..., :32]], -1) * s)

    q, k = rot(q), rot(k)
    out = np.zeros((S, V_HEADS, V_HEAD_DIM), np.float32)
    for hh in range(V_HEADS):
        sc = (q[:, hh] @ k[:, hh].T) * (V_HEAD_DIM ** -0.5)
        p = np.exp(sc - sc.max(-1, keepdims=True))
        p = _r(rnd, p / p.sum(-1, keepdims=True))
        out[:, hh] = _r(rnd, p @ v[:, hh])
    x = _r(rnd, x + linear(out.reshape(S, V_HID), w["proj_w"], rnd, w["proj_b"]))
    y = layernorm(x, w["n2_w"], w["n2_b"], rnd)
    y = linear(_r(rnd, gelu_tanh(linear(y, w["fc1_w"], rnd, w["fc1_b"]))), w["fc2_w"], rnd, w["fc2_b"])
    return _r(rnd, x + y)


def vision_merger(x, w, rnd):
    """LayerNorm(1024) per patch, 4 patches of a 2x2 block -> one 4096 row, fc1 + GELU(erf) + fc2."""
    y = layernorm(x, w["n_w"], w["n_b"], rnd).reshape(-1, 4 * V_HID)
    y = _r(rnd, gelu_erf(linear(y, w["fc1_w"], rnd, w["fc1_b"])))
    return linear(y, w["fc2_w"], rnd, w["fc2_b"])


def patch_embed(pixels, w, b, rnd):
    """pixels [S][3 * 2 * 16 * 16] in (c, t, ph, pw) order; conv3d with stride = kernel is a matmul."""
    return linear(pixels, w.reshape(V_HID, -1), rnd, b)

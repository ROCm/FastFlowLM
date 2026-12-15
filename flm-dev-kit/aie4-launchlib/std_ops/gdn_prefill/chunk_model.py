#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""chunk_model.py -- numpy model of the chunked (WY) gated delta rule, for the MMAC evaluation in NOTES.md.

One unit (S [128 k][64 v] fp32), chunks of C = 16 tokens (= one input block):

    g_i  = cumulative log2 decay,  G_i = 2^g_i,  E_ij = 2^(g_i - g_j)         (only factors <= 1: no 1 / decay)
    A_ij = beta_i E_ij (k_i . k_j)  (j < i),   Mq_ij = E_ij (q_i . k_j)  (j <= i)
    X = K S0,  P = Q S0                                             MMAC 1: [16 x 128] [128 x 64] twice
    Y = beta v - (beta G) X ;  U = (I + A)^-1 Y   (forward substitution, 120 row MACs on the vector unit)
    O = G P + Mq U
    S = G_C S0 + K'^T U,   K'_j = (G_C / G_j) k_j                    MMAC 2: [128 x 16] [16 x 64]

MMAC operands are bf16. q and k are exact bf16 (the model rounds them). S0 and U are fp32: they are split in
`pieces` bf16 pieces (hi, lo, ...), each piece one MMAC with fp32 accumulation. The model uses fp32 for the
accumulation (the dqmm op measures rel L2 <= 6e-5 for a K = 2048 MMAC dot product on the HW, so the MMAC
accumulator is accurate enough for this).

    python3 chunk_model.py [L]      prints o / S relative L2 against the sequential fp64 recurrence for
                                    exact fp32 operands and for 1, 2, 3 bf16 pieces

Result (L = 512, 2026-11-10): exact 8.8e-9 (o), 2.6e-8 (S); 1 piece 1.5e-3 / 1.9e-3 (fails the 1e-3 limit);
2 pieces 9.6e-5 (o, bf16-rounded, the old kernel has 9.3e-5) / 3.1e-6 (S); 3 pieces: bit-equal after rounding.
"""
import sys

import numpy as np

rng = np.random.default_rng(1)
DK = DV = 128
VC = 64


def bf16(x):
    """Round to bf16 (nearest even), as fp32."""
    x = np.asarray(x, np.float32)
    u = x.view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return r.view(np.float32)


def split(x, n):
    """x as n bf16 pieces (hi, lo, ...): their sum is x to 8 n bits."""
    out, r = [], x.astype(np.float32)
    for _ in range(n):
        p = bf16(r)
        out.append(p)
        r = (r - p).astype(np.float32)
    return out


def gen(L):
    """q, k (bf16, normalized as the kernel does), v (bf16), decay, beta of L tokens of one unit."""
    def norm(x, scale=None):
        y = bf16(x / np.sqrt((x * x).sum(1, keepdims=True) + 1e-6))
        return y if scale is None else bf16(y * scale)

    q = norm(bf16(rng.standard_normal((L, DK))), 0.08837890625)
    k = norm(bf16(rng.standard_normal((L, DK))))
    v = bf16(rng.standard_normal((L, VC)))
    alpha, beta = bf16(rng.standard_normal(L) - 2.0), bf16(1.5 * rng.standard_normal(L))
    A, dt = -np.exp(0.7 * rng.standard_normal() - 0.5), 0.5 * rng.standard_normal()
    x = alpha + dt
    decay = np.exp(A * np.where(x > 20, x, np.log1p(np.exp(x))))
    return q, k, v, decay, 1 / (1 + np.exp(-beta))


def sequential(q, k, v, decay, b, S):
    """The model, token by token, in fp64."""
    S = S.astype(np.float64).copy()
    o = np.zeros((len(q), VC))
    for t in range(len(q)):
        u = b[t] * v[t] - b[t] * decay[t] * (S.T @ k[t])
        S = decay[t] * S + np.outer(k[t], u)
        o[t] = S.T @ q[t]
    return o, S


def chunked(q, k, v, decay, b, S, C=16, pieces=None):
    """The chunked form. pieces None: exact fp32 operands; n: S0 and U in n bf16 pieces for the matmuls."""
    S = S.astype(np.float32).copy()
    o = np.zeros((len(q), VC))
    mm = (lambda a, m: a.astype(np.float64) @ m.astype(np.float64)) if pieces is None else (
        lambda a, m: sum(a.astype(np.float64) @ p.astype(np.float64) for p in split(m, pieces)))
    for c0 in range(0, len(q), C):
        n = min(C, len(q) - c0)
        qc, kc, vc, dc, bc = q[c0:c0 + n], k[c0:c0 + n], v[c0:c0 + n], decay[c0:c0 + n], b[c0:c0 + n]
        g = np.cumsum(np.log2(dc))
        G = np.exp2(g)
        E = np.exp2(g[:, None] - g[None, :])
        kk, qk = kc.astype(np.float64) @ kc.T.astype(np.float64), qc.astype(np.float64) @ kc.T.astype(np.float64)
        Am = bc[:, None] * E * kk * np.tril(np.ones((n, n)), -1)
        Mq = E * qk * np.tril(np.ones((n, n)), 0)
        X, P = mm(kc, S), mm(qc, S)
        Y = bc[:, None] * vc - (bc * G)[:, None] * X
        U = np.zeros((n, VC))
        for i in range(n):
            U[i] = Y[i] - Am[i, :i] @ U[:i]
        o[c0:c0 + n] = G[:, None] * P + Mq @ U
        Up = np.exp2(g[-1] - g)[:, None] * U              # u'_j = G_C / G_j u_j
        S = (G[-1] * S.astype(np.float64) + mm(kc.T, Up)).astype(np.float32)
    return o, S


if __name__ == "__main__":
    L = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    q, k, v, d, b = gen(L)
    S0 = (0.05 * rng.standard_normal((DK, VC))).astype(np.float32)
    o_r, S_r = sequential(q, k, v, d, b, S0)
    rel = lambda x, r: np.linalg.norm(x - r) / np.linalg.norm(r)
    for pieces in (None, 1, 2, 3):
        o_c, S_c = chunked(q, k, v, d, b, S0, 16, pieces)
        print(f"pieces {pieces}: o rel (before bf16) {rel(o_c, o_r):.2e}  o rel (bf16 o) {rel(bf16(o_c), bf16(o_r)):.2e}"
              f"  S rel {rel(S_c, S_r):.2e}")

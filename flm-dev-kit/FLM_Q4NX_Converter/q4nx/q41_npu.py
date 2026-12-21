# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Q4_1 for the mixed Q4_1 / Q8_0 NPU decode (generic_decoding_layer, QUANT_TYPE __Q41_Q80_MIX__).

The kernel reads q41_block_t (kernels/model_spec.h) packed plain column major over the whole 32-row block (PARALLEL_ROWS 32):

    bf16 scales[256 / 32][32]; bf16 mins[256 / 32][32]; uint4 qs[256 columns][32 rows]   (5120 bytes per 32x256 block)

with w ~= d q + m per 32-column group, q in 0..15. The scale and the min are quantized to bf16 *before* q is chosen (so q is the
best code for the values the kernel will actually use), then refined by least squares: with q fixed, the d and m that minimise
the group's squared error, rounded to bf16, and q again - kept only where it lowers that group's error. On the Qwen3-ASR
projections this lowers the RMS error of plain min/max Q4_1 by about 7 %.

quantize_q41_gptq (opt-in, convert.py --q41-calib): the same format fitted with GPTQ against calibration activations.
"""
import torch

GROUP = 32
ROWS = 32
COLS = 256


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).to(torch.float32)


def quantize_q41(w: torch.Tensor, refine: int = 3):
    """w [N, K] -> d, m [N, K / 32] (bf16-valued float32), q [N, K] uint8 in 0..15"""
    N, K = w.shape
    assert K % GROUP == 0
    x = w.float().reshape(N, K // GROUP, GROUP)
    lo, hi = x.amin(-1), x.amax(-1)
    d = _bf16((hi - lo) / 15.0)
    m = _bf16(lo)

    def codes(d, m):
        inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        return torch.clamp(torch.floor((x - m[..., None]) * inv[..., None] + 0.5), 0, 15)

    q = codes(d, m)
    err = ((q * d[..., None] + m[..., None] - x) ** 2).sum(-1)
    for _ in range(refine):
        qm, xm = q.mean(-1, keepdim=True), x.mean(-1, keepdim=True)
        var = ((q - qm) ** 2).sum(-1)
        cov = ((q - qm) * (x - xm)).sum(-1)
        d2 = _bf16(torch.where(var > 0, cov / torch.clamp(var, min=1e-30), d))
        m2 = _bf16(xm[..., 0] - d2 * qm[..., 0])
        q2 = codes(d2, m2)
        e2 = ((q2 * d2[..., None] + m2[..., None] - x) ** 2).sum(-1)
        better = e2 < err
        d, m = torch.where(better, d2, d), torch.where(better, m2, m)
        q = torch.where(better[..., None], q2, q)
        err = torch.where(better, e2, err)
    return d.reshape(N, -1), m.reshape(N, -1), q.reshape(N, K).to(torch.uint8)


def _nearest_codes(x, d, m):
    inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    return torch.clamp(torch.floor((x - m[..., None]) * inv[..., None] + 0.5), 0, 15)


def _weighted_group_error(x, weight, d, m, q):
    return (weight * (q * d[..., None] + m[..., None] - x) ** 2).sum(-1)


def _weighted_least_squares(x, weight, q, d_old, m_old):
    sw = weight.sum(-1)
    swq = (weight * q).sum(-1)
    swq2 = (weight * q * q).sum(-1)
    swx = (weight * x).sum(-1)
    swqx = (weight * q * x).sum(-1)
    det = sw * swq2 - swq * swq
    solvable = det > 1e-12 * torch.clamp(sw * swq2, min=1e-30)
    safe_det = torch.where(solvable, det, torch.ones_like(det))
    d = torch.where(solvable, (sw * swqx - swq * swx) / safe_det, d_old)
    m = torch.where(solvable, (swq2 * swx - swq * swqx) / safe_det, m_old)
    return _bf16(d), _bf16(m)


def _keep_better(best, candidate):
    better = candidate[3] < best[3]
    return tuple(torch.where(better[..., None] if b.dim() > better.dim() else better, c, b)
                 for b, c in zip(best, candidate))


def _fit_groups_weighted(x, weight, steps: int = 24, refine: int = 2):
    """x, weight [rows, 32] -> d, m [rows] (bf16 values), q [rows, 32]: lowest weighted error over a sweep of step sizes."""
    lo, hi = x.amin(-1), x.amax(-1)
    span = hi - lo
    d_start, m_start = _bf16(span / 15.0), _bf16(lo)
    q = _nearest_codes(x, d_start, m_start)
    best = (d_start, m_start, q, _weighted_group_error(x, weight, d_start, m_start, q))
    for step in range(steps + 1):
        levels = 14.0 + 0.1 * step
        iscale = torch.where(span > 0, levels / torch.clamp(span, min=1e-30), torch.zeros_like(span))
        q = torch.clamp(torch.floor((x - lo[..., None]) * iscale[..., None] + 0.5), 0, 15)
        d, m = _weighted_least_squares(x, weight, q, d_start, m_start)
        q = _nearest_codes(x, d, m)
        best = _keep_better(best, (d, m, q, _weighted_group_error(x, weight, d, m, q)))
    for _ in range(refine):
        d, m = _weighted_least_squares(x, weight, best[2], best[0], best[1])
        q = _nearest_codes(x, d, m)
        best = _keep_better(best, (d, m, q, _weighted_group_error(x, weight, d, m, q)))
    return best[0], best[1], best[2]


def _upper_cholesky_of_inverse(h: torch.Tensor, damp: float) -> torch.Tensor:
    h = h.double().clone()
    dead = torch.diagonal(h) <= 0
    h[dead, dead] = 1.0
    h += damp * torch.diagonal(h).mean() * torch.eye(h.shape[0], dtype=h.dtype)
    h_inv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    return torch.linalg.cholesky(h_inv, upper=True).float()


def quantize_q41_gptq(w: torch.Tensor, h: torch.Tensor, damp: float = 0.01, block: int = 128):
    """GPTQ fit in the same format. w [N, K]; h [K, K] = mean x^T x of the matrix input over calibration data.
    -> d, m [N, K / 32] (bf16-valued float32), q [N, K] uint8 in 0..15, like quantize_q41."""
    N, K = w.shape
    assert K % GROUP == 0 and block % GROUP == 0 and h.shape == (K, K)
    work = w.float().clone()
    upper = _upper_cholesky_of_inverse(h, damp)
    importance = torch.diagonal(h).float().clamp(min=0)
    importance = (importance / importance.mean()).expand(N, K)
    d = torch.zeros(N, K // GROUP)
    m = torch.zeros(N, K // GROUP)
    q = torch.zeros(N, K)
    for start in range(0, K, block):
        end = min(start + block, K)
        cols = work[:, start:end].clone()
        errors = torch.zeros_like(cols)
        u = upper[start:end, start:end]
        for j in range(end - start):
            col = start + j
            g = col // GROUP
            if col % GROUP == 0:
                d[:, g], m[:, g], _ = _fit_groups_weighted(cols[:, j:j + GROUP], importance[:, col:col + GROUP])
            q[:, col] = _nearest_codes(cols[:, j:j + 1], d[:, g], m[:, g])[:, 0]
            errors[:, j] = (cols[:, j] - (q[:, col] * d[:, g] + m[:, g])) / u[j, j]
            cols[:, j + 1:] -= errors[:, j:j + 1] * u[j:j + 1, j + 1:]
        work[:, end:] -= errors @ upper[start:end, end:]
    return d, m, q.to(torch.uint8)


def pack_q41(d: torch.Tensor, m: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """-> int8 [N / 32, K / 256, 5120] q41_block_t blocks; nibble byte = row 2r (low) | row 2r + 1 (high), columns in order."""
    N, K = q.shape
    assert N % ROWS == 0 and K % COLS == 0
    P, Q, gpb = N // ROWS, K // COLS, COLS // GROUP
    ds = d.reshape(P, ROWS, Q, gpb).permute(0, 2, 3, 1).contiguous().to(torch.bfloat16).view(torch.uint8).reshape(P, Q, -1)
    ms = m.reshape(P, ROWS, Q, gpb).permute(0, 2, 3, 1).contiguous().to(torch.bfloat16).view(torch.uint8).reshape(P, Q, -1)
    qq = q.reshape(P, ROWS, Q, COLS).permute(0, 2, 3, 1).contiguous().reshape(P, Q, COLS, ROWS // 2, 2)
    qb = ((qq[..., 0] & 0x0F) | ((qq[..., 1] & 0x0F) << 4)).reshape(P, Q, -1)
    return torch.cat([ds, ms, qb], dim=-1).contiguous().view(torch.int8)

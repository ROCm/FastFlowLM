# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Round-trip verifier for Ternary Bonsai 2.5 27B model.q4nx against the source PQ2_0 GGUF.

    python verify_bonsai27b_q4nx.py --gguf model.gguf --q4nx <out>/model.q4nx

The 2-bit t2 decoder below is written from first principles (row, col) -> (chunk, byte, 2-bit field),
independent of q4nx/t2_npu.py's reshapes. Exit status 0 only if every tensor in model.q4nx matches.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import mmap
import os
import struct
import sys

import numpy as np

try:
    from q4nx.t2_npu import (
        PQ2_GROUP_BYTES,
        Pq2GgufReader,
        T2_CHUNK_BYTES,
        bf16_u16_to_f32,
        extract_prism_hadamard_signs,
        f32_to_bf16_u16,
        fwht_1024_rows_f32,
        split_q_and_gate,
        untile_v_heads,
    )
except ModuleNotFoundError:
    _spec = importlib.util.spec_from_file_location(
        "t2_npu", os.path.join(os.path.dirname(os.path.abspath(__file__)), "q4nx", "t2_npu.py")
    )
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["t2_npu"] = _mod
    _spec.loader.exec_module(_mod)
    PQ2_GROUP_BYTES = _mod.PQ2_GROUP_BYTES
    Pq2GgufReader = _mod.Pq2GgufReader
    T2_CHUNK_BYTES = _mod.T2_CHUNK_BYTES
    bf16_u16_to_f32 = _mod.bf16_u16_to_f32
    extract_prism_hadamard_signs = _mod.extract_prism_hadamard_signs
    f32_to_bf16_u16 = _mod.f32_to_bf16_u16
    fwht_1024_rows_f32 = _mod.fwht_1024_rows_f32
    split_q_and_gate = _mod.split_q_and_gate
    untile_v_heads = _mod.untile_v_heads

CHUNK_BANDS = 64


class _SafetensorsReader:
    def __init__(self, path: str):
        self._fh = open(path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack_from("<Q", self._mm, 0)[0]
        self._base = 8 + hdr_len
        hdr = json.loads(self._mm[8 : self._base].decode("utf-8"))
        self.meta = hdr.pop("__metadata__", {})
        self.entries = hdr

    def close(self):
        self._mm.close()
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def get(self, name: str):
        e = self.entries[name]
        dtype = e["dtype"]
        shape = tuple(e["shape"])
        start, end = e["data_offsets"]
        raw = self._mm[self._base + start : self._base + end]
        if dtype == "I8":
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        elif dtype == "BF16":
            arr = np.frombuffer(raw, dtype="<u2").reshape(shape)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(shape)
        else:
            raise ValueError(f"{name}: unsupported dtype {dtype}")
        return dtype, shape, arr


def _t2_maps():
    r = np.arange(32)[:, None]
    c = np.arange(256)[None, :]
    j = r // 8
    p = r % 8
    code_byte = 128 + (c >> 3) * 64 + (c & 7) * 8 + p
    code_shift = 2 * j
    scale_byte = (np.arange(2)[None, :] * 32 + np.arange(32)[:, None]) * 2
    return code_byte, code_shift, scale_byte


def _file_chunk_index(band, col_block, col_blocks):
    return (band // 2) * col_blocks * 2 + col_block * 2 + (band % 2)


def decode_t2_to_f32(blobs: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Decode uint8 [blocks, 2176] in std_perm order -> fp32 [rows, cols] from first principles."""
    code_byte, code_shift, scale_byte = _t2_maps()
    col_blocks = cols // 256
    out = np.empty((rows, cols), dtype=np.float32)
    for band0 in range(0, rows // 32, CHUNK_BANDS):
        bands = np.arange(band0, min(band0 + CHUNK_BANDS, rows // 32))
        idx = _file_chunk_index(bands[:, None], np.arange(col_blocks)[None, :], col_blocks)
        blk = blobs[idx]  # [nb, cb, 2176]
        codes = (blk[:, :, code_byte] >> code_shift) & 3
        if (codes == 3).any():
            raise ValueError("Decoded illegal ternary code 3")
        lo = blk[:, :, scale_byte].astype(np.uint16)
        hi = blk[:, :, scale_byte + 1].astype(np.uint16)
        d = bf16_u16_to_f32(lo | (hi << np.uint16(8)))  # [nb, cb, 32, 2]
        d_col = np.repeat(d, 128, axis=-1)
        w = (codes.astype(np.float32) - 1.0) * d_col
        out[bands[0] * 32 : (bands[-1] + 1) * 32] = w.transpose(0, 2, 1, 3).reshape(-1, cols)
    return out


def gguf_pq2_dequant_bf16_scale(raw: np.ndarray, row_signs: np.ndarray | None = None) -> np.ndarray:
    """Reference dequantization of PQ2_0 rows using bf16-rounded scales (matching kernel law)."""
    rows, row_bytes = raw.shape
    groups = row_bytes // PQ2_GROUP_BYTES
    g = raw.reshape(rows, groups, PQ2_GROUP_BYTES)
    s_bf16 = f32_to_bf16_u16(np.ascontiguousarray(g[:, :, :2]).view("<f2")[..., 0].astype(np.float32))
    s = bf16_u16_to_f32(s_bf16)  # [rows, groups]
    q = g[:, :, 2:]
    codes = np.empty((rows, groups, 32, 4), dtype=np.int8)
    codes[..., 0] = (q & 3).astype(np.int8)
    codes[..., 1] = ((q >> 2) & 3).astype(np.int8)
    codes[..., 2] = ((q >> 4) & 3).astype(np.int8)
    codes[..., 3] = ((q >> 6) & 3).astype(np.int8)
    signed_codes = codes.reshape(rows, groups * 128).astype(np.int8) - np.int8(1)
    if row_signs is not None:
        signed_codes = signed_codes * row_signs.astype(np.int8)[:, None]
    vals = signed_codes.astype(np.float32) * np.repeat(s, 128, axis=-1)
    return vals


def same_f32_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--q4nx", required=True)
    args = ap.parse_args()

    fails = 0
    seen = set()

    def check(q_name: str, ok: bool, detail: str, verbose: bool = False):
        nonlocal fails
        seen.add(q_name)
        if not ok:
            fails += 1
        if not ok or verbose:
            print(("PASS " if ok else "FAIL ") + f"{q_name}: {detail}")

    with Pq2GgufReader(args.gguf) as gg, _SafetensorsReader(args.q4nx) as sf:
        hidden_s, og_s, ffn_s = extract_prism_hadamard_signs(gg)
        hidden_f32 = hidden_s.astype(np.float32)

        for name, want in (
            ("model.hadamard.hidden_signs", hidden_s),
            ("model.hadamard.og_signs", og_s),
            ("model.hadamard.ffn_signs", ffn_s),
        ):
            dt, sh, arr = sf.get(name)
            ok = dt == "I8" and sh == want.shape and np.array_equal(arr.view(np.int8), want)
            check(name, ok, f"{dt} {list(sh)}", verbose=True)

        dt, sh, emb = sf.get("model.embed_tokens.pq2_0")
        want_emb = gg.read_pq2_rows("token_embd.weight")
        check("model.embed_tokens.pq2_0", dt == "I8" and sh == want_emb.shape and np.array_equal(emb, want_emb),
              f"{dt} {list(sh)} (PQ2_0 raw)", verbose=True)

        dt, sh, norm = sf.get("model.norm.weight")
        want_norm = f32_to_bf16_u16(gg.read_f32("output_norm.weight") * hidden_f32)
        check("model.norm.weight", dt == "BF16" and sh == (5120,) and np.array_equal(norm, want_norm),
              f"{dt} {list(sh)}", verbose=True)

        dt, sh, lm = sf.get("lm_head.weight")
        want_lm = gguf_pq2_dequant_bf16_scale(gg.read_pq2_rows("output.weight"))
        got_lm = decode_t2_to_f32(lm, 248320, 5120)
        check("lm_head.weight", dt == "I8" and sh == (155200, T2_CHUNK_BYTES) and same_f32_bits(got_lm, want_lm),
              f"{dt} {list(sh)} (248320x5120 exact)", verbose=True)

        max_t2ab_rel = 0.0
        for l in range(64):
            bp = f"blk.{l}."
            pre = f"model.layers.{l}."
            verb = l in (0, 3)

            for g_sfx, q_sfx in (
                ("attn_norm.weight", "input_layernorm.weight"),
                ("post_attention_norm.weight", "post_attention_layernorm.weight"),
            ):
                dt, sh, got = sf.get(pre + q_sfx)
                want = f32_to_bf16_u16(gg.read_f32(bp + g_sfx) * hidden_f32)
                check(pre + q_sfx, dt == "BF16" and sh == (5120,) and np.array_equal(got, want), f"{dt} {list(sh)}", verb)

            for g_sfx, q_sfx, rows, cols, rsign in (
                ("ffn_up.weight", "mlp.up_proj.weight", 17408, 5120, ffn_s),
                ("ffn_gate.weight", "mlp.gate_proj.weight", 17408, 5120, None),
                ("ffn_down.weight", "mlp.down_proj.weight", 5120, 17408, None),
            ):
                dt, sh, got = sf.get(pre + q_sfx)
                dec = decode_t2_to_f32(got, rows, cols)
                want = gguf_pq2_dequant_bf16_scale(gg.read_pq2_rows(bp + g_sfx), row_signs=rsign)
                check(pre + q_sfx, dt == "I8" and sh == (rows * cols // 8192, T2_CHUNK_BYTES) and same_f32_bits(dec, want),
                      f"{dt} {list(sh)}", verb)

            if l % 4 != 3:
                qkv_raw = untile_v_heads(gg.read_pq2_rows(bp + "attn_qkv.weight"), v0=4096)
                dt, sh, got = sf.get(pre + "linear_attn.qkv_proj.weight")
                check(pre + "linear_attn.qkv_proj.weight",
                      dt == "I8" and sh == (6400, T2_CHUNK_BYTES) and same_f32_bits(decode_t2_to_f32(got, 10240, 5120), gguf_pq2_dequant_bf16_scale(qkv_raw)),
                      f"{dt} {list(sh)}", verb)

                z_raw = untile_v_heads(gg.read_pq2_rows(bp + "attn_gate.weight"), v0=0)
                dt, sh, got = sf.get(pre + "linear_attn.z_proj.weight")
                check(pre + "linear_attn.z_proj.weight",
                      dt == "I8" and sh == (3840, T2_CHUNK_BYTES) and same_f32_bits(decode_t2_to_f32(got, 6144, 5120), gguf_pq2_dequant_bf16_scale(z_raw)),
                      f"{dt} {list(sh)}", verb)

                dt, sh, got = sf.get(pre + "linear_attn.ssm_out_proj.weight")
                check(pre + "linear_attn.ssm_out_proj.weight",
                      dt == "I8" and sh == (3840, T2_CHUNK_BYTES) and same_f32_bits(decode_t2_to_f32(got, 5120, 6144), gguf_pq2_dequant_bf16_scale(gg.read_pq2_rows(bp + "ssm_out.weight"))),
                      f"{dt} {list(sh)}", verb)

                alpha = untile_v_heads(gg.read_f32(bp + "ssm_alpha.weight"), v0=0, vdim=1) * hidden_f32[None, :]
                beta = untile_v_heads(gg.read_f32(bp + "ssm_beta.weight"), v0=0, vdim=1) * hidden_f32[None, :]
                for q_sfx, mat in (("linear_attn.ssm_alpha_proj.weight", alpha), ("linear_attn.ssm_beta_proj.weight", beta)):
                    want_t = np.zeros((5120, 64), dtype=np.float32)
                    want_t[:, :48] = mat.T
                    dt, sh, got = sf.get(pre + q_sfx)
                    check(pre + q_sfx, dt == "BF16" and sh == (5120, 64) and np.array_equal(got, f32_to_bf16_u16(want_t)),
                          f"{dt} {list(sh)}", verb)

                dt, sh, got = sf.get(pre + "linear_attn.ssm_ab.t2")
                dec_ab = decode_t2_to_f32(got, 768, 5120).reshape(8, 96, 5120).sum(axis=0)
                want_ab = fwht_1024_rows_f32(np.concatenate([alpha, beta], axis=0))
                rel = float(np.linalg.norm(dec_ab - want_ab) / np.linalg.norm(want_ab))
                max_t2ab_rel = max(max_t2ab_rel, rel)
                check(pre + "linear_attn.ssm_ab.t2", dt == "I8" and sh == (480, T2_CHUNK_BYTES) and rel < 0.01,
                      f"{dt} {list(sh)} (8-plane rel_l2={rel:.4e})", verb)

                conv = np.ascontiguousarray(untile_v_heads(gg.read_f32(bp + "ssm_conv1d.weight"), v0=4096).T)
                dt, sh, got = sf.get(pre + "linear_attn.ssm_conv1d.weight")
                check(pre + "linear_attn.ssm_conv1d.weight",
                      dt == "BF16" and sh == (4, 10240) and np.array_equal(got, f32_to_bf16_u16(conv)),
                      f"{dt} {list(sh)}", verb)

                dt, sh, got = sf.get(pre + "linear_attn.ssm_norm.weight")
                check(pre + "linear_attn.ssm_norm.weight",
                      dt == "BF16" and sh == (128,) and np.array_equal(got, f32_to_bf16_u16(gg.read_f32(bp + "ssm_norm.weight"))),
                      f"{dt} {list(sh)}", verb)

                for g_sfx, q_sfx in (("ssm_a", "linear_attn.ssm_a"), ("ssm_dt.bias", "linear_attn.ssm_dt.bias")):
                    dt, sh, got = sf.get(pre + q_sfx)
                    want = untile_v_heads(gg.read_f32(bp + g_sfx), v0=0, vdim=1)
                    check(pre + q_sfx, dt == "F32" and sh == (48,) and same_f32_bits(got, want), f"{dt} {list(sh)}", verb)
            else:
                q_raw, gate_raw = split_q_and_gate(gg.read_pq2_rows(bp + "attn_q.weight"), head_dim=256)
                for q_sfx, raw_m, rows, cols in (
                    ("self_attn.q_proj.weight", q_raw, 6144, 5120),
                    ("self_attn.gate_proj.weight", gate_raw, 6144, 5120),
                    ("self_attn.k_proj.weight", gg.read_pq2_rows(bp + "attn_k.weight"), 1024, 5120),
                    ("self_attn.v_proj.weight", gg.read_pq2_rows(bp + "attn_v.weight"), 1024, 5120),
                    ("self_attn.o_proj.weight", gg.read_pq2_rows(bp + "attn_output.weight"), 5120, 6144),
                ):
                    dt, sh, got = sf.get(pre + q_sfx)
                    check(pre + q_sfx,
                          dt == "I8" and sh == (rows * cols // 8192, T2_CHUNK_BYTES) and same_f32_bits(decode_t2_to_f32(got, rows, cols), gguf_pq2_dequant_bf16_scale(raw_m)),
                          f"{dt} {list(sh)}", verb)
                for g_sfx, q_sfx in (("attn_q_norm.weight", "self_attn.q_norm.weight"), ("attn_k_norm.weight", "self_attn.k_norm.weight")):
                    dt, sh, got = sf.get(pre + q_sfx)
                    check(pre + q_sfx, dt == "BF16" and sh == (256,) and np.array_equal(got, f32_to_bf16_u16(gg.read_f32(bp + g_sfx))),
                          f"{dt} {list(sh)}", verb)

        extra = set(sf.entries.keys()) - seen
        if extra:
            fails += 1
            print(f"FAIL extra tensors in q4nx: {sorted(extra)[:5]}")
        print(f"{len(seen)} tensors checked, {len(sf.entries)} in q4nx, max t2ab rel_l2={max_t2ab_rel:.4e}, {fails} failed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

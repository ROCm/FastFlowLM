#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Unit check for Qwen4-MoE converter config, arch detection, MTP dropping,
hyper-connection down_inject splitting, PLE raw n-gram preservation, and the
generated `/tmp/tiny_qwen4_test` checkpoint + reference logits.

Runs with plain `python3` + `numpy` (uses lightweight in-process stubs when
`torch` / `gguf` / `einops` / `safetensors` are not installed in the active Python).
"""

from __future__ import annotations

import json
import os
import py_compile
import re
import sys
import tempfile
import types
from enum import IntEnum

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _install_stubs_if_needed() -> bool:
    """Install minimal stubs for gguf/torch/einops/safetensors/mpmath when absent."""
    needed = False
    for mod_name in ("gguf", "torch", "einops", "safetensors", "mpmath"):
        try:
            __import__(mod_name)
        except ImportError:
            needed = True
            break
    if not needed:
        return False

    # --- gguf stub ---
    gguf_mod = types.ModuleType("gguf")
    gguf_const = types.ModuleType("gguf.constants")

    class GGMLQuantizationType(IntEnum):
        F32 = 0
        F16 = 1
        Q4_0 = 2
        Q4_1 = 3
        Q5_0 = 6
        Q5_1 = 7
        Q8_0 = 8
        Q8_1 = 9
        Q4_K = 12
        Q5_K = 13
        Q6_K = 14
        BF16 = 30
        MXFP4 = 39

    gguf_const.GGMLQuantizationType = GGMLQuantizationType
    gguf_const.GGML_QUANT_SIZES = {
        GGMLQuantizationType.Q4_0: (32, 18),
        GGMLQuantizationType.Q4_1: (32, 20),
        GGMLQuantizationType.Q4_K: (256, 144),
        GGMLQuantizationType.Q8_0: (32, 34),
    }

    class _DummyGGUFReader:
        def __init__(self, path=None):
            self.path = path
            self.fields = {}
            self.tensors = []

    def _dequantize(data, tensor_type):
        return np.asarray(data, dtype=np.float32)

    def _quantize(data, tensor_type):
        return np.asarray(data, dtype=np.uint8)

    gguf_mod.GGUFReader = _DummyGGUFReader
    gguf_mod.GGMLQuantizationType = GGMLQuantizationType
    gguf_mod.dequantize = _dequantize
    gguf_mod.quantize = _quantize
    gguf_mod.Q8_0 = GGMLQuantizationType.Q8_0
    gguf_mod.constants = gguf_const
    sys.modules["gguf"] = gguf_mod
    sys.modules["gguf.constants"] = gguf_const

    # --- torch stub (backed by numpy) ---
    torch_mod = types.ModuleType("torch")
    torch_nn = types.ModuleType("torch.nn")
    torch_nn_f = types.ModuleType("torch.nn.functional")

    class _FakeTensor:
        def __init__(self, arr: np.ndarray, dtype_tag: str = "float32"):
            self._arr = np.ascontiguousarray(arr)
            self.dtype = dtype_tag

        @property
        def shape(self):
            return self._arr.shape

        @property
        def ndim(self):
            return self._arr.ndim

        @property
        def T(self):
            return _FakeTensor(self._arr.T, self.dtype)

        def contiguous(self):
            return _FakeTensor(np.ascontiguousarray(self._arr), self.dtype)

        def clone(self):
            return _FakeTensor(self._arr.copy(), self.dtype)

        def to(self, dtype):
            return _FakeTensor(self._arr.copy(), str(dtype))

        def view(self, dtype):
            return _FakeTensor(self._arr, str(dtype))

        def transpose(self, d0, d1):
            return _FakeTensor(np.swapaxes(self._arr, d0, d1), self.dtype)

        def squeeze(self, dim=None):
            return _FakeTensor(np.squeeze(self._arr, axis=dim), self.dtype)

        def reshape(self, *shape):
            return _FakeTensor(self._arr.reshape(*shape), self.dtype)

        def numpy(self):
            return self._arr

        def __getitem__(self, item):
            return _FakeTensor(self._arr[item], self.dtype)

    torch_mod.Tensor = _FakeTensor
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.float32 = "float32"
    torch_mod.float16 = "float16"
    torch_mod.int8 = "int8"
    torch_mod.uint8 = "uint8"
    torch_mod.from_numpy = lambda a: _FakeTensor(np.asarray(a), str(np.asarray(a).dtype))
    torch_mod.cat = lambda ts, dim=0: _FakeTensor(np.concatenate([t.numpy() for t in ts], axis=dim), ts[0].dtype)
    torch_mod.stack = lambda ts, dim=0: _FakeTensor(np.stack([t.numpy() for t in ts], axis=dim), ts[0].dtype)
    torch_mod.nn = torch_nn
    torch_nn.functional = torch_nn_f
    sys.modules["torch"] = torch_mod
    sys.modules["torch.nn"] = torch_nn
    sys.modules["torch.nn.functional"] = torch_nn_f

    # --- einops stub ---
    einops_mod = types.ModuleType("einops")
    einops_mod.rearrange = lambda x, pattern, **kw: x
    einops_mod.repeat = lambda x, pattern, **kw: x
    einops_mod.unpack = lambda x, ps, pattern: [x]
    einops_mod.pack = lambda xs, pattern: (xs[0], [])
    einops_mod.reduce = lambda x, pattern, reduction, **kw: x
    sys.modules["einops"] = einops_mod

    # --- safetensors stub ---
    st_mod = types.ModuleType("safetensors")
    st_torch = types.ModuleType("safetensors.torch")
    _saved_files: dict[str, tuple[dict, dict | None]] = {}

    def _save_file(tensors, filename, metadata=None):
        _saved_files[filename] = (dict(tensors), dict(metadata) if metadata else None)

    st_torch.save_file = _save_file
    st_torch.load_file = lambda filename: {}
    st_torch._saved_files = _saved_files
    st_mod.torch = st_torch
    st_mod.safe_open = lambda *a, **kw: None
    sys.modules["safetensors"] = st_mod
    sys.modules["safetensors.torch"] = st_torch

    # --- mpmath stub ---
    mp_mod = types.ModuleType("mpmath")
    mp_lib = types.ModuleType("mpmath.libmp")
    mp_lib.int_types = (int,)
    mp_mod.libmp = mp_lib
    sys.modules["mpmath"] = mp_mod
    sys.modules["mpmath.libmp"] = mp_lib

    return True


class _FakeField:
    def __init__(self, name: str, val):
        self.name = name
        self._val = val
        if isinstance(val, str):
            self.parts = [val.encode("utf-8")]
            self.data = [0]
        else:
            self.parts = []
            self.data = []

    def contents(self):
        return self._val


class _FakeReader:
    def __init__(self, meta: dict, tensors: list):
        self.fields = {k: _FakeField(k, v) for k, v in meta.items()}
        self.tensors = tensors


class _FakeRawTensor:
    def __init__(self, name: str, arr: np.ndarray, tensor_type):
        self.name = name
        self.data = arr
        self.shape = np.array(arr.shape[::-1], dtype=np.int64)  # GGUF stores cols-first
        self.tensor_type = tensor_type


def check_syntax():
    files = [
        "convert.py",
        "make_tiny_qwen4_q4nx.py",
        "q4nx/constants.py",
        "q4nx/model_converter.py",
        "q4nx/models/__init__.py",
        "q4nx/models/qwen4_moe.py",
    ]
    for rel in files:
        py_compile.compile(os.path.join(HERE, rel), doraise=True)
    print(f"[PASS] Syntax check passed for {len(files)} Python files")


def check_config_and_tiny_checkpoint(tiny_dir: str):
    cfg_path = os.path.join(HERE, "configs", "qwen4_a3b.json")
    q4_cfg = json.load(open(cfg_path, encoding="utf-8"))
    assert q4_cfg["default_tensor_type"] == "Q4_K"
    assert q4_cfg["q4nx_config"]["row_block_size"] == 32
    assert q4_cfg["q4nx_config"]["col_block_size"] == 256

    # Build regexes for all allowed q4nx_name templates from configs/qwen4_a3b.json
    patterns = [
        re.compile("^" + re.escape(v["q4nx_name"]).replace(r"\{bid\}", r"(\d+)") + "$")
        for v in q4_cfg["name_map"].values()
    ]

    # Validate /tmp/tiny_qwen4_test artifacts
    from make_tiny_qwen4_q4nx import read_safetensors_header

    tiny_cfg = json.load(open(os.path.join(tiny_dir, "config.json"), encoding="utf-8"))
    tc = tiny_cfg["text_config"]
    assert tc["num_hidden_layers"] == 4
    assert tc["layer_types"] == ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    assert tc["ple_layer_ids"] == [2]
    assert tc["hidden_size"] == 64 and tc["hc_count"] == 4 and tc["hc_lowrank"] == 16
    assert tc["vocab_size"] == 256 and tc["eos_token_id"] == 2

    header, payload_bytes = read_safetensors_header(os.path.join(tiny_dir, "model.q4nx"))
    meta = header.get("__metadata__", {})
    assert meta.get("arch") == "qwen4_moe"
    tensor_names = sorted(k for k in header if k != "__metadata__")
    assert len(tensor_names) == 113, f"Expected 113 tensors, got {len(tensor_names)}"

    unmatched = [n for n in tensor_names if not any(p.match(n) for p in patterns)]
    assert not unmatched, f"Tensors in tiny model.q4nx not in configs/qwen4_a3b.json: {unmatched}"

    ref = json.load(open(os.path.join(tiny_dir, "reference_logits.json"), encoding="utf-8"))
    assert ref["prefill_and_decode"]["cache_vs_full_max_abs_diff"] < 1e-4
    assert ref["qsa_pruning_trace"]["cache_vs_full_max_abs_diff"] < 1e-4
    assert len(ref["prefill_and_decode"]["prefill"]["last_token"]["logits"]) == 256
    assert len(ref["prefill_and_decode"]["decode_steps"]) == 2

    # Check QSA pruning actually dropped a group in the 13+2 trace
    last_sel = ref["qsa_pruning_trace"]["decode_steps"][-1]["debug"]["layers"][3]["qsa_selected_indices"][0]
    assert len(last_sel) == 8 + 3, f"Expected 8 budget + 3 tail = 11 tokens, got {last_sel}"

    # Verify all logits are finite
    for step_logits in [ref["prefill_and_decode"]["prefill"]["last_token"]["logits"]] + [
        s["logits"] for s in ref["prefill_and_decode"]["decode_steps"]
    ]:
        arr = np.array(step_logits, dtype=np.float32)
        assert np.all(np.isfinite(arr)), "Non-finite logits found!"

    print(
        f"[PASS] configs/qwen4_a3b.json & {tiny_dir} verified "
        f"({len(tensor_names)} tensors matched, {payload_bytes} payload bytes, QSA pruned to {len(last_sel)} KV tokens)"
    )


def check_converter_logic():
    used_stubs = _install_stubs_if_needed()
    from gguf.constants import GGMLQuantizationType
    from q4nx.constants import ModelArch, ModelArchConfigs
    from q4nx.model_converter import get_model_arch_from_gguf
    from q4nx.models.qwen4_moe import QWEN4_A3B

    assert ModelArchConfigs[ModelArch.QWEN4_A3B] == "qwen4_a3b.json"

    # 1. Auto-detection & -f overrides
    r_qwen4 = _FakeReader({"general.architecture": "qwen4exp"}, [])
    assert get_model_arch_from_gguf(r_qwen4) == ModelArch.QWEN4_A3B
    for alias in ("qwen4", "qwen4exp", "qwen4_moe", "qwen4-moe"):
        assert get_model_arch_from_gguf(_FakeReader({"general.architecture": "llama"}, []), alias) == ModelArch.QWEN4_A3B
    r_mmproj = _FakeReader(
        {"general.architecture": "clip", "clip.vision.projection_dim": 2048, "general.basename": "Qwen4-35B-A3B"},
        [],
    )
    assert get_model_arch_from_gguf(r_mmproj) == ModelArch.QWEN4_A3B

    # 2. Construct a synthetic qwen4exp GGUF reader testing:
    #    - _is_full_attention_layer (tensor-based + metadata fallback)
    #    - _drop_mtp_tensors (blk.4.nextn.* + top-level nextn.*)
    #    - fused hc_attn_down_inject / hc_ffn_down_inject AND separate hc_attn_down / hc_attn_inject
    #    - per_layer_token_embd.weight preserved raw (Q8_0 uint8 bytes + metadata)
    #    - PLE norms (norm_key, norm_query, norm_conv) recognized as host BF16
    meta = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 5,  # 4 decoder + 1 MTP
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.embedding_length": 64,
        "qwen4exp.feed_forward_length": 32,
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.hyper_connection.count": 4,
        "qwen4exp.hyper_connection.low_rank": 16,
        "qwen4exp.attention.value_length": 32,
        "qwen4exp.ssm.state_size": 16,
        "qwen4exp.ssm.group_count": 2,
        "qwen4exp.ssm.time_step_rank": 4,
    }
    raw_ngram = np.arange(432 * 10, dtype=np.uint8).reshape(432, 10)
    down_inject_arr = np.arange(20 * 256, dtype=np.float32).reshape(20, 256)
    tensors = [
        _FakeRawTensor("token_embd.weight", np.zeros((256, 64), dtype=np.float32), GGMLQuantizationType.BF16),
        _FakeRawTensor("output.weight", np.zeros((256, 64), dtype=np.float32), GGMLQuantizationType.BF16),
        _FakeRawTensor("per_layer_token_embd.weight", raw_ngram, GGMLQuantizationType.Q8_0),
        _FakeRawTensor("blk.0.attn_qkv.weight", np.zeros((128, 64), dtype=np.float32), GGMLQuantizationType.BF16),
        _FakeRawTensor("blk.0.hc_attn_down_inject.weight", down_inject_arr, GGMLQuantizationType.BF16),
        _FakeRawTensor("blk.0.hc_ffn_down_inject.weight", down_inject_arr, GGMLQuantizationType.BF16),
        _FakeRawTensor("blk.1.hc_attn_down.weight", np.ones((16, 256), dtype=np.float32), GGMLQuantizationType.BF16),
        _FakeRawTensor("blk.1.hc_attn_inject.weight", np.full((4, 256), 2.0, dtype=np.float32), GGMLQuantizationType.BF16),
        _FakeRawTensor("blk.1.ple_norm_key.weight", np.zeros((256,), dtype=np.float32), GGMLQuantizationType.F32),
        _FakeRawTensor("blk.1.ple_norm_query.weight", np.zeros((256,), dtype=np.float32), GGMLQuantizationType.F32),
        _FakeRawTensor("blk.1.ple_norm_conv.weight", np.zeros((256,), dtype=np.float32), GGMLQuantizationType.F32),
        _FakeRawTensor("blk.1.ple_conv1d.weight", np.zeros((4, 256), dtype=np.float32), GGMLQuantizationType.F32),
        _FakeRawTensor("blk.3.attn_q.weight", np.zeros((128, 64), dtype=np.float32), GGMLQuantizationType.BF16),
        _FakeRawTensor("blk.3.indexer.q_proj.weight", np.zeros((32, 64), dtype=np.float32), GGMLQuantizationType.BF16),
        # MTP block (blk.4 + top-level nextn.*)
        _FakeRawTensor("blk.4.attn_q.weight", np.zeros((128, 64), dtype=np.float32), GGMLQuantizationType.BF16),
        _FakeRawTensor("blk.4.nextn.eh_proj.weight", np.zeros((64, 128), dtype=np.float32), GGMLQuantizationType.BF16),
        _FakeRawTensor("blk.4.nextn.hc_head_norm.weight", np.zeros((256,), dtype=np.float32), GGMLQuantizationType.F32),
        _FakeRawTensor("nextn.pre_projection.weight", np.zeros((64, 64), dtype=np.float32), GGMLQuantizationType.BF16),
    ]

    old_cwd = os.getcwd()
    try:
        os.chdir(HERE)
        conv = QWEN4_A3B(_FakeReader(meta, tensors))

        # Check _is_full_attention_layer (0,1,2 linear; 3 full; 2 has no tensors -> metadata fallback!)
        assert conv._is_full_attention_layer(0) is False
        assert conv._is_full_attention_layer(1) is False
        assert conv._is_full_attention_layer(2) is False
        assert conv._is_full_attention_layer(3) is True

        # Check _is_host_bf16_tensor on all PLE norms & non-host tensors
        for nm in (
            "model.layer.1.ple.norm_key.weight",
            "model.layer.1.ple.norm_query.weight",
            "model.layer.1.ple.norm_conv.weight",
            "model.layer.1.ple.conv1d.weight",
            "model.layer.1.ple.key_proj.weight",
            "model.layer.3.self_attn.indexer.q_proj.weight",
            "model.layer.3.self_attn.indexer.k_layernorm.weight",
            "model.layer.0.attn_hyper_connection.hc_norm.weight",
            "model.layer.0.shared_expert_gate.weight",
        ):
            assert conv._is_host_bf16_tensor(nm), f"Expected host BF16 for {nm}"
        for nm in (
            "model.ple.ngram_embedding.weight",
            "model.layer.0.moe_router.weight",
            "model.layer.3.self_attn.q_proj.weight",
            "lm_head.weight",
        ):
            assert not conv._is_host_bf16_tensor(nm), f"Did not expect host BF16 for {nm}"

        # Run convert() into a temp dir
        with tempfile.TemporaryDirectory() as tmpdir:
            conv.convert(tmpdir, weights_type="language")
            out = conv.q4nx_tensors

            # MTP tensors must be dropped (no model.layer.4.* or nextn.*)
            assert not any(k.startswith("model.layer.4.") or "nextn" in k for k in out), (
                f"MTP tensors leaked: {[k for k in out if k.startswith('model.layer.4.') or 'nextn' in k]}"
            )
            assert conv.num_layers == 4

            # Fused hc_attn_down_inject & hc_ffn_down_inject split cleanly
            d_attn = out["model.layer.0.attn_hyper_connection.input_mix_weight_down.weight"].numpy()
            i_attn = out["model.layer.0.attn_hyper_connection.block_inject_weight.weight"].numpy()
            assert d_attn.shape == (16, 256) and i_attn.shape == (4, 256)
            assert np.array_equal(d_attn, down_inject_arr[:16])
            assert np.array_equal(i_attn, down_inject_arr[16:])
            assert "model.layer.0.attn_hyper_connection.down_inject.weight" not in out

            # Separate hc_attn_down & hc_attn_inject kept cleanly
            assert out["model.layer.1.attn_hyper_connection.input_mix_weight_down.weight"].shape == (16, 256)
            assert out["model.layer.1.attn_hyper_connection.block_inject_weight.weight"].shape == (4, 256)

            # PLE conv1d transposed from [4, 256] -> [256, 4]
            assert out["model.layer.1.ple.conv1d.weight"].shape == (256, 4)

            # Raw row-wise n-gram table preserved verbatim without dequantizing
            ng = out["model.ple.ngram_embedding.weight"].numpy()
            assert ng.dtype == np.uint8 and np.array_equal(ng, raw_ngram)
            assert conv.q4nx_metadata["ple_ngram_ggml_type"] == "Q8_0"

            # Verify _drop_mtp_tensors when block_count does NOT count MTP (block_count=4, blk.4.nextn.*)
            meta_uncounted = dict(meta, **{"qwen4exp.block_count": 4})
            conv2 = QWEN4_A3B(_FakeReader(meta_uncounted, tensors))
            conv2._drop_mtp_tensors()
            assert conv2.num_layers == 4
            assert "blk.3.attn_q.weight" in conv2.gguf_tensors
            assert "blk.4.attn_q.weight" not in conv2.gguf_tensors
            assert "nextn.pre_projection.weight" not in conv2.gguf_tensors
    finally:
        os.chdir(old_cwd)

    print(f"[PASS] QWEN4_A3B converter logic unit checks passed (stubs={used_stubs})")


def main():
    tiny_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny_qwen4_test"
    check_syntax()
    check_config_and_tiny_checkpoint(tiny_dir)
    check_converter_logic()
    print("\nALL QWEN4 CONVERTER & PARITY CHECKS PASSED")


if __name__ == "__main__":
    main()

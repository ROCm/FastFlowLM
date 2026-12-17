#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""Self-check for the FastFlowLM PEFT LoRA converter."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file


_CONVERTER_PATH = Path(__file__).resolve().parent / "q4nx" / "lora_converter.py"
_SPEC = importlib.util.spec_from_file_location("flm_lora_converter_check", _CONVERTER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
LoraConverter = _MOD.LoraConverter
LoraModelSpec = _MOD.LoraModelSpec
FORMAT = _MOD.FORMAT
ALIGNMENT = _MOD.ALIGNMENT
DEFAULT_RANK_BLOCK = _MOD.DEFAULT_RANK_BLOCK
supported_lora_profiles = _MOD.supported_lora_profiles


def _make_e4b_base(base_dir: Path, hidden_size: int = 2560, num_layers: int = 42) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    global_layers = {5, 11, 17, 23, 29, 35, 41}
    config = {
        "model_type": "gemma4_text",
        "hidden_size": hidden_size,
        "intermediate_size": 10240,
        "num_hidden_layers": num_layers,
        "num_kv_shared_layers": 18,
        "use_double_wide_mlp": False,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "global_head_dim": 512,
        "layer_types": [
            "full_attention" if i in global_layers else "sliding_attention"
            for i in range(num_layers)
        ],
    }
    (base_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _write_adapter(
    adapter_dir: Path,
    tensors: dict[str, torch.Tensor],
    *,
    rank: int = 16,
    alpha: float = 32.0,
    use_rslora: bool = False,
    base_name: str = "google/gemma-4-E4B-it",
    extra_config: dict | None = None,
) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "bias": "none",
        "base_model_name_or_path": base_name,
    }
    if extra_config:
        cfg.update(extra_config)
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save_file(tensors, str(adapter_dir / "adapter_model.safetensors"))


def _unpack_a(raw: bytes, rank: int, in_features: int) -> torch.Tensor:
    t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(
        rank // DEFAULT_RANK_BLOCK, in_features // 256, 256, DEFAULT_RANK_BLOCK
    )
    return t.permute(0, 3, 1, 2).reshape(rank, in_features).contiguous()


def _unpack_b(raw: bytes, rank: int, out_features: int) -> torch.Tensor:
    t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(
        out_features // 32, rank // DEFAULT_RANK_BLOCK, DEFAULT_RANK_BLOCK, 32
    )
    return t.permute(0, 3, 1, 2).reshape(out_features, rank).contiguous()


class TestLoraConverter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.base_dir = self.root / "Gemma4-E4B-IT-NPU2"
        _make_e4b_base(self.base_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _sample_language_tensors(self, rank: int, seed: int = 0) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        return {
            # Layer 0 (SWA, non-skip): Q (2560->2048), K (2560->512)
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight":
                torch.randn((rank, 2560), generator=gen, dtype=torch.bfloat16),
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight":
                torch.randn((2048, rank), generator=gen, dtype=torch.bfloat16) * 0.1,
            "base_model.model.model.language_model.layers.0.self_attn.k_proj.lora_A.weight":
                torch.randn((rank, 2560), generator=gen, dtype=torch.bfloat16),
            "base_model.model.model.language_model.layers.0.self_attn.k_proj.lora_B.weight":
                torch.randn((512, rank), generator=gen, dtype=torch.bfloat16) * 0.1,
            # Layer 5 (Global, non-skip): Q (2560->4096), O (4096->2560), down (10240->2560)
            "base_model.model.model.language_model.layers.5.self_attn.q_proj.lora_A.weight":
                torch.randn((rank, 2560), generator=gen, dtype=torch.bfloat16),
            "base_model.model.model.language_model.layers.5.self_attn.q_proj.lora_B.weight":
                torch.randn((4096, rank), generator=gen, dtype=torch.bfloat16) * 0.1,
            "base_model.model.model.language_model.layers.5.self_attn.o_proj.lora_A.weight":
                torch.randn((rank, 4096), generator=gen, dtype=torch.bfloat16),
            "base_model.model.model.language_model.layers.5.self_attn.o_proj.lora_B.weight":
                torch.randn((2560, rank), generator=gen, dtype=torch.bfloat16) * 0.1,
            "base_model.model.model.language_model.layers.5.mlp.down_proj.lora_A.weight":
                torch.randn((rank, 10240), generator=gen, dtype=torch.bfloat16),
            "base_model.model.model.language_model.layers.5.mlp.down_proj.lora_B.weight":
                torch.randn((2560, rank), generator=gen, dtype=torch.bfloat16) * 0.1,
            # Layer 24 (SWA, shared-KV skip): K present but must be marked active=False
            "base_model.model.model.language_model.layers.24.self_attn.k_proj.lora_A.weight":
                torch.randn((rank, 2560), generator=gen, dtype=torch.bfloat16),
            "base_model.model.model.language_model.layers.24.self_attn.k_proj.lora_B.weight":
                torch.randn((512, rank), generator=gen, dtype=torch.bfloat16) * 0.1,
            "base_model.model.model.language_model.layers.24.self_attn.q_proj.lora_A.weight":
                torch.randn((rank, 2560), generator=gen, dtype=torch.bfloat16),
            "base_model.model.model.language_model.layers.24.self_attn.q_proj.lora_B.weight":
                torch.randn((2048, rank), generator=gen, dtype=torch.bfloat16) * 0.1,
        }

    def test_roundtrip_standard_and_rslora_and_masks(self) -> None:
        self.assertEqual(supported_lora_profiles(), ["gemma4-e4b"])
        for rank, use_rslora in ((8, False), (16, True), (32, False), (64, True)):
            with self.subTest(rank=rank, use_rslora=use_rslora):
                src_tensors = self._sample_language_tensors(rank, seed=rank)
                adapter_dir = self.root / f"adapter_r{rank}_{int(use_rslora)}"
                out_dir = self.root / f"out_r{rank}_{int(use_rslora)}"
                _write_adapter(
                    adapter_dir, src_tensors, rank=rank, alpha=32.0,
                    use_rslora=use_rslora, base_name="/local/custom_checkpoint",
                )

                manifest = LoraConverter(self.base_dir, adapter_dir).convert(out_dir)
                self.assertEqual(manifest["format"], FORMAT)
                self.assertEqual(manifest["format"], "fastflowlm_lora")
                self.assertEqual(manifest["version"], 1)
                self.assertEqual(manifest["arch"], "gemma4_text")
                self.assertEqual(manifest["base_model"], "gemma4-e4b")
                self.assertEqual(manifest["projections"], ["q", "k", "v", "o", "gate", "up", "down"])
                self.assertEqual(manifest["components"], ["language"])
                self.assertEqual(manifest["use_rslora"], use_rslora)
                self.assertNotIn("adapter_sha256", manifest)
                self.assertNotIn("base_fingerprint", manifest)
                expected_scale = (32.0 / math.sqrt(rank)) if use_rslora else (32.0 / rank)
                self.assertAlmostEqual(manifest["scale"], expected_scale, places=6)

                self.assertEqual(manifest["layers"][0]["enable_mask"], 0b0000011)
                self.assertEqual(manifest["layers"][5]["enable_mask"], (1 << 0) | (1 << 3) | (1 << 6))
                self.assertEqual(manifest["layers"][24]["enable_mask"], 1 << 0)
                self.assertEqual(manifest["layers"][1]["enable_mask"], 0)
                self.assertEqual(manifest["layers"][1]["bytes"], ALIGNMENT)

                blob = (out_dir / "adapter.bin").read_bytes()
                self.assertEqual(len(blob), manifest["adapter_bytes"])
                for t in manifest["tensors"]:
                    self.assertEqual(t["a_offset"] % ALIGNMENT, 0)
                    self.assertEqual(t["b_offset"] % ALIGNMENT, 0)
                    self.assertLessEqual(t["b_offset"] + t["b_bytes"], len(blob))
                by_name = {t["name"]: t for t in manifest["tensors"]}
                self.assertFalse(by_name["language.layer_24.k"]["active"])
                self.assertTrue(by_name["language.layer_24.q"]["active"])

                t5o = by_name["language.layer_5.o"]
                a_unpacked = _unpack_a(
                    blob[t5o["a_offset"]:t5o["a_offset"] + t5o["a_bytes"]], rank, 4096
                )
                b_unpacked = _unpack_b(
                    blob[t5o["b_offset"]:t5o["b_offset"] + t5o["b_bytes"]], rank, 2560
                )
                src_a = src_tensors["base_model.model.model.language_model.layers.5.self_attn.o_proj.lora_A.weight"]
                src_b = src_tensors["base_model.model.model.language_model.layers.5.self_attn.o_proj.lora_B.weight"]
                self.assertTrue(torch.equal(a_unpacked, src_a.to(torch.bfloat16)))
                expected_b = (src_b.float() * expected_scale).to(torch.bfloat16)
                self.assertTrue(torch.equal(b_unpacked, expected_b))

    def test_deterministic_reproducibility(self) -> None:
        tensors = self._sample_language_tensors(16, seed=7)
        adapter_dir = self.root / "det_adapter"
        _write_adapter(adapter_dir, tensors, rank=16, alpha=32.0)
        out1 = self.root / "det_out1"
        out2 = self.root / "det_out2"
        LoraConverter(self.base_dir, adapter_dir).convert(out1)
        LoraConverter(self.base_dir, adapter_dir).convert(out2)
        self.assertEqual((out1 / "adapter.bin").read_bytes(), (out2 / "adapter.bin").read_bytes())
        self.assertEqual((out1 / "adapter.json").read_bytes(), (out2 / "adapter.json").read_bytes())

    def test_zero_multimodal_placeholders_are_skipped(self) -> None:
        tensors = self._sample_language_tensors(8, seed=1)
        tensors["base_model.model.model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.lora_A.weight"] = (
            torch.randn((8, 768), dtype=torch.bfloat16)
        )
        tensors["base_model.model.model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.lora_B.weight"] = (
            torch.zeros((768, 8), dtype=torch.bfloat16)
        )
        tensors["base_model.model.model.audio_tower.layers.0.self_attn.q_proj.linear.lora_A.weight"] = (
            torch.randn((8, 1024), dtype=torch.bfloat16)
        )
        tensors["base_model.model.model.audio_tower.layers.0.self_attn.q_proj.linear.lora_B.weight"] = (
            torch.zeros((1024, 8), dtype=torch.bfloat16)
        )
        adapter_dir = self.root / "zero_mm"
        out_dir = self.root / "zero_mm_out"
        _write_adapter(adapter_dir, tensors, rank=8, alpha=16.0)

        conv = LoraConverter(self.base_dir, adapter_dir)
        manifest = conv.convert(out_dir)
        self.assertEqual(conv.skipped_tensors, 4)
        self.assertEqual(manifest["components"], ["language"])

    def test_nonzero_multimodal_lora_is_rejected(self) -> None:
        tensors = self._sample_language_tensors(8, seed=2)
        tensors["base_model.model.model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.lora_A.weight"] = (
            torch.randn((8, 768), dtype=torch.bfloat16)
        )
        tensors["base_model.model.model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.lora_B.weight"] = (
            torch.ones((768, 8), dtype=torch.bfloat16) * 0.01
        )
        adapter_dir = self.root / "nz_mm"
        _write_adapter(adapter_dir, tensors, rank=8, alpha=16.0)
        with self.assertRaisesRegex(ValueError, "non-zero vision/audio"):
            LoraConverter(self.base_dir, adapter_dir).convert(self.root / "nz_mm_out")

    def test_rejects_unsupported_configs_and_geometries(self) -> None:
        tensors = self._sample_language_tensors(8, seed=3)
        bad_cases = [
            ("bad_rank", {"r": 12}, "Unsupported LoRA rank"),
            ("dora", {"use_dora": True}, "use_dora"),
            ("qalora", {"use_qalora": True}, "use_qalora"),
            ("bias", {"bias": "all"}, "bias"),
            ("rank_pattern", {"rank_pattern": {"q_proj": 16}}, "rank_pattern"),
            ("modules_to_save", {"modules_to_save": ["lm_head"]}, "modules_to_save"),
        ]
        for label, extra, pattern in bad_cases:
            with self.subTest(case=label):
                ad = self.root / f"bad_{label}"
                _write_adapter(ad, tensors, rank=8, alpha=16.0, extra_config=extra)
                with self.assertRaisesRegex(ValueError, pattern):
                    LoraConverter(self.base_dir, ad)

        e2b_base = self.root / "e2b_base"
        _make_e4b_base(e2b_base, hidden_size=1536, num_layers=35)
        ad = self.root / "ok_ad"
        _write_adapter(ad, tensors, rank=8, alpha=16.0)
        with self.assertRaisesRegex(ValueError, "supported profiles: gemma4-e4b"):
            LoraConverter(e2b_base, ad)

    def test_rejects_unpaired_and_nonfinite(self) -> None:
        tensors = self._sample_language_tensors(8, seed=4)
        unpaired = dict(tensors)
        del unpaired["base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight"]
        ad = self.root / "unpaired"
        _write_adapter(ad, unpaired, rank=8, alpha=16.0)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            LoraConverter(self.base_dir, ad).convert(self.root / "unpaired_out")

        nan_tensors = dict(tensors)
        bad = nan_tensors["base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight"].clone()
        bad[0, 0] = float("nan")
        nan_tensors["base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight"] = bad
        ad_nan = self.root / "nan_ad"
        _write_adapter(ad_nan, nan_tensors, rank=8, alpha=16.0)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            LoraConverter(self.base_dir, ad_nan).convert(self.root / "nan_out")

    def test_hf_nested_text_config_is_accepted(self) -> None:
        hf_base = self.root / "hf_gemma4_e4b"
        hf_base.mkdir()
        flat = json.loads((self.base_dir / "config.json").read_text(encoding="utf-8"))
        nested = {"model_type": "gemma4", "text_config": flat}
        (hf_base / "config.json").write_text(json.dumps(nested, indent=2) + "\n", encoding="utf-8")

        ad = self.root / "hf_ad"
        _write_adapter(ad, self._sample_language_tensors(8, seed=11), rank=8, alpha=16.0)
        manifest = LoraConverter(hf_base, ad).convert(self.root / "hf_out")
        self.assertEqual(manifest["base_model"], "gemma4-e4b")

    def test_custom_model_spec_extensibility(self) -> None:
        class _ToyDenseSpec(LoraModelSpec, register=False):
            profile = "toy-dense-2l"
            arch = "toy_dense"
            _RE = re.compile(r"layers\.(\d+)\.self_attn\.(q|o)_proj\.lora_([AB])\.weight$")

            @classmethod
            def matches(cls, base_config: dict) -> bool:
                return base_config.get("model_type") == "toy_dense"

            def num_layers(self) -> int:
                return int(self.base_config["num_hidden_layers"])

            def projection_dims(self, layer: int, projection: str) -> tuple[int, int, bool]:
                return (512, 512, True)

            def parse_tensor_key(self, key: str):
                match = self._RE.search(key)
                if not match:
                    raise ValueError(f"Unsupported adapter tensor: {key}")
                return int(match.group(1)), match.group(2), match.group(3).lower()

        toy_base = self.root / "toy_base"
        toy_base.mkdir()
        toy_cfg = {"model_type": "toy_dense", "hidden_size": 512, "num_hidden_layers": 2}
        (toy_base / "config.json").write_text(json.dumps(toy_cfg) + "\n", encoding="utf-8")

        gen = torch.Generator().manual_seed(99)
        toy_tensors = {
            "base_model.model.layers.1.self_attn.q_proj.lora_A.weight":
                torch.randn((8, 512), generator=gen, dtype=torch.bfloat16),
            "base_model.model.layers.1.self_attn.q_proj.lora_B.weight":
                torch.randn((512, 8), generator=gen, dtype=torch.bfloat16) * 0.1,
        }
        toy_adapter = self.root / "toy_adapter"
        _write_adapter(toy_adapter, toy_tensors, rank=8, alpha=16.0, base_name="org/toy-dense")

        out_dir = self.root / "toy_out"
        manifest = LoraConverter(toy_base, toy_adapter, spec=_ToyDenseSpec(toy_cfg)).convert(out_dir)
        self.assertEqual(manifest["format"], "fastflowlm_lora")
        self.assertEqual(manifest["arch"], "toy_dense")
        self.assertEqual(manifest["base_model"], "toy-dense-2l")
        self.assertEqual(manifest["layers"][0]["enable_mask"], 0)
        self.assertEqual(manifest["layers"][1]["enable_mask"], 1)
        self.assertEqual(supported_lora_profiles(), ["gemma4-e4b"])


if __name__ == "__main__":
    unittest.main()

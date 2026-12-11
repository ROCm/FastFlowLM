# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""PEFT LoRA converter for FastFlowLM NPU packages.

The generated package is independent of the base model.q4nx file so the base
Q4_1 weights stay untouched. Canonical A matrices are packed K-major in
[rank_blocks, K/k_tile, k_tile, rank_block] BF16 order, and alpha-scaled B
matrices are packed in [N/n_tile, rank_blocks, rank_block, n_tile] BF16 order.
Every layer and tensor starts on a 4096-byte boundary for direct NPU DMA.

Model-specific geometry, key parsing, and skip rules live in registered
LoraModelSpec subclasses; only models with verified NPU LoRA runtime support
are registered here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type

import torch
from safetensors import safe_open


FORMAT = "fastflowlm_lora"
VERSION = 1
ALIGNMENT = 4096
DEFAULT_PROJECTIONS: Tuple[str, ...] = ("q", "k", "v", "o", "gate", "up", "down")
DEFAULT_SUPPORTED_RANKS = frozenset({8, 16, 32, 64})
DEFAULT_RANK_BLOCK = 8
DEFAULT_K_TILE = 256
DEFAULT_N_TILE = 32

_LORA_SPEC_REGISTRY: List[Type["LoraModelSpec"]] = []


def _align(value: int, alignment: int = ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


def _bf16_bytes(tensor: torch.Tensor) -> bytes:
    tensor = tensor.to(dtype=torch.bfloat16, device="cpu").contiguous()
    if not torch.isfinite(tensor).all().item():
        raise ValueError("LoRA weights overflow BF16 after conversion/scaling")
    return tensor.view(torch.uint8).numpy().tobytes()


class LoraModelSpec(ABC):
    """Model-specific contract for converting PEFT LoRA weights to FastFlowLM."""

    profile: str = ""
    arch: str = ""
    projections: Tuple[str, ...] = DEFAULT_PROJECTIONS
    supported_ranks: frozenset[int] = DEFAULT_SUPPORTED_RANKS
    rank_block: int = DEFAULT_RANK_BLOCK
    k_tile: int = DEFAULT_K_TILE
    n_tile: int = DEFAULT_N_TILE
    components: Tuple[str, ...] = ("language",)

    def __init_subclass__(cls, register: bool = True, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if register and cls.profile:
            _LORA_SPEC_REGISTRY.append(cls)

    def __init__(self, base_config: dict) -> None:
        self.base_config = base_config

    @classmethod
    @abstractmethod
    def matches(cls, base_config: dict) -> bool:
        """Return True if base_config matches this model profile."""

    @abstractmethod
    def num_layers(self) -> int:
        """Return the number of transformer layers in the target tower."""

    @abstractmethod
    def projection_dims(self, layer: int, projection: str) -> Tuple[int, int, bool]:
        """Return (in_features, out_features, active) for a layer projection."""

    @abstractmethod
    def parse_tensor_key(self, key: str) -> Optional[Tuple[int, str, str]]:
        """Parse a PEFT tensor key into (layer, projection, 'a'|'b'), or None if skipped."""

    def handle_skipped_tensor(self, key: str, tensor: torch.Tensor) -> bool:
        """Validate a non-target tensor; return True to skip or raise ValueError."""
        raise ValueError(f"Unsupported adapter tensor: {key}")

    def a_layout_name(self) -> str:
        return f"rank_blocks,k_blocks_{self.k_tile},k_{self.k_tile},rank_{self.rank_block}"

    def b_layout_name(self) -> str:
        return f"out_blocks_{self.n_tile},rank_blocks,rank_{self.rank_block},out_{self.n_tile}"


class Gemma4ELoraSpec(LoraModelSpec):
    """Language-tower LoRA specification for Gemma4-E4B (2560 hidden, 42 layers)."""

    profile = "gemma4-e4b"
    arch = "gemma4_text"
    _MODEL_TYPES = frozenset({"gemma4_text", "gemma4"})
    _GEOMETRY = (2560, 42)
    _MULTIMODAL_RE = re.compile(
        r"(?:^|\.)(?:vision_tower|audio_tower)\..*\.lora_([AB])\.weight$"
    )
    _LANGUAGE_RE = re.compile(
        r"(?:^|\.)(?:language_model\.)?layers\.(\d+)\."
        r"(?:self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)\."
        r"lora_([AB])\.weight$"
    )

    def __init__(self, base_config: dict) -> None:
        super().__init__(base_config)
        text_cfg = base_config.get("text_config", base_config)
        self.layers = int(text_cfg["num_hidden_layers"])
        self.hidden = int(text_cfg["hidden_size"])
        self.intermediate = int(text_cfg["intermediate_size"])
        self.non_skip_layers = self.layers - int(text_cfg.get("num_kv_shared_layers", 0))
        self.double_wide = bool(text_cfg.get("use_double_wide_mlp", False))
        self.layer_types = text_cfg["layer_types"]
        self.num_heads = int(text_cfg["num_attention_heads"])
        self.num_kv_heads = int(text_cfg["num_key_value_heads"])
        self.swa_head_dim = int(text_cfg["head_dim"])
        self.global_head_dim = int(text_cfg["global_head_dim"])

    @classmethod
    def matches(cls, base_config: dict) -> bool:
        if base_config.get("model_type") not in cls._MODEL_TYPES:
            return False
        text_cfg = base_config.get("text_config", base_config)
        geometry = (
            int(text_cfg.get("hidden_size", 0)),
            int(text_cfg.get("num_hidden_layers", 0)),
        )
        return geometry == cls._GEOMETRY

    def num_layers(self) -> int:
        return self.layers

    def projection_dims(self, layer: int, projection: str) -> Tuple[int, int, bool]:
        is_global = self.layer_types[layer] == "full_attention"
        head_dim = self.global_head_dim if is_global else self.swa_head_dim
        q_dim = self.num_heads * head_dim
        kv_dim = self.num_kv_heads * head_dim
        mlp_dim = self.intermediate * (2 if self.double_wide and layer >= self.non_skip_layers else 1)
        dims = {
            "q": (self.hidden, q_dim),
            "k": (self.hidden, kv_dim),
            "v": (self.hidden, kv_dim),
            "o": (q_dim, self.hidden),
            "gate": (self.hidden, mlp_dim),
            "up": (self.hidden, mlp_dim),
            "down": (mlp_dim, self.hidden),
        }
        in_features, out_features = dims[projection]
        active = not (projection in {"k", "v"} and layer >= self.non_skip_layers)
        return in_features, out_features, active

    def parse_tensor_key(self, key: str) -> Optional[Tuple[int, str, str]]:
        if self._MULTIMODAL_RE.search(key):
            return None
        match = self._LANGUAGE_RE.search(key)
        if not match:
            raise ValueError(f"Unsupported adapter tensor: {key}")
        layer = int(match.group(1))
        projection = match.group(2) or match.group(3)
        matrix = match.group(4).lower()
        return layer, projection, matrix

    def handle_skipped_tensor(self, key: str, tensor: torch.Tensor) -> bool:
        mm = self._MULTIMODAL_RE.search(key)
        if not mm:
            raise ValueError(f"Unsupported adapter tensor: {key}")
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"Non-finite values in {key}")
        if mm.group(1) == "B" and tensor.numel() > 0 and tensor.abs().max().item() > 0.0:
            raise ValueError(
                f"Adapter contains non-zero vision/audio LoRA weights ({key}); "
                f"only {self.profile} language-tower LoRA is supported"
            )
        return True


def supported_lora_profiles() -> List[str]:
    """Return all model profiles currently supported by the LoRA converter."""
    return [spec_cls.profile for spec_cls in _LORA_SPEC_REGISTRY]


def resolve_lora_spec(base_config: dict) -> LoraModelSpec:
    """Select the registered LoraModelSpec matching base_config."""
    matches = [spec_cls for spec_cls in _LORA_SPEC_REGISTRY if spec_cls.matches(base_config)]
    if len(matches) == 1:
        return matches[0](base_config)
    if len(matches) > 1:
        names = ", ".join(cls.profile for cls in matches)
        raise ValueError(f"Ambiguous LoRA model specs matched base config: {names}")
    model_type = base_config.get("model_type")
    text_cfg = base_config.get("text_config", base_config)
    geometry = (
        int(text_cfg.get("hidden_size", 0)),
        int(text_cfg.get("num_hidden_layers", 0)),
    )
    supported = ", ".join(supported_lora_profiles())
    raise ValueError(
        f"Unsupported base model for LoRA conversion (model_type={model_type!r}, "
        f"geometry={geometry}); supported profiles: {supported}"
    )


class LoraConverter:
    """Generic PEFT LoRA converter parameterized by a LoraModelSpec."""

    def __init__(
        self,
        base_model_dir: Path,
        adapter_dir: Path,
        spec: Optional[LoraModelSpec] = None,
    ):
        self.base_model_dir = base_model_dir.resolve()
        self.adapter_dir = adapter_dir.resolve()
        self.base_config_path = self.base_model_dir / "config.json"
        self.adapter_config_path = self.adapter_dir / "adapter_config.json"
        self.adapter_weights_path = self.adapter_dir / "adapter_model.safetensors"

        for path in (
            self.base_config_path,
            self.adapter_config_path,
            self.adapter_weights_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(path)

        self.base_config = json.loads(self.base_config_path.read_text(encoding="utf-8"))
        self.adapter_config = json.loads(self.adapter_config_path.read_text(encoding="utf-8"))
        self.spec = spec if spec is not None else resolve_lora_spec(self.base_config)
        self._validate_adapter_config()

        self.rank = int(self.adapter_config["r"])
        self.alpha = float(self.adapter_config["lora_alpha"])
        self.use_rslora = bool(self.adapter_config.get("use_rslora", False))
        self.scale = (self.alpha / math.sqrt(self.rank)) if self.use_rslora else (self.alpha / self.rank)
        self.layers = self.spec.num_layers()
        self.skipped_tensors = 0

    def _validate_adapter_config(self) -> None:
        adapter = self.adapter_config
        if str(adapter.get("peft_type", "")).upper() != "LORA":
            raise ValueError("adapter peft_type must be LORA")
        rank = int(adapter.get("r", 0))
        if rank not in self.spec.supported_ranks or rank % self.spec.rank_block != 0:
            raise ValueError(
                f"Unsupported LoRA rank {rank}; expected one of {sorted(self.spec.supported_ranks)}"
            )
        if not math.isfinite(float(adapter.get("lora_alpha", float("nan")))):
            raise ValueError("lora_alpha must be finite")
        if adapter.get("rank_pattern"):
            raise ValueError("rank_pattern is not supported")
        if adapter.get("alpha_pattern"):
            raise ValueError("alpha_pattern is not supported")
        if adapter.get("bias", "none") != "none" or adapter.get("lora_bias", False):
            raise ValueError("LoRA bias is not supported")
        for key in ("use_dora", "use_qalora"):
            if adapter.get(key, False):
                raise ValueError(f"{key} is not supported")
        if adapter.get("modules_to_save"):
            raise ValueError("modules_to_save is not supported")
        if adapter.get("layer_replication"):
            raise ValueError("layer_replication is not supported")

    def _load_pairs(self) -> Dict[Tuple[int, str], Dict[str, torch.Tensor]]:
        pairs: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}
        self.skipped_tensors = 0

        with safe_open(str(self.adapter_weights_path), framework="pt", device="cpu") as tensors:
            for key in sorted(tensors.keys()):
                parsed = self.spec.parse_tensor_key(key)
                if parsed is None:
                    value = tensors.get_tensor(key)
                    if self.spec.handle_skipped_tensor(key, value):
                        self.skipped_tensors += 1
                    continue

                layer, projection, matrix = parsed
                if not 0 <= layer < self.layers:
                    raise ValueError(f"Layer index out of range in {key}")
                pair = pairs.setdefault((layer, projection), {})
                if matrix in pair:
                    raise ValueError(f"Duplicate LoRA {matrix.upper()} tensor for layer {layer} {projection}")
                value = tensors.get_tensor(key)
                if not torch.isfinite(value).all().item():
                    raise ValueError(f"Non-finite values in {key}")
                pair[matrix] = value

        if not pairs:
            raise ValueError(f"Adapter contains no supported LoRA tensors for {self.spec.profile}")

        for (layer, projection), pair in sorted(pairs.items()):
            if set(pair) != {"a", "b"}:
                raise ValueError(f"Unpaired LoRA tensors for layer {layer} {projection}")
            in_features, out_features, _ = self.spec.projection_dims(layer, projection)
            if tuple(pair["a"].shape) != (self.rank, in_features):
                raise ValueError(
                    f"A shape mismatch at layer {layer} {projection}: "
                    f"got {tuple(pair['a'].shape)}, expected {(self.rank, in_features)}"
                )
            if tuple(pair["b"].shape) != (out_features, self.rank):
                raise ValueError(
                    f"B shape mismatch at layer {layer} {projection}: "
                    f"got {tuple(pair['b'].shape)}, expected {(out_features, self.rank)}"
                )
            if in_features % self.spec.k_tile or out_features % self.spec.n_tile:
                raise ValueError(f"Unsupported unaligned shape at layer {layer} {projection}")
        return pairs

    def _pack_a(self, tensor: torch.Tensor) -> bytes:
        # [R, K] -> [R/rank_block, K/k_tile, k_tile, rank_block], K-major within each rank block.
        rb = self.spec.rank_block
        kt = self.spec.k_tile
        packed = tensor.reshape(self.rank // rb, rb, -1, kt)
        packed = packed.permute(0, 2, 3, 1).contiguous()
        return _bf16_bytes(packed)

    def _pack_b(self, tensor: torch.Tensor) -> bytes:
        # [N, R] -> [N/n_tile, R/rank_block, rank_block, n_tile], rank-major within each output shard.
        rb = self.spec.rank_block
        nt = self.spec.n_tile
        scaled = tensor.float() * self.scale
        packed = scaled.reshape(-1, nt, self.rank // rb, rb)
        packed = packed.permute(0, 2, 3, 1).contiguous()
        return _bf16_bytes(packed)

    def convert(self, output_dir: Path) -> dict:
        pairs = self._load_pairs()
        output_dir = output_dir.resolve()
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent))
        rb = self.spec.rank_block
        try:
            binary_path = temp_dir / "adapter.bin"
            manifest = {
                "format": FORMAT,
                "version": VERSION,
                "adapter_id": self.adapter_dir.name,
                "arch": self.spec.arch,
                "base_model": self.spec.profile,
                "projections": list(self.spec.projections),
                "rank": self.rank,
                "rank_block_size": rb,
                "rank_blocks": self.rank // rb,
                "alpha": self.alpha,
                "use_rslora": self.use_rslora,
                "scale": self.scale,
                "scale_fused_to_b": True,
                "dtype": "bf16",
                "alignment": ALIGNMENT,
                "components": list(self.spec.components),
                "num_layers": self.layers,
                "layers": [],
                "tensors": [],
            }

            offset = 0
            a_layout = self.spec.a_layout_name()
            b_layout = self.spec.b_layout_name()
            with binary_path.open("wb") as binary:
                for layer in range(self.layers):
                    layer_start = _align(offset)
                    if layer_start != offset:
                        binary.write(b"\0" * (layer_start - offset))
                    offset = layer_start
                    layer_entry = {"layer": layer, "offset": layer_start, "bytes": 0, "enable_mask": 0}

                    for bit, projection in enumerate(self.spec.projections):
                        pair = pairs.get((layer, projection))
                        if pair is None:
                            continue
                        in_features, out_features, active = self.spec.projection_dims(layer, projection)
                        a_data = self._pack_a(pair["a"])
                        b_data = self._pack_b(pair["b"])

                        a_offset = _align(offset)
                        if a_offset != offset:
                            binary.write(b"\0" * (a_offset - offset))
                        binary.write(a_data)
                        offset = a_offset + len(a_data)

                        b_offset = _align(offset)
                        if b_offset != offset:
                            binary.write(b"\0" * (b_offset - offset))
                        binary.write(b_data)
                        offset = b_offset + len(b_data)

                        if active:
                            layer_entry["enable_mask"] |= 1 << bit
                        manifest["tensors"].append({
                            "name": f"language.layer_{layer}.{projection}",
                            "layer": layer,
                            "projection": projection,
                            "active": active,
                            "in_features": in_features,
                            "out_features": out_features,
                            "rank": self.rank,
                            "rank_blocks": self.rank // rb,
                            "a_offset": a_offset,
                            "a_bytes": len(a_data),
                            "a_layout": a_layout,
                            "b_offset": b_offset,
                            "b_bytes": len(b_data),
                            "b_layout": b_layout,
                        })

                    layer_entry["bytes"] = _align(offset) - layer_start
                    if layer_entry["bytes"] == 0:
                        # Runtime BOs cannot be zero-sized; keep one page so layer indexing stays stable.
                        layer_entry["bytes"] = ALIGNMENT
                    target_end = layer_start + layer_entry["bytes"]
                    if target_end > offset:
                        binary.write(b"\0" * (target_end - offset))
                    offset = target_end
                    manifest["layers"].append(layer_entry)

            manifest["adapter_bytes"] = offset
            (temp_dir / "adapter.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8"
            )

            output_dir.mkdir(parents=True, exist_ok=True)
            os.replace(temp_dir / "adapter.bin", output_dir / "adapter.bin")
            os.replace(temp_dir / "adapter.json", output_dir / "adapter.json")
            return manifest
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

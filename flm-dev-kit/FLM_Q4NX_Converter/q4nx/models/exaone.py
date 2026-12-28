# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch
from gguf import GGUFReader


class Exaone(__Q4NX_Converter, model_arch=ModelArch.EXAONE):
    """EXAONE 3.5: dense Llama-style decoder with a tied embedding.

    `model.embed_tokens.weight` is BF16 (pass -e <the safetensors shard holding transformer.wte.weight>) and
    `lm_head.weight` is its copy in the config's default type (Q8_0). Every other tensor keeps its GGUF type.
    """

    def __init__(self, gguf_reader: GGUFReader):
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()

    def convert(self, q4nx_path: str, weights_type: str = "language"):
        if weights_type != "language":
            raise ValueError("EXAONE 3.5 is text only")
        if self._has_lm_head():
            raise ValueError("EXAONE 3.5 is expected to have a tied embedding (no output.weight)")
        self.q4nx_tensors = {}

        embd = self.gguf_tensors["token_embd.weight"]
        head_type = embd.get_used_quantization_type(self.default_tensor_type)
        self.q4nx_tensors["lm_head.weight"] = self._pack(*embd.unpack(self.default_tensor_type), tensor_type=head_type)

        vocab_size, hidden_size = embd.shape[1], embd.shape[0]      # GGUF dims are (cols, rows)
        table = self._load_bf16_embedding(vocab_size, hidden_size)
        if table is None:
            raise ValueError("pass -e <safetensors with transformer.wte.weight>: the embedding ships as BF16")
        self.q4nx_tensors[self.forward_name_map["token_embd.weight"]] = table

        for t in self.gguf_tensors.values():
            # rope_freqs holds the llama3 scale factors; the engine computes them from config.json
            if t.name in ("token_embd.weight", "rope_freqs.weight"):
                continue
            if t.name not in self.forward_name_map:
                raise ValueError(f"No name mapping for {t.name}: not an EXAONE 3.5 GGUF")
            target = t.get_used_quantization_type(self.tensor_q4nx_type_map[t.name])
            unpacked = t.unpack(self.tensor_q4nx_type_map[t.name])
            self.q4nx_tensors[self.forward_name_map[t.name]] = self._pack(*unpacked, tensor_type=target)

        self._export_q4nx_tensors(q4nx_path)
        self._extract_tokenizer_json(q4nx_path)

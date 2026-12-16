# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Prompt ids for test_flm (chat template, no thinking), or ids back to text.

  python -I test/tok.py enc "<text>" <out.txt>    |    python -I test/tok.py dec <ids...>
Reads $MODEL_DIR/tokenizer.json (pip package `tokenizers`).
"""
import os
import sys

from tokenizers import Tokenizer

t = Tokenizer.from_file(os.path.join(os.environ["MODEL_DIR"], "tokenizer.json"))
if sys.argv[1] == "enc":
    text = "<|im_start|>user\n" + sys.argv[2] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids = t.encode(text, add_special_tokens=False).ids
    with open(sys.argv[3], "w") as f:
        f.write(" ".join(map(str, ids)) + "\n")
    print(len(ids), "ids")
else:
    print(repr(t.decode([int(x) for x in sys.argv[2:]], skip_special_tokens=False)))

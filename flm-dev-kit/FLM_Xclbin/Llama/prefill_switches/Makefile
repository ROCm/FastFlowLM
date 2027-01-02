# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream MODEL_TYPE=LLAMA_8B|LLAMA_3B|LLAMA_1B
#   Builds llama_prefill.switches (mm=SHARE_Q4_1 + generic_prefill_attention) -> build/$(MODEL_TYPE)/xclbins/

MODEL_TYPE ?= LLAMA_8B
OUT_DIR := build/$(MODEL_TYPE)/xclbins

.PHONY: bitstream clean
bitstream:
	mkdir -p $(OUT_DIR)
	bash build.sh $(OUT_DIR) $(MODEL_TYPE)
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py $(OUT_DIR)/*.switches

clean:
	rm -rf build

# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# make bitstream   build/xclbins/minicpm5_prefill.switches + mm_acc16s.xclbin + attn_bfp16.xclbin + mc5_moe.xclbin

.PHONY: all bitstream clean_all
all: bitstream

bitstream:
	mkdir -p build/xclbins
	bash build.sh build/xclbins
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/xclbins/*.switches

clean_all:
	rm -rf build

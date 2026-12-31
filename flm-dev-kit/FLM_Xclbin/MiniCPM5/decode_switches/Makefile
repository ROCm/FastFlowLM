# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   MiniCPM5 decode control-packet switches (moe_layer <-> lm_head) -> build/xclbins/

.PHONY: bitstream clean clean_all
bitstream:
	mkdir -p build/xclbins
	bash build.sh build/xclbins
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/xclbins/*.switches

clean clean_all:
	rm -rf build

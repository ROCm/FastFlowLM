# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   Qwen4 prefill control-packet switches + standalone xclbins -> build/xclbins/ (see build.sh)

.PHONY: bitstream clean clean_all
bitstream:
	mkdir -p build/xclbins
	bash build.sh build/xclbins
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/xclbins/*.switches

clean clean_all:
	rm -rf build

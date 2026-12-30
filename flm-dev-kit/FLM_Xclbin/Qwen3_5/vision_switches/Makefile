# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Qwen3.5-4B vision encoder control-packet switches -> build/xclbins/ (see build.sh)

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	bash build.sh build/xclbins
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/xclbins/*.switches

clean:
	rm -rf build

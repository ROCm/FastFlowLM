# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Qwen3.5-4B vision encoder control-packet switches against the vision_mm_acc16 matmul
#                  -> build/xclbins/ (../vision_switches/build.sh acc16)

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	bash ../vision_switches/build.sh build/xclbins acc16
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/xclbins/*.switches

clean:
	rm -rf build

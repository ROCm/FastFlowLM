# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Qwen3.5 prefill control-packet switches against the mm_acc16s matmul -> build/xclbins/
#                  (../prefill_switches/build.sh share; tracks dequant_mm_bfp16_acc16_512x1024 SHARE)

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	bash ../prefill_switches/build.sh build/xclbins share
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/xclbins/*.switches

clean:
	rm -rf build

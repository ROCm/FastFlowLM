# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Qwen3.5 prefill control-packet switches against the mm_acc16 matmul -> build/xclbins/
#                  (../prefill_switches/build.sh acc16)

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	bash ../prefill_switches/build.sh build/xclbins acc16
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/xclbins/*.switches

clean:
	rm -rf build

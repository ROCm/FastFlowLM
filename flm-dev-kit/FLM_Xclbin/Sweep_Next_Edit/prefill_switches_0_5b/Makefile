# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the sweep-next-edit:0.5b prefill kernels and their control-packet switches -> build/xclbins/
#                  (../prefill_switches/build.sh with the DH 64 GQA 4 attention of ../prefill_attention_d64)

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	bash ../prefill_switches/build.sh build/xclbins Sweep_Next_Edit/prefill_attention_d64
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/xclbins/*.switches

clean:
	rm -rf build

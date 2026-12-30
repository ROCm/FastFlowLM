# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream MODEL_TYPE=SWEEP_NEXT_EDIT_1_5B|SWEEP_NEXT_EDIT_0_5B   decode layer + check layer and their switches
#                -> build/<MODEL_TYPE>/xclbins/ (see build.sh)

MODEL_TYPE ?= SWEEP_NEXT_EDIT_1_5B
.PHONY: bitstream clean
bitstream:
	mkdir -p build/$(MODEL_TYPE)/xclbins
	bash build.sh build/$(MODEL_TYPE)/xclbins $(MODEL_TYPE)
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/$(MODEL_TYPE)/xclbins/*.switches

clean:
	rm -rf build

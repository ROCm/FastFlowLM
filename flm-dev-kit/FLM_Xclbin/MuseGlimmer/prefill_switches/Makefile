# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Muse-Glimmer-1.5 prefill control-packet switches -> build/xclbins/ (see build.sh; lockstep with mm_acc16s compact act 5)

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	bash build.sh build/xclbins
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/xclbins/*.switches

clean:
	rm -rf build

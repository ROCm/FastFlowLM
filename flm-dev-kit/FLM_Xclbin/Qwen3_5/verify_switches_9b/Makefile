# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Qwen3.5-9B DFlash2 verify control-packet switches -> build/xclbins/
#                  (VERIFY_MODEL=9b ../verify_switches/build.sh)

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	VERIFY_MODEL=9b bash ../verify_switches/build.sh build/xclbins
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/xclbins/*.switches

clean:
	rm -rf build

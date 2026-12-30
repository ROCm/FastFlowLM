# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Qwen3.5-9B DFlash2 verify control-packet switches -> build/xclbins/
#                  (VERIFY_MODEL=9b ../verify_switches/build.sh)

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	SWITCH_AWAIT=0 VERIFY_MODEL=9b bash ../verify_switches/build.sh build/xclbins

clean:
	rm -rf build

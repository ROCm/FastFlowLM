# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Inkling2 8-row verify overlay (Inkling2/verify_layer) and its warm switches with the lm_head8 window
#                  (Inkling2/lm_head8) -> build/xclbins/: verify.xclbin, inkling2_verify.switches (the decode_switches build with VERIFY=1)

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	VERIFY=1 bash ../decode_switches/build.sh build/xclbins

clean:
	rm -rf build ../decode_switches/build

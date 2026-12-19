# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Inkling2 8-row verify overlay (Inkling2/verify_layer) and its warm switches with the lm_head8 window
#                  (Inkling2/lm_head8) -> build/xclbins/: verify.xclbin, inkling2_verify.switches (the decode_switches build with VERIFY=1)
#
# decode_switches/build.sh always works in its own build/work. The work folder is moved here afterwards,
# so this unit's build/ holds its own apps' input_with_addresses.mlir (CI's RTP check reads them there).

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	VERIFY=1 bash ../decode_switches/build.sh build/xclbins
	rm -rf build/work
	mv ../decode_switches/build/work build/work

clean:
	rm -rf build ../decode_switches/build

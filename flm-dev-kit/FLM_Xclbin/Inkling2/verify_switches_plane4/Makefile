# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Inkling2 plane4 8-row verify overlay (Inkling2/verify_layer_plane4) and its warm switches
#                  with the lm_head8 window (Inkling2/lm_head8) -> build/xclbins/: verify_plane4.xclbin (stamped
#                  USER:I2V8_CAPS), inkling2_verify_plane4.switches (see build.sh)

.PHONY: bitstream clean

bitstream:
	mkdir -p build/xclbins
	bash build.sh build/xclbins

# Only this unit's build: it has its own work tree and never shares ../decode_switches/build.
clean:
	rm -rf build

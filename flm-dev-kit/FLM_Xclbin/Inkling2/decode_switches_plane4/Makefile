# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Inkling2 plane4 decode control-packet switches and the decode xclbin they are for -> build/xclbins/
#                  (see build.sh; the plane4 kernel variant of ../decode_switches)

.PHONY: bitstream clean

# -DPLANE4_KV selects the packed 128x8 plane4 KV path of the decode overlay; build.sh passes it to
# the dec unit's `make kernel` (the lm_head build does not need it).
PLANE4_KARGS ?= -DPLANE4_KV
export PLANE4_KARGS

bitstream:
	mkdir -p build/xclbins
	bash build.sh build/xclbins

clean:
	rm -rf build

# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the sweep-next-edit:0.5b prefill kernels and their control-packet switches -> build/xclbins/
#                  (../prefill_switches/build.sh with the DH 64 GQA 4 attention)

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	bash ../prefill_switches/build.sh build/xclbins attention_DH_64_GQA_1_4

clean:
	rm -rf build

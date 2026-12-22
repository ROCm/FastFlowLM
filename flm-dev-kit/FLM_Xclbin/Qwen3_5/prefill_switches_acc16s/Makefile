# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Qwen3.5 prefill control-packet switches against the mm_acc16s (SHARE k-half) matmul -> build/xclbins/
#                  (../prefill_switches/build.sh share)

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	bash ../prefill_switches/build.sh build/xclbins share

clean:
	rm -rf build

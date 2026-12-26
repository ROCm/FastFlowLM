# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# make bitstream   the Qwen3.5-2B prefill control-packet switches against mm_acc16s + QWEN3_5_2B_Q4K lm_head -> build/xclbins/

.PHONY: bitstream clean
bitstream:
	mkdir -p build/xclbins
	KERNEL_PEANO_EXTRA="-DGDN_AP_LOW=1 -DGDN_AP_UNROLL=2" PREFILL_LM_MODEL=QWEN3_5_2B_Q4K bash ../prefill_switches/build.sh build/xclbins share

clean:
	rm -rf build

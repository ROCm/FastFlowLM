# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The prefill switches of ../prefill_switches with the Q4_K SHARE matmul. Needs the kernel toolchain env (setup.sh).
.PHONY: all bitstream clean clean_all

all: bitstream

bitstream:
	mkdir -p build/xclbins
	bash ../prefill_switches/build.sh build/xclbins q4k

clean: clean_all

clean_all:
	rm -rf build

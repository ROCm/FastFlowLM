# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Control-packet switches of the EXAONE 3.5 prefill (build.sh). Needs the kernel toolchain env (setup.sh).
.PHONY: all bitstream clean clean_all

all: bitstream

bitstream:
	mkdir -p build/xclbins
	bash build.sh build/xclbins
	python3 ../../../aie2p-launchlib/launchlib/tests/test_patch_switches.py build/xclbins/*.switches

clean: clean_all

clean_all:
	rm -rf build

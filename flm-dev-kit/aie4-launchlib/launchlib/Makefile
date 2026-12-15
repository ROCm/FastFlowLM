# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# launchlib: header-only C++20 library that builds one ELF of launch kernels. See README.md.
#
#   make test    host tests, no device and no design needed:
#                  the register table is up to date (tools/gen_hw.py --check)
#                  the page split and the checks of the program (tests/test_cert.cpp)
#                  the ELF carries our instructions (tests/test_elf*)
#                  the ELF is byte for byte the ELF of XRT libaiebu.a (tests/test_elf_ref.cpp; only if libaiebu.a is there)
#                  core ELF -> .img (make_package.py) and the C++ reader of the .img (tests/test_img*)
#                  the addresses of the tiles (tests/test_tile.cpp)
#                  PacketStream and PacketBuf (tests/test_packets.cpp)
#                  wrong uses of tile.hpp and rt.hpp do not compile (tests/test_no_compile.py)
#                  the manifest; Rt takes the element width from Arg (tests/test_manifest.py, tests/test_rt.cpp)
#                  the list of configurations: C++ = JSON, errors (tests/test_config.cpp)
#   make clean
#
# Needs: g++ (C++20), nlohmann-json3-dev, python3. The library needs no XRT library to write the ELF.
# The reference test needs XRT (libaiebu.a and its headers in $(XILINX_XRT); source /opt/xilinx/xrt/setup.sh).
# The tests that need designs are the ops' tests in ../std_ops (make -C ../std_ops tests).

here := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
b    := $(here)/build
CXX  ?= g++
xrt  := $(XILINX_XRT)
CXXFLAGS := -std=c++20 -O1 -g -Wall -Wextra -I$(here)/include
hdrs := $(shell find $(here)/include/launch -name '*.hpp') $(here)/tests/check.hpp
tests := cert elf img rt tile packets config concat
# The reference of elf.hpp: the aiebu library of XRT. Run only when it is there.
ref := $(if $(and $(xrt),$(wildcard $(xrt)/lib/libaiebu.a)),elf_ref)

MAKEFLAGS += -j4

all: test

$(b):
	mkdir -p $(b)

# Only the reference test links the aiebu library (XRT): headers in $(xrt)/include, libaiebu.a.
$(b)/test_elf_ref: aiebu = -I$(xrt)/include
$(b)/test_elf_ref: aiebu_lib = $(xrt)/lib/libaiebu.a

$(b)/test_%: $(here)/tests/test_%.cpp $(hdrs) | $(b)
	$(CXX) $(CXXFLAGS) $(aiebu) $< $(aiebu_lib) -o $@

test: $(tests:%=$(b)/test_%) $(ref:%=$(b)/test_%)
	python3 $(here)/tools/gen_hw.py --check
	$(b)/test_cert
	python3 $(here)/tests/test_elf.py $(b)
	$(if $(ref),$(b)/test_elf_ref,@echo 'test_elf_ref: skipped (no $$XILINX_XRT/lib/libaiebu.a)')
	$(b)/test_img
	python3 $(here)/tests/test_img.py $(b)
	python3 $(here)/tests/test_manifest.py
	$(b)/test_tile
	$(b)/test_rt
	$(b)/test_packets
	CXX=$(CXX) python3 $(here)/tests/test_no_compile.py
	$(b)/test_config
	$(b)/test_concat

clean:
	rm -rf $(b)

.PHONY: all test clean

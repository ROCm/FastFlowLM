# makefiles/windows.mk -- Windows: tool paths, and where the programs come from.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Windows has no AIE toolchain: the kernels and images are not built here. The
# programs are the engine's committed packages (PREBUILT_PKG, one package root
# with every op), refreshed on Linux by the engine's `make copy`. Only the
# tests' hosts are built, with MSVC, against those packages' own headers
# (pkg/<op>/include/: they match the images, the sources' may be newer).
#
# GNU make from PowerShell after `. C:\dev\flm-devenv.ps1` (MSVC), with Git's sh
# for the recipes, as the engine (FLM_DLL/detail/aie_next/qwen3_6_moe_npu) is
# built. Dependencies under C:/dev: XRT's headers, xrt_coreutil.lib
# (xrtNPUfromDLL) and aiebu_static.lib (the engine's `make aiebu`, at the aiebu
# commit Linux links, so the ELFs assembled match).

# Git's tools last: its link and find must not shadow MSVC's link and System32's find.
# A short path: GNU make breaks on a SHELL with a space in it.
GIT_USR_BIN ?= C:/PROGRA~1/Git/usr/bin
export PATH := $(PATH);$(GIT_USR_BIN)
SHELL := $(GIT_USR_BIN)/sh.exe

WIN_HOME := $(realpath $(dir $(lastword $(MAKEFILE_LIST)))..)
PREBUILT_PKG ?= $(realpath ${WIN_HOME}/../../FLM_DLL/detail/aie_next/qwen3_6_moe_npu/pkg)
XRT_INCLUDE  ?= C:/dev/XRT/src/runtime_src/core/include
XRT_LIB_DIR  ?= C:/dev/xrtNPUfromDLL
AIEBU_DIR    ?= C:/dev/aiebu
AIEBU_LIB    ?= $(AIEBU_DIR)/build/WNinja/src/cpp/aiebu_static.lib
# -openmp:llvm (the tests use collapse and simd) runs on libomp140, which only
# ships in VS's debug_nonredist: copied beside the tests
LIBOMP_DLL   ?= $(firstword $(wildcard $(VCINSTALLDIR)Redist/MSVC/*/debug_nonredist/x64/Microsoft.VC143.OpenMP.LLVM/libomp140.x86_64.dll) \
                  $(wildcard C:/msvsn2022/VC/Redist/MSVC/*/debug_nonredist/x64/Microsoft.VC143.OpenMP.LLVM/libomp140.x86_64.dll))

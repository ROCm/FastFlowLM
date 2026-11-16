# makefiles/trace_op.mk -- `make trace` of one program, in ${OP_BLD}/trace/<program>/.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# op.mk runs it (make -C <dir> -f trace_op.mk trace ...) and gives OP_DIR, PROGRAM,
# OP_CONFIG, GEN_DIR, DESIGN_PATH, TRACE_HOST and NPU_VIZ (NPU_Visualization,
# a copy synced by hand). The standard aiecc flow, not
# the package: <program>.mlir with the trace (--trace-size), the kernels plus their
# -gline-tables-only twins in project/, aiecc -> <program>.elf, then TRACE_HOST runs it.
# NPU_VIZ/design/common/build/trace.mk does the two builds, the run and the page.

HOME_DIR := $(realpath $(dir $(lastword $(MAKEFILE_LIST)))/..)
include ${HOME_DIR}/makefiles/common.mk

TRACE_TOML  := ${OP_DIR}/trace.toml
TRACE_RUN   := LD_LIBRARY_PATH=${XRT_DIR}/lib ${NPU_LOCK} ${TRACE_HOST} ${PROGRAM}.elf
TRACE_DEPS  := ${PROGRAM}.elf
TRACE_TITLE := ${PROGRAM}
include ${NPU_VIZ}/design/common/build/trace.mk

KERNEL_SRCS := $(wildcard ${OP_DIR}/kernel/*.cc)
# KERNEL_ARGS and KERNEL_EXTRA_HDRS (headers of another op, see attn_fused/Makefile) come from the environment
KERNEL_HDRS := $(wildcard ${OP_DIR}/kernel/*.h ${OP_DIR}/kernel/*.hpp ${GEN_DIR}/*.hpp) ${KERNEL_EXTRA_HDRS}
PM_BANK_MAX ?= 16128
KERNEL_OBJS := $(patsubst ${OP_DIR}/kernel/%.cc,%.o,${KERNEL_SRCS})
KERNEL_CC    = ${PEANO}/bin/clang++ ${PEANO_FLAGS} -I${OP_DIR}/kernel -I${GEN_DIR} ${KERNEL_ARGS}
# hand asm leaves, as in op.mk
KERNEL_ASMS := $(wildcard ${OP_DIR}/kernel/asm/*.s)
ASM_OBJS    := $(patsubst ${OP_DIR}/kernel/asm/%.s,project/%.asm.o,${KERNEL_ASMS})

all: ${PROGRAM}.elf

# trace.mk also writes summary.txt (loops) and funcs.txt (cycles by function and call site).

# the linked object here (aiecc finds it beside the .mlir), the line-table twin in project/
%.o: ${OP_DIR}/kernel/%.cc ${KERNEL_HDRS} ${KERNEL_ASMS}
	mkdir -p project
ifeq (${KERNEL_ASMS},)
	${KERNEL_CC} -c $< -o $@
	${KERNEL_CC} -gline-tables-only -fno-function-sections -c $< -o project/$*.dbg.o
else
	$(foreach s,${KERNEL_ASMS},${PEANO}/bin/clang++ --target=aie4-none-unknown-elf -c ${s} -o project/$(notdir ${s:.s=.asm.o}) &&) true
	${KERNEL_CC} -c $< -o project/$*.c.o
	${PEANO}/bin/ld.lld -r project/$*.c.o ${ASM_OBJS} -o $@
	${KERNEL_CC} -gline-tables-only -fno-function-sections -c $< -o project/$*.dbg.c.o
	${PEANO}/bin/ld.lld -r project/$*.dbg.c.o ${ASM_OBJS} -o project/$*.dbg.o
endif

${PROGRAM}.mlir: ${OP_DIR}/iron/${PROGRAM}_design.py ${OP_CONFIG} $(TRACE_STAMP)
	PYTHONPATH=${DESIGN_PATH}:$${PYTHONPATH} python3 $< --config ${OP_CONFIG} $(TRACE_PY_ARGS) > $@.tmp && mv $@.tmp $@

${PROGRAM}.elf: ${PROGRAM}.mlir ${KERNEL_OBJS}
	aiecc --tmpdir=project --get-full-elf --peano ${PEANO} --dump-intermediates -j 8 --full-elf-name=$@ $<
	@# aiecc links PM with 32 KB. A launchlib bank has 16 KB - 256 B (make_package.py check_bank).
	@for e in project/elfs_main_core_*/*.elf; do \
	  n=$$(${PEANO}/bin/llvm-readelf -lW $$e | awk '$$1=="LOAD" && $$3=="0x00000000" {print strtonum($$6)}'); \
	  [ -n "$$n" ] && [ $$n -le ${PM_BANK_MAX} ] || { echo "$$e: PM $$n B > ${PM_BANK_MAX} B (launchlib bank)"; rm -f $@; exit 1; }; \
	done

.PHONY: all

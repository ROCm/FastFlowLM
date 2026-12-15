#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
# Modified by Alfred

include makefiles/common.mk
MODEL_TYPE ?= QWEN3_5_2B
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

# MODEL_TYPE=<model>_SL builds the same design with STATELESS_X (kernels/rms_residual.cc, kernels/gate.cc): every run takes x from
# DDR and returns it to DDR, so the xclbin stays correct when another process's command makes the firmware
# reload the design between two runs, and no core counts the layers of a period. The host sequence must then send x with, and receive x from,
# every run, and write the gate core's mode RTP.
# MODEL_TYPE=<type>_B<n> (n = 2..8): the b2 design with BATCH_B = n (the engine's layer_rows<n>.xclbin)
ifneq ($(filter %_B2 %_B3 %_B4 %_B5 %_B6 %_B7 %_B8,$(MODEL_TYPE)),)
BATCH_B := $(subst B,,$(lastword $(subst _, ,$(MODEL_TYPE))))
MODEL_CORE := $(patsubst %_B$(BATCH_B),%,$(MODEL_TYPE))
else
MODEL_CORE := $(MODEL_TYPE)
endif
MODEL_BASE := $(patsubst %_SL,%,$(MODEL_CORE))
KERNEL_ARGS := -DMODEL_TYPE=${MODEL_BASE}
ifneq ($(MODEL_BASE),$(MODEL_CORE))
KERNEL_ARGS += -DSTATELESS_X
# read by iron/gate.py (the gate core gets a mode RTP)
export STATELESS_X := 1
endif
# MiniCPM-V 1B layer_lm (the 0.8B shape): which kernels select round-to-nearest-even for their calls (bit i = KERNEL_RNE_SCOPE(i)).
# Measured against a fp32 reference of the same Q4 weights (decode-step logits, KL, 500 teacher-forced steps): glu(5) gate(6) rope(7)
# rms_residual(8) and gate_delta_net_decode(10) together get more accurate with it (0.0156 -> 0.0082); attn_kv(9) alone and in the set is
# not better; conv(0), attn_qk(1) and delta_net_norm(2) get worse (0.035); proj_main(3) does not change; ab_proj(4) breaks (its exp /
# softplus / sigmoid lookup tables index with the default floor mode). Those keep the default mode, as does every other MODEL_TYPE of this design.
# The bf16-weight types (QWEN3_5_08B_BF16[_SL]) also set proj_main(3): its fp32 -> bf16 output then has no downward bias, with the same
# worst --check cosine and speed (measured over 6 random contexts, kv-scale 1 and 8).
# The Q8_0 type (QWEN3_5_08B_Q80[_SL]) takes the bf16 types' mask by default; KERNEL_RNE_MASK=1504 builds the Q4 types' mask.
KERNEL_RNE_MASK ?= $(if $(or $(findstring 08B_BF16,$(MODEL_BASE)),$(findstring 08B_Q80,$(MODEL_BASE))),1512,$(if $(findstring 08B,$(MODEL_BASE)),1504,0))
KERNEL_ARGS += -DKERNEL_RNE_MASK=${KERNEL_RNE_MASK}
# decoding_batch: most sequences one run can carry (projection row passes, rms staging); the host writes the actual count per run
BATCH_ROWS_MAX ?= 8
KERNEL_ARGS += -DBATCH_ROWS_MAX=${BATCH_ROWS_MAX}
# decoding_batch b2: sequences every layer run carries (fixed by the design: the mem tile BD chains count them); 1 = today's one-row layer
BATCH_B ?= 1
KERNEL_ARGS += -DBATCH_B=${BATCH_B}
export BATCH_B
# Every kernel of the 0.8B designs sets its rounding mode itself (floor unless its bit is set in the mask above): a core keeps the mode a previous
# design left, so a kernel that relies on the default runs in another process's mode when that process ran on the core before.
ifneq ($(findstring 08B,$(MODEL_BASE)),)
KERNEL_ARGS += -DFLM_KERNEL_ENTRY_FLOOR
endif
IRON_ARGS := ${MODEL_BASE}

# Kernel makefile
include makefiles/kernel.mk

# Bitstream makefile
include makefiles/bitstream.mk

# Host makefile
include makefiles/host.mk

.PHONY: run all kernel link bitstream host clean clean_all instructions
all: ${XCLBIN_TARGET} ${INSTS_TARGET} ${HOST_C_TARGET}
clean_all:
	-@rm -rf build 
	-@rm -rf log
	-@rm -rf *.exe
	-@rm -rf trace*
	-@rm -rf routes



kernel: ${KERNEL_OBJS}


instructions: ${INSTS_TARGETS}


link: ${IRON_BOTH_MLIR_TARGET}


bitstream: ${XCLBIN_TARGETS}


host: ${HOST_C_TARGET}


clean:
	-@rm -rf build/host
	-@rm -rf ${HOST_C_TARGET}



test: $(HOST_C_TARGET)
	./$(HOST_C_TARGET) --xclbin build/${MODEL_TYPE}/xclbins/layer.xclbin $(ARGS)

route: ${IRON_BOTH_MLIR_TARGET}
	mkdir -p routes
	aie-opt --aie-create-pathfinder-flows --aie-find-flows ${<} | aie-translate --aie-flows-to-json > ./routes/route.json
	python visualize.py -j ./routes/route.json

FASTFLOWLM_SRC ?= /path/to/FastFlowLM/src
MODEL_DIR ?= /path/to/models/Qwen3.5-2B-NPU2
build/tokenize_ids: tools/tokenize_ids.cpp
	mkdir -p build
	g++-13 -std=c++20 -O2 -I$(FASTFLOWLM_SRC)/include -I$(FASTFLOWLM_SRC)/../third_party/tokenizers-cpp/include \
		$< $(FASTFLOWLM_SRC)/common/tokenizer/tokenizer.cpp -o $@ \
		-L$(FASTFLOWLM_SRC)/build/tokenizers-cpp -L$(FASTFLOWLM_SRC)/build/tokenizers-cpp/sentencepiece/src \
		-ltokenizers_cpp -ltokenizers_c -lsentencepiece -ldl -lpthread

# Token ids of the story text repeated to ~12K tokens (input for --prompt-ids)
build/story_ids.txt: build/tokenize_ids
	for i in $$(seq 13); do cat $(FASTFLOWLM_SRC)/test/qwen3_5vl_npu/bench_text.txt; done > build/story_x13.txt
	./build/tokenize_ids $(MODEL_DIR) build/story_x13.txt $@

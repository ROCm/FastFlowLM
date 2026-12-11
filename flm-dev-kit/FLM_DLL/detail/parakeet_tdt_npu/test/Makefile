# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Standalone host tests of the Parakeet-TDT engine (no NPU / XRT needed). AVX-512 CPU.
#   make goldens MODEL=<package dir> GOLDENS=<goldens dir> AUDIO=<wav dir>      stage by stage against the goldens
#   make run MODEL=... MANIFEST=<manifest.jsonl> OUT=<run dir> [REF=<reference run>] [FREE_OUT=<run dir>] [AUDIO=...]
#        traces in the scorer's layout: free, or teacher-forced on REF (the free greedy text then goes to FREE_OUT)
#   make api MODEL=... MANIFEST=... OUT=...                                      the library's transcribe(), with word times
CXX      ?= g++-13
include ../../../flags.mk
INC      := -I../../../include
CXXFLAGS := -O3 -std=c++20 $(FLM_MARCH) -fopenmp -Wall $(INC)

FLM_MODEL_PATH ?= $(HOME)/.config/flm
MODEL    ?= $(FLM_MODEL_PATH)/models/Parakeet-TDT-0.6B-v2-NPU2
GOLDENS  ?= ../goldens
AUDIO    ?=
MANIFEST ?=
OUT      ?=
REF      ?=
FREE_OUT ?=

SRC  := run_manifest.cpp ../parakeet_tdt_npu.cpp ../audio/parakeet_tdt_encoder.cpp ../audio/parakeet_tdt_gemm.cpp \
        ../audio/parakeet_tdt_mel.cpp ../decoder/parakeet_tdt_decoder.cpp ../decoder/parakeet_tdt_tokenizer.cpp
HDRS := npz.hpp wav.hpp $(wildcard ../audio/*.hpp ../decoder/*.hpp) ../../../include/models/parakeet_tdt/parakeet_tdt_npu.hpp

run_manifest: $(SRC) $(HDRS)
	$(CXX) $(CXXFLAGS) -I.. -o $@ $(SRC)

goldens: run_manifest
	./run_manifest $(MODEL) --goldens $(GOLDENS) $(if $(AUDIO),--audio_dir $(AUDIO))

run: run_manifest
	./run_manifest $(MODEL) --manifest $(MANIFEST) --out $(OUT) $(if $(AUDIO),--audio_dir $(AUDIO)) \
		$(if $(REF),--forced $(REF)) $(if $(FREE_OUT),--free_out $(FREE_OUT))

api: run_manifest
	./run_manifest $(MODEL) --manifest $(MANIFEST) --out $(OUT) --api $(if $(AUDIO),--audio_dir $(AUDIO))

clean:
	rm -f run_manifest

.PHONY: goldens run api clean

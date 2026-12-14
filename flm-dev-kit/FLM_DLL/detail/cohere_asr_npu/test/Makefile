# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Standalone host tests of the Cohere Transcribe 2 Nano engine pieces (no NPU / XRT needed for the host builds). AVX-512 CPU.
#   make run MODEL=<model dir>             encoder vs the goldens
#   make run_npu MODEL=<model dir>         the same with the products on audio_gemm.xclbin
#   make run_chain MODEL=<model dir>       the same with the blocks as one chain (cohere_enc.xclbin, cohere_enc.switches)
CXX      ?= g++
INC      := -I../../../include
CXXFLAGS := -O3 -std=c++20 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512bf16 -fopenmp -Wall -Wno-unused-function $(INC)

# the checkpoint where flm keeps it ($FLM_MODEL_PATH/models/..., else ~/.config/flm/models/...); the goldens from
# tools/dump_goldens.py ($FLM_REFERENCE_DIR/cohere_asr, else ../goldens)
FLM_MODEL_PATH ?= $(HOME)/.config/flm
MODEL    ?= $(FLM_MODEL_PATH)/models/Cohere-Transcribe-2.0-Nano-NPU2
GOLDENS  ?= $(if $(FLM_REFERENCE_DIR),$(FLM_REFERENCE_DIR)/cohere_asr,../goldens)
CLIPS    ?= fl6 t10 t24 fl35

ENC_SRC  := ../audio/cohere_asr_encoder.cpp
ENC_HDRS := ../audio/cohere_asr_encoder.hpp ../audio/cohere_asr_common.hpp npy.hpp npu_backend.hpp ../npu/cohere_asr_chain.hpp

encoder_test: encoder_test.cpp $(ENC_SRC) $(ENC_HDRS)
	$(CXX) $(CXXFLAGS) -o $@ encoder_test.cpp $(ENC_SRC)

run: encoder_test
	./encoder_test $(MODEL)/model.safetensors $(GOLDENS) $(CLIPS)

# matrix products on the NPU (XRT): make run_npu XCLBIN=<audio_gemm.xclbin>
# (-include climits: npu_cmd.hpp uses UCHAR_MAX without including it, which newer g++ headers no longer pull in)
XRT_ROOT ?= /usr
GEMM_NPU := ../npu/cohere_asr_gemm_npu.cpp ../npu/cohere_asr_chain.cpp ../audio/cohere_asr_mel.cpp \
            ../npu/cohere_asr_dec_chain.cpp   # the chain's feature extractor tables; the decoder whose caches RING passes write
XCLBIN   ?= ../../../../FLM_Xclbin/bfp16_gemm/build/xclbins/gemm.xclbin
encoder_test_npu: encoder_test.cpp $(ENC_SRC) $(GEMM_NPU) $(ENC_HDRS)
	$(CXX) $(CXXFLAGS) -DENC_TEST_NPU -include climits -I$(XRT_ROOT)/include -o $@ encoder_test.cpp $(ENC_SRC) $(GEMM_NPU) \
		-L$(XRT_ROOT)/lib -lxrt_coreutil ../../../../../src/lib/xrt/libaiebu.a

run_npu: encoder_test_npu
	env COHERE_GEMM_XCLBIN=$(XCLBIN) ./encoder_test_npu $(MODEL)/model.safetensors $(GOLDENS) $(CLIPS)

# the blocks as one chain (cohere_enc.xclbin + cohere_enc.switches, FLM_Xclbin/cohere_asr/encoder_switches): make run_chain
# a folder with cohere_enc.xclbin and cohere_enc.switches (encoder_switches' build/xclbins, or the installed model's)
ENC_DIR  ?= ../../../../FLM_Xclbin/cohere_asr/encoder_switches/build/xclbins
run_chain: encoder_test_npu
	env COHERE_ENC_DIR=$(ENC_DIR) ./encoder_test_npu $(MODEL)/model.safetensors $(GOLDENS) $(CLIPS)

# end to end (features, encoder, decoder, tokenizer): make check / check_npu against the goldens; make transcribe_npu, then
#   COHERE_GEMM_XCLBIN=... ./transcribe_npu MODEL_DIR file.wav --json out.json
TR_SRC  := transcribe.cpp ../audio/cohere_asr_mel.cpp ../decoder/cohere_asr_decoder.cpp ../decoder/cohere_asr_tokenizer.cpp $(ENC_SRC)
TR_HDRS := $(ENC_HDRS) ../audio/cohere_asr_mel.hpp ../decoder/cohere_asr_decoder.hpp ../decoder/cohere_asr_tokenizer.hpp wav.hpp

transcribe: $(TR_SRC) $(TR_HDRS)
	$(CXX) $(CXXFLAGS) -o $@ $(TR_SRC)

transcribe_npu: $(TR_SRC) $(GEMM_NPU) $(TR_HDRS)
	$(CXX) $(CXXFLAGS) -DCOHERE_NPU -include climits -I$(XRT_ROOT)/include -o $@ $(TR_SRC) $(filter-out $(TR_SRC),$(GEMM_NPU)) \
		-L$(XRT_ROOT)/lib -lxrt_coreutil ../../../../../src/lib/xrt/libaiebu.a

# the decoder's batched step on the NPU in a context of its own (cohere_dec.xclbin + an empty cohere_dec.switches, from
# FLM_Xclbin/cohere_asr/dec_one/build.sh): make check_dec
DEC_DIR ?= ../../../../FLM_Xclbin/cohere_asr/dec_one/build/xclbins
dec_chain_test: dec_chain_test.cpp ../npu/cohere_asr_dec_chain.cpp ../npu/cohere_asr_dec_chain.hpp ../npu/cohere_asr_dec_rows_seq.hpp ../npu/cohere_asr_gemm4_bf16_seq.hpp
	$(CXX) $(CXXFLAGS) -include climits -I$(XRT_ROOT)/include -o $@ dec_chain_test.cpp ../npu/cohere_asr_dec_chain.cpp \
		../decoder/cohere_asr_tokenizer.cpp -L$(XRT_ROOT)/lib -lxrt_coreutil ../../../../../src/lib/xrt/libaiebu.a

check_dec: dec_chain_test
	./dec_chain_test $(MODEL) $(DEC_DIR) $(GOLDENS) $(CLIPS)

check: transcribe
	./transcribe $(MODEL) --goldens $(GOLDENS) $(CLIPS)

check_npu: transcribe_npu
	env COHERE_GEMM_XCLBIN=$(XCLBIN) ./transcribe_npu $(MODEL) --goldens $(GOLDENS) $(CLIPS)

check_chain: transcribe_npu
	env COHERE_ENC_DIR=$(ENC_DIR) ./transcribe_npu $(MODEL) --goldens $(GOLDENS) $(CLIPS)

# word timestamps vs transformers (goldens with align.json from tools/dump_alignment.py): make align / align_npu
AL_SRC  := align_test.cpp ../align/cohere_asr_align_heads.cpp ../align/cohere_asr_aligner.cpp $(ENC_SRC)
AL_HDRS := $(ENC_HDRS) ../align/cohere_asr_align_heads.hpp ../align/cohere_asr_aligner.hpp

align_test: $(AL_SRC) $(AL_HDRS)
	$(CXX) $(CXXFLAGS) -o $@ $(AL_SRC)

align_test_npu: $(AL_SRC) $(GEMM_NPU) $(AL_HDRS)
	$(CXX) $(CXXFLAGS) -DCOHERE_NPU -include climits -I$(XRT_ROOT)/include -o $@ $(AL_SRC) $(GEMM_NPU) \
		-L$(XRT_ROOT)/lib -lxrt_coreutil ../../../../../src/lib/xrt/libaiebu.a

align: align_test
	./align_test $(MODEL) $(GOLDENS) $(CLIPS)

align_npu: align_test_npu
	env COHERE_GEMM_XCLBIN=$(XCLBIN) ./align_test_npu $(MODEL) $(GOLDENS) $(CLIPS)

# the NPU word alignment (FLM_Xclbin/cohere_asr/align) against the host aligner on the goldens' logits, or on the engine's
# dumps (COHERE_ASR_ALIGN_DUMP): make align_npu_check [CASES="dump dirs"]
ALIGN_XCLBIN ?= ../../../../FLM_Xclbin/cohere_asr/align/build/xclbins/align.xclbin
CASES        ?= $(addprefix $(GOLDENS)/,$(CLIPS))
AN_SRC := align_npu_test.cpp ../align/cohere_asr_aligner.cpp ../npu/cohere_asr_align_npu.cpp
align_npu_test: $(AN_SRC) ../align/cohere_asr_aligner.hpp ../npu/cohere_asr_align_npu.hpp ../npu/cohere_asr_align_seq.hpp npy.hpp
	$(CXX) $(CXXFLAGS) -include climits -I$(XRT_ROOT)/include -o $@ $(AN_SRC) -L$(XRT_ROOT)/lib -lxrt_coreutil ../../../../../src/lib/xrt/libaiebu.a

align_npu_check: align_npu_test
	./align_npu_test $(ALIGN_XCLBIN) $(CASES)

# the encoder side as one NPU pass (cohere_asr_chain::encode) vs the goldens and the host code: make pass [BENCH=K]
PASS_SRC := pass_test.cpp ../align/cohere_asr_align_heads.cpp $(ENC_SRC)
pass_test: $(PASS_SRC) $(GEMM_NPU) $(ENC_HDRS) ../align/cohere_asr_align_heads.hpp ../npu/cohere_asr_subsample_seq.hpp ../npu/cohere_asr_gemm_bf16_seq.hpp \
		../npu/cohere_asr_melfe_seq.hpp ../npu/cohere_asr_bnorm_seq.hpp ../audio/cohere_asr_mel.hpp wav.hpp
	$(CXX) $(CXXFLAGS) -include climits -I$(XRT_ROOT)/include -o $@ $(PASS_SRC) $(GEMM_NPU) \
		-L$(XRT_ROOT)/lib -lxrt_coreutil ../../../../../src/lib/xrt/libaiebu.a

pass: pass_test
	env COHERE_ENC_DIR=$(ENC_DIR) ./pass_test $(MODEL) $(GOLDENS) $(if $(BENCH),--bench $(BENCH)) $(CLIPS)

align_chain: align_test_npu
	env COHERE_ENC_DIR=$(ENC_DIR) ./align_test_npu $(MODEL) $(GOLDENS) $(CLIPS)

clean:
	rm -f encoder_test encoder_test_npu transcribe transcribe_npu align_test align_test_npu align_npu_test

.PHONY: run run_npu check check_npu align align_npu align_npu_check clean

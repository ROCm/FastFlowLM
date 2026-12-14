# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# The test host's include paths (make host only): host/mel_ref.cpp compiles the engine's feature extractor (the
# reference); pack_bfp16.hpp gives the gemm's weight values.
CXX_FLAGS += -I$(FLM_XCLBIN_DIR)/../FLM_DLL/detail/cohere_asr_npu/audio -I$(FLM_XCLBIN_DIR)/../FLM_DLL/include -I$(FLM_XCLBIN_DIR)/bfp16_gemm/host

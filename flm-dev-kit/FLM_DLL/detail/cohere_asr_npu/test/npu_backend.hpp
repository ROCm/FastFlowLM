// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file npu_backend.hpp
/// \brief The tests' NPU, from the environment: COHERE_ENC_DIR=<folder of cohere_enc.xclbin and cohere_enc.switches> runs
///        the encoder's blocks as one chain (cohere_asr_chain) and the other products in the same context; otherwise
///        COHERE_GEMM_XCLBIN=<audio_gemm.xclbin> runs the products (COHERE_GEMM_BF16=1: the file is gemm_bf16.xclbin).
#pragma once
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "../npu/cohere_asr_gemm_npu.hpp"
#include "../npu/cohere_asr_chain.hpp"

struct npu_backend {
    std::mutex mu;
    xrt::device device{0};
    npu_xclbin_manager npu{npu_device::device_npu2, &device, false};
    std::unique_ptr<cohere_asr_gemm_npu> gemm;
    npu_app_manager* mgr = nullptr;            // cohere_enc's (COHERE_ENC_DIR)
    std::string dir;
    std::unique_ptr<cohere_asr_chain> chain;   // destroyed before the gemm whose window it set

    explicit npu_backend(const std::string& weights) {
        if (const char* d = std::getenv("COHERE_ENC_DIR")) {
            npu_app_manager* m = mgr = npu.register_xclbin(std::string(d) + "/cohere_enc.xclbin");
            dir = d;
            gemm = std::make_unique<cohere_asr_gemm_npu>(m, &mu, /*bf16_x=*/true);
            chain = std::make_unique<cohere_asr_chain>(m, std::string(d) + "/cohere_enc.switches", weights, *gemm, &mu);
            return;
        }
        const char* xclbin = std::getenv("COHERE_GEMM_XCLBIN");
        if (!xclbin) throw std::runtime_error("set COHERE_ENC_DIR or COHERE_GEMM_XCLBIN");
        gemm = std::make_unique<cohere_asr_gemm_npu>(npu.register_xclbin(xclbin), &mu, std::getenv("COHERE_GEMM_BF16") != nullptr);
    }
};

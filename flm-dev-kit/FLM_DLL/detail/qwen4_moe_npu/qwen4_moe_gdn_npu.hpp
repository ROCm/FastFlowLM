// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// qwen4_moe_gdn_npu.hpp : NPU causal conv1d (convb) + gated delta net (gdn) + host rms_norm*sigmoid gating
// for Qwen4-35B-A3B prefill. Runs via aie2p-launchlib ctrlpkt switches (XRT) or standalone xclbins (HRX / fallback).
#pragma once

#include "qwen4_moe_host.hpp"
#include "buffer.hpp"

#include <memory>
#include <string>

class npu_app_manager;
class npu_xclbin_manager;

namespace q4m {

struct pf_launch;

class npu_gdn {
    struct Impl;
    std::unique_ptr<Impl> p;

  public:
    // Switch mode: convb and gdn run as guests inside prefill_overlay's hardware context.
    npu_gdn(pf_launch* ll, npu_app_manager* ovl_am);
    // Standalone mode: registers convb.xclbin and gdn.xclbin on the shared npu_xclbin_manager (HRX or fallback).
    npu_gdn(npu_xclbin_manager* npu, const std::string& conv_xclbin, const std::string& gdn_xclbin);
    ~npu_gdn();

    bool ok() const;
    bool can(int T) const;

    // Runs conv1d + silu + Q/K L2 norm + gated delta net on NPU, updates conv ring & ssm state, and writes
    // gated output o[T][GVD] = rms_norm(gdn_o, L.ssm_norm) * sigmoid(z).
    // y: [T][ld] bf16 in_proj output (qkv[0..8191], z[8192..12287], alpha[12288..12319], beta[12320..12351]).
    // Optional y_bo: device BO holding y (>= Lp * ld elements) for zero-copy convb input (rows [0..T) already on device).
    // Optional sx_out + sx_G8: when non-null, writes gated output directly in sx bfp16 layout and syncs it to device
    // (skipping float* o).
    bool run(const layer_weights& L, int P0, int T, const u16* y, size_t ld,
             float* ring, float* ssm, float* o, bool cold = true,
             buffer<u16>* y_bo = nullptr, buffer<u16>* sx_out = nullptr, uint32_t sx_G8 = 0);
};

}   // namespace q4m

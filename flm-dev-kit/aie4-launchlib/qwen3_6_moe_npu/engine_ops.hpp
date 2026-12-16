// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
// engine_ops.hpp: which op package each engine role calls, and the engine's settings.
// Each <op>_seq.hpp comes from the package `make ops` builds with config/<op>.toml.
// eng_ops maps a role the engine names (dqmm_proj, rms_norm, ...) to the namespace
// of an op's metadata classes. The settings pick the bf16 build: bf16 prefill
// edges and K/V cache, the bf16 router.
#pragma once

#include "attn_fused_seq.hpp"
#include "attn_prefill_seq.hpp"
#include "conv1d_seq.hpp"
#include "dqmm_seq.hpp"
#include "gdn_decode_seq.hpp"
#include "gdn_prefill_seq.hpp"
#include "mm_seq.hpp"
#include "mm_dot_seq.hpp"
#include "moe_seq.hpp"
#include "moe_combine_seq.hpp"
#include "moe_gather_seq.hpp"
#include "moe_route_seq.hpp"
#include "mvm_seq.hpp"
#include "mvm_dot_seq.hpp"
#include "qk_norm_rope_seq.hpp"
#include "rms_add_seq.hpp"
#include "rms_gated_seq.hpp"
#include "vision_attn_seq.hpp"

#define QWEN_MX_PREFILL 0
#define QWEN_Q8_PREFILL 0
#define QWEN_Q4K_EMBEDDING 0
#define QWEN_ROUTER_BF16 1

namespace eng_cfg {
// FLM's images folder of this engine (the Makefile's IMAGES): model_list's npu3 "name"
inline constexpr const char *kImagesName = "Qwen3.6-35B-A3B-dev04";
inline constexpr const char *kPackageEnv = "QWEN3_6_MOE_NPU_PACKAGE";
inline constexpr bool kMxPrefill = false;
inline constexpr bool kQ8Prefill = false;
inline constexpr bool kMxKvCache = false;
inline constexpr bool kQ8KvCache = false;
inline constexpr bool kQ4KEmbedding = false;
inline constexpr bool kRouterBf16 = true;
inline constexpr int kRouterRows = 512;
} // namespace eng_cfg

namespace eng_ops {
namespace attn_fused = ::attn_fused_s;
namespace attn_prefill = ::attn_prefill_row;
namespace conv1d = ::conv1d;
namespace dqmm_proj = ::dqmm;
namespace dqmm_router = ::dqmm;
namespace gdn_decode = ::gdn_decode;
namespace gdn_prefill = ::gdn_prefill;
namespace mm = ::mm;
namespace mm_dot = ::mm_dot;
namespace moe = ::moe;
namespace moe_combine = ::moe_combine;
namespace moe_gather = ::moe_gather;
namespace moe_route = ::moe_route;
namespace mvm = ::mvm;
namespace mvm_dot = ::mvm_dot;
namespace qk_norm_rope = ::qk_norm_rope;
namespace rms_bf16 = ::rms_add;
namespace rms_gated = ::rms_gated;
namespace rms_norm = ::rms_add;
namespace rms_post = ::rms_add;
namespace vision_attn = ::vision_attn_row;
} // namespace eng_ops

// Copyright (c) 2026 Advanced Micro Devices, Inc.

/// \file test_builtin_backends.cpp
/// \brief Which backend of which family states a backend-specific feature
/// \note The other registry tests stub register_builtin_backends out. This one links the
///       real builtin_backends.cpp, so it reads the registrations the product ships: a
///       feature added to an NPU backend, or to another hip-ep family, fails here.
/// \note Nothing is constructed: no engine library is loaded (they are delay-loaded),
///       and neither an NPU nor a GPU is needed. Built with the oga-hipep backend and
///       without the core backend, like the Windows XRT product build of this suite.
#include "AutoModel/model_backend.hpp"
#include "test_support.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

using flm::backend::BackendFeature;
using flm::backend::BackendRegistry;
using flm::backend::BackendTraits;
using flm::backend::kFlmBackendId;
using flm::backend::kOgaHipepBackendId;

namespace {

/// \brief the one registration that runs `batch_messages`
const char* const kBatchFamily = "minicpm-v-4.7";

void TestOnlyMiniCpmVOnOgaHipepStatesTheChatBatch() {
    const BackendRegistry& registry = BackendRegistry::instance();
    std::size_t flm_backends = 0;
    std::size_t hipep_backends = 0;
    std::size_t with_batch = 0;
    for (const auto& [family, backends] : registry.provider_inventory()) {
        for (const auto& [id, providers] : backends) {
            for (const std::string& provider : providers) {
                const BackendTraits traits = registry.traits(family, id, provider);
                const bool is_the_one = family == kBatchFamily && id == kOgaHipepBackendId;
                if (id == kFlmBackendId) ++flm_backends;
                if (id == kOgaHipepBackendId) ++hipep_backends;
                if (traits.features.has(BackendFeature::kChatBatch)) ++with_batch;
                if (traits.features.has(BackendFeature::kChatBatch) != is_the_one ||
                    (!is_the_one && traits.features.bits != 0)) {
                    throw std::runtime_error(
                        "family '" + family + "' on backend '" + id + "' (provider '" + provider +
                        "') states features " + std::to_string(traits.features.bits));
                }
            }
        }
    }
    // The registrations were read: an empty registry would pass the loop above, and so
    // would one with no hip-ep family besides the one that runs batches.
    TEST_REQUIRE(flm_backends > 1);
    TEST_REQUIRE(hipep_backends > 1);
    TEST_REQUIRE(with_batch == 1);
}

void TestTheNpuBackendOfMiniCpmVStatesNoFeature() {
    const BackendRegistry& registry = BackendRegistry::instance();
    TEST_REQUIRE(registry.has(kBatchFamily, kFlmBackendId));
    TEST_REQUIRE(registry.has(kBatchFamily, kOgaHipepBackendId));

    // the same family, the NPU backend: its traits are the defaults, as on main
    const BackendTraits npu = registry.traits(kBatchFamily, kFlmBackendId);
    TEST_REQUIRE(npu.features.bits == 0);
    TEST_REQUIRE(npu.needs_npu_xclbin);
    TEST_REQUIRE(npu.supports_preemption);
    TEST_REQUIRE(npu.needs_npu_device);
    TEST_REQUIRE(npu.max_context_length == 0);

    const BackendTraits gpu = registry.traits(kBatchFamily, kOgaHipepBackendId);
    TEST_REQUIRE(gpu.features.bits == static_cast<std::uint32_t>(BackendFeature::kChatBatch));

    // the other MiniCPM-V families have an NPU backend only
    for (const char* family : {"minicpm-v-4.7-moe", "minicpm-v-4.7-bf16", "minicpm-ocr", "minicpm5"}) {
        TEST_REQUIRE(registry.has(family, kFlmBackendId));
        TEST_REQUIRE(!registry.has(family, kOgaHipepBackendId));
        TEST_REQUIRE(registry.traits(family, kFlmBackendId).features.bits == 0);
    }
}

}  // namespace

int main() {
    RunTest(TestOnlyMiniCpmVOnOgaHipepStatesTheChatBatch,
            "only minicpm-v-4.7 on oga-hipep states the chat batch");
    RunTest(TestTheNpuBackendOfMiniCpmVStatesNoFeature,
            "the NPU backend of minicpm-v-4.7 states no feature");
    std::cout << "All builtin backend tests passed\n";
    return 0;
}

// Copyright (c) 2026 Advanced Micro Devices, Inc.

/// \file test_builtin_backends.cpp
/// \brief Which backend of which family states a backend-specific feature
/// \note The other registry tests stub register_builtin_backends out. This one links the
///       real builtin_backends.cpp, so it reads the registrations the product ships: a
///       feature added to an NPU backend, or to another hip-ep family, fails here.
/// \note Nothing is constructed: no engine library is loaded (they are delay-loaded),
///       and neither an NPU nor a GPU is needed. Built with the oga-hipep backend and
///       without the core backend, like the Windows XRT product build of this suite.
/// \note On a pull request an engine's library may be pending its dev-kit swap; the engine
///       is then registered with the factory of engine_swap_pending.hpp (CMakeLists.txt).
///       The last test checks that factory on an engine whose members are declared and never
///       defined. The static_asserts after that engine check that the factory's macro still
///       refuses an engine FlmBackend could not build.
#include "AutoModel/model_backend.hpp"
#include "engine_swap_pending.hpp"
#include "test_support.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using flm::backend::BackendContext;
using flm::backend::BackendFeature;
using flm::backend::BackendRegistry;
using flm::backend::BackendTraits;
using flm::backend::kFlmBackendId;
using flm::backend::kOgaHipepBackendId;

/// \brief an engine pending its dev-kit swap: it declares what an engine header declares,
///        and none of it is defined
class engine_pending_swap : public causal_lm {
public:
    engine_pending_swap(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L = 4096);
    ~engine_pending_swap() override;
    buffer<bf16> forward(int ids) override;
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr) override;
    void set_context_length(int L) override;
    void load_weights(Q4NX& q4nx) override;
    void update_max_length(uint32_t MAX_L) override;
    void clear_context() override;
    buffer<bf16> get_k_cache(int layer_idx, int idx) override;
    buffer<bf16> get_v_cache(int layer_idx, int idx) override;
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;
};
FLM_ENGINE_SWAP_PENDING(engine_pending_swap)

// FLM_ENGINE_SWAP_PENDING asserts FlmBackendEngine<Engine>, so it fails the build on an
// engine FlmBackend<Engine> could not build, as the product's compile of that does:

/// \brief built from one more argument than FlmBackend passes
class engine_with_another_constructor : public engine_pending_swap {
public:
    engine_with_another_constructor(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L,
                                    bool extra);
};
static_assert(!flm::backend::FlmBackendEngine<engine_with_another_constructor>);

/// \brief a causal_lm that overrides none of its pure virtuals
class engine_left_abstract : public causal_lm {
public:
    engine_left_abstract(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L = 4096);
};
static_assert(!flm::backend::FlmBackendEngine<engine_left_abstract>);

/// \brief built, loaded and cleared as an engine is, but no causal_lm
class engine_not_a_causal_lm {
public:
    engine_not_a_causal_lm(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L = 4096);
    void load_weights(Q4NX& q4nx);
    void clear_context();
};
static_assert(!flm::backend::FlmBackendEngine<engine_not_a_causal_lm>);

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

void TestTheFactoryOfAnEnginePendingItsSwapNamesNoSymbolOfIt() {
    // none of engine_pending_swap is defined: the general flm_factory would not link for it,
    // and this one names nothing of it, so the test links without a library
    const flm::backend::BackendFactory factory = flm::backend::flm_factory<engine_pending_swap>();
    RequireContains(RequireThrows<std::runtime_error>([&] { factory(BackendContext{}); }),
                    "engine_pending_swap is not linked");
}

}  // namespace

int main() {
    RunTest(TestOnlyMiniCpmVOnOgaHipepStatesTheChatBatch,
            "only minicpm-v-4.7 on oga-hipep states the chat batch");
    RunTest(TestTheNpuBackendOfMiniCpmVStatesNoFeature,
            "the NPU backend of minicpm-v-4.7 states no feature");
    RunTest(TestTheFactoryOfAnEnginePendingItsSwapNamesNoSymbolOfIt,
            "the factory of an engine pending its swap names no symbol of it");
    RunTest([] {
        using flm::backend::DeviceDomain;

        const BackendRegistry& registry = BackendRegistry::instance();
        for (const auto& [family, backends] : registry.provider_inventory()) {
            for (const auto& [id, providers] : backends) {
                for (const std::string& provider : providers) {
                    const BackendTraits t = registry.traits(family, id, provider);
                    TEST_REQUIRE(t.capabilities.device_domain != DeviceDomain::kUnknown);
                    if (id == kOgaHipepBackendId) {
                        TEST_REQUIRE(t.capabilities.device_domain == DeviceDomain::kGpuHipEp);
                    } else if (id == kFlmBackendId || id == flm::backend::kCoreBackendId) {
                        TEST_REQUIRE(t.capabilities.device_domain == DeviceDomain::kNpu);
                    }
                }
            }
        }
        TEST_REQUIRE(registry.traits("qwen3.8-mtp", kFlmBackendId).max_context_length == 16377);
        TEST_REQUIRE(registry.traits("qwen3.8-dflash2", kFlmBackendId).max_context_length == 16377);
        TEST_REQUIRE(registry.traits("qwen3.8-mtp", kFlmBackendId).capabilities.max_context_length == 16377);
    }, "all builtin backends declare structured BackendCapabilities");
    std::cout << "All builtin backend tests passed\n";
    return 0;
}

/// \file backend_contract.hpp
/// \brief Lightweight backend and catalog identifiers shared by model lookup
///        and execution code
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace flm::backend {

/// \brief FastFlowLM's own NPU kernel flow
/// \note Every model family registers this backend, so it is the default for a
///       catalog entry that names none.
inline constexpr const char* kFlmBackendId = "flm";

/// \brief Kernels reached through ryzenai-corelib
/// \note This backend is added only for supported families when corelib is
///       enabled; it does not replace FastFlowLM's backend.
inline constexpr const char* kCoreBackendId = "core";

/// \brief OGA packages run on the GPU through a separately installed hip-ep
inline constexpr const char* kOgaHipepBackendId = "oga-hipep";

/// \brief Provider id for implementations linked into FastFlowLM itself.
/// \note A backend identifies an artifact/execution contract; a provider
///       identifies one implementation of that contract.
inline constexpr const char* kBuiltinProviderId = "builtin";

/// \brief Catalog entry key naming the required backend contract
inline constexpr const char* kBackendKey = "backend";

/// \brief Catalog entry key naming an implementation of the backend contract
inline constexpr const char* kBackendProviderKey = "backend_provider";

/// \brief Model-family suffix selecting the ryzenai-corelib contract
/// \note Corelib models have distinct artifacts and therefore distinct tags.
inline constexpr const char* kCoreFamilySuffix = "-core";

/// \brief Model-family suffix selecting an OGA package run through hip-ep
inline constexpr const char* kOgaHipepFamilySuffix = "-oga-hipep";

/// \brief Something a request can ask for that only some backends run
/// \note A backend states its features where it is registered for a family
///       (BackendTraits::features), so whether a request can be served is known from
///       the catalog and the registry alone: before the model is loaded, and before
///       another model is unloaded for it. A backend states none unless it names
///       them, so a new feature leaves every backend that does not know of it as it
///       was.
enum class BackendFeature : std::uint32_t {
    /// \brief Independent conversations run together as the rows of one batch
    ///        (`batch_messages` of Chat Completions)
    /// \note The backend implements flm::backend::BatchBackend and the family's
    ///       frontend derives from BatchChatModel.
    kChatBatch = 1u << 0,
};

/// \brief a set of BackendFeature, empty unless features are named
struct BackendFeatures {
    std::uint32_t bits = 0;

    constexpr BackendFeatures() = default;
    constexpr BackendFeatures(BackendFeature feature)
        : bits(static_cast<std::uint32_t>(feature)) {}

    constexpr bool has(BackendFeature feature) const {
        return (bits & static_cast<std::uint32_t>(feature)) != 0;
    }
    constexpr BackendFeatures operator|(BackendFeatures other) const {
        BackendFeatures both;
        both.bits = bits | other.bits;
        return both;
    }
};

enum class DeviceDomain : std::uint8_t {
    kUnknown = 0,
    kCpu,
    kNpu,
    kGpuHipEp,
    kGpuGeneric,
};

constexpr std::string_view device_class_for(DeviceDomain domain) noexcept {
    switch (domain) {
        case DeviceDomain::kNpu:
            return "npu";
        case DeviceDomain::kGpuHipEp:
        case DeviceDomain::kGpuGeneric:
            return "gpu";
        case DeviceDomain::kCpu:
            return "cpu";
        case DeviceDomain::kUnknown:
            break;
    }
    return {};
}

struct BackendCapabilities {
    DeviceDomain device_domain = DeviceDomain::kNpu;
    std::uint32_t max_context_length = 0;  // 0 = defer to model config (max_position_embeddings / genai_config)
    std::uint32_t max_output_tokens = 0;   // 0 = bounded by effective context - prompt
};

struct BackendTraits {
    bool needs_npu_xclbin = true;
    bool supports_preemption = true;
    std::uint32_t max_context_length = 0;
    bool needs_npu_device = true;
    /// \brief what this backend runs for this family beyond one conversation at a time
    BackendFeatures features;
    /// \brief structured device and capacity contract (appended to preserve aggregate compat)
    BackendCapabilities capabilities{};
};

constexpr std::uint32_t effective_context_limit(const BackendTraits& traits,
                                                std::uint32_t model_config_limit = 0) noexcept {
    std::uint32_t limit = 0;
    auto tighten = [&](std::uint32_t candidate) {
        if (candidate == 0) return;
        if (limit == 0 || candidate < limit) limit = candidate;
    };
    tighten(traits.max_context_length);
    tighten(traits.capabilities.max_context_length);
    tighten(model_config_limit);
    return limit;
}

inline BackendTraits make_flm_traits(std::uint32_t max_context_length = 0) {
    BackendTraits traits;
    traits.max_context_length = max_context_length;
    traits.capabilities.device_domain = DeviceDomain::kNpu;
    traits.capabilities.max_context_length = max_context_length;
    return traits;
}

inline BackendTraits make_core_traits(std::uint32_t max_context_length) {
    BackendTraits traits;
    traits.needs_npu_xclbin = false;
    traits.supports_preemption = false;
    traits.max_context_length = max_context_length;
    traits.needs_npu_device = true;
    traits.capabilities.device_domain = DeviceDomain::kNpu;
    traits.capabilities.max_context_length = max_context_length;
    return traits;
}

inline constexpr const char* kNoNpuDevice = "No NPU device available";

struct NpuUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <class OpenDevice>
auto prepare_backend_device(const BackendTraits& traits, OpenDevice&& open)
    -> decltype(open()) {
    if (!traits.needs_npu_device) return nullptr;
    if (auto* device = open()) return device;
    throw NpuUnavailable(kNoNpuDevice);
}

constexpr std::string_view device_for_backend(std::string_view backend) {
    if (backend == kOgaHipepBackendId) return "gpu";
    if (backend == kFlmBackendId || backend == kCoreBackendId) return "npu";
    return {};
}

constexpr std::string_view device_class_for_backend(const BackendTraits& traits,
                                                    std::string_view backend) noexcept {
    const auto dc = device_class_for(traits.capabilities.device_domain);
    return dc.empty() ? device_for_backend(backend) : dc;
}

using BackendProviderInventory =
    std::map<std::string,
             std::map<std::string, std::vector<std::string>>>;

}  // namespace flm::backend

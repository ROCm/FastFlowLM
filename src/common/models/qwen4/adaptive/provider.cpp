/// \file provider.cpp
/// \brief Opt-in Windows Qwen4 local provider. Registration never loads HIP.
#include "AutoModel/model_frontend.hpp"
#include "models/qwen4/adaptive/frontend.hpp"
#include "models/qwen4/adaptive/host_room.hpp"
#include "models/qwen4/adaptive/windows_lease.hpp"

#ifdef FLM_ADAPTIVE_STRIX_EXPERIMENT
#include "strix_experiment.hpp"
#endif

namespace flm::qwen4::adaptive {
namespace {
static_assert(HIPEP_BACKEND_ABI_VERSION == 6, "unqualified HIP EP split ABI");
using Generation = HipepGeneration<WindowsLease>;
using Frontend = TextFrontend<Generation>;

PackagePins inventory(const std::filesystem::path& folder) {
    return PackageFiles::pinned_inventory(folder, FLM_ADAPTIVE_MANIFEST_SHA256);
}

Initialization::Sample observe(uint64_t identity) {
    return {observe_host_room(identity), GetTickCount64()};
}

std::string diagnostic(const Assessment& a) {
    constexpr std::array names{"PhysicalDdr", "ProcessCommit", "SystemCommit", "Locked", "ProcessDedicated",
                               "ProcessShared", "AdapterDedicated", "AdapterShared", "LocalBudget", "NonLocalBudget"};
    static_assert(names.size() == static_cast<size_t>(Resource::Count));
    constexpr std::array reasons{"None", "Identity", "Stale", "MissingSample", "UnknownBound",
                                 "Insufficient", "Transient", "HardStop"};
    std::string text = "adaptive-moe: unqualified HIP initialization: ";
    text += reasons.at(static_cast<size_t>(a.reason));
    if (a.limiting) text += std::string(" at ") + names.at(static_cast<size_t>(*a.limiting));
    if (a.deficit) text += ", missing " + std::to_string(a.deficit) + " bytes";
    return text;
}

// Only an independently qualified platform owner may supply these. Empty
// optionals are unknown, never zero. Neither the manifest nor the environment
// can provide driver bounds, enable a runtime, or opt into payload reads.
struct WindowsFactory {
    Initialization first{};
    PhaseEnvelope authentication{};
    std::function<std::unique_ptr<WindowsLease>(std::stop_token)> acquire;

    std::unique_ptr<backend::ModelBackend> operator()(const backend::BackendContext& ctx) const {
        try {
            return Frontend::prepare(ctx, [&] {
                first.require_payload(authentication, observe);
                if (!acquire) throw std::runtime_error("adaptive-moe: no qualified Windows HIP EP session");
                return std::make_shared<PackageFiles>(ctx.model_path, inventory(ctx.model_path), first.hard_stop);
            }, [&](std::shared_ptr<const PackageFiles> files) {
                return Generation::open(first, [&] { return observe(first.application.identity); },
                                        acquire, std::move(files), ctx.model_path, {});
            });
        } catch (const TextRefused& error) {
            throw std::runtime_error(diagnostic(error.assessment));
        }
    }
};
} // namespace

// Single-threaded startup, only after seeing the reserved marker. Keep the
// ordinary model catalog, extensions and Qwen4 provider selection unchanged.
void register_windows_provider() {
    auto& formats = catalog::local_package_formats();
    auto it = std::ranges::find(formats, catalog::kAdaptiveMoeMarker, &catalog::LocalPackageFormat::marker);
    if (it == formats.end() || it->read || !it->reserved || it->backend != backend::kAdaptiveMoeBackendId)
        throw std::logic_error("invalid adaptive-moe package registration");
    it->read = [](const std::filesystem::path& folder, const std::string& platform) {
        return CatalogReader{inventory(folder)}(folder, platform);
    };
    constexpr auto id = backend::kAdaptiveMoeProviderId;
#ifdef FLM_ADAPTIVE_STRIX_EXPERIMENT
    if (const char* event = std::getenv("FLM_WP73_NATIVE_EVENT"); event && *event) {
        strix::stop = std::make_unique<strix::Stop>(event);
        backend::BackendRegistry::instance().register_provider("qwen4", backend::kAdaptiveMoeBackendId, id,
            [](const backend::BackendContext& ctx) { return strix::load(ctx, inventory); },
            TextBackend<strix::Generation>::traits());
        frontend::FrontendRegistry::instance().register_frontend("qwen4", [](void* device) {
            if (device) throw std::invalid_argument("unexpected NPU on local Qwen4 frontend");
            return frontend::own_frontend(std::make_unique<strix::Frontend>());
        }, id);
        return;
    }
#endif
    backend::BackendRegistry::instance().register_provider("qwen4", backend::kAdaptiveMoeBackendId, id,
                                                           WindowsFactory{}, TextBackend<Generation>::traits());
    frontend::FrontendRegistry::instance().register_frontend("qwen4", [](void* device) {
        if (device) throw std::invalid_argument("unexpected NPU on local Qwen4 frontend");
        return frontend::own_frontend(std::make_unique<Frontend>());
    }, id);
}

#ifdef FLM_ADAPTIVE_STRIX_EXPERIMENT
bool strix_experiment_enabled() { return static_cast<bool>(strix::stop); }
void wait_for_strix_stop() { strix::stop->wait(); }
int finish_strix_experiment(int code) {
    if (!strix::stop) return code;
    if (strix::Generation::quarantined() && !strix::Generation::try_retire()) {
        strix::receipt("retirement-unconfirmed");
        return code ? code : 1;
    }
    return code;
}
#endif
} // namespace flm::qwen4::adaptive

/// \file provider.cpp
/// \brief Opt-in Windows Qwen4 local provider. Registration never loads HIP.
#include "models/qwen4/adaptive/frontend.hpp"
#include "models/qwen4/adaptive/windows_session.hpp"
#include "utils/utils.hpp"

#include <cstdlib>
#include <iostream>

namespace flm::qwen4::adaptive {
namespace {
static_assert(HIPEP_BACKEND_ABI_VERSION == 6, "unqualified HIP EP split ABI");
using Generation = HipepGeneration<WindowsSession>;
using Frontend = TextFrontend<Generation>;

std::stop_source stopping;

void flush() noexcept { // TerminateProcess drops what is still buffered
    std::cout.flush();
    std::cerr.flush();
    std::fflush(nullptr);
}

std::filesystem::path environment(const wchar_t* name) {
    std::wstring value(GetEnvironmentVariableW(name, nullptr, 0), L'\0');
    value.resize(GetEnvironmentVariableW(name, value.data(), static_cast<DWORD>(value.size())));
    return value;
}

WindowsSession::Setup setup() {
    WindowsSession::Setup s;
    s.ep = environment(L"FLM_ADAPTIVE_EP_DIR");
    if (s.ep.empty()) s.ep = std::filesystem::path(utils::get_executable_directory()) / "adaptive-moe";
    s.hip = s.ep;
    std::error_code ignored;
    if (!std::filesystem::exists(s.hip / "amdhip64_7.dll", ignored)) {
        const auto sdk = environment(L"HIP_PATH");
        if (sdk.empty())
            throw std::runtime_error("adaptive-moe: HIP_PATH is not set; install the AMD HIP SDK for Windows 7.2 or newer");
        s.hip = sdk / "bin";
    }
    const auto data = environment(L"LOCALAPPDATA");
    if (data.empty()) throw std::runtime_error("adaptive-moe: LOCALAPPDATA is not set, so compiled kernels have no folder");
    s.cache = data / "FastFlowLM" / "adaptive-moe";
    s.usage = device_load::make_reader();
    s.log = [](const std::string& line) { header_print("FLM", "adaptive-moe: " << line); };
    return s;
}

std::unique_ptr<backend::ModelBackend> load(const backend::BackendContext& ctx) {
    const auto stop = stopping.get_token();
    return Frontend::prepare(ctx, [&] { return std::make_shared<PackageFiles>(ctx.model_path, stop); },
        [&](std::shared_ptr<const PackageFiles> files) {
            return Generation::open(std::move(files), stop, [] { return std::make_unique<WindowsSession>(setup()); });
        });
}
} // namespace

// Single-threaded startup, only after seeing the reserved marker. Keep the
// ordinary model catalog, extensions and Qwen4 provider selection unchanged.
void register_windows_provider() {
    auto& formats = catalog::local_package_formats();
    auto it = std::ranges::find(formats, catalog::kAdaptiveMoeMarker, &catalog::LocalPackageFormat::marker);
    if (it == formats.end() || it->read || !it->reserved || it->backend != backend::kAdaptiveMoeBackendId)
        throw std::logic_error("invalid adaptive-moe package registration");
    it->read = CatalogReader{};
    Frontend::register_pair(load, log_privacy::env_switch_on("FLM_ADAPTIVE_BENCH") ? &std::cerr : nullptr);
    std::atexit([] { // an exit() on an error path
        flush();
        end_process(EXIT_FAILURE);
    });
}

void request_stop() noexcept { stopping.request_stop(); }

void end_process(int code) noexcept {
    if (!WindowsSession::loaded()) return;
    TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
}

int finish(int code) noexcept {
    if (Generation::quarantined() && !Generation::try_retire()) {
        std::cerr << "Error: adaptive-moe: the GPU did not confirm that its work ended; the process ends now\n";
        if (!code) code = EXIT_FAILURE;
    }
    flush();
    end_process(code);
    return code;
}
} // namespace flm::qwen4::adaptive

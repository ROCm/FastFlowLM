/// \file npu_device.cpp
/// \brief Open the shared NPU device only when a model needs it.
#include "utils/utils.hpp"
#include "AutoModel/backend_contract.hpp"
#include "utils/load_trace.hpp"

#include <mutex>
#include <system_error>

#if defined(_WIN32) && !defined(FLM_USE_HRX)
#include "xrt/experimental/xrt_ini.h"
#endif

#if defined(_WIN32) && defined(FLM_ENABLE_OGA_HIPEP)
#include <delayimp.h>

static HRESULT load_xrt_imports() {
    __try {
        return __HrLoadAllImportsForDll("xrt_coreutil.dll");
    } __except (GetExceptionCode() == VcppException(ERROR_SEVERITY_ERROR, ERROR_MOD_NOT_FOUND) ||
                GetExceptionCode() == VcppException(ERROR_SEVERITY_ERROR, ERROR_PROC_NOT_FOUND)
                    ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return HRESULT_FROM_WIN32(HRESULT_CODE(GetExceptionCode()));
    }
}
#endif

namespace utils {

bool valid_npu_power_mode(std::string_view mode) {
    return mode == "default" || mode == "powersaver" || mode == "balanced" ||
           mode == "performance" || mode == "turbo";
}

#if defined(_WIN32) && !defined(FLM_USE_HRX)
/// \brief Keep every XRT buffer resident in NPU memory for its whole life.
/// \note The Windows (MCDM) XRT shim makes each BO resident when it is allocated. Its residency
///       controller, on by default since late 2025, then evicts the BOs of any command not run since
///       the last trim when Windows sends a trim notification (periodic or memory pressure), and
///       makes them resident again at the next submit. A model whose runs are built before its
///       weights load (qwen3.6-moe) can see its weights evicted back to system memory during the
///       load and re-paged on the first request. Turning the controller off keeps the residency the
///       BOs get at allocation, which is how FastFlowLM's engines expect their buffers. ryzenai-corelib
///       turns it off for the same reason. XRT reads the key once, at the process's first buffer
///       allocation, so it is set before the device opens; set() throws once the key has been read.
static void disable_xrt_residency_controller() {
    static std::once_flag once;
    std::call_once(once, [] {
        try {
            xrt::ini::set("Runtime.disable_residency_controller", "true");
        } catch (const std::exception& e) {
            header_print("WARNING", "Could not disable the XRT residency controller (" << e.what()
                                        << "); NPU buffers may be evicted to system memory when idle");
        }
    });
}
#endif

static flm_rt::device* open_npu_device() {
    try {
#if defined(_WIN32) && defined(FLM_ENABLE_OGA_HIPEP)
        const auto status = load_xrt_imports();
        if (FAILED(status)) {
            throw std::system_error(HRESULT_CODE(status), std::system_category(), "xrt_coreutil.dll");
        }
#endif
#if defined(_WIN32) && !defined(FLM_USE_HRX)
        disable_xrt_residency_controller();
#endif
        static flm_rt::device device(0);
        return &device;
    } catch (const std::exception& error) {
        throw flm::backend::NpuUnavailable(std::string(flm::backend::kNoNpuDevice) + ": " + error.what());
    }
}

#ifdef _WIN32
/// \brief Set the NPU power mode with the driver's xrt-smi, without letting it hold up the model load.
/// xrt-smi.exe is started directly (no cmd.exe), with no console window and no inherited handles,
/// and is given kWaitMs; it normally returns in ~0.15 s. A failure or a timeout costs only the power
/// mode: the NPU keeps its current mode and the model still loads (#1199).
static void configure_power_mode(const std::string& power_mode) {
    flm::load_trace::Scope scope("xrt_smi.configure_pmode");
    constexpr DWORD kWaitMs = 10000;
    wchar_t system_dir[MAX_PATH];
    const UINT length = GetSystemDirectoryW(system_dir, MAX_PATH);
    const std::wstring exe = (length > 0 && length < MAX_PATH ? std::wstring(system_dir, length)
                                                              : std::wstring(L"C:\\Windows\\System32")) +
                             L"\\AMD\\xrt-smi.exe";
    std::wstring command = L"\"" + exe + L"\" configure --pmode " +
                           std::wstring(power_mode.begin(), power_mode.end());
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                        nullptr, &startup, &process)) {
        header_print("WARNING", "Could not start xrt-smi to set the NPU power mode (Windows error "
                                    << GetLastError() << "); the NPU keeps its current power mode");
        scope.code(static_cast<int>(GetLastError()));
        return;
    }
    CloseHandle(process.hThread);
    const DWORD wait = WaitForSingleObject(process.hProcess, kWaitMs);
    DWORD exit_code = 0;
    if (wait == WAIT_TIMEOUT) {
        TerminateProcess(process.hProcess, 1);
        scope.code(-1);
        header_print("WARNING", "xrt-smi did not set the NPU power mode within " << kWaitMs / 1000
                                    << " s; stopped it, the NPU keeps its current power mode");
    } else if (wait != WAIT_OBJECT_0 || !GetExitCodeProcess(process.hProcess, &exit_code)) {
        exit_code = static_cast<DWORD>(-2);
        header_print("WARNING", "Lost track of xrt-smi while setting the NPU power mode; the NPU may keep "
                                "its current power mode");
    } else if (exit_code != 0) {
        header_print("WARNING", "xrt-smi could not set the NPU power mode to " << power_mode << " (exit code "
                                    << exit_code << "); the NPU keeps its current power mode");
    }
    scope.code(static_cast<int>(exit_code));
    CloseHandle(process.hProcess);
}
#endif

flm_rt::device* require_npu_device(flm_rt::device* shared_device,
                                   const std::string& power_mode) {
#ifdef _WIN32
    if (!valid_npu_power_mode(power_mode)) {
        throw std::invalid_argument("Invalid power mode: " + power_mode);
    }
#else
    (void)power_mode;
#endif
    auto* device = shared_device ? shared_device : open_npu_device();
#ifdef FLM_USE_HRX
    // The device object outlives hrx::Runtime::shutdown(), so it does not open HRX again. Open it here,
    // before any engine does: the app's ensure() then owns the new initialization, and a later shutdown()
    // can close it. An engine's own ensure() would open it without taking ownership. No lock: shutdown()
    // requires that nothing loads while it runs, and every model load comes through here.
    flm_rt::rt();
#endif
#ifdef _WIN32
    static std::once_flag power_configured;
    std::call_once(power_configured, [&] {
        header_print("FLM", "Configuring NPU Power Mode to " + power_mode +
                             (power_mode == "performance" ? " (flm default)" : ""));
        configure_power_mode(power_mode);
    });
#endif
    return device;
}

}  // namespace utils

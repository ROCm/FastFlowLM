/// \file main.cpp
/// \brief Main entry point for the FLM application
/// \author FastFlowLM Team
/// \date 2025-08-05
/// \version 0.9.24
/// \note This is a source file for the main entry point
#pragma once
#include "AutoDecisionModel/auto_decision_model.hpp"
#include "AutoEmbeddingModel/all_embedding_model.hpp"
#include "runner.hpp"
#include "server.hpp"
#include "dual_serve.hpp"
#include "model_list.hpp"
#include "build_features.hpp"
#include "AutoModel/model_backend.hpp"
#include "AutoModel/model_frontend.hpp"
#include "AutoModel/local_model_entry.hpp"
#include "models/qwen4/adaptive/startup.hpp"
#include "model_downloader.hpp"
#include "update.hpp"
#include "AutoModel/local_model_oga.hpp"
#include "utils/utils.hpp"
#include "utils/npu_platform.hpp"
#include "utils/async_console.hpp"
#include "program_args.hpp"
#include "AutoModel/local_model_npu.hpp"
#include "minja/chat-template.hpp"
#include "whisper/whisper_family.hpp"
#ifndef FLM_NO_AUDIO
#include "qwen3_tts/modeling_qwen3_tts.hpp"
#endif
#include <cstring>
#include <iostream>
#include <fstream>
#include <iterator>
#include <string>
#include <tuple>
#include <chrono>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <filesystem>
#include <cstdlib>
#ifdef _WIN32
#include <windows.h>
#include <shlobj.h>
#include <shellapi.h>
#include <io.h>
#include "utils/wmi_helper.hpp"
#endif
#include "utils/vm_args.hpp"
#include <boost/program_options.hpp>
#include "benchmarking.hpp"
#ifdef FLM_ENABLE_CORE
#if defined(FLM_USE_HRX)
#error "FLM_ENABLE_CORE requires the XRT backend (FLM_USE_HRX=OFF): corelib opens the NPU through XRT"
#endif
#include "core/corelib_model_backend.hpp"
#include "core/corelib_runtime.hpp"
#endif
#if defined(FLM_ENABLE_OGA_HIPEP)
#include "oga/oga_hipep_backend.hpp"
#endif

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <linux/types.h>
#include <libdrm/drm.h>
#include <sys/utsname.h>
#include <cerrno>
#include "npu_utils/amdxdna_accel.h"
#endif

#include "AutoModel/automodel.hpp"

#ifndef _WIN32
#include <dlfcn.h>
#endif

// Global variables
///@brief should_exit is used to control the server thread
std::atomic<bool> should_exit(false);
std::mutex exit_mutex;
std::condition_variable exit_cv;

#if !defined(FLM_USE_HRX) && !defined(_WIN32)
///@brief Preload critical XRT libraries from the executable directory
///@details This ensures that dlopen() calls within libraries find the bundled versions
///@note Only on Linux/Unix for the XRT backend; Windows handles DLL loading
///      differently and the HRX backend has no equivalent preload requirement.
void preload_bundled_libraries() {
    std::string exe_dir = utils::get_executable_directory();

    // When running inside a snap, LD_LIBRARY_PATH already points at the
    // bundled XRT libs (e.g. $SNAP/usr/lib/x86_64-linux-gnu).  Passing a
    // bare library name lets the dynamic linker resolve it via
    // LD_LIBRARY_PATH, which avoids hard-coding the arch triplet.
    // Outside of a snap the bundled libraries are expected to live in
    // lib/ relative to the executable.
    const char* snap_env = std::getenv("SNAP");
    std::string lib_prefix = snap_env && *snap_env ? "" : exe_dir + "/lib/";

    const std::vector<std::string> libraries = {
        "libxrt_core.so.2",           // Core - no dependencies
        "libxrt_coreutil.so.2",       // Depends on core
        "libxrt_driver_xdna.so.2",    // Driver
    };

    // Try to load the library with RTLD_GLOBAL so symbols are available to dependent libraries
    // Don't care about failures
    for (const auto& lib : libraries) {
        std::string lib_path = lib_prefix + lib;
        void* handle = dlopen(lib_path.c_str(), RTLD_LAZY | RTLD_GLOBAL);
    }
}
#endif



#ifdef _WIN32
///@brief get_unicode_command_line_args gets Unicode command line arguments
///@param argc_out reference to store argument count
///@return vector of UTF-8 encoded argument strings
std::vector<std::string> get_unicode_command_line_args(int& argc_out) {
    std::vector<std::string> args;
    
    // Get the Unicode command line
    LPWSTR* szArglist;
    int nArgs;
    
    szArglist = CommandLineToArgvW(GetCommandLineW(), &nArgs);
    if (szArglist == nullptr) {
        argc_out = 0;
        return args;
    }
    
    argc_out = nArgs;
    
    // Convert each argument from wide string to UTF-8
    for (int i = 0; i < nArgs; i++) {
        std::wstring warg(szArglist[i]);
        
        // Convert to UTF-8
        int size_needed = WideCharToMultiByte(CP_UTF8, 0, warg.c_str(), (int)warg.size(), nullptr, 0, nullptr, nullptr);
        if (size_needed > 0) {
            std::string utf8_arg(size_needed, 0);
            WideCharToMultiByte(CP_UTF8, 0, warg.c_str(), (int)warg.size(), &utf8_arg[0], size_needed, nullptr, nullptr);
            args.push_back(utf8_arg);
        } else {
            args.push_back(""); // fallback for conversion error
        }
    }
    
    // Free memory allocated by CommandLineToArgvW
    LocalFree(szArglist);
    
    return args;
}
#endif

///@brief get_user_documents_directory gets the user's Documents directory
///@return the user's Documents directory path


///@brief ensure_models_directory creates the models directory if it doesn't exist
///@param exe_dir the executable directory
void ensure_models_directory(const std::string& exe_dir) {
    // Use Documents/flm/models directory on Windows or ~/.config/flm on Linux for models instead of executable directory
    std::string models_dir = utils::get_models_directory();
    if (!std::filesystem::exists(models_dir)) {
        std::filesystem::create_directories(models_dir);
    }
}

std::atomic<bool> running(true);
std::condition_variable cv;
std::mutex mtx;
void signal_handler(int signal) {
    if (signal == SIGINT) {
        running = false;
        cv.notify_one();
    }
}

///@brief create_lm_server is used to create the ollama server
///@param models the model list
///@param default_tag the default tag
///@param port the port to listen on, default is 52625, same with the ollama server
///@param npu_device the NPU device owned by main, shared with the handler
///@return the server
std::unique_ptr<WebServer> create_lm_server(model_list& models, ModelDownloader& downloader, program_args_t& args, flm_rt::device* npu_device);

#ifdef _WIN32
std::string get_driver_version(const std::string& device_name) {
    std::string driver_version;
    wmi::WMIConnection wmi;
    if (!wmi.is_valid()) {
        return "";
    }

    std::wstring query = L"SELECT * FROM Win32_PnPSignedDriver WHERE DeviceName LIKE '%" +
        wmi::string_to_wstring(device_name) + L"%'";

    wmi.query(query, [&driver_version](IWbemClassObject* pObj) {
        if (driver_version.empty()) {  // Only get first match
            driver_version = wmi::get_property_string(pObj, L"DriverVersion");
        }
        });

    return driver_version;
}

std::string identify_npu_arch() {
    wmi::WMIConnection wmi_conn;
    if (!wmi_conn.is_valid()) {
        return "";
    }

    // XDNA2 NPU: AMD vendor 1022, device 17F0
    bool found_xdna2 = false;
    wmi_conn.query(
        L"SELECT PNPDeviceID FROM Win32_PnPEntity WHERE PNPDeviceID LIKE '%VEN_1022&DEV_17F0%'",
        [&found_xdna2](IWbemClassObject* pObj) {
            found_xdna2 = true;
        });

    if (found_xdna2) {
        return "XDNA2";
    }
    return "";
}

#endif

#ifndef _WIN32
///@brief checks this process's memlock limit, raising it to infinity when it can
///@return whether the limit is at least 100 MB once raised
static bool check_memlock(nlohmann::json& validation_json, bool print_human) {
    bool memlock_ok = true;
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
        validation_json["memlock_limit"] = (rl.rlim_cur == RLIM_INFINITY)
            ? "infinity"
            : std::to_string(static_cast<unsigned long long>(rl.rlim_cur));
        if (rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < 100 * 1024 * 1024) {
            struct rlimit rl_new = { RLIM_INFINITY, RLIM_INFINITY };
            if (setrlimit(RLIMIT_MEMLOCK, &rl_new) == 0) {
                rl.rlim_cur = RLIM_INFINITY;
                rl.rlim_max = RLIM_INFINITY;
                validation_json["memlock_limit"] = "infinity";
                if (print_human)
                    header_print_g("Linux", "Memlock Limit: set to infinity");
            } else {
                if (print_human) {
                    header_print_r("ERROR", "Memlock limit is too low (" << (rl.rlim_cur / 1024 / 1024) << "MB). Please raise the limit or set to infinity.");
                }
                memlock_ok = false;
            }
        } else if (print_human) {
            if (rl.rlim_cur == RLIM_INFINITY) {
                header_print_g("Linux", "Memlock Limit: infinity");
            } else {
                header_print("Linux", "Memlock Limit: " << (rl.rlim_cur / 1024 / 1024) << " MB");
            }
        }
    } else {
        if (print_human)
            perror("Failed to get memlock limit");
    }
    validation_json["memlock_ok"] = memlock_ok;
    return memlock_ok;
}
#endif

static bool sanity_check_npu_stack(bool quiet, bool json_output = false) {
    bool print_human = !quiet && !json_output;
#ifdef FLM_ENABLE_CORE
    // The stock checks below hold an XDNA2 device ID, driver line, firmware and
    // column count against what FastFlowLM's own kernels need. On dev04 only
    // corelib's models run, so the NPU is ready when corelib says it can run
    // them: the same gate the core backend comes up behind, which loads XRT
    // and asks whether the NPU stack is one corelib supports, opening no
    // context. On aie2p a corelib build runs FastFlowLM's own models, and they
    // are checked as in any other.
    if (utils::get_device() == utils::npu_platform::dev04) {
        nlohmann::json validation_json = {
            {"object", "npu_stack_validation"},
#ifdef _WIN32
            {"platform", "windows"},
#else
            {"platform", "linux"},
#endif
            {"npu_platform", std::string(utils::platform_id(utils::npu_platform::dev04))},
            {"backend", "core"}
        };
        bool corelib_npu_ok = true;
        try {
            (void)flm::corelib::CorelibRuntime::GetOrCreate(
                std::filesystem::path(utils::get_executable_directory()));
        } catch (const std::exception& e) {
            corelib_npu_ok = false;
            validation_json["corelib_error"] = e.what();
            if (print_human)
                header_print_r("ERROR", "corelib cannot run on this NPU: " << e.what());
        }
        validation_json["corelib_npu_ok"] = corelib_npu_ok;
        if (corelib_npu_ok && print_human)
            header_print_g("FLM", "corelib: NPU usable");
        bool ready = corelib_npu_ok;
#ifndef _WIN32
        ready = check_memlock(validation_json, print_human) && ready;
#endif
        if (print_human)
            header_print_g("FLM", "NPU platform: " << validation_json["npu_platform"].get<std::string>());
        validation_json["ready"] = ready;
        if (json_output)
            std::cout << validation_json.dump(4) << std::endl;
        return ready;
    }
#endif
#ifndef _WIN32
    nlohmann::json validation_json = {
        {"object", "npu_stack_validation"},
        {"platform", "windows"},
        {"kernel_ok", true},
        {"amd_device_found", true},
        {"all_fw_ok", true},
        {"enough_cols", true},
        {"memlock_ok", true},
        {"devices", nlohmann::json::array()},
        {"ready", true}
    };
    validation_json["platform"] = "linux";
    // The same generation the catalog was filtered for in main().
    validation_json["npu_platform"] =
        std::string(utils::platform_id(utils::get_device()));
    // Check kernel version
    struct utsname u_name;
    if (uname(&u_name) != 0) {
        if (print_human)
            perror("Failed to get kernel version");
        validation_json["kernel_ok"] = false;
        validation_json["ready"] = false;
        if (json_output) {
            std::cout << validation_json.dump(4) << std::endl;
        }
        return false;
    }
    validation_json["kernel"] = u_name.release;
    if (print_human) {
        header_print("Linux", "Kernel: " << u_name.release);
    }

    // Check firmware version of all AMD devices
    bool all_fw_ok = true;
    bool enough_cols = true;
    bool amd_device_found = false;
    bool drm_version_ok = true;
    bool kernel_ok = true;

    for (int i = 0; i < 16; ++i) {
        std::string dev_name = "/dev/accel/accel" + std::to_string(i);
        int fd = open(dev_name.c_str(), O_RDWR);

        if (fd < 0) {
            if (errno == ENOENT)
                break;
            if (errno == EBUSY) {
                validation_json["devices"].push_back({{"device", dev_name}, {"busy", true}});
                if (print_human)
                    header_print_r("ERROR", "NPU " + dev_name + " could not be opened: device busy");
            }
            continue;
        }

        struct drm_version drm_v;
        memset(&drm_v, 0, sizeof(drm_v));
        std::string drm_version_str = "unknown";
        if (ioctl(fd, DRM_IOCTL_VERSION, &drm_v) == 0) {
            drm_version_str = std::to_string(drm_v.version_major) + "." + std::to_string(drm_v.version_minor);
            if (!(drm_v.version_major > 0 || (drm_v.version_major == 0 && drm_v.version_minor >= 6))) {
                drm_version_ok = false;
            }
        } else {
            drm_version_ok = false;
        }
        validation_json["drm_version"] = drm_version_str;

        amdxdna_drm_query_firmware_version query_fw_version;
        amdxdna_drm_get_info get_info = {
            .param = DRM_AMDXDNA_QUERY_FIRMWARE_VERSION,
            .buffer_size = sizeof(amdxdna_drm_query_firmware_version),
            .buffer = (unsigned long)&query_fw_version,
        };

        int ret = ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &get_info);
        if (ret < 0) {
            close(fd);
            // ENOTTY means it's not an AMD device, just ignore it.
            if (errno != ENOTTY) {
                 if (!quiet) {
                    header_print_r("ERROR", "Error code: " << ret << " on " << dev_name);
                    perror("Failed to get firmware version");
                 }
            }
            continue;
        }

        amd_device_found = true;

        nlohmann::json device_entry = {
            {"device", dev_name},
            {"fw_major", query_fw_version.major},
            {"fw_minor", query_fw_version.minor},
            {"fw_patch", query_fw_version.patch},
            {"fw_build", query_fw_version.build}
        };

        bool fw_ok = (query_fw_version.major > 1 || (query_fw_version.major == 1 && query_fw_version.minor >= 1));
        device_entry["fw_ok"] = fw_ok;
        if (!fw_ok) {
            all_fw_ok = false;
            if (print_human) {
                header_print_r("ERROR", "NPU firmware version on " + dev_name + " is incompatible. Please update NPU firmware!");
            }
        }

        amdxdna_drm_query_aie_metadata query_aie_metadata;
        get_info.param = DRM_AMDXDNA_QUERY_AIE_METADATA;
        get_info.buffer_size = sizeof(amdxdna_drm_query_aie_metadata);
        get_info.buffer = (unsigned long)&query_aie_metadata;
        if (ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &get_info) == 0) {
            device_entry["cols"] = query_aie_metadata.cols;
            if (query_aie_metadata.cols < 8) {
                enough_cols = false;
                if (print_human) {
                    header_print_r("ERROR", "NPU " + dev_name + " does not have enough columns (" << query_aie_metadata.cols << " < 8)");
                }
            }
        }
        close(fd);

        if (print_human) {
            header_print_g("Linux", "NPU: " + dev_name + " with " + std::to_string(query_aie_metadata.cols) + " columns");
            header_print_g("Linux", "NPU FW Version: " << query_fw_version.major << "." << query_fw_version.minor << "." << query_fw_version.patch << "." << query_fw_version.build);
        }

        validation_json["devices"].push_back(device_entry);
    }
    validation_json["amd_device_found"] = amd_device_found;
    validation_json["all_fw_ok"] = all_fw_ok;
    validation_json["enough_cols"] = enough_cols;

    if (amd_device_found) {
        if (!drm_version_ok)
            kernel_ok = false;
        if (print_human) {
            if (drm_version_ok)
                header_print_g("Linux", "amdxdna version: " << validation_json["drm_version"].get<std::string>());
            else
                header_print_r("ERROR", "amdxdna version " << validation_json["drm_version"].get<std::string>() << " is incompatible");
        }
    }
    validation_json["kernel_ok"] = kernel_ok;

    if (!amd_device_found && print_human) {
        header_print_r("ERROR", "No NPU device found.");
    }

    const bool memlock_ok = check_memlock(validation_json, print_human);

    if (print_human) {
        header_print_g("Linux", "NPU platform: " << validation_json["npu_platform"].get<std::string>());
    }

    bool overall_ok = amd_device_found && kernel_ok && all_fw_ok && enough_cols && memlock_ok;
    validation_json["ready"] = overall_ok;
    if (json_output) {
        std::cout << validation_json.dump(4) << std::endl;
    }

    return overall_ok;
#else
    nlohmann::json validation_json = {
        {"object", "npu_stack_validation"},
        {"platform", "windows"},
        {"amd_device_found", true},
        {"npu_driver_ok", true},
        {"npu_platform",
         std::string(utils::platform_id(utils::get_device()))},
        {"ready", true}
    };
    std::string npu_arch = identify_npu_arch();
    if (npu_arch.empty()) {
        if (print_human)
            header_print("Error", "No XDNA2 NPU hardware detected");
        validation_json["ready"] = false;
        validation_json["amd_device_found"] = false;
        if (json_output) {
            std::cout << validation_json.dump(4) << std::endl;
        }
        return false;
    }

    std::string min_drv = __NPU_VERSION__;
    std::string drv = get_driver_version("NPU Compute Accelerator Device");
    int mver_0, mver_1, mver_2, mver_3;
    int ver_0, ver_1, ver_2, ver_3;
    sscanf(min_drv.c_str(), "%d.%d.%d.%d", &mver_0, &mver_1, &mver_2, &mver_3);
    sscanf(drv.c_str(), "%d.%d.%d.%d", &ver_0, &ver_1, &ver_2, &ver_3);

    if (ver_3 < mver_3) {
        if (print_human) {
            header_print("Error", "NPU driver version doesn't meet the minimum!");
        }
        validation_json["ready"] = false;
        validation_json["npu_driver_ok"] = false;
        if (json_output) {
            std::cout << validation_json.dump(4) << std::endl;
        }
        return false;
    }

    if (print_human) {
        header_print_g("Windows", "NPU: " << npu_arch);
        header_print_g("Windows", "NPU dirver version: " << drv);
        header_print_g("Windows", "NPU platform: " << validation_json["npu_platform"].get<std::string>());
    }

    if (json_output) {
        std::cout << validation_json.dump(4) << std::endl;
    }
    return true;
#endif
}


#ifdef FLM_ENABLE_CORE
/// \brief brings corelib up for the process and tears it down on every exit path
/// \note main() has early `return 1`s and a catch-all, so the teardown has to be
///       a destructor rather than a trailing call. A failed shutdown must not
///       mask whatever the program was already reporting, hence the swallow.
struct CoreProcessGuard {
    ~CoreProcessGuard() {
        try {
            flm::corelib::CorelibRuntime::ShutdownProcess();
        } catch (const std::exception& e) {
            std::cerr << "Warning: corelib shutdown failed: " << e.what() << std::endl;
        } catch (...) {
            std::cerr << "Warning: corelib shutdown failed" << std::endl;
        }
    }
};
#endif

#if defined(_WIN32) && defined(FLM_ENABLE_OGA_HIPEP)
///@brief end a process that loaded hip-ep at Ctrl+C, Ctrl+Break or closing its console
///@note The default handler, which runs when this one returns FALSE, ends the process
///      through ExitProcess, which never finishes once hip-ep is loaded.
static BOOL WINAPI end_hipep_process_on_console_event(DWORD event) {
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT || event == CTRL_CLOSE_EVENT) {
        flm::oga::EndProcessIfHipEpLoaded(STATUS_CONTROL_C_EXIT);
    }
    return FALSE;
}
#endif

#ifdef FLM_ENABLE_ADAPTIVE_MOE
///@brief stop an adaptive-moe server on Ctrl+C; a second Ctrl+C, or closing the console, ends it at once
///@note As in llama-server: the first one lets the GPU finish its step, the second does not wait for it.
static BOOL WINAPI stop_adaptive_on_console_event(DWORD event) {
    static std::atomic_flag asked;
    if ((event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT) && !asked.test_and_set()) {
        std::cerr << "\nStopping. Press Ctrl+C again to end now." << std::endl;
        flm::qwen4::adaptive::request_stop();
        {
            std::lock_guard<std::mutex> lock(mtx);
            running = false;
        }
        cv.notify_all();
        return TRUE;
    }
    flm::qwen4::adaptive::end_process(static_cast<int>(STATUS_CONTROL_C_EXIT));
    return FALSE;
}
#endif

///@brief make the folder named by --model-dir a catalog model for this process
///@param args the parsed arguments; model_tag is set to the new model's tag
///@param models the catalog the entry is added to
///@param platform the NPU platform id of this machine, which a package built for one generation is bound to
///@return false after printing why the folder cannot be run
///@note The folder's files say which package format it holds and so which backend
///      runs it (see AutoModel/local_model_*.hpp). The families listed in the
///      error are those this build can run on that backend: a frontend exists
///      and the backend is registered for it.
static bool register_local_model(program_args_t& args, model_list& models, const std::string& platform,
                                 bool adaptive) {
    auto& frontends = flm::frontend::FrontendRegistry::instance();
    auto& backends = flm::backend::BackendRegistry::instance();
    try {
        // --think / --tools: unset leaves the chat template in charge
        auto local = flm::catalog::build_local_model_entry(args.model_dir, args.family, platform,
                                                           args.think_override, args.tools_override, adaptive);
        if (adaptive) flm::qwen4::adaptive::check_adaptive_pair(local, frontends, backends);
        const std::string backend = local.backend;
        if (!frontends.has(args.family) || !backends.has(args.family, backend)) {
            std::string runnable;
            for (const auto& family : frontends.available()) {
                if (!backends.has(family, backend)) continue;
                if (!runnable.empty()) runnable += ", ";
                runnable += family;
            }
            header_print("ERROR", "--family " << args.family << " cannot run this model folder in this build ("
                                              << backend << ")"
                                              << (runnable.empty() ? std::string()
                                                                   : "; families that can: " + runnable));
            return false;
        }
        const std::string folder = local.entry.at("name").get<std::string>();
        models.add_local_model(local.model_type, local.size, std::move(local.entry));
        args.model_tag = local.tag;
        header_print("FLM", "Model folder " << folder << " runs as " << local.tag
                                             << " (family " << args.family << ", " << backend << ")");
        return true;
    } catch (const std::exception& error) {
        header_print("ERROR", "--model-dir: " << error.what());
        return false;
    }
}

///@brief `flm list --check-updates`: every installed oga-hipep model, or the one args.model_tag names,
///       against the newest revision of its Hugging Face repo
///@return the exit code
///@note Reads only: `flm pull <tag> --update` is what downloads the newer files.
static int list_model_updates(model_list& models, ModelDownloader& downloader, const program_args_t& args) {
    namespace update = flm::model_update;
    if (args.list_filter == "not-installed") {
        header_print("ERROR", "--check-updates compares installed models; it does not combine with --filter not-installed");
        return 1;
    }
    std::string only;
    if (!args.model_tag.empty() && args.model_tag != "model-faker") {
        only = models.rectify_model_tag(args.model_tag);
        if (!models.is_model_supported(only)) {
            header_print("ERROR", "Model not found: " << args.model_tag << "; Please check with `flm list` and try again.");
            return 1;
        }
        if (!update::tracks_updates(models.get_model_info(only).second)) {
            header_print("ERROR", only << " is not an oga-hipep model from a Hugging Face repo; --check-updates "
                                          "compares those only. Other models change with FastFlowLM releases.");
            return 1;
        }
    }
    // Installed as `flm list --filter installed` has it: every file is there (nothing is hashed).
    std::vector<nlohmann::json> installed;
    const nlohmann::json catalog = models.get_all_models();
    for (const auto& model : catalog["models"]) {
        const std::string tag = model["name"].get<std::string>();
        if ((!only.empty() && tag != only) || !update::tracks_updates(model)) continue;
        if (downloader.is_model_downloaded(tag, true, /*fast_check=*/true) == ModelDownloader::ModelStatus::Ready) {
            installed.push_back(model);
        }
    }
    if (!only.empty() && installed.empty()) {
        header_print("ERROR", only << " is not installed; run `flm pull " << only << "` first.");
        return 1;
    }

    // Once the Hub is out of reach the other models skip it rather than each wait out the timeout.
    std::string unreachable;
    const update::Fetch fetch = [&unreachable](const std::string& url, bool use_hf_token) {
        if (!unreachable.empty()) return download_utils::HttpResponse{0, {}, unreachable};
        auto response = download_utils::http_get(url, use_hf_token);
        if (response.status == 0) unreachable = response.error.empty() ? "no answer from Hugging Face" : response.error;
        return response;
    };

    nlohmann::json output = {{"models", nlohmann::json::array()}};
    if (!args.json_output) std::cout << "Models:" << std::endl;
    for (auto& model : installed) {
        const std::string tag = model["name"].get<std::string>();
        nlohmann::json update_json;
        std::string line;
        const char* icon = " ❔";
        try {
            const update::Check check = downloader.check_update(tag, fetch);
            update_json = update::to_json(check);
            line = update::describe(check);
            if (check.status == update::Status::UpToDate) icon = " ✅";
            else if (check.status == update::Status::UpdateAvailable) icon = " ⬆️";
        } catch (const std::exception& e) {
            update_json = {{"status", "unknown"}, {"note", e.what()}};
            line = std::string("not checked: ") + e.what();
        }
        if (args.json_output) {
            model["installed"] = true;
            model["update"] = std::move(update_json);
            output["models"].push_back(std::move(model));
        } else {
            std::cout << "  - " << tag << (args.sub_process_mode ? "" : icon) << " " << line << std::endl;
        }
    }
    if (args.json_output) {
        std::cout << output.dump(4) << std::endl;
    } else if (installed.empty()) {
        std::cout << "  No installed oga-hipep models." << std::endl;
    }
    return 0;
}

///@brief run the command line; main ends the process with its result
///@param argc the number of arguments
///@param argv the arguments
///@return the exit code
/// \brief the family of a catalog tag ("" when the catalog has no family for it)
static std::string family_of_tag(model_list& models, const std::string& tag) {
    if (!models.is_model_supported(models.rectify_model_tag(tag))) return "";
    return models.get_model_info(tag).second.value("details", nlohmann::json::object()).value("family", std::string());
}

#ifndef FLM_NO_AUDIO
/// \brief `flm tts <tag> "<text>"`: speak the text into a WAV file
static int run_tts(model_list& models, ModelDownloader& downloader, const program_args_t& args) {
    const auto [tag, info] = models.get_model_info(args.model_tag);
    switch (downloader.is_model_downloaded(tag, false, /*fast_check=*/true)) {
        case ModelDownloader::ModelStatus::Ready:
            break;
        case ModelDownloader::ModelStatus::Outdated:
        case ModelDownloader::ModelStatus::Missing:
            if (!downloader.pull_model(tag, args.modelscope)) {
                header_print("ERROR", "Failed to pull model: " + tag);
                return 1;
            }
            break;
        case ModelDownloader::ModelStatus::Incompatible:
            header_print("ERROR", "Model is incompatible with this version of FastFlowLM: " + tag);
            return 1;
    }
    const std::string folder = info.value("xclbin_folder", info.at("name").get<std::string>());
    Qwen3TTS tts(utils::require_npu_device(nullptr, args.power_mode), args.preemption);
    tts.load_model(models.get_model_path(tag), utils::path_join(utils::find_xclbin_path(), "xclbins", folder));
    Qwen3TTS::options o;
    o.text = args.tts_text;
    o.voice = args.tts_voice;
    o.instructions = args.tts_instructions;
    o.language = args.tts_language;
    o.seed = args.tts_seed;
    o.ref_text = args.tts_ref_text;
    o.x_vector_only = args.tts_x_vector_only;
    if (!args.tts_ref_audio.empty()) {
        std::ifstream clip(args.tts_ref_audio, std::ios::binary);
        if (!clip) {
            header_print("ERROR", "cannot read --ref-audio " << args.tts_ref_audio);
            return 1;
        }
        o.ref_audio.assign(std::istreambuf_iterator<char>(clip), std::istreambuf_iterator<char>());
    }
    try {
        const Qwen3TTS::result r = tts.synthesize(o, tag);
        std::ofstream out(args.tts_output, std::ios::binary);
        const std::string wav = Qwen3TTS::to_wav(r.samples);
        out.write(wav.data(), (std::streamsize)wav.size());
        if (!out) {
            header_print("ERROR", "could not write " << args.tts_output);
            return 1;
        }
        header_print("FLM", "Wrote " << args.tts_output << ": " << r.seconds << " s of speech, "
                            << (r.clone.empty() ? "voice " + r.voice : "cloned voice (" + r.clone + ")")
                            << ", language " << r.language << ", seed " << o.seed);
    } catch (const Qwen3TTS::request_error& e) {
        header_print("ERROR", e.what());
        return 1;
    }
    return 0;
}
#endif

static int run_flm(int argc, char* argv[]) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#if defined(FLM_ENABLE_OGA_HIPEP)
    SetConsoleCtrlHandler(end_hipep_process_on_console_event, TRUE);
    // The exit(EXIT_FAILURE) of an error path would hang the same way.
    std::atexit([] { flm::oga::EndProcessIfHipEpLoaded(EXIT_FAILURE); });
#endif
#elif !defined(FLM_USE_HRX)
    // XRT backend: preload bundled XRT libraries from the executable directory.
    preload_bundled_libraries();
#endif
    
    // Parse command line arguments using Boost Program Options
    program_args_t parsed_args;
    if (!arg_utils::parse_options(argc, argv, parsed_args)) {
        return 1;
    }

    if (parsed_args.command == "help") {
        return 0;
    }

    if (parsed_args.command == "version") {
#ifdef FLM_NO_AUDIO
        if (parsed_args.json_output) {
            std::cout << "{ \"version\": \"" << __FLM_VERSION__ << "\", \"audio\": false }" << std::endl;
        } else {
            std::cout << "FLM v" << __FLM_VERSION__ << " (text-only build: no audio)" << std::endl;
        }
#else
        if (parsed_args.json_output) {
            std::cout << "{ \"version\": \"" << __FLM_VERSION__ << "\" }" << std::endl;
        } else {
            std::cout << "FLM v" << __FLM_VERSION__ << std::endl;
        }
#endif
        return 0;
    }

    if (parsed_args.command == "port") {
        if (parsed_args.json_output) {
            std::cout << "{ \"port\": " << utils::get_server_port(parsed_args.port) << " }" << std::endl;
        } else {
            std::cout << "Server Port: " << utils::get_server_port(parsed_args.port) << std::endl;
        }
        return 0;
    }

    if (parsed_args.command == "uninstall") {
#if defined(FLM_ENABLE_OGA_HIPEP)
        try {
            return flm::oga::UninstallHipEp() ? 0 : 1;
        } catch (const std::exception& e) {
            header_print("ERROR", e.what());
            return 1;
        }
#else
        header_print("ERROR", "This flm build has no oga-hipep backend, so it installs no hip-ep runtime");
        return 1;
#endif
    }

    bool adaptive = false;
    try {
        const auto* configured = std::getenv("FLM_BACKEND");
        void (*on_marker)() = nullptr;
#ifdef FLM_ENABLE_ADAPTIVE_MOE
        on_marker = flm::qwen4::adaptive::register_windows_provider;
#endif
        adaptive = flm::qwen4::adaptive::adaptive_startup(parsed_args, configured ? configured : "", on_marker);
#ifdef FLM_ENABLE_ADAPTIVE_MOE
        if (adaptive) SetConsoleCtrlHandler(stop_adaptive_on_console_event, TRUE);
#endif
    } catch (const std::exception& error) {
        header_print("ERROR", "--model-dir: " << error.what());
        return 1;
    }

    // Get the command, model tag, and force flag
    std::string exe_dir = utils::get_executable_directory();
    std::string config_path;
    try {
        if (!adaptive) config_path = utils::find_model_list(parsed_args.json_output);
        // header_print("FLM", "Fetching models from: " + config_path);
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }

#ifdef FLM_ENABLE_CORE
    // Declared before the extension guard so extension objects are destroyed
    // before their underlying runtime is shut down.
    CoreProcessGuard core_guard;
    flm::core::SetRequestedKvCacheBits(parsed_args.kv_cache_bits);
#else
    if (parsed_args.kv_cache_bits != 0)
        header_print("WARNING", "--kv-cache-bits is ignored: this flm build has no core backend");
#endif
    auto& frontend_registry = flm::frontend::FrontendRegistry::instance();
    struct ExtensionUnloadGuard {
        flm::frontend::FrontendRegistry& registry;
        ~ExtensionUnloadGuard() { registry.unload_extensions(); }
    } extension_unload_guard{frontend_registry};

    if (!parsed_args.model_extensions.empty()) {
        try {
            const auto reserved_model_tags =
                flm::catalog::load_model_catalog_tags(config_path);
            for (const auto& manifest : parsed_args.model_extensions) {
                frontend_registry.load_extension(
                    manifest, reserved_model_tags);
            }
        } catch (const std::exception& error) {
            header_print("ERROR", "Failed to load model extension: "
                                      << error.what());
            return 1;
        }
    }

    // Get the models directory from environment variable or default
    std::string models_dir = adaptive ? std::string{} : utils::get_models_directory();

    // validate opens its own probe device; do not open a model device first.
    if (parsed_args.command == "validate") {
        return sanity_check_npu_stack(false, parsed_args.json_output) ? 0 : 1;
    }

    // Two things decide what this binary can run, and they are independent.
    // The generation is the machine's, answered by the device itself, and says
    // which artifacts run here at all; the backend ids are the kernel flows
    // that were linked in, and a tag names its own flow.
    // A dedicated GPU package does not need an NPU generation. In a
    // core-enabled build even querying it can initialize the NPU runtime.
    const auto platform = adaptive ? std::string{} : std::string(utils::platform_id(utils::get_device()));

    auto& backend_registry = flm::backend::BackendRegistry::instance();
    auto availble_models = adaptive
        ? model_list::for_single_local(backend_registry.backend_ids(), backend_registry.provider_inventory())
        : model_list(config_path, models_dir, platform, backend_registry.backend_ids(),
                     frontend_registry.catalog_overlays(), frontend_registry.available(),
                     backend_registry.provider_inventory());

    // --model-dir: the folder is the model, so it becomes a catalog entry here and
    // everything below sees an ordinary tag.
    if (!parsed_args.model_dir.empty() &&
        !register_local_model(parsed_args, availble_models, platform, adaptive)) {
        return 1;
    }

    const bool starts_model = parsed_args.command == "run" || parsed_args.command == "serve" ||
                              parsed_args.command == "bench" || parsed_args.command == "tts";

    // An NPU folder runs on the kernels filed under xclbins/<model name>; pick that folder.
    if (!adaptive && !parsed_args.model_dir.empty()) {
        try {
            const std::string note = flm::catalog::select_npu_kernels(
                availble_models, parsed_args.model_tag, parsed_args.family, parsed_args.xclbin_folder,
                std::filesystem::path(utils::find_xclbin_path()) / "xclbins");
            if (!note.empty()) header_print("FLM", note);
        } catch (const std::exception& error) {
            header_print("ERROR", "--model-dir: " << error.what());
            return 1;
        }
    }

    // Set process priority to high for better performance
#ifdef _WIN32
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#endif

    if (parsed_args.command == "run" || parsed_args.command == "serve" || parsed_args.command == "pull" || parsed_args.command == "remove" || parsed_args.command == "check" || parsed_args.command == "bench" || parsed_args.command == "tts") {
        parsed_args.model_tag = availble_models.rectify_model_tag(parsed_args.model_tag);
#ifdef FLM_NO_AUDIO
        if (availble_models.is_audio_model_left_out(parsed_args.model_tag)) {
            header_print("ERROR", parsed_args.model_tag << " is a speech model, not in this build: " << flm::kNoAudioMessage);
            return 1;
        }
#endif
      if (parsed_args.model_tag != "model-faker" && (!availble_models.is_model_supported(parsed_args.model_tag))) {
            header_print("ERROR", "Model not found: " << parsed_args.model_tag << "; Please check with `flm list` and try again.");
            return 1;
        }
    }
  
    if (parsed_args.command == "serve" || parsed_args.command == "run") {
        // -a / -e must name a model of the right kind.
        auto family_of = [&](const std::string& tag) {
            auto [resolved_tag, info] = availble_models.get_model_info(tag);
            return info.value("details", nlohmann::json::object()).value("family", std::string());
        };
#ifdef FLM_NO_AUDIO
        if (parsed_args.asr) {
            header_print("ERROR", "--asr: " << flm::kNoAudioMessage);
            return 1;
        }
#endif
        if (parsed_args.asr) {
            if (!availble_models.is_model_supported(parsed_args.asr_tag)) {
                header_print("ERROR", "ASR model not found: " << parsed_args.asr_tag << "; Please check with `flm list` and try again.");
                return 1;
            }
            const std::string asr_family = family_of(parsed_args.asr_tag);
            const bool serve_only = flm::is_qwen3_asr_family(asr_family) || flm::is_engine_asr_family(asr_family);
            if (!flm::is_whisper_family(asr_family) && !(serve_only && parsed_args.command == "serve")) {
                header_print("ERROR", parsed_args.asr_tag << " is not an ASR model" << (serve_only ? " for `flm run`; use `flm serve`" : "") << "; use e.g. -a whisper-v3:turbo");
                return 1;
            }
        }
        if (!parsed_args.tts_tag.empty()) {
#ifdef FLM_NO_AUDIO
            header_print("ERROR", "--tts: " << flm::kNoAudioMessage);
            return 1;
#endif
            parsed_args.tts_tag = availble_models.rectify_model_tag(parsed_args.tts_tag);
            if (!availble_models.is_model_supported(parsed_args.tts_tag)) {
                header_print("ERROR", "TTS model not found: " << parsed_args.tts_tag << "; Please check with `flm list` and try again.");
                return 1;
            }
            if (!flm::is_tts_family(family_of(parsed_args.tts_tag))) {
                header_print("ERROR", parsed_args.tts_tag << " is not a text-to-speech model; use e.g. --tts qwen3-tts:1.7b-customvoice");
                return 1;
            }
            if (flm::is_tts_family(family_of(parsed_args.model_tag))) {
                header_print("ERROR", parsed_args.model_tag << " is a text-to-speech model: serve it alone (`flm serve "
                                      << parsed_args.model_tag << "`) or next to a chat model with --tts");
                return 1;
            }
        }
        if (parsed_args.embed) {
            parsed_args.embed_tag = availble_models.rectify_model_tag(parsed_args.embed_tag);
            if (!availble_models.is_model_supported(parsed_args.embed_tag)) {
                header_print("ERROR", "Embedding model not found: " << parsed_args.embed_tag << "; Please check with `flm list` and try again.");
                return 1;
            }
            if (!is_embedding_model(availble_models.get_model_info(parsed_args.embed_tag).second)) {
                header_print("ERROR", parsed_args.embed_tag << " is not an embedding model; use e.g. -e embed-gemma:300m");
                return 1;
            }
        }
        if (!parsed_args.second_model_tag.empty()) {
            try {
                std::tie(parsed_args.model_tag, parsed_args.second_model_tag) = flm::residency::validate_dual_serve_models(
                    availble_models, parsed_args, [&](const nlohmann::json& info) {
                        return frontend_registry.generation_provider(info.at("details").at("family").get<std::string>(),
                                                                     info.value("frontend_provider", std::string()));
                    });
            } catch (const std::exception& e) {
                header_print("ERROR", "Cannot serve these two models together: " << e.what());
                return 1;
            }
        }
        if (parsed_args.command == "serve" && parsed_args.auto_model) {
            try {
                const int effective_ctx = parsed_args.ctx_length != -1 ? std::max(parsed_args.ctx_length, 512) : -1;
                (void)validate_auto_model_config(availble_models, parsed_args, effective_ctx);
            } catch (const std::exception& e) {
                header_print("ERROR", e.what());
                return 1;
            }
        }
    }

    if (starts_model && !utils::valid_npu_power_mode(parsed_args.power_mode)) {
        std::cout << "Invalid power mode: " << parsed_args.power_mode << std::endl;
        std::cout << "Valid power modes: default, powersaver, balanced, performance, turbo" << std::endl;
        return 1;
    }

    // Handle special case for serve command - use default tag if none provided
    if (parsed_args.command == "serve" && parsed_args.model_tag.empty()) {
        parsed_args.model_tag = "model-faker"; // Use default tag
    }

#ifndef _WIN32
    // Raise memlock limit to accommodate the model being loaded
    if ((parsed_args.command == "run" || parsed_args.command == "serve" || parsed_args.command == "bench" || parsed_args.command == "tts")) {
        rlim_t model_size = 0;
        rlim_t asr_size = 0;
        rlim_t embedding_size = 0;

        for (const auto& tag : {parsed_args.model_tag, parsed_args.second_model_tag}) {
            if (tag == "model-faker" || tag.empty()) continue;
            auto [resolved_tag, model_info] = availble_models.get_model_info(tag);
            if (model_info.contains("size")) {
                model_size += model_info["size"].get<uint64_t>();
            }
        }
        if (parsed_args.asr) {
            asr_size = 1000000000;
            header_print_g("FLM", "ASR mode enabled: reserving additional 1GB of memory");
        }
        if (!parsed_args.tts_tag.empty()) {
            const uint64_t tts_size = availble_models.get_model_info(parsed_args.tts_tag).second.value("size", uint64_t{3000000000});
            asr_size += tts_size;
            header_print_g("FLM", "TTS model enabled: reserving additional " << tts_size / 1000000 << " MB of memory");
        }
        if (parsed_args.embed) {
            embedding_size = availble_models.get_model_info(parsed_args.embed_tag).second.value("size", uint64_t{300000000});
            header_print_g("FLM", "Embedding mode enabled: reserving additional " << embedding_size / 1000000 << "MB of memory");
        }
        if (!parsed_args.decision.empty()) {
            // the decision model's own weights (d3:edge ~0.6 GB, d3:lite 0.56 GB, d3:nano 1.34 GB, d3:mini 3.43 GB, d3:flash ~5.5 GB in the catalog's size) plus
            // its scratch: 1 GB by default (a 4096-row pass; bigger prompts allocate per call) and the fp32 readout. A
            // catalog entry whose 32,768-token pass needs far more (d3:turbo, 27B: ~7.3 GB of pass scratch and ~1.4 GB of
            // transients, audit estimate) says so in "scratch" (bytes).
            uint64_t decision_size = 0;
            uint64_t decision_scratch = 1000000000;
            auto [decision_tag, decision_info] = availble_models.get_model_info(parsed_args.decision);
            if (decision_info.contains("size")) {
                decision_size = decision_info["size"].get<uint64_t>();
            }
            if (decision_info.contains("scratch")) {
                decision_scratch = decision_info["scratch"].get<uint64_t>();
            }
            embedding_size += decision_size + decision_scratch;
            header_print_g("FLM", "Decision model enabled: reserving additional "
                                      << ((decision_size + decision_scratch) / 1000000) << " MB of memory");
        }

        // Add 512MB overhead for working memory beyond the model itself
        rlim_t required = model_size + asr_size + embedding_size + (512ULL * 1024 * 1024);
        struct rlimit rl;
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
            if (rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < required) {
                struct rlimit rl_new = { required, required };
                if (setrlimit(RLIMIT_MEMLOCK, &rl_new) == 0) {
                    header_print_g("Linux", "Memlock Limit: raised to " << (required / 1024 / 1024) << " MB");
                } else {
                    header_print("Linux", "Warning: could not raise memlock limit to " << (required / 1024 / 1024) << " MB");
                }
            }
        }
    }
#endif

    // code for all commands:

    if (parsed_args.preemption){
        header_print("FLM", "Allowing high priority tasks to preempt FLM!");
    }


    try {

        // Load the model list with the models directory as the base
        ModelDownloader downloader(availble_models);
#if defined(FLM_ENABLE_OGA_HIPEP)
        downloader.set_hipep_runtime(flm::model_update::parse_version(flm::oga::HipEpRuntimeVersion()));
#endif
        if (parsed_args.dry_run) {
            std::cout << downloader.preview_pull(parsed_args.model_tag, parsed_args.modelscope, parsed_args.force_redownload);
            return 0;
        }

        // Ensure models directory exists
        if (!adaptive && !std::filesystem::exists(models_dir)) {
            std::filesystem::create_directories(models_dir);
        }

        // A decision model answers System One requests over HTTP only; it is not a chat model.
        if ((parsed_args.command == "run" || parsed_args.command == "serve" || parsed_args.command == "bench") &&
            decisionModelTags.count(parsed_args.model_tag)) {
            header_print("FLM", parsed_args.model_tag << " is a decision model: serve it with `flm serve --decision "
                                << parsed_args.model_tag << "` (optionally next to a chat model) and POST /v1/systemone");
            return 1;
        }
        if ((parsed_args.command == "run" || parsed_args.command == "bench") &&
            parsed_args.model_tag != "model-faker" &&
            is_embedding_model(availble_models.get_model_info(parsed_args.model_tag).second)) {
            header_print("ERROR", parsed_args.model_tag << " is an embedding model: use `flm serve "
                                  << parsed_args.model_tag << "` and POST /v1/embeddings");
            return 1;
        }
        if ((parsed_args.command == "run" || parsed_args.command == "bench") &&
            parsed_args.model_tag != "model-faker" &&
            flm::catalog::is_rerank_model(availble_models.get_model_info(parsed_args.model_tag).second)) {
            header_print("ERROR", parsed_args.model_tag << " is a reranking model: use `flm serve "
                                  << parsed_args.model_tag << "` and POST /v1/rerank");
            return 1;
        }
        if ((parsed_args.command == "run" || parsed_args.command == "serve" || parsed_args.command == "bench") &&
            parsed_args.model_tag != "model-faker" &&
            flm::is_engine_asr_family(availble_models.get_model_info(parsed_args.model_tag).second
                                     .value("details", nlohmann::json::object()).value("family", std::string()))) {
            header_print("ERROR", parsed_args.model_tag << " is a transcription model: use `flm serve -a "
                                  << parsed_args.model_tag << "` and POST /v1/audio/transcriptions");
            return 1;
        }
        const bool tts_model = parsed_args.model_tag != "model-faker" &&
                               flm::is_tts_family(family_of_tag(availble_models, parsed_args.model_tag));
        if (parsed_args.command == "tts" && !tts_model) {
            header_print("ERROR", parsed_args.model_tag << " is not a text-to-speech model; use e.g. `flm tts qwen3-tts:1.7b-customvoice \"Hello.\"`");
            return 1;
        }
        if ((parsed_args.command == "run" || parsed_args.command == "bench") && tts_model) {
            header_print("ERROR", parsed_args.model_tag << " is a text-to-speech model: use `flm tts " << parsed_args.model_tag
                                  << " \"<text>\" -o out.wav`, or `flm serve " << parsed_args.model_tag
                                  << "` and POST /v1/audio/speech");
            return 1;
        }
#ifndef FLM_NO_AUDIO
        if (parsed_args.command == "tts") return run_tts(availble_models, downloader, parsed_args);
#endif
        flm_rt::device* npu_device = nullptr;
        if (!adaptive && (parsed_args.command == "serve" || parsed_args.command == "bench") &&
            parsed_args.model_tag != "model-faker") {
            const auto info = availble_models.get_model_info(parsed_args.model_tag).second;
            if (!is_embedding_model(info) && !flm::catalog::is_rerank_model(info) && !tts_model) {
                npu_device = resolve_model_load(parsed_args.model_tag, availble_models, parsed_args.backend)
                                 .prepare_device(nullptr, parsed_args.power_mode);
            }
            // `flm serve <gpu> <npu>`: a missing NPU ends the start here, before the GPU model is downloaded.
            if (!npu_device && !parsed_args.second_model_tag.empty()) {
                npu_device = resolve_model_load(parsed_args.second_model_tag, availble_models, parsed_args.backend)
                                 .prepare_device(nullptr, parsed_args.power_mode);
            }
        }
        if (parsed_args.command == "bench") {
            // Like run and serve: fetch the model (from HF, or ModelScope with --modelscope) if it is not on disk yet.
            const std::string bench_tag = availble_models.get_model_info(parsed_args.model_tag).first;
            switch (downloader.is_model_downloaded(bench_tag, false, /*fast_check=*/true)) {
                case ModelDownloader::ModelStatus::Ready:
                    break;
                case ModelDownloader::ModelStatus::Outdated:
                case ModelDownloader::ModelStatus::Missing:
                    if (!downloader.pull_model(bench_tag, parsed_args.modelscope)) {
                        header_print("ERROR", "Failed to pull model: " + bench_tag);
                        return 1;
                    }
                    break;
                case ModelDownloader::ModelStatus::Incompatible:
                    header_print("ERROR", "Model is incompatible with this version of FastFlowLM: " + bench_tag);
                    return 1;
            }
            benchmarking::BenchmarkResults_t results = benchmarking::run_benchmarks(parsed_args.model_tag, parsed_args.input_file_name, availble_models, parsed_args.iterations, npu_device, parsed_args.backend, parsed_args.ctx_length);
        }
        else if (parsed_args.command == "run") {
            check_and_notify_new_version();
            Runner runner(availble_models, downloader, parsed_args, npu_device);
            runner.run();

        } else if (parsed_args.command == "serve") {
            // Request threads log on every request; keep them from waiting on a redirected console.
            flm::async_console::Console console;
            if (!adaptive) check_and_notify_new_version();
            // Create the server
            int port = utils::get_server_port(parsed_args.port);
            if (parsed_args.port == -1) { // User did not specify port
                header_print("FLM", "Using environment-specified port: " << port);
                parsed_args.port = port; // overwrite to ensure server uses correct port
            } else {
                header_print("FLM", "Using user-specified port: " << port);
            }
            auto server = create_lm_server(availble_models, downloader, parsed_args, npu_device);
            server->set_max_connections(parsed_args.max_socket_connections);           // Allow up to 10 concurrent connections
            server->set_io_threads(10);          // Allow up to 5 io threads
            server->set_npu_queue_length(parsed_args.max_npu_queue);           // Allow up to 10 concurrent queue
            // Start the server
            header_print("FLM", "Starting server on port " << port << "...");
            server->start();
            header_print("FLM", "Press Ctrl+C to stop.");
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv.wait(lock, [] { return !running.load(); });
            }
            // header_print("FLM", "Stopping server...");
            // server->stop();
        }
        else if (parsed_args.command == "pull") {
                // --update is the only thing that moves an oga-hipep model to newer files of its repo.
                bool success = parsed_args.update
                    ? downloader.update_model(parsed_args.model_tag, parsed_args.force_redownload)
                    : downloader.pull_model(parsed_args.model_tag, parsed_args.modelscope, parsed_args.force_redownload);
                if (!success) {
                    header_print("ERROR", "Failed to pull model: " + parsed_args.model_tag);
                    return 1; 
                }
        }
        else if (parsed_args.command == "remove") {
            // Remove the model, this will be used to remove the model
            downloader.remove_model(parsed_args.model_tag);
        }
        else if (parsed_args.command == "check") {
            downloader.check_model(parsed_args.model_tag, parsed_args.modelscope);
        }
        else if (parsed_args.command == "list") {
            // List the models, this will be used to list the models
            if (!(parsed_args.list_filter == "installed" || parsed_args.list_filter == "not-installed" || parsed_args.list_filter == "all")) {
                header_print("Error", "Invalid filter: please use 'all', 'installed', or 'not-installed'");
                return 1;
            }
            if (parsed_args.check_updates) {
                return list_model_updates(availble_models, downloader, parsed_args);
            }
            if (parsed_args.json_output) {
                nlohmann::json output_json;
                output_json["models"] = nlohmann::json::array();
                nlohmann::json models = availble_models.get_all_models();
                for (const auto& model : models["models"]) {
                    // Fast path: `list` only needs presence + compatibility,
                    // so skip HF metadata fetch and per-file hash verification.
                    ModelDownloader::ModelStatus status = downloader.is_model_downloaded(model["name"].get<std::string>(), /*parsed_args.sub_process_mode*/true, /*fast_check=*/true);
                    bool is_present = (status == ModelDownloader::ModelStatus::Ready);
                    if ((parsed_args.list_filter == "installed") == is_present || parsed_args.list_filter == "all") {
                        nlohmann::json model_entry = model;
                        model_entry["installed"] = is_present;
                        output_json["models"].push_back(model_entry);
                    }
                }
                std::cout << output_json.dump(4) << std::endl;
            }
            else {
                std::cout << "Models:" << std::endl;
                nlohmann::json models = availble_models.get_all_models();
                bool any_model_listed = false;
                for (const auto& model : models["models"]) {
                    // Fast path: skip HF metadata fetch and per-file hash verification.
                    ModelDownloader::ModelStatus status = downloader.is_model_downloaded(model["name"].get<std::string>(), parsed_args.sub_process_mode, /*fast_check=*/true);
                    bool is_present = (status == ModelDownloader::ModelStatus::Ready);
                    if ((parsed_args.list_filter == "installed") == is_present || parsed_args.list_filter == "all") {
                        std::cout << "  - " << model["name"].get<std::string>();
                        if (!parsed_args.sub_process_mode) {
                            switch (status) {
                                case ModelDownloader::ModelStatus::Ready:        std::cout << " ✅"; break;
                                case ModelDownloader::ModelStatus::Missing:      std::cout << " ⏬"; break;
                                case ModelDownloader::ModelStatus::Outdated:     std::cout << " ⚠️"; break;
                                case ModelDownloader::ModelStatus::Incompatible: std::cout << " ⚠️"; break;
                            }
                        }
                        if (!parsed_args.sub_process_mode) {
                            if (const auto base = availble_models.get_base_model(model["name"].get<std::string>())) {
                                std::cout << " (requires " << *base << ")";
                            }
                        }
                        std::cout << std::endl;
                        any_model_listed = true;
                    }
                }
                if (!any_model_listed) {
                    std::cout << "  No models found for the specified filter." << std::endl;
                }
            }
        }
        else {
            // Invalid command, this will be used to show the invalid command
            std::cerr << "Invalid command: " << parsed_args.command << std::endl;
            std::cerr << "Use --help for usage information" << std::endl;
            return 1;
        }
        // Return 0 if the command is valid; corelib_guard shuts corelib down.
        return 0;
    } catch (const std::exception& e) {
        // If an error occurs, this will be used to show the error
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}

///@brief main function
///@param argc the number of arguments
///@param argv the arguments
///@return the exit code
int main(int argc, char* argv[]) {
    const int code = run_flm(argc, argv);
#if defined(FLM_ENABLE_OGA_HIPEP)
    // run_flm released what it held; ExitProcess would hang in hip-ep's DLL teardown.
    flm::oga::EndProcessIfHipEpLoaded(static_cast<unsigned int>(code));
#endif
#ifdef FLM_ENABLE_ADAPTIVE_MOE
    return flm::qwen4::adaptive::finish(code);
#else
    return code;
#endif
}

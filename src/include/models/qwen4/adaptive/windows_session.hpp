/// \file windows_session.hpp
/// \brief The HIP runtime, HIP EP context and fixed buffers of one loaded model.
#pragma once

#include "device_load.hpp"
#include "models/qwen4/adaptive/generation.hpp"
#include "models/qwen4/adaptive/kernel_source.hpp"
#include "models/qwen4/adaptive/load_check.hpp"

#include <hip/hiprtc.h>

#include <bit>
#include <functional>

namespace flm::qwen4::adaptive {

/// The device and host buffers. A failed allocation leaves the earlier ones
/// to release(), which never frees a pointer twice.
class WindowsPayload {
public:
    static constexpr size_t kStagingBytes = 16 << 20;
    /// Page-locked host memory: copies from ordinary memory are many times slower.
    struct HostApi {
        hipError_t (*allocate)(void**, size_t, unsigned);
        decltype(&hipHostFree) free;
    };

    DecoderBinding bind(const GenerationConfig& config, int ordinal, HipepApi ep, HipCopyApi hip,
                        auto allocate, HostApi host, uint32_t read_ms, uint32_t drain_ms, const auto& check) {
        const auto make = [&](size_t i, size_t bytes) {
            check();
            if (i == device_.size()) device_.push_back(nullptr);
            if (allocate(&device_[i], bytes) != hipSuccess || !device_[i]) {
                if (device_[i]) uncertain_ = true;
                throw std::runtime_error("adaptive-moe: allocating " + std::to_string(bytes >> 20) +
                                         " MiB of GPU memory failed");
            }
            return DeviceRange(device_[i], bytes);
        };
        const auto resident = static_cast<size_t>(RoutedLayout(config.layout).resident_bytes());
        const auto backbone = make(0, WeightPlan::bytes(config.layout, config.capacity) - resident);
        const auto bank = make(1, kHotBankBytes);
        if (backbone.overlaps(bank)) alias();
        const auto arena = make(2, decoder_arena_bytes(config.plans.rows, config.capacity));
        if (backbone.overlaps(arena) || bank.overlaps(arena)) alias();
        // One block per layer: Windows places a whole allocation in either
        // dedicated or shared GPU memory, and neither holds all of them.
        DeviceBlocks fixed(backbone);
        for (size_t at = 0; at < resident; at += kLateLayerBytes) {
            const auto block = make(device_.size(), kLateLayerBytes);
            for (const auto& other : fixed.blocks()) if (block.overlaps(other)) alias();
            if (block.overlaps(bank) || block.overlaps(arena)) alias();
            fixed.append(block);
        }
        std::optional<KernelBinding> kernels;
        if (config.kernels) {
            const auto scratch = make(device_.size(), HipKernels::scratch_bytes(config.plans.rows));
            for (const auto& other : fixed.blocks()) if (scratch.overlaps(other)) alias();
            if (scratch.overlaps(bank) || scratch.overlaps(arena)) alias();
            kernels.emplace(nullptr, std::array<hipFunction_t, kKernelNames.size()>{}, scratch); // the session adds the code
        }
        check();
        void* staging = nullptr;
        const auto staging_bytes = kStagingBytes * (hip.side ? 2 : 1);
        if (host.allocate(&staging, staging_bytes, 0) != hipSuccess || !staging)
            throw std::runtime_error("adaptive-moe: allocating the transfer buffer failed");
        staging_ = {static_cast<std::byte*>(staging), {host.free}};
        output_ = std::make_unique_for_overwrite<float[]>(kStoredRows);
        return {config.plans, ordinal, ep, hip, fixed, bank,
                {static_cast<std::byte*>(arena.at(0, arena.size())), arena.size()}, {staging_.get(), staging_bytes},
                {output_.get(), kStoredRows}, read_ms, drain_ms, kernels};
    }

    bool quiescent(HipCopyApi hip, int ordinal) const noexcept {
        return !uncertain_ && hip.select && hip.fence && hip.select(ordinal) == hipSuccess && hip.fence() == hipSuccess;
    }

    bool release(HipCopyApi hip, decltype(&hipFree) free, int ordinal) noexcept {
        if (uncertain_) return false;
        if (std::ranges::any_of(device_, [](void* p) { return p != nullptr; })) {
            if (!free || !quiescent(hip, ordinal)) return false;
            for (auto it = device_.rbegin(); it != device_.rend(); ++it) {
                if (!*it) continue;
                if (free(*it) != hipSuccess) {
                    uncertain_ = true;
                    return false;
                }
                *it = nullptr;
            }
        }
        staging_.reset();
        output_.reset();
        return true;
    }

private:
    [[noreturn]] void alias() {
        uncertain_ = true;
        throw std::runtime_error("aliased Qwen4 device allocations");
    }

    std::vector<void*> device_ = std::vector<void*>(3); // weights, bank, arena, resident layers, kernel scratch
    struct HostFree {
        decltype(&hipHostFree) free;
        void operator()(std::byte* p) const noexcept { free(p); }
    };
    std::unique_ptr<std::byte, HostFree> staging_{nullptr, {}};
    std::unique_ptr<float[]> output_;
    bool uncertain_ = false;
};

/// One session per process. The libraries stay loaded until the process ends;
/// see loaded().
class WindowsSession {
public:
    struct Setup {
        std::filesystem::path hip, ep, cache; // library folders, compiled-kernel cache
        std::function<device_load::Snapshot()> usage; // memory in use by every process
        std::function<void(const std::string&)> log;
        GenerationConfig config{}; // the same as HipepGeneration::open()'s
    };

    explicit WindowsSession(Setup setup) : setup_(std::move(setup)) {}
    WindowsSession(const WindowsSession&) = delete;
    WindowsSession& operator=(const WindowsSession&) = delete;

    /// HIP was loaded, so the process has to end without DLL teardown: that
    /// can hang and keep the GPU memory.
    static bool loaded() noexcept { return loaded_.load(); }

    DecoderBinding bind(std::stop_token hard) {
        const auto check = [&] { check_text_stop({}, hard.stop_requested()); };
        const auto hip_file = library(setup_.hip, L"amdhip64_7.dll");
        const auto ep_file = library(setup_.ep, L"hipep_backend.dll");
        library(setup_.hip, L"hipblaslt.dll"); // the EP loads these two by name
        library(setup_.ep, L"custom_kernels_gfx1150.dll");
        if (!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) || !AddDllDirectory(setup_.hip.c_str()) ||
            !AddDllDirectory(setup_.ep.c_str()))
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "adaptive-moe: cannot add the runtime folders");
        check();
        loaded_.store(true);
        const auto hip = load(hip_file);
        select_device(hip);
        check();
        check_memory(hip, check);
        hip_ = {symbol<decltype(&hipSetDevice)>(hip, "hipSetDevice"), symbol<decltype(&hipMemset)>(hip, "hipMemset"),
                symbol<decltype(&hipMemcpyAsync)>(hip, "hipMemcpyAsync"),
                symbol<decltype(&hipDeviceSynchronize)>(hip, "hipDeviceSynchronize")};
        if (setup_.config.kernels) {
            destroy_ = symbol<decltype(destroy_)>(hip, "hipStreamDestroy");
            hip_.side_fence = symbol<decltype(&hipStreamSynchronize)>(hip, "hipStreamSynchronize");
            if (symbol<decltype(&hipStreamCreateWithFlags)>(hip, "hipStreamCreateWithFlags")(
                    &hip_.side, hipStreamNonBlocking) != hipSuccess) {
                hip_.side = nullptr;
                throw std::runtime_error("adaptive-moe: HIP did not open a stream");
            }
        }
        const auto allocate = symbol<hipError_t (*)(void**, size_t)>(hip, "hipMalloc");
        const WindowsPayload::HostApi host{symbol<decltype(WindowsPayload::HostApi::allocate)>(hip, "hipHostMalloc"),
                                           symbol<decltype(&hipHostFree)>(hip, "hipHostFree")};
        free_ = symbol<decltype(free_)>(hip, "hipFree");
        open_ep(load(ep_file));
        check();
        auto binding = payload_.bind(setup_.config, ordinal_, ep_, hip_, allocate, host, kReadMs, kDrainMs, check);
        if (binding.kernels) load_kernels(hip, *binding.kernels);
        return binding;
    }

    bool quiescent() const noexcept { return payload_.quiescent(hip_, ordinal_); }

    bool release() noexcept {
        if (release_uncertain_ || ((ep_.context || hip_.side) && !quiescent())) return false;
        if ((hip_.side && destroy_(std::exchange(hip_.side, nullptr)) != hipSuccess) ||
            (kernels_ && unload_(std::exchange(kernels_, nullptr)) != hipSuccess)) {
            release_uncertain_ = true;
            return false;
        }
        if (!payload_.release(hip_, free_, ordinal_)) return false;
        if (ep_.context) close_(std::exchange(ep_.context, nullptr));
        return true;
    }

private:
    static constexpr uint32_t kReadMs = 30000, kDrainMs = 5000;

    static uint64_t bytes(const GenerationConfig& c) {
        return WeightPlan::bytes(c.layout, c.capacity) + decoder_arena_bytes(c.plans.rows, c.capacity) +
               (c.kernels ? HipKernels::scratch_bytes(c.plans.rows) : 0);
    }
    static std::filesystem::path library(const std::filesystem::path& folder, const wchar_t* name) {
        auto file = folder / name;
        std::error_code ignored;
        if (!folder.is_absolute() || !std::filesystem::is_regular_file(file, ignored))
            throw std::runtime_error("adaptive-moe: missing runtime library " + text(file));
        return file;
    }
    static std::string text(const std::filesystem::path& path) {
        const auto utf8 = path.u8string();
        return {utf8.begin(), utf8.end()};
    }
    static HMODULE load(const std::filesystem::path& file) {
        const auto module = LoadLibraryExW(file.c_str(), nullptr,
                                           LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!module)
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "adaptive-moe: cannot load " + text(file));
        return module;
    }
    template<class Fn>
    static Fn symbol(HMODULE module, const char* name) {
        const auto address = GetProcAddress(module, name);
        if (!address) throw std::runtime_error(std::string("adaptive-moe: the runtime has no ") + name);
        return std::bit_cast<Fn>(address);
    }

    void select_device(HMODULE hip) {
        int version = 0, count = 0;
        if (symbol<decltype(&hipInit)>(hip, "hipInit")(0) != hipSuccess ||
            symbol<decltype(&hipRuntimeGetVersion)>(hip, "hipRuntimeGetVersion")(&version) != hipSuccess ||
            symbol<decltype(&hipGetDeviceCount)>(hip, "hipGetDeviceCount")(&count) != hipSuccess)
            throw std::runtime_error("adaptive-moe: HIP found no usable GPU");
        if (version < kMinimumHip)
            throw std::runtime_error("adaptive-moe: needs HIP " + hip_version_text(kMinimumHip) + " or newer, found " +
                                     hip_version_text(version));
        const auto properties = symbol<decltype(&hipGetDeviceProperties)>(hip, "hipGetDevicePropertiesR0600");
        std::string found;
        for (int i = 0; i < count && ordinal_ < 0; ++i) {
            hipDeviceProp_t device{};
            if (properties(&device, i) != hipSuccess) continue;
            if (supported_gpu(device.gcnArchName)) {
                ordinal_ = i;
                setup_.log("HIP " + hip_version_text(version) + ", " + device.name + " (" + device.gcnArchName + ")");
            } else {
                found += std::string(found.empty() ? "" : ", ") + device.gcnArchName;
            }
        }
        if (ordinal_ < 0)
            throw std::runtime_error("adaptive-moe: needs a gfx1150 GPU (Radeon 890M or 880M), found " +
                                     (found.empty() ? std::string("none") : found));
        if (symbol<decltype(&hipSetDevice)>(hip, "hipSetDevice")(ordinal_) != hipSuccess)
            throw std::runtime_error("adaptive-moe: HIP cannot select the GPU");
    }

    void check_memory(HMODULE hip, const auto& check) {
        const auto query = symbol<decltype(&hipMemGetInfo)>(hip, "hipMemGetInfo");
        const auto reading = check_load_memory([&] {
            check();
            MemoryReading now;
            now.need = kGpuNeed + bytes(setup_.config) - bytes(GenerationConfig{});
            size_t free = 0, total = 0;
            if (query(&free, &total) == hipSuccess && total) now.hip_free = free, now.hip_total = total;
            const auto all = setup_.usage();
            now.dedicated = all.gpu.dedicated_size;
            now.used = all.gpu.dedicated;
            now.ram = all.available;
            return now;
        }, [] { Sleep(500); });
        setup_.log(reading.text());
        setup_.usage = nullptr; // ends its sampling thread
    }

    void open_ep(HMODULE ep) {
        compile_ = symbol<decltype(compile_)>(ep, "hipep_backend_compile");
        run_ = symbol<decltype(run_)>(ep, "hipep_backend_run");
        error_ = symbol<decltype(error_)>(ep, "hipep_backend_last_error");
        close_ = symbol<decltype(close_)>(ep, "hipep_backend_close");
        ep_ = {nullptr, symbol<decltype(&hipep_backend_abi_version)>(ep, "hipep_backend_abi_version"),
               symbol<decltype(&hipep_backend_supports)>(ep, "hipep_backend_supports"),
               symbol<decltype(&hipep_backend_find)>(ep, "hipep_backend_find"), compile, run,
               HipepProgram::compile_budget(setup_.config.layout, setup_.config.plans, setup_.config.capacity,
                                            setup_.config.kernels)};
        if (ep_.version() != HIPEP_BACKEND_ABI_VERSION)
            throw std::runtime_error("adaptive-moe: hipep_backend.dll has interface version " +
                                     std::to_string(ep_.version()) + ", this build needs " +
                                     std::to_string(HIPEP_BACKEND_ABI_VERSION));
        // The EP reads the path in the process code page.
        ep_.context = symbol<decltype(&hipep_backend_open)>(ep, "hipep_backend_open")(
            ordinal_, setup_.cache.string().c_str());
        if (!ep_.context) throw std::runtime_error(std::string("adaptive-moe: HIP EP did not open: ") + error_(nullptr));
    }

    /// Compile FLM's kernels with the runtime's own compiler. Takes about two seconds.
    void load_kernels(HMODULE hip, KernelBinding& to) {
        int version = 0;
        if (symbol<decltype(&hipRuntimeGetVersion)>(hip, "hipRuntimeGetVersion")(&version) != hipSuccess)
            throw std::runtime_error("adaptive-moe: HIP has no version");
        wchar_t name[32];
        std::swprintf(name, std::size(name), L"hiprtc%02d%02d.dll", version / 10000000, version / 100000 % 100);
        const auto rtc = load(library(setup_.hip, name));
        const auto destroy = symbol<decltype(&hiprtcDestroyProgram)>(rtc, "hiprtcDestroyProgram");
        const auto source = kernel_source();
        hiprtcProgram program{};
        if (symbol<decltype(&hiprtcCreateProgram)>(rtc, "hiprtcCreateProgram")(&program, source.c_str(), "flm.hip", 0,
                                                                                nullptr, nullptr) != HIPRTC_SUCCESS)
            throw std::runtime_error("adaptive-moe: hiprtc did not start");
        const std::unique_ptr<hiprtcProgram, decltype(destroy)> owner(&program, destroy);
        const char* const options[]{"--offload-arch=gfx1150", "-O3", "-std=c++17"};
        size_t bytes = 0;
        if (symbol<decltype(&hiprtcCompileProgram)>(rtc, "hiprtcCompileProgram")(program, 3, options) != HIPRTC_SUCCESS) {
            std::string log;
            if (symbol<decltype(&hiprtcGetProgramLogSize)>(rtc, "hiprtcGetProgramLogSize")(program, &bytes) == HIPRTC_SUCCESS) {
                log.resize(bytes);
                symbol<decltype(&hiprtcGetProgramLog)>(rtc, "hiprtcGetProgramLog")(program, log.data());
            }
            throw std::runtime_error("adaptive-moe: compiling FLM's kernels failed: " + log);
        }
        std::vector<char> code;
        if (symbol<decltype(&hiprtcGetCodeSize)>(rtc, "hiprtcGetCodeSize")(program, &bytes) != HIPRTC_SUCCESS || !bytes)
            throw std::runtime_error("adaptive-moe: hiprtc returned no code");
        code.resize(bytes);
        if (symbol<decltype(&hiprtcGetCode)>(rtc, "hiprtcGetCode")(program, code.data()) != HIPRTC_SUCCESS)
            throw std::runtime_error("adaptive-moe: hiprtc returned no code");
        unload_ = symbol<decltype(unload_)>(hip, "hipModuleUnload");
        if (symbol<decltype(&hipModuleLoadData)>(hip, "hipModuleLoadData")(&kernels_, code.data()) != hipSuccess) {
            kernels_ = nullptr;
            throw std::runtime_error("adaptive-moe: HIP did not load FLM's kernels");
        }
        const auto find = symbol<decltype(&hipModuleGetFunction)>(hip, "hipModuleGetFunction");
        for (size_t i = 0; i < to.code.size(); ++i)
            if (find(&to.code[i], kernels_, kKernelNames[i]) != hipSuccess)
                throw std::runtime_error(std::string("adaptive-moe: FLM's kernels have no ") + kKernelNames[i]);
        to.launch = symbol<decltype(&hipModuleLaunchKernel)>(hip, "hipModuleLaunchKernel");
    }

    // The EP's own message is the only explanation of a failed call.
    static hipep_backend_code* compile(hipep_backend_ctx* ctx, const hipep_backend_split_desc* graph,
                                       int wait, int* status) {
        auto* code = compile_(ctx, graph, wait, status);
        if (!code)
            std::fprintf(stderr, "adaptive-moe: compiling %s failed: %s\n",
                         graph->tensors[graph->n_tensors - 1].op, error_(ctx));
        return code;
    }
    static int run(hipep_backend_code* code, void* const* args, void* stream) {
        const int status = run_(code, args, stream);
        if (status) std::fprintf(stderr, "adaptive-moe: the GPU run failed: %s\n", error_(nullptr));
        return status;
    }

    inline static std::atomic<bool> loaded_{false};
    inline static decltype(&hipep_backend_compile) compile_ = nullptr;
    inline static decltype(&hipep_backend_run) run_ = nullptr;
    inline static decltype(&hipep_backend_last_error) error_ = nullptr;

    Setup setup_;
    WindowsPayload payload_;
    HipepApi ep_{};
    HipCopyApi hip_{};
    decltype(&hipFree) free_ = nullptr;
    bool release_uncertain_ = false;
    hipModule_t kernels_ = nullptr;
    decltype(&hipModuleUnload) unload_ = nullptr;
    decltype(&hipStreamDestroy) destroy_ = nullptr;
    decltype(&hipep_backend_close) close_ = nullptr;
    int ordinal_ = -1;
};

} // namespace flm::qwen4::adaptive

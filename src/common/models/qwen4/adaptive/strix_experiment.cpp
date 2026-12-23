/// \file strix_experiment.cpp
/// \brief One supervised real-weight WP-73 server experiment, not product admission.
#include "models/qwen4/adaptive/frontend.hpp"
#include "models/qwen4/adaptive/windows_lease.hpp"

#include <bit>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <variant>

namespace flm::qwen4::adaptive::strix {
namespace {

void receipt(const char* phase) noexcept {
    std::fprintf(stderr, "WP73_STRIX %s\n", phase);
    std::fflush(stderr);
}

std::wstring setting(const wchar_t* name) {
    const DWORD needed = GetEnvironmentVariableW(name, nullptr, 0);
    if (!needed) return {};
    std::wstring value(needed, L'\0');
    const DWORD got = GetEnvironmentVariableW(name, value.data(), needed);
    if (!got || got >= needed) throw std::runtime_error("changed Strix launch settings");
    value.resize(got);
    return value;
}

class Stop {
    HANDLE event_ = nullptr, wait_ = nullptr;
    std::stop_source source_;

    static void CALLBACK signal(void* owner, BOOLEAN) noexcept {
        static_cast<Stop*>(owner)->source_.request_stop();
    }

public:
    explicit Stop(std::string_view input) {
        uintptr_t handle = 0;
        const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), handle);
        if (error != std::errc{} || end != input.data() + input.size() || !handle)
            throw std::runtime_error("invalid Strix supervisor stop handle");
        event_ = reinterpret_cast<HANDLE>(handle);
        DWORD flags = 0;
        if (!GetHandleInformation(event_, &flags) || !(flags & HANDLE_FLAG_INHERIT) ||
            WaitForSingleObject(event_, 0) != WAIT_TIMEOUT)
            throw std::runtime_error("missing unsignalled Strix supervisor stop event");
        if (!RegisterWaitForSingleObject(&wait_, event_, signal, this, INFINITE, WT_EXECUTEONLYONCE))
            throw std::runtime_error("cannot watch Strix supervisor stop event");
    }
    ~Stop() {
        UnregisterWaitEx(wait_, INVALID_HANDLE_VALUE);
        CloseHandle(event_);
    }
    std::stop_token token() const noexcept { return source_.get_token(); }
    void wait() {
        if (WaitForSingleObject(event_, INFINITE) != WAIT_OBJECT_0)
            throw std::runtime_error("Strix supervisor stop wait failed");
        source_.request_stop();
        receipt("stop");
    }
};

std::unique_ptr<Stop> stop;

using Path = std::filesystem::path;
constexpr auto hip_image = L"amdhip64_7.dll", blas_image = L"hipblaslt.dll",
               ep_image = L"hipep_backend.dll", kernel_image = L"custom_kernels_gfx1150.dll";
constexpr std::string_view hip_sha = "b558d1e23023e925c69b3a398f1d9a95e9c268bd347b7e596fbd08f013e84593",
    blas_sha = "fe21b2c9d53c159dc45cacdbbec64ba807b55636124a09bb0fe44c14b980dcd6",
    ep_sha = "834c225580c02a10c6e50894698799c78b299aa93ec90f9e397bbed95dbf6df9",
    kernel_sha = "356c2fd60e7b55e4b3b2f3933f14fcdbbe747ee1a0c9c0db35baab4e207f124a";

class ImagePin {
    std::unique_ptr<void, decltype(&CloseHandle)> handle_;
    const Path file_;

public:
    ImagePin(Path file, std::string_view sha)
        : handle_(nullptr, CloseHandle), file_(std::move(file)) {
        if (!file_.is_absolute()) throw std::runtime_error("Strix runtime paths must be absolute");
        const auto handle = CreateFileW(file_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                        FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (handle == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot hold Strix runtime image");
        handle_.reset(handle);
        FILE_ATTRIBUTE_TAG_INFO info{};
        if (GetFileType(handle) != FILE_TYPE_DISK ||
            !GetFileInformationByHandleEx(handle, FileAttributeTagInfo, &info, sizeof(info)) ||
            (info.FileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)))
            throw std::runtime_error("invalid Strix runtime image");
        picosha2::hash256_one_by_one digest;
        std::array<unsigned char, 65536> bytes;
        for (;;) {
            check_text_stop({}, stop->token().stop_requested());
            DWORD got = 0;
            if (!ReadFile(handle, bytes.data(), static_cast<DWORD>(bytes.size()), &got, nullptr))
                throw std::runtime_error("cannot read held Strix runtime image");
            if (!got) break;
            digest.process(bytes.begin(), bytes.begin() + got);
        }
        digest.finish();
        if (picosha2::get_hash_hex_string(digest) != sha)
            throw std::runtime_error("unexpected Strix runtime image hash: " + file_.filename().string());
    }

    void verify_loaded(HMODULE module) const {
        std::wstring path(32768, L'\0');
        const auto got = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
        if (!module || !got || got >= path.size()) throw std::runtime_error("missing Strix runtime image");
        path.resize(got);
        if (_wcsicmp(path.c_str(), file_.c_str()) != 0)
            throw std::runtime_error("unexpected loaded Strix runtime path");
    }

    HMODULE load() const {
        const auto module = LoadLibraryExW(file_.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                          LOAD_LIBRARY_SEARCH_USER_DIRS | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!module) throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                             "cannot load Strix runtime image");
        verify_loaded(module);
        // Modules outlive the one server and are retired by this process's exit.
        return module;
    }
};

template<class Fn>
Fn symbol(HMODULE module, const char* name) {
    const auto address = GetProcAddress(module, name);
    if (!address) throw std::runtime_error(std::string("missing Strix runtime export: ") + name);
    return std::bit_cast<Fn>(address);
}

using Binding = DecoderBinding<std::monostate>;
constexpr TextPlans plans{1, 2, 3, 4, TextPlans::max_rows};

class Lease {
    const Path sdk_, backend_dir_, cache_;
    const ImagePin hip_pin_, blas_pin_, ep_pin_, kernel_pin_;
    WindowsPayload payload_;
    HipepApi ep_{};
    HipCopyApi hip_{};
    hipError_t (*allocate_)(void**, size_t) = nullptr;
    decltype(&hipFree) free_ = nullptr;
    decltype(&hipep_backend_close) close_ = nullptr;
    inline static decltype(&hipep_backend_compile) compile_ = nullptr;
    inline static decltype(&hipep_backend_run) run_ = nullptr;
    inline static decltype(&hipep_backend_last_error) error_ = nullptr;
    inline static size_t compile_calls_ = 0;

    static hipep_backend_code* compile(hipep_backend_ctx* ctx, const hipep_backend_split_desc* graph,
                                       int wait, int* status) {
        ++compile_calls_;
        auto* result = compile_(ctx, graph, wait, status);
        if (!result)
            std::fprintf(stderr, "WP73_STRIX compile-failed n=%zu status=%d op=%s error=%s\n",
                         compile_calls_, *status, graph->tensors[graph->n_tensors - 1].op, error_(ctx));
        return result;
    }

    static int run(hipep_backend_code* code, void* const* args, void* stream) {
        const int status = run_(code, args, stream);
        if (status) std::fprintf(stderr, "WP73_STRIX run-failed status=%d error=%s\n", status, error_(nullptr));
        return status;
    }

public:
    Lease()
        : sdk_(setting(L"FLM_WP73_NATIVE_HIP")), backend_dir_(setting(L"FLM_WP73_NATIVE_EP")),
          cache_(setting(L"FLM_WP73_NATIVE_CACHE")), hip_pin_(sdk_ / hip_image, hip_sha),
          blas_pin_(sdk_ / blas_image, blas_sha), ep_pin_(backend_dir_ / ep_image, ep_sha),
          kernel_pin_(backend_dir_ / kernel_image, kernel_sha) {}

    Binding bind(std::stop_token hard) {
        const auto check = [&] { check_text_stop({}, hard.stop_requested()); };
        check();
        if (!cache_.is_absolute() || std::filesystem::exists(cache_) || GetModuleHandleW(hip_image) ||
            GetModuleHandleW(blas_image) || GetModuleHandleW(ep_image) || GetModuleHandleW(kernel_image))
            throw std::runtime_error("Strix experiment needs an unused cache and no prior HIP EP load");
        if (!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_USER_DIRS) ||
            !AddDllDirectory(sdk_.c_str()) || !AddDllDirectory(backend_dir_.c_str()))
            throw std::runtime_error("cannot set pinned Strix DLL directories");
        const auto hip = hip_pin_.load();
        int version = 0, count = 0;
        char pci[64]{};
        hipDeviceProp_t prop{};
        const auto select = symbol<decltype(&hipSetDevice)>(hip, "hipSetDevice");
        if (symbol<decltype(&hipInit)>(hip, "hipInit")(0) != hipSuccess ||
            symbol<decltype(&hipRuntimeGetVersion)>(hip, "hipRuntimeGetVersion")(&version) != hipSuccess ||
            version != 70260201 ||
            symbol<decltype(&hipGetDeviceCount)>(hip, "hipGetDeviceCount")(&count) != hipSuccess || count < 1)
            throw std::runtime_error("unexpected Strix HIP version or device enumeration error");
        for (int i = 0; i < count; ++i) {
            if (symbol<decltype(&hipDeviceGetPCIBusId)>(hip, "hipDeviceGetPCIBusId")(pci, sizeof(pci), i) != hipSuccess)
                throw std::runtime_error("cannot identify Strix HIP adapter");
            if (std::string_view(pci) == "0000:c4:00.0") {
                if (ordinal_ != -1) throw std::runtime_error("ambiguous Strix HIP adapter");
                ordinal_ = i;
            }
        }
        if (ordinal_ < 0 ||
            symbol<decltype(&hipGetDeviceProperties)>(hip, "hipGetDevicePropertiesR0600")(&prop, ordinal_) != hipSuccess ||
            std::string_view(prop.gcnArchName).substr(0, 7) != "gfx1150" || select(ordinal_) != hipSuccess)
            throw std::runtime_error("unexpected Strix HIP device");
        receipt("device gfx1150 hip=70260201");
        check();
        hip_ = {select, symbol<decltype(&hipMemset)>(hip, "hipMemset"),
                symbol<decltype(&hipMemcpy)>(hip, "hipMemcpy"), symbol<decltype(&hipDeviceSynchronize)>(hip, "hipDeviceSynchronize")};
        allocate_ = symbol<decltype(allocate_)>(hip, "hipMalloc");
        free_ = symbol<decltype(free_)>(hip, "hipFree");
        const auto ep = ep_pin_.load();
        compile_ = symbol<decltype(compile_)>(ep, "hipep_backend_compile");
        run_ = symbol<decltype(run_)>(ep, "hipep_backend_run");
        error_ = symbol<decltype(error_)>(ep, "hipep_backend_last_error");
        close_ = symbol<decltype(close_)>(ep, "hipep_backend_close");
        ep_ = {nullptr, symbol<decltype(&hipep_backend_abi_version)>(ep, "hipep_backend_abi_version"),
               symbol<decltype(&hipep_backend_supports)>(ep, "hipep_backend_supports"),
               symbol<decltype(&hipep_backend_find)>(ep, "hipep_backend_find"), compile, run,
               RoutedLayout(Layout::D1io).compile_budget(plans.rows)};
        if (ep_.version() != HIPEP_BACKEND_ABI_VERSION) throw std::runtime_error("unexpected Strix EP ABI");
        const auto utf8 = cache_.u8string();
        ep_.context = symbol<decltype(&hipep_backend_open)>(ep, "hipep_backend_open")(
            ordinal_, reinterpret_cast<const char*>(utf8.c_str()));
        if (!ep_.context) throw std::runtime_error(std::string("Strix EP open failed: ") + error_(nullptr));
        receipt("ep-open");
        constexpr auto arena_bytes = DecoderState::bytes(plans.rows) + ActivationFrame::bytes(plans.rows);
        return payload_.bind(plans, Layout::D1io, ordinal_, ep_, hip_, allocate_,
                             arena_bytes, 0, std::monostate{},
                             30000, 5000, hard, check);
    }

    void ready() const {
        kernel_pin_.verify_loaded(GetModuleHandleW(kernel_image));
        blas_pin_.verify_loaded(GetModuleHandleW(blas_image));
        if (GetModuleHandleW(L"libhipblaslt.dll")) throw std::runtime_error("unexpected Strix BLAS alias");
        std::fprintf(stderr, "WP73_STRIX prepared rows=%zu compile_calls=%zu\n", plans.rows, compile_calls_);
        std::fflush(stderr);
    }

    Assessment assess(Stage) const noexcept { return {Condition::Normal, Refusal::None, {}, 0, 0}; }
    bool quiescent() const noexcept { return payload_.quiescent(hip_, ordinal_); }
    bool release() noexcept {
        if (ep_.context && !quiescent()) return false;
        if (!payload_.release(hip_, free_, ordinal_)) return false;
        if (ep_.context) {
            close_(ep_.context);
            ep_.context = nullptr;
            receipt("fenced-freed-closed");
        }
        return true;
    }

private:
    int ordinal_ = -1;
};

using Generation = HipepGeneration<Lease, PackageFiles, DirectReads, Binding>;
using Frontend = TextFrontend<Generation>;

auto load(const backend::BackendContext& ctx) {
    return Frontend::prepare(ctx, [&] {
        receipt("auth-begin");
        const auto pins = PackageFiles::pinned_inventory(ctx.model_path, FLM_ADAPTIVE_MANIFEST_SHA256);
        auto files = std::make_shared<PackageFiles>(ctx.model_path, pins, stop->token());
        receipt("authenticated");
        return files;
    }, [&](std::shared_ptr<const PackageFiles> files) {
        Lease* lease = nullptr;
        auto gen = Generation::open_isolated(std::move(files), ctx.model_path, stop->token(), [&] {
            auto result = std::make_unique<Lease>();
            lease = result.get();
            return result;
        });
        lease->ready();
        return gen;
    });
}
} // namespace

void register_provider() {
    const char* event = std::getenv("FLM_WP73_NATIVE_EVENT");
    if (!event || !*event) return register_windows_provider();
    install_package_reader();
    stop = std::make_unique<Stop>(event);
    Frontend::register_pair(load);
}

auto supervised_wait(std::string_view host) -> void (*)() {
    if (!stop) return nullptr;
    if (host != "127.0.0.1")
        throw std::invalid_argument("the isolated Strix experiment requires --host 127.0.0.1");
    return [] { stop->wait(); };
}

// The count and SHA-256 of the consumed IDs as little-endian int32, never the text.
void log_input(const TextChat& chat, const std::string& request_id) {
    const auto* frontend = dynamic_cast<const Frontend*>(&chat);
    if (!frontend) return;
    const auto ids = frontend->consumed_ids();
    static_assert(std::endian::native == std::endian::little);
    const auto* bytes = reinterpret_cast<const unsigned char*>(ids.data());
    const auto line = json{{"request_id", request_id}, {"tokens", ids.size()},
                           {"ids_sha256", picosha2::hash256_hex_string(bytes, bytes + ids.size_bytes())}}.dump();
    std::fprintf(stderr, "WP73_INPUT %s\n", line.c_str());
    std::fflush(stderr);
}

int finish(int code) {
    if (Generation::quarantined() && !Generation::try_retire()) {
        receipt("retirement-unconfirmed");
        return code ? code : 1;
    }
    return code;
}

} // namespace flm::qwen4::adaptive::strix

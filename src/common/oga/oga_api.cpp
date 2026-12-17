// Copyright (c) 2026 Advanced Micro Devices, Inc.

#include "oga/oga_api.hpp"
#include "oga_runtime_install.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winver.h>
#else
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#endif

namespace flm::oga {
namespace {
/// \brief the libraries a hip-ep package must have; the first is OGA itself
#ifdef _WIN32
constexpr std::array<std::string_view, 3> kPackageFiles{
    "onnxruntime-genai.dll", "onnxruntime.dll", kAmdGpuProviderLibrary};
#else
constexpr std::array<std::string_view, 3> kPackageFiles{
    "libonnxruntime-genai.so", "libonnxruntime.so.1", kAmdGpuProviderLibrary};
#endif

#ifdef _WIN32
using ModuleHandle = HMODULE;
#else
using ModuleHandle = void*;
#endif

constexpr const wchar_t* kPackageRootVariable = L"HIPEP_PKG_ROOT";
constexpr std::string_view kHipEpFolder = "hip-ep";
/// \brief the hip-ep release whose OGA this backend is built against
constexpr const char* kMinimumHipEp = "0.5.3";

std::string Text(const std::filesystem::path& path) {
    const auto utf8 = path.u8string();
    return std::string(utf8.begin(), utf8.end());
}

/// \brief a folder hip-ep may be unzipped under; `label` is how the error names it
struct DefaultFolder {
    const wchar_t* variable;
    const char* label;
};
/// \brief in this order, a tie between equal versions prefers the first
#ifdef _WIN32
constexpr std::array<DefaultFolder, 2> kDefaultFolders{{
    {L"LOCALAPPDATA", "%LOCALAPPDATA%"},
    {L"ProgramFiles", "%ProgramFiles%"},
}};
constexpr const char* kSourceSeparator = "\\";
#else
/// \note EnvironmentPath answers XDG_DATA_HOME with ~/.local/share when it is not set.
constexpr std::array<DefaultFolder, 1> kDefaultFolders{{
    {L"XDG_DATA_HOME", "$XDG_DATA_HOME"},
}};
constexpr const char* kSourceSeparator = "/";
#endif

/// \brief the numeric parts of the first dotted number in a folder name, such as "0.5.2" in
/// "hipep_0.5.2_windows"; empty when the name has no dotted number
std::optional<std::vector<std::uint32_t>> ParseVersionName(std::string_view name) {
    for (std::size_t start = 0; start < name.size(); ++start) {
        // Read a digit run from its first digit only. A run too large for 32 bits
        // must not be read again from a later digit.
        if (start > 0 && name[start - 1] >= '0' && name[start - 1] <= '9') continue;
        std::string_view rest = name.substr(start);
        std::vector<std::uint32_t> parts;
        for (;;) {
            std::uint32_t part = 0;
            const char* const begin = rest.data();
            const auto [end, error] = std::from_chars(begin, begin + rest.size(), part);
            if (error != std::errc()) break;
            parts.push_back(part);
            rest.remove_prefix(static_cast<std::size_t>(end - begin));
            if (rest.empty() || rest.front() != '.') break;
            rest.remove_prefix(1);
        }
        if (parts.size() > 1) return parts;
    }
    return std::nullopt;
}

/// \return negative, zero or positive as `a` is older than, equal to or newer than `b`
int CompareVersions(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) {
    for (std::size_t i = 0; i < std::max(a.size(), b.size()); ++i) {
        const std::uint32_t x = i < a.size() ? a[i] : 0;
        const std::uint32_t y = i < b.size() ? b[i] : 0;
        if (x != y) return x < y ? -1 : 1;
    }
    return 0;
}

/// \brief a version folder under one of the default folders
struct FoundVersion {
    std::filesystem::path path;
    std::string source;
    std::string name;
    std::optional<std::vector<std::uint32_t>> parts;
    /// \brief the index into kDefaultFolders
    std::size_t folder = 0;
};

/// \brief the order discovery tries folders in: newest version first, names that are not versions
/// last, then the default folder order, then the name
bool TriedBefore(const FoundVersion& a, const FoundVersion& b) {
    if (a.parts.has_value() != b.parts.has_value()) return a.parts.has_value();
    if (a.parts && b.parts) {
        if (const int order = CompareVersions(*a.parts, *b.parts); order != 0) return order > 0;
    }
    if (a.folder != b.folder) return a.folder < b.folder;
    return a.name < b.name;
}

ModuleHandle LoadFromPackage(const std::filesystem::path& file) {
#ifdef _WIN32
    HMODULE module = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!module) {
        throw std::runtime_error("failed to load '" + Text(file) + "' (Windows error " +
                                 std::to_string(GetLastError()) + ")");
    }
    return module;
#else
    // RTLD_GLOBAL: OGA resolves onnxruntime's symbols from the global scope, as it would
    // with the DLL search order on Windows.
    void* module = dlopen(file.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!module) {
        const char* why = dlerror();
        throw std::runtime_error("failed to load '" + Text(file) + "': " +
                                 (why ? why : "unknown error"));
    }
    return module;
#endif
}

#ifndef _WIN32
/// \brief load the hipBLASLt the system provides, into the global scope
/// \note hip-ep resolves hipBLASLt's symbols from the process when it JIT-compiles a
///       model, so the library has to be loaded RTLD_GLOBAL first. A caller no longer
///       needs LD_PRELOAD for that. On Ubuntu the library is in libhipblaslt1.
void LoadSystemHipBlasLt() {
    if (dlopen("libhipblaslt.so.1", RTLD_NOW | RTLD_GLOBAL)) return;
    const char* primary_why = dlerror();
    const std::string primary_error = primary_why ? primary_why : "unknown error";
    if (dlopen("libhipblaslt.so", RTLD_NOW | RTLD_GLOBAL)) return;
    (void)dlerror();
    throw std::runtime_error(
        "failed to load libhipblaslt.so.1, which hip-ep needs: " + primary_error +
        ". Install the distribution's hipBLASLt (Ubuntu: libhipblaslt1) or set LD_LIBRARY_PATH "
        "to a ROCm that has it.");
}
#endif

/// \brief what GetOrCreate shares with the API it hands out
struct Cache {
    std::mutex mutex;
    std::weak_ptr<const OgaApi> api;
};

Cache& GetCache() {
    static Cache cache;
    return cache;
}

/// \brief set before LoadHipEp loads the first DLL of a package
std::atomic<bool> hipep_loaded{false};

/// \brief load the package that FindPackage picks, resolve its OGA entry points, and
///        register its EP library on the first load
/// \note Runs under GetOrCreate's lock, which also guards `registered`.
std::shared_ptr<const OgaApi> LoadHipEp(std::optional<FileVersion> model_minimum) {
    // The DLLs stay loaded, and OGA keeps the registration, until the process exits.
    static std::optional<Package> registered;
    static HipEpUsageLock usage_lock;
    Package package = registered ? *registered : EnsureHipEpPackage(EnvironmentPath, model_minimum);
    HipEpUsageLock pending_lock;
    if (!usage_lock.held()) pending_lock = AcquireHipEpUsageLock(package.bin);
#ifdef _WIN32
    if (GetEnvironmentVariableW(L"HIPDNN_EP_STRICT", nullptr, 0) == 0)
        _putenv_s("HIPDNN_EP_STRICT", "1");
#else
    setenv("HIPDNN_EP_STRICT", "1", /*overwrite=*/0);
#endif
    hipep_loaded = true;
    // hipgpu.dll loads hipblaslt.dll by name when it creates a model, and delay-loads
    // amdhip64_7.dll by name, which the GPU driver also puts in System32. Loading
    // hipblaslt.dll from the package loads its amdhip64_7.dll from there too, so both
    // names resolve to modules already loaded, and the process DLL search path is
    // left as it was.
#ifdef _WIN32
    LoadFromPackage(package.bin / "hipblaslt.dll");
    // A System32 onnxruntime.dll of another version would otherwise satisfy
    // onnxruntime-genai.dll's import.
    LoadFromPackage(package.bin / "onnxruntime.dll");
#else
    // On Linux the ROCm libraries come from the system (LD_LIBRARY_PATH / ldconfig), not
    // from the package. Load hipblaslt from the package if it carries one, otherwise the
    // system's, and load the onnxruntime the package was built against before OGA's own
    // dependency is resolved.
    if (std::filesystem::is_regular_file(package.bin / "libhipblaslt.so")) {
        LoadFromPackage(package.bin / "libhipblaslt.so");
        if (pending_lock.held()) usage_lock = std::move(pending_lock);
    } else {
        LoadSystemHipBlasLt();
    }
    LoadFromPackage(package.bin / kPackageFiles[1]);
    if (pending_lock.held()) usage_lock = std::move(pending_lock);
#endif
    ModuleHandle genai = LoadFromPackage(package.bin / kPackageFiles.front());
    if (pending_lock.held()) usage_lock = std::move(pending_lock);
    OgaApi::Resolver resolver = [genai](std::string_view name) -> void* {
        const std::string terminated(name);
#ifdef _WIN32
        return reinterpret_cast<void*>(GetProcAddress(genai, terminated.c_str()));
#else
        return dlsym(genai, terminated.c_str());
#endif
    };
    auto api = OgaApi::ResolveForTest(std::move(resolver), std::move(package));
    if (!registered) {
        RegisterAmdGpuProvider(*api);
        registered = api->package();
    }
    return api;
}
}  // namespace

bool AtLeast(FileVersion version, FileVersion minimum) {
    return std::tie(version.major, version.minor, version.build, version.revision) >=
           std::tie(minimum.major, minimum.minor, minimum.build, minimum.revision);
}

std::string VersionText(FileVersion version) {
    return std::to_string(version.major) + "." + std::to_string(version.minor) + "." +
           std::to_string(version.build);
}

#ifdef _WIN32
std::optional<FileVersion> ReadFileVersion(const std::filesystem::path& file) {
    DWORD ignored = 0;
    const DWORD size = GetFileVersionInfoSizeW(file.c_str(), &ignored);
    if (size == 0) return std::nullopt;
    std::vector<std::byte> data(size);
    if (!GetFileVersionInfoW(file.c_str(), 0, size, data.data())) return std::nullopt;
    VS_FIXEDFILEINFO* info = nullptr;
    UINT length = 0;
    if (!VerQueryValueW(data.data(), L"\\", reinterpret_cast<void**>(&info), &length) ||
        length < sizeof(VS_FIXEDFILEINFO)) {
        return std::nullopt;
    }
    return FileVersion{HIWORD(info->dwFileVersionMS), LOWORD(info->dwFileVersionMS),
                       HIWORD(info->dwFileVersionLS), LOWORD(info->dwFileVersionLS)};
}
#else
// ELF shared objects carry no version resource, so a Linux package has no version to read.
// InspectPackage then trusts the package the user named in HIPEP_PKG_ROOT.
std::optional<FileVersion> ReadFileVersion(const std::filesystem::path&) { return std::nullopt; }
#endif

std::filesystem::path EnvironmentPath(const wchar_t* name) {
#ifdef _WIN32
    const DWORD needed = GetEnvironmentVariableW(name, nullptr, 0);
    if (needed == 0) return {};
    std::wstring value(needed, L'\0');
    value.resize(GetEnvironmentVariableW(name, value.data(), needed));
    return value;
#else
    // The variable names here are ASCII, so a plain narrowing copy is exact.
    std::string narrow;
    for (const wchar_t* c = name; *c; ++c) narrow.push_back(static_cast<char>(*c));
    const char* value = std::getenv(narrow.c_str());
    if (value && *value) return std::filesystem::path(value);
    // The XDG default for the per-user data folder, where the installer places hip-ep.
    if (narrow == "XDG_DATA_HOME") {
        if (const char* home = std::getenv("HOME"); home && *home)
            return std::filesystem::path(home) / ".local" / "share";
    }
    return {};
#endif
}

PackageSearch SearchPackages(const PackageEnvironment& environment) {
    PackageSearch search;
    if (std::filesystem::path root = environment(kPackageRootVariable); !root.empty()) {
        search.candidates.push_back({"HIPEP_PKG_ROOT", std::move(root)});
        return search;
    }

    std::vector<FoundVersion> found;
    for (std::size_t index = 0; index < kDefaultFolders.size(); ++index) {
        const DefaultFolder& folder = kDefaultFolders[index];
        const std::filesystem::path base = environment(folder.variable);
        if (base.empty()) {
            search.notes.push_back(std::string(folder.label) + " is not set");
            continue;
        }
        const std::filesystem::path hipep = base / kHipEpFolder;
        std::error_code error;
        if (!std::filesystem::is_directory(hipep, error)) {
            search.notes.push_back("'" + Text(hipep) + "' does not exist");
            continue;
        }
        const std::size_t before = found.size();
        const std::filesystem::directory_iterator end;
        std::filesystem::directory_iterator entry(hipep, error);
        for (; !error && entry != end; entry.increment(error)) {
            std::error_code entry_error;
            if (!entry->is_directory(entry_error)) continue;
            std::string name = Text(entry->path().filename());
            const std::string source = std::string(folder.label) + kSourceSeparator +
                                       std::string(kHipEpFolder) + kSourceSeparator + name;
            found.push_back({entry->path(), source, name, ParseVersionName(name), index});
        }
        if (found.size() == before)
            search.notes.push_back("'" + Text(hipep) + "' has no version folder");
    }
    std::sort(found.begin(), found.end(), TriedBefore);
    for (FoundVersion& version : found)
        search.candidates.push_back({std::move(version.source), std::move(version.path)});
    return search;
}

std::variant<Package, std::string> InspectPackage(const PackageCandidate& candidate,
                                                  std::optional<FileVersion> minimum_ep_version) {
    if (candidate.root.empty()) return std::string("not set");
    std::error_code error;
    if (!std::filesystem::is_directory(candidate.root, error))
        return "'" + Text(candidate.root) + "' is not a directory";
#ifdef _WIN32
    const std::filesystem::path bin = std::filesystem::is_directory(candidate.root / "bin", error)
                                          ? candidate.root / "bin"
                                          : candidate.root;
#else
    // The Linux zip keeps its shared libraries in lib/ (bin/ holds the tools), so look there first.
    std::filesystem::path bin = candidate.root;
    for (const char* sub : {"lib", "bin"}) {
        if (std::filesystem::is_regular_file(candidate.root / sub / kPackageFiles.front(), error)) {
            bin = candidate.root / sub;
            break;
        }
    }
#endif
    std::string missing;
    for (const std::string_view file : kPackageFiles) {
        if (std::filesystem::is_regular_file(bin / file, error)) continue;
        missing += missing.empty() ? "" : ", ";
        missing += file;
    }
    if (!missing.empty()) return "'" + Text(bin) + "' has no " + missing;
    const std::filesystem::path oga = bin / kPackageFiles.front();
    const std::optional<FileVersion> version = ReadFileVersion(oga);
#ifdef _WIN32
    if (!version) return "'" + Text(oga) + "' has no file version";
#endif
    if (version && !AtLeast(*version, kMinimumOgaVersion)) {
        return "'" + Text(oga) + "' is OGA " + VersionText(*version) + ", older than " +
               VersionText(kMinimumOgaVersion);
    }
    const auto provider = bin / kAmdGpuProviderLibrary;
    const auto ep_version = ReadFileVersion(provider);
    if (minimum_ep_version) {
#ifdef _WIN32
        if (!ep_version) return "'" + Text(provider) + "' has no file version";
#endif
        if (ep_version && !AtLeast(*ep_version, *minimum_ep_version)) {
            return "'" + Text(provider) + "' is hip-ep " + VersionText(*ep_version) + ", older than " +
                   VersionText(*minimum_ep_version);
        }
    }
    // On Linux the OGA and hip-ep versions are unknown; the package is used as the user supplied it.
    return Package{candidate.source, bin, version.value_or(kMinimumOgaVersion), ep_version};
}

Package FindPackage(const std::vector<PackageCandidate>& candidates,
                    const std::vector<std::string>& notes,
                    std::optional<FileVersion> minimum_ep_version) {
    std::string reasons;
    for (const PackageCandidate& candidate : candidates) {
        auto inspected = InspectPackage(candidate, minimum_ep_version);
        if (auto* package = std::get_if<Package>(&inspected)) return std::move(*package);
        reasons += "\n  " + candidate.source + ": " + std::get<std::string>(inspected);
    }
    for (const std::string& note : notes) reasons += "\n  " + note;
    throw std::runtime_error(
        "no usable hip-ep package for the oga-hipep backend:" + reasons +
        "\nInstall hip-ep " + (minimum_ep_version ? VersionText(*minimum_ep_version) : kMinimumHipEp) +
        " or later (OGA " + VersionText(kMinimumOgaVersion) +
        " or later). "
#ifdef _WIN32
        "hip-ep's amdgpu-<version>.zip has no installer, so unzip it into"
        " %LOCALAPPDATA%\\hip-ep or %ProgramFiles%\\hip-ep, where"
        " each folder that holds the DLLs (or a bin directory holding them) is a package. Or set"
        " HIPEP_PKG_ROOT to the package root: when it is set, no other folder is tried.");
#else
        "Unzip the hip-ep Linux package (hipep_<version>_linux.zip) into $XDG_DATA_HOME/hip-ep"
        " (default ~/.local/share/hip-ep), where each folder that holds lib/ or bin/ with"
        " libonnxruntime-genai.so, libonnxruntime.so.1 and libamdgpu-ep.so is a package. Or set"
        " HIPEP_PKG_ROOT to the package root: when it is set, no other folder is tried.");
#endif
}

OgaApi::OgaApi(Resolver resolver, Package package) : package_(std::move(package)) {
#define FLM_RESOLVE_OGA_FUNCTION(member, symbol)                                   \
    {                                                                              \
        void* address = resolver(#symbol);                                         \
        if (!address) throw std::runtime_error("missing OGA symbol: " #symbol);    \
        functions_.member = reinterpret_cast<decltype(functions_.member)>(address); \
    }
    FLM_OGA_FUNCTIONS(FLM_RESOLVE_OGA_FUNCTION)
#undef FLM_RESOLVE_OGA_FUNCTION
#define FLM_RESOLVE_OPTIONAL_OGA_FUNCTION(member, symbol) \
    functions_.member = reinterpret_cast<decltype(functions_.member)>(resolver(#symbol));
    FLM_OGA_OPTIONAL_FUNCTIONS(FLM_RESOLVE_OPTIONAL_OGA_FUNCTION)
#undef FLM_RESOLVE_OPTIONAL_OGA_FUNCTION
}

std::shared_ptr<const OgaApi> OgaApi::ResolveForTest(Resolver resolver, Package package) {
    if (!resolver) throw std::invalid_argument("OGA resolver is empty");
    return std::shared_ptr<const OgaApi>(new OgaApi(std::move(resolver), std::move(package)));
}

bool HipEpLoaded() noexcept { return hipep_loaded.load(); }

std::shared_ptr<const OgaApi> OgaApi::GetOrCreate(std::optional<FileVersion> model_minimum) {
    auto api = GetOrCreateWith([model_minimum] { return LoadHipEp(model_minimum); });
    const auto& loaded = api->package();
    bool too_old = false;
    if (model_minimum) {
#ifdef _WIN32
        too_old = !loaded.ep_version || !AtLeast(*loaded.ep_version, *model_minimum);
#else
        // Linux packages carry no version resource, so an unknown hip-ep version cannot be
        // rejected here; only a known older version is.
        too_old = loaded.ep_version && !AtLeast(*loaded.ep_version, *model_minimum);
#endif
    }
    if (too_old) {
        throw std::runtime_error("this model requires hip-ep " + VersionText(*model_minimum) +
                                 " or later; flm already loaded hip-ep from '" + Text(loaded.bin) +
                                 "'. Restart flm with a compatible package");
    }
    return api;
}

std::shared_ptr<const OgaApi> OgaApi::GetOrCreateWith(
    const std::function<std::shared_ptr<const OgaApi>()>& load) {
    Cache& cache = GetCache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (std::shared_ptr<const OgaApi> api = cache.api.lock()) return api;
    std::shared_ptr<const OgaApi> api = load();
    cache.api = api;
    return api;
}

const OgaFunctions& OgaApi::functions() const noexcept { return functions_; }
const Package& OgaApi::package() const noexcept { return package_; }

void OgaApi::Check(OgaResult* result, std::string_view what) const {
    if (!result) return;
    const char* message = functions_.result_get_error(result);
    std::string text(what);
    text += " failed: ";
    text += message ? message : "unknown error";
    functions_.destroy_result(result);
    throw OgaError(text);
}

void RegisterAmdGpuProvider(const OgaApi& api) {
    const std::string library = Text(api.package().bin / kAmdGpuProviderLibrary);
    // OGA loads the library through the ANSI code page before it registers it through UTF-8.
#ifdef _WIN32
    const bool ascii =
        std::all_of(library.begin(), library.end(), [](unsigned char c) { return c < 0x80; });
    if (!ascii && GetACP() != CP_UTF8) {
        throw std::runtime_error("cannot register '" + library +
                                 "' with OGA, which needs an ASCII path for it. Set HIPEP_PKG_ROOT"
                                 " to a hip-ep package under an ASCII path");
    }
#endif
    // OGA reports a failed registration by throwing rather than by an OgaResult.
    const std::string failed = "failed to register '" + library + "' as " + kAmdGpuProviderName;
    try {
        api.functions().register_execution_provider_library(kAmdGpuProviderName, library.c_str());
    } catch (const std::exception& error) {
        throw std::runtime_error(failed + ": " + error.what());
    } catch (...) {
        throw std::runtime_error(failed);
    }
}

}  // namespace flm::oga

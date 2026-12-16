/// \file npu_platform.cpp
/// \brief which NPU generation this host has (aie2p vs npu3)
#include "utils/npu_platform.hpp"

#include <cctype>
#include <cstdint>

#if defined(FLM_ENABLE_CORE)
#include "core/corelib_runtime.hpp"
#include "utils/utils.hpp"
#elif defined(FLM_NPU_XRT_DETECT)
#include <exception>
#include <xrt/xrt_device.h>
#include "utils/xrt_imports.hpp"
#endif

namespace utils {

namespace {

/// 64-bit FNV-1a of npu3's word in its XRT device names. Only the hash is
/// kept: npu3 is not announced, so its name stays out of the source.
constexpr uint64_t kNpu3WordHash = 0xA3765D5E0B3E007CULL;

/// \brief 64-bit FNV-1a of a word
uint64_t word_hash(std::string_view word) {
    uint64_t hash = 0xCBF29CE484222325ULL;
    for (char letter : word) {
        hash ^= static_cast<unsigned char>(letter);
        hash *= 0x100000001B3ULL;
    }
    return hash;
}

/// \brief whether one word of the name (letters and digits, lower case) is npu3's
bool has_npu3_word(std::string_view name) {
    std::string word;
    for (size_t i = 0; i <= name.size(); ++i) {
        const unsigned char letter = i < name.size() ? static_cast<unsigned char>(name[i]) : ' ';
        if (std::isalnum(letter)) {
            word += static_cast<char>(std::tolower(letter));
            continue;
        }
        if (!word.empty() && word_hash(word) == kNpu3WordHash) return true;
        word.clear();
    }
    return false;
}

#if defined(FLM_NPU_XRT_DETECT) && !defined(FLM_ENABLE_CORE)
/// \brief the generation of XRT device 0, read from its name
npu_platform platform_from_xrt() {
#if defined(_WIN32) && defined(FLM_ENABLE_OGA_HIPEP)
    // xrt_coreutil.dll is delay-loaded: without the driver, stay on the default
    if (FAILED(load_xrt_imports())) return default_npu_platform();
#endif
    try {
        const xrt::device device(0);  // throws when there is no NPU
        const std::string name = device.get_info<xrt::info::device::name>();
        return platform_from_device_name(name).value_or(default_npu_platform());
    } catch (const std::exception&) {
        return default_npu_platform();
    }
}
#endif

}  // namespace

npu_platform get_device() {
#if defined(FLM_ENABLE_CORE)
    static const npu_platform platform = platform_from_corelib_arch(
        flm::corelib::CorelibRuntime::NpuArch(get_executable_directory()));
    return platform;
#elif defined(FLM_NPU_XRT_DETECT)
    static const npu_platform platform = platform_from_xrt();
    return platform;
#else
    return default_npu_platform();
#endif
}

std::optional<npu_platform> platform_from_device_name(std::string_view name) {
    if (has_npu3_word(name)) return npu_platform::npu3;
    if (name.find("Strix") != std::string_view::npos) return npu_platform::aie2p;
    if (name.find("Krackan") != std::string_view::npos) return npu_platform::aie2p;
    return std::nullopt;
}

std::optional<npu_platform> parse_platform(std::string_view text) {
    text = canonical_platform_id(text);
    if (text == platform_id(npu_platform::aie2p)) return npu_platform::aie2p;
    if (text == platform_id(npu_platform::npu3)) return npu_platform::npu3;
    return std::nullopt;
}

}  // namespace utils

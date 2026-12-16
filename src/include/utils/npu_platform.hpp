/// \file npu_platform.hpp
/// \brief the NPU generation a build runs on (aie2p vs npu3)
/// \note  The generation is a property of the silicon, not of the build: it
///        says which model artifacts this machine can run at all, and the
///        catalog in model_list.json names one on every entry. Which *kernels*
///        execute them is a second, independent axis with its own vocabulary --
///        see kFlmBackendId and kCoreBackendId in AutoModel/model_backend.hpp --
///        and neither one implies the other.
/// \note  npu3 names silicon that has not been announced. When it ships,
///        this enumerator, the string platform_id() returns, and the catalog
///        key in model_list.json are the whole of the rename; nothing on disk
///        and nothing a user has downloaded is named after it.
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace utils {

/// \brief NPU generation an FLM build targets
enum class npu_platform {
    aie2p,    ///< the AIE2P generation: Strix / Strix Halo / Krackan Point
    npu3      ///< the AIE4 generation, not yet announced
};

/// \brief the catalog id for a platform, as written in model_list.json
/// \param platform the platform
/// \return "aie2p" or "npu3"
constexpr std::string_view platform_id(npu_platform platform) {
    return platform == npu_platform::npu3 ? std::string_view("npu3")
                                          : std::string_view("aie2p");
}

/// \brief a catalog id with the old name of npu3 ("dev04") read as "npu3"
/// \note Catalogs and overlays written before the rename say "dev04".
constexpr std::string_view canonical_platform_id(std::string_view text) {
    return text == "dev04" ? platform_id(npu_platform::npu3) : text;
}

/// \brief the generation assumed when nothing identifies one
/// \note An aie4 build's flm engines run on npu3 silicon only, so that
///       build assumes npu3; every other build assumes aie2p.
constexpr npu_platform default_npu_platform() {
#if defined(FLM_NPU_AIE4)
    return npu_platform::npu3;
#else
    return npu_platform::aie2p;
#endif
}

/// \brief the generation corelib's name for this machine's NPU stands for
/// \param arch what corelib reports: "npu_aiem", "npu_aie2p", or "" for none it knows
constexpr npu_platform platform_from_corelib_arch(std::string_view arch) {
    if (arch == "npu_aiem") return npu_platform::npu3;
    if (arch == "npu_aie2p") return npu_platform::aie2p;
    return default_npu_platform();
}

/// \brief ask the machine which NPU generation it has
/// \return the generation of the NPU in this host
/// \note A build that links corelib asks corelib, which reads the device
///       itself: FastFlowLM keeps no table of devices. An XRT build
///       without corelib reads the XRT device's PCI id
///       (platform_from_pci_device), then its name
///       (platform_from_device_name). A build with
///       neither, or whose answer names no generation, answers
///       default_npu_platform(): npu3 for an aie4 build, whose flm
///       engines and corelib's models are offered side by side, else aie2p.
///       Asked once per process.
npu_platform get_device();

/// \brief the generation a PCI device id stands for
/// \param device_id the "device" of xrt::info::device::pcie_info, e.g. "17f1" or "0x17F1"
/// \return aie2p for 17f0 (Strix, Strix Halo, Krackan), npu3 for 17f1,
///         nullopt for any other id (the device name decides then)
std::optional<npu_platform> platform_from_pci_device(std::string_view device_id);

/// \brief the generation an XRT device name stands for
/// \param name xrt::info::device::name of the NPU
/// \return npu3 when one word of the name is npu3's (kept only as its
///         hash, since npu3 is not announced), aie2p for a Strix or
///         Krackan name, nullopt for any other name
std::optional<npu_platform> platform_from_device_name(std::string_view name);

/// \brief parse a catalog platform id
/// \param text the id, e.g. "npu3"
/// \return the platform, or nullopt when the id is unknown ("dev04" is npu3)
std::optional<npu_platform> parse_platform(std::string_view text);

}  // namespace utils

// Copyright (c) 2026 Advanced Micro Devices, Inc.

/// \file oga_api.hpp
/// \brief The onnxruntime-genai (OGA) C API, loaded at run time from a hip-ep package
/// \note flm links nothing from OGA: the package is installed separately, so
///       its DLLs are found and loaded when a model first needs them, and every
///       entry point is resolved by name into OgaFunctions.
#pragma once

#include "onnxruntime-genai/ort_genai_c.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#define FLM_OGA_FUNCTIONS(X)                                                       \
    X(result_get_error, OgaResultGetError)                                         \
    X(destroy_result, OgaDestroyResult)                                            \
    X(destroy_string, OgaDestroyString)                                            \
    X(register_execution_provider_library, OgaRegisterExecutionProviderLibrary)    \
    X(create_config, OgaCreateConfig)                                              \
    X(config_clear_providers, OgaConfigClearProviders)                             \
    X(config_append_provider, OgaConfigAppendProvider)                             \
    X(config_set_provider_option, OgaConfigSetProviderOption)                      \
    X(config_overlay, OgaConfigOverlay)                                            \
    X(destroy_config, OgaDestroyConfig)                                            \
    X(create_model_from_config, OgaCreateModelFromConfig)                          \
    X(model_get_device_type, OgaModelGetDeviceType)                                \
    X(destroy_model, OgaDestroyModel)                                              \
    X(create_generator_params, OgaCreateGeneratorParams)                           \
    X(generator_params_set_search_number, OgaGeneratorParamsSetSearchNumber)       \
    X(destroy_generator_params, OgaDestroyGeneratorParams)                         \
    X(create_generator, OgaCreateGenerator)                                        \
    X(destroy_generator, OgaDestroyGenerator)                                      \
    X(generator_append_tokens, OgaGenerator_AppendTokens)                          \
    X(generator_get_logits, OgaGenerator_GetLogits)                                \
    X(tensor_get_type, OgaTensorGetType)                                           \
    X(tensor_get_shape_rank, OgaTensorGetShapeRank)                                \
    X(tensor_get_shape, OgaTensorGetShape)                                         \
    X(tensor_get_data, OgaTensorGetData)                                           \
    X(destroy_tensor, OgaDestroyTensor)                                            \
    X(create_tensor_from_buffer, OgaCreateTensorFromBuffer)                        \
    X(create_named_tensors, OgaCreateNamedTensors)                                 \
    X(named_tensors_set, OgaNamedTensorsSet)                                       \
    X(destroy_named_tensors, OgaDestroyNamedTensors)                               \
    X(generator_set_inputs, OgaGenerator_SetInputs)

/// \brief entry points an OGA may lack; OgaFunctions holds null for each one it does not export
/// \note OGA 0.17 exports no OgaGenerator_SnapshotState. The image-processor
///       entries are optional so a text-only API still resolves; a prompt that
///       stages images checks them and names the one that is missing. Without the
///       three a batch needs (a search flag, OgaGenerator_GenerateNextToken and
///       OgaGenerator_SetLogits) the engine runs no batch (OgaEngine::batch_limit).
#define FLM_OGA_OPTIONAL_FUNCTIONS(X)                                              \
    X(generator_snapshot_state, OgaGenerator_SnapshotState)                        \
    X(generator_rewind_to, OgaGenerator_RewindTo)                                  \
    X(generator_params_set_search_bool, OgaGeneratorParamsSetSearchBool)           \
    X(generator_generate_next_token, OgaGenerator_GenerateNextToken)               \
    X(generator_set_logits, OgaGenerator_SetLogits)                                \
    X(load_images_from_buffers, OgaLoadImagesFromBuffers)                          \
    X(destroy_images, OgaDestroyImages)                                            \
    X(create_multimodal_processor, OgaCreateMultiModalProcessor)                   \
    X(destroy_multimodal_processor, OgaDestroyMultiModalProcessor)                 \
    X(processor_process_images, OgaProcessorProcessImages)                         \
    X(named_tensors_get, OgaNamedTensorsGet)

namespace flm::oga {

/// \brief a Windows file version, major.minor.build.revision
struct FileVersion {
    std::uint32_t major = 0;
    std::uint32_t minor = 0;
    std::uint32_t build = 0;
    std::uint32_t revision = 0;
};

/// \brief the oldest onnxruntime-genai the backend takes; the vendored header matches its C API
/// \note OGA 0.17 (hip-ep 0.5.2) cannot rewind a hybrid model's recurrent state.
inline constexpr FileVersion kMinimumOgaVersion{0, 19, 0, 0};

inline constexpr FileVersion kLegacyHipEpVersion{0, 5, 3, 0};

/// \brief the oldest onnxruntime-genai that can rewind a hybrid model's recurrent state
/// \note OGA 0.19 snapshots that state (OgaGenerator_SnapshotState) and restores
///       it in OgaGenerator_RewindTo to the snapshot's length, and to no other.
inline constexpr FileVersion kRewindOgaVersion{0, 19, 0, 0};

/// \brief whether `version` is `minimum` or later
bool AtLeast(FileVersion version, FileVersion minimum);

/// \brief the name the EP library is registered under
/// \note OGA's AMDGPU provider attaches the EP devices of this name to a session.
inline constexpr const char* kAmdGpuProviderName = "AMDGPUExecutionProvider";

/// \brief the EP library of a hip-ep package, registered under kAmdGpuProviderName
#ifdef _WIN32
inline constexpr const char* kAmdGpuProviderLibrary = "hipgpu.dll";
#else
// The Linux hip-ep package ships the same EP entry points (CreateEpFactories) as libhipgpu.so.
inline constexpr const char* kAmdGpuProviderLibrary = "libamdgpu-ep.so";
#endif

/// \brief one place a hip-ep package may be, in the order they are tried
struct PackageCandidate {
    /// \brief what named the root, e.g. "HIPEP_PKG_ROOT"
    std::string source;
    /// \brief the package root, empty when the source names none
    std::filesystem::path root;
};

/// \brief a hip-ep package that has every DLL and a new enough OGA
struct Package {
    std::string source;
    /// \brief the directory holding the DLLs: root\\bin, or root when it has no bin
    std::filesystem::path bin;
    /// \brief onnxruntime-genai.dll's file version
    FileVersion oga_version;
    /// \brief hipgpu.dll's file version when present
    std::optional<FileVersion> ep_version;
};

/// \brief "major.minor.build"
std::string VersionText(FileVersion version);

/// \brief a DLL's fixed file version, empty when it has no version resource
std::optional<FileVersion> ReadFileVersion(const std::filesystem::path& file);

/// \brief the value of an environment variable as a path, empty when it is unset
using PackageEnvironment = std::function<std::filesystem::path(const wchar_t* name)>;

/// \brief the PackageEnvironment of this process
std::filesystem::path EnvironmentPath(const wchar_t* name);

/// \brief where discovery looked, in the order it tried
struct PackageSearch {
    std::vector<PackageCandidate> candidates;
    /// \brief default folders that were not searched or hold no version folder, for the error
    std::vector<std::string> notes;
};

/// \brief where this build looks for a hip-ep package, in order
/// \note HIPEP_PKG_ROOT, when set, is the only candidate. Otherwise the
///       candidates are the version folders under %LOCALAPPDATA%\hip-ep and
///       %ProgramFiles%\hip-ep, newest version first. A folder name that is not a
///       version comes after all of them; equal versions keep the %LOCALAPPDATA% one first.
PackageSearch SearchPackages(const PackageEnvironment& environment);

/// \brief check one candidate
/// \return the package, or why the candidate does not qualify
std::variant<Package, std::string> InspectPackage(const PackageCandidate& candidate,
                                                  std::optional<FileVersion> minimum_ep_version = {});

/// \brief the first candidate that qualifies
/// \param notes appended to the error when no candidate qualifies
/// \throws std::runtime_error naming every candidate and why it was rejected
Package FindPackage(const std::vector<PackageCandidate>& candidates,
                    const std::vector<std::string>& notes = {},
                    std::optional<FileVersion> minimum_ep_version = {});

struct OgaFunctions {
#define FLM_DECLARE_OGA_FUNCTION(member, symbol) decltype(&::symbol) member{};
    FLM_OGA_FUNCTIONS(FLM_DECLARE_OGA_FUNCTION)
    FLM_OGA_OPTIONAL_FUNCTIONS(FLM_DECLARE_OGA_FUNCTION)
#undef FLM_DECLARE_OGA_FUNCTION
};

/// \brief an OGA call that returned an error
class OgaError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// \brief the OGA C API of one hip-ep package
class OgaApi final {
public:
    using Resolver = std::function<void*(std::string_view)>;

    /// \brief the API of the process's hip-ep package, subject to the model's minimum version
    /// \note The first load in a process registers the package's EP library
    ///       (RegisterAmdGpuProvider), so every later load must pick the same package.
    ///       The cache holds no owning reference. The API lives as long as an
    ///       owner holds it; loading again after the last owner went finds the
    ///       DLLs already mapped. The DLLs are never unloaded here, and
    ///       OgaShutdown() is never called: flm swaps models inside one process,
    ///       and on hip-ep 0.5.2 (OGA 0.17.0) creating a generator after
    ///       OgaShutdown() crashes inside onnxruntime.dll (access violation under
    ///       OgaCreateGenerator), although ort_genai_c.h says GenAI may be used
    ///       again. Measured with `flm serve`: oga-hipep, then an NPU model, then
    ///       oga-hipep again crashes with the call and passes without it. A process
    ///       that loaded hip-ep ends through EndProcessIfHipEpLoaded.
    static std::shared_ptr<const OgaApi> GetOrCreate(std::optional<FileVersion> model_minimum = {});

    /// \brief GetOrCreate with `load` in place of the hip-ep loader
    static std::shared_ptr<const OgaApi> GetOrCreateWith(
        const std::function<std::shared_ptr<const OgaApi>()>& load);

    /// \brief an API whose entry points come from `resolver`
    static std::shared_ptr<const OgaApi> ResolveForTest(Resolver resolver, Package package = {});

    const OgaFunctions& functions() const noexcept;
    const Package& package() const noexcept;

    /// \brief throw OgaError if `result` holds an error, and destroy it either way
    void Check(OgaResult* result, std::string_view what) const;

    /// \brief a deleter that hands an OGA object back to its Destroy function
    template <typename T>
    struct Destroy {
        void(OGA_API_CALL* destroy)(T*) = nullptr;
        void operator()(T* object) const noexcept {
            if (object) destroy(object);
        }
    };

    template <typename T>
    using Owned = std::unique_ptr<T, Destroy<T>>;

private:
    OgaApi(Resolver resolver, Package package);

    OgaFunctions functions_{};
    Package package_;
};

/// \brief register the package's kAmdGpuProviderLibrary with OGA under kAmdGpuProviderName
/// \note OGA keeps a registration until the process exits and refuses a second one
///       under the same name.
/// \throws std::runtime_error naming the library if OGA cannot register it
void RegisterAmdGpuProvider(const OgaApi& api);

/// \brief whether this process has started loading a hip-ep package's DLLs
/// \note Such a process must not end through ExitProcess: the HIP runtime's DLL teardown
///       then waits in the GPU driver for good. See EndProcessIfHipEpLoaded.
bool HipEpLoaded() noexcept;

}  // namespace flm::oga

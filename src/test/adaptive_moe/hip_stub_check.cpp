/// \file hip_stub_check.cpp
/// \brief Compile-time only: the stub and a real HIP SDK agree on what the tests use.
/// CI compiles it against the stub, a developer build against the installed SDK.
#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>

#include <type_traits>

static_assert(hipSuccess == 0 && hipErrorInvalidValue == 1 && hipErrorOutOfMemory == 2 && hipErrorUnknown == 999);
static_assert(hipMemcpyHostToHost == 0 && hipMemcpyHostToDevice == 1 && hipMemcpyDeviceToHost == 2 &&
              hipMemcpyDeviceToDevice == 3 && hipMemcpyDefault == 4);
static_assert(std::is_same_v<decltype(&hipInit), hipError_t (*)(unsigned int)>);
static_assert(std::is_same_v<decltype(&hipRuntimeGetVersion), hipError_t (*)(int*)>);
static_assert(std::is_same_v<decltype(&hipGetDeviceCount), hipError_t (*)(int*)>);
static_assert(std::is_same_v<decltype(&hipGetDevicePropertiesR0600), hipError_t (*)(hipDeviceProp_tR0600*, int)>);
static_assert(std::is_same_v<decltype(&hipGetDeviceProperties), decltype(&hipGetDevicePropertiesR0600)>);
static_assert(std::is_same_v<decltype(hipDeviceProp_t::name), char[256]>);
static_assert(std::is_same_v<decltype(hipDeviceProp_t::gcnArchName), char[256]>);
static_assert(std::is_same_v<decltype(&hipMemGetInfo), hipError_t (*)(size_t*, size_t*)>);
static_assert(std::is_same_v<decltype(static_cast<hipError_t (*)(void**, size_t)>(&hipMalloc)), hipError_t (*)(void**, size_t)>);
static_assert(std::is_same_v<decltype(&hipDeviceSynchronize), hipError_t (*)()>);
static_assert(std::is_same_v<decltype(&hipSetDevice), hipError_t (*)(int)>);
static_assert(std::is_same_v<decltype(&hipFree), hipError_t (*)(void*)>);
static_assert(std::is_same_v<decltype(static_cast<hipError_t (*)(void**, size_t, unsigned int)>(&hipHostMalloc)),
                             hipError_t (*)(void**, size_t, unsigned int)>);
static_assert(std::is_same_v<decltype(&hipHostFree), hipError_t (*)(void*)>);
static_assert(std::is_same_v<decltype(&hipMemcpyAsync),
                             hipError_t (*)(void*, const void*, size_t, hipMemcpyKind, hipStream_t)>);
static_assert(std::is_same_v<decltype(&hipMemset), hipError_t (*)(void*, int, size_t)>);
static_assert(hipStreamNonBlocking == 1);
static_assert(std::is_same_v<decltype(&hipStreamCreateWithFlags), hipError_t (*)(hipStream_t*, unsigned int)>);
static_assert(std::is_same_v<decltype(&hipStreamSynchronize), hipError_t (*)(hipStream_t)>);
static_assert(std::is_same_v<decltype(&hipStreamDestroy), hipError_t (*)(hipStream_t)>);
static_assert(std::is_same_v<decltype(&hipModuleLoadData), hipError_t (*)(hipModule_t*, const void*)>);
static_assert(std::is_same_v<decltype(&hipModuleUnload), hipError_t (*)(hipModule_t)>);
static_assert(std::is_same_v<decltype(&hipModuleGetFunction), hipError_t (*)(hipFunction_t*, hipModule_t, const char*)>);
static_assert(std::is_same_v<decltype(&hipModuleLaunchKernel),
                             hipError_t (*)(hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                            unsigned, hipStream_t, void**, void**)>);
static_assert(HIPRTC_SUCCESS == 0 && HIPRTC_ERROR_COMPILATION == 6);
static_assert(std::is_same_v<decltype(&hiprtcCreateProgram),
                             hiprtcResult (*)(hiprtcProgram*, const char*, const char*, int, const char* const*, const char* const*)>);
static_assert(std::is_same_v<decltype(&hiprtcCompileProgram), hiprtcResult (*)(hiprtcProgram, int, const char* const*)>);
static_assert(std::is_same_v<decltype(&hiprtcGetProgramLogSize), hiprtcResult (*)(hiprtcProgram, size_t*)>);
static_assert(std::is_same_v<decltype(&hiprtcGetProgramLog), hiprtcResult (*)(hiprtcProgram, char*)>);
static_assert(std::is_same_v<decltype(&hiprtcGetCodeSize), hiprtcResult (*)(hiprtcProgram, size_t*)>);
static_assert(std::is_same_v<decltype(&hiprtcGetCode), hiprtcResult (*)(hiprtcProgram, char*)>);
static_assert(std::is_same_v<decltype(&hiprtcDestroyProgram), hiprtcResult (*)(hiprtcProgram*)>);

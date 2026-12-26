/// \file fake_runtime.cpp
/// \brief Stand-ins for amdhip64_7.dll, hipep_backend.dll and hiprtc0702.dll. No device.
/// FLM_FAKE_RUNTIME names the one thing that goes wrong; events() lists the calls in order.
#include <windows.h>

#include <cstdint>
#include <cstring>
#include <string>

namespace {
std::string called;

bool fault(const char* name) {
    char value[64]{};
    const auto n = GetEnvironmentVariableA("FLM_FAKE_RUNTIME", value, sizeof(value));
    return n && n < sizeof(value) && !std::strcmp(value, name);
}
void note(const std::string& event) { called += event + ';'; }
} // namespace

extern "C" const char* events() { return called.c_str(); }
extern "C" void reset_events() { called.clear(); }

#ifdef FLM_FAKE_HIP
#include <hip/hip_runtime_api.h>

namespace {
int allocations = 0;
hipError_t answer(const char* name) { return fault(name) ? hipErrorUnknown : hipSuccess; }
} // namespace

extern "C" {
hipError_t hipInit(unsigned int flags) {
    note("init");
    return flags ? hipErrorInvalidValue : answer("no driver");
}
hipError_t hipRuntimeGetVersion(int* version) {
    *version = fault("old runtime") ? 70153211 : 70260201;
    return hipSuccess;
}
hipError_t hipGetDeviceCount(int* count) {
    *count = 3;
    return hipSuccess;
}
hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int device) {
    if (device == 0) return hipErrorInvalidValue; // one device that cannot be read is skipped
    std::strcpy(prop->name, device == 1 ? "Fake 780M" : "Fake 890M");
    std::strcpy(prop->gcnArchName, device == 1 || fault("other gpu") ? "gfx1103" : "gfx1150:xnack-");
    return hipSuccess;
}
hipError_t hipSetDevice(int device) {
    note("set " + std::to_string(device));
    return hipSuccess;
}
hipError_t hipMemGetInfo(size_t* free, size_t* total) {
    *free = *total = size_t{20} << 30; // like a real one: with shared memory, blind to other programs
    return hipSuccess;
}
hipError_t hipMalloc(void** ptr, size_t) {
    if (fault("out of memory") && allocations == 2) return hipErrorOutOfMemory;
    note("malloc");
    *ptr = reinterpret_cast<void*>((uint64_t{1} << 44) + (static_cast<uint64_t>(allocations++) << 32));
    return hipSuccess;
}
hipError_t hipFree(void*) {
    note("free");
    --allocations;
    return hipSuccess;
}
hipError_t hipDeviceSynchronize(void) {
    note("sync");
    return answer("lost device");
}
hipError_t hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipErrorUnknown; }
hipError_t hipHostMalloc(void** ptr, size_t bytes, unsigned int) {
    note("host malloc");
    *ptr = ::operator new(bytes);
    return hipSuccess;
}
hipError_t hipHostFree(void* ptr) {
    note("host free");
    ::operator delete(ptr);
    return hipSuccess;
}
hipError_t hipMemset(void*, int, size_t) { return hipErrorUnknown; }
hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int flags) {
    note("open stream");
    if (flags != hipStreamNonBlocking) return hipErrorInvalidValue;
    *stream = reinterpret_cast<hipStream_t>(&called);
    return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t) { return answer("lost device"); }
hipError_t hipStreamDestroy(hipStream_t) { note("destroy stream"); return answer("stream destroy"); }
hipError_t hipModuleLoadData(hipModule_t* module, const void* image) {
    note("load module");
    if (std::strcmp(static_cast<const char*>(image), "fake code")) return hipErrorInvalidValue;
    *module = reinterpret_cast<hipModule_t>(&called);
    return hipSuccess;
}
hipError_t hipModuleUnload(hipModule_t) { note("unload module"); return answer("module unload"); }
hipError_t hipModuleGetFunction(hipFunction_t* function, hipModule_t, const char*) {
    *function = reinterpret_cast<hipFunction_t>(&called);
    return answer("missing kernel");
}
hipError_t hipModuleLaunchKernel(hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                 unsigned, hipStream_t, void**, void**) { return hipErrorUnknown; }
}
#elif defined(FLM_FAKE_RTC)
#include <hip/hiprtc.h>

extern "C" {
hiprtcResult hiprtcCreateProgram(hiprtcProgram* program, const char* source, const char*, int headers,
                                 const char* const*, const char* const*) {
    note("create");
    if (!source || !*source || headers != 0) return HIPRTC_ERROR_COMPILATION;
    *program = reinterpret_cast<hiprtcProgram>(&called);
    return HIPRTC_SUCCESS;
}
hiprtcResult hiprtcCompileProgram(hiprtcProgram, int n, const char* const* opts) {
    note("compile");
    return n == 3 && !std::strcmp(opts[0], "--offload-arch=gfx1150") && !fault("rtc compile") ?
        HIPRTC_SUCCESS : HIPRTC_ERROR_COMPILATION;
}
hiprtcResult hiprtcGetProgramLogSize(hiprtcProgram, size_t* bytes) { *bytes = sizeof("fake compile error"); return HIPRTC_SUCCESS; }
hiprtcResult hiprtcGetProgramLog(hiprtcProgram, char* log) { std::strcpy(log, "fake compile error"); return HIPRTC_SUCCESS; }
hiprtcResult hiprtcGetCodeSize(hiprtcProgram, size_t* bytes) { *bytes = sizeof("fake code"); return HIPRTC_SUCCESS; }
hiprtcResult hiprtcGetCode(hiprtcProgram, char* code) { std::strcpy(code, "fake code"); return HIPRTC_SUCCESS; }
hiprtcResult hiprtcDestroyProgram(hiprtcProgram* program) { note("destroy"); *program = nullptr; return HIPRTC_SUCCESS; }
}
#else
#include <hipep_backend.h>

extern "C" {
int hipep_backend_abi_version(void) { return fault("other interface") ? 5 : HIPEP_BACKEND_ABI_VERSION; }
hipep_backend_ctx* hipep_backend_open(int device, const char* cache) {
    note("open " + std::to_string(device) + ' ' + cache);
    return fault("no context") ? nullptr : reinterpret_cast<hipep_backend_ctx*>(&called);
}
int hipep_backend_supports(hipep_backend_ctx*, const hipep_backend_split_desc*) { return 1; }
hipep_backend_code* hipep_backend_find(hipep_backend_ctx*, const hipep_backend_split_desc*, int*) { return nullptr; }
hipep_backend_code* hipep_backend_compile(hipep_backend_ctx*, const hipep_backend_split_desc*, int, int* status) {
    *status = HIPEP_BACKEND_STATUS_REFUSED;
    return nullptr;
}
int hipep_backend_run(hipep_backend_code*, void* const*, void*) { return 1; }
void hipep_backend_close(hipep_backend_ctx*) { note("close"); }
const char* hipep_backend_last_error(hipep_backend_ctx*) { return "a made-up reason"; }
}
#endif

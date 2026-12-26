/// \file hiprtc.h
/// \brief The hiprtc declarations the adaptive host tests name. See hip_runtime_api.h.
#pragma once

#include <cstddef>

enum hiprtcResult {
    HIPRTC_SUCCESS = 0,
    HIPRTC_ERROR_COMPILATION = 6,
};
typedef struct _hiprtcProgram* hiprtcProgram;

extern "C" {
hiprtcResult hiprtcCreateProgram(hiprtcProgram* prog, const char* src, const char* name, int numHeaders,
                                 const char* const* headers, const char* const* includeNames);
hiprtcResult hiprtcCompileProgram(hiprtcProgram prog, int numOptions, const char* const* options);
hiprtcResult hiprtcGetProgramLogSize(hiprtcProgram prog, size_t* logSizeRet);
hiprtcResult hiprtcGetProgramLog(hiprtcProgram prog, char* log);
hiprtcResult hiprtcGetCodeSize(hiprtcProgram prog, size_t* codeSizeRet);
hiprtcResult hiprtcGetCode(hiprtcProgram prog, char* code);
hiprtcResult hiprtcDestroyProgram(hiprtcProgram* prog);
}

/// \file xrt_imports.hpp
/// \brief load the delay-loaded xrt_coreutil.dll before the first XRT call
/// \note  A Windows build with the oga-hipep backend delay-loads
///        xrt_coreutil.dll, so flm starts on a machine without the NPU driver.
///        A call into a missing delay-loaded DLL raises a structured
///        exception, not a C++ one, so every first XRT call checks here first.
#pragma once

#if defined(_WIN32) && defined(FLM_ENABLE_OGA_HIPEP)
#include <windows.h>

/// \brief resolve every xrt_coreutil.dll import now
/// \return S_OK, or a failed HRESULT when the DLL or an export is missing
HRESULT load_xrt_imports();
#endif

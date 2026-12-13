/// \file build_features.hpp
/// \brief What this build of flm was configured with (CMake options that remove features)
#pragma once

namespace flm {

#ifdef FLM_NO_AUDIO
inline constexpr bool kBuildHasAudio = false;
#else
inline constexpr bool kBuildHasAudio = true;
#endif

/// \brief the one message every audio entry point of a text-only build answers with
inline constexpr const char* kNoAudioMessage =
    "this FastFlowLM build has no audio support (built with FLM_ENABLE_AUDIO=OFF)";

}  // namespace flm

// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file decision_audio.hpp
/// \brief The waveform steps the decision models' media code takes before the feature extractor: channels averaged
///        to mono, then resampled to the extractor's rate as torchaudio's functional.resample does by default (a
///        Hann-windowed sinc over 6 zero crossings, cut at 0.99 of the lower Nyquist, one filter per output phase).
#pragma once

#include <cstddef>
#include <vector>

namespace flm::decision_audio {

/// Interleaved samples of `channels` channels -> mono (the mean of the channels).
std::vector<float> to_mono(const std::vector<float>& interleaved, int channels);

/// The length of `n` samples at `rate` resampled to `target`: ceil(n * target / rate) in lowest terms.
long long resampled_length(long long n, int rate, int target);

/// `wave` (mono) from `rate` to `target`; unchanged when the rates match.
std::vector<float> resample(const std::vector<float>& wave, int rate, int target);

}  // namespace flm::decision_audio

/// \file audio_input_disabled.cpp
/// \brief The audio halves of the Gemma 4 and Qwen3.5-Omni frontends in a text-only build (FLM_NO_AUDIO)
/// \note Stands in for modeling_gemma4e_audio.cpp, modeling_gemma4_12b_audio.cpp and
///       modeling_qwen3_5_omni_audio.cpp, which CMake leaves out when FLM_ENABLE_AUDIO=OFF.
///       Every entry point refuses the request; nothing here decodes audio.
#include "AutoModel/modeling_gemma4_12b.hpp"
#include "AutoModel/modeling_gemma4e.hpp"
#include "AutoModel/modeling_qwen3_5_omni.hpp"
#include "build_features.hpp"

namespace {

[[noreturn]] void refuse_audio() {
    throw ModelRequestError(400, false, flm::kNoAudioMessage, "invalid_request_error");
}

}  // namespace

AudioReader::AudioReader() = default;
AudioReader::~AudioReader() = default;

audio_data_t Gemma4e::load_audio(const std::string&, int, MonoDownmixMode) { refuse_audio(); }
audio_data_t Gemma4e::load_audio_base64(const std::string&, int, MonoDownmixMode) { refuse_audio(); }
std::vector<audio_data_t> Gemma4e::clip_audio_length(audio_data_t&, double) { refuse_audio(); }
void Gemma4e::extract_spectrogram(std::vector<audio_data_t>&, gemma4e_audio_payload_t&) { refuse_audio(); }

audio_data_t Gemma4_12B::load_audio(const std::string&, int, MonoDownmixMode) { refuse_audio(); }
audio_data_t Gemma4_12B::load_audio_base64(const std::string&, int, MonoDownmixMode) { refuse_audio(); }
void Gemma4_12B::extract_waveform_features(audio_data_t&, int, int, std::vector<bf16>&, int&, size_t) { refuse_audio(); }
void Gemma4_12B::extract_waveform_features_chunked(audio_data_t&, int, int, std::vector<std::vector<bf16>>&,
                                                   std::vector<int>&) {
    refuse_audio();
}

audio_data_t Qwen3_5_Omni::load_audio(const std::string&, int, MonoDownmixMode) { refuse_audio(); }
audio_data_t Qwen3_5_Omni::load_audio_base64(const std::string&, int, MonoDownmixMode) { refuse_audio(); }
std::vector<audio_data_t> Qwen3_5_Omni::clip_audio_length(audio_data_t&, double) { refuse_audio(); }
void Qwen3_5_Omni::extract_spectrogram(std::vector<audio_data_t>&, qwen3_5_omni_audio_payload_t&) { refuse_audio(); }
std::string Qwen3_5_Omni::get_audio_tokens(int) { refuse_audio(); }
void Qwen3_5_Omni::pad_audio(std::vector<audio_data_t>&) { refuse_audio(); }

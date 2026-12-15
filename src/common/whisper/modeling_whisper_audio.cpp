/// \file modeling_whisper_audio.hpp
/// \brief modeling_whisper_audio class
/// \author FastFlowLM Team
/// \date 2025-10-17
/// \version 0.9.24
/// \note This is a source file for the modeling_whisper_audio class
#include "whisper/modeling_whisper.hpp"
#include <iostream>
#include <stdexcept>
#include <cstring>
#include <cmath>
#include <complex>
#include <algorithm>
#include <limits>
#include <vector>
#include <complex>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include "utils/utils.hpp"
#include "utils/debug_utils.hpp"
#include "buffer.hpp"
#include "tensor_2d.hpp"
#include "audio/audio_reader.hpp"
#include "audio/audio_decoder.hpp"
#include <fstream>
#include <iterator>
#include <immintrin.h>  // For AVX intrinsics

// Decoding, downmix and resampling go through AudioReader. Whisper expects
// 16 kHz mono; stereo is averaged (0.5 L + 0.5 R). The samples then pass
// through 16-bit PCM exactly as the previous FFmpeg path did (swresample's
// float -> s16 conversion, then s16 / 32768), so Whisper sees the same input
// it always has.
static std::vector<float> load_whisper_audio(const std::vector<uint8_t>& bytes) {
    constexpr int TARGET_SAMPLE_RATE = 16000;
    AudioReader reader;
    audio_data_t audio;
    if (!reader.load_audio_from_memory(bytes.data(), bytes.size(), audio, TARGET_SAMPLE_RATE, MonoDownmixMode::MEAN)) {
        std::string reason;
        audio::probe_audio_file(bytes.data(), bytes.size(), reason);
        throw Whisper::undecodable_audio("the audio file could not be decoded: " +
                                         (reason.empty() ? std::string("unknown reason") : reason));
    }
    for (float& s : audio.samples) {
        const long q = std::lrint(s * 32768.0f);
        s = static_cast<float>(std::clamp(q, -32768L, 32767L)) / 32768.0f;
    }
    return std::move(audio.samples);
}

std::vector<float> Whisper::_load_audio(std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw undecodable_audio("could not open the audio file " + filename);
    }
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return load_whisper_audio(bytes);
}

std::vector<float> Whisper::_load_audio(std::vector<uint8_t>& audio_data) {
    return load_whisper_audio(audio_data);
}

static float hann_window[400] = {
    0.0000e+00, 6.1691e-05, 2.4673e-04, 5.5507e-04, 9.8664e-04, 1.5413e-03,
    2.2190e-03, 3.0195e-03, 3.9426e-03, 4.9882e-03, 6.1558e-03, 7.4453e-03,
    8.8564e-03, 1.0389e-02, 1.2042e-02, 1.3815e-02, 1.5708e-02, 1.7721e-02,
    1.9853e-02, 2.2103e-02, 2.4472e-02, 2.6957e-02, 2.9560e-02, 3.2278e-02,
    3.5112e-02, 3.8060e-02, 4.1123e-02, 4.4298e-02, 4.7586e-02, 5.0986e-02,
    5.4497e-02, 5.8117e-02, 6.1847e-02, 6.5684e-02, 6.9629e-02, 7.3680e-02,
    7.7836e-02, 8.2096e-02, 8.6460e-02, 9.0925e-02, 9.5491e-02, 1.0016e-01,
    1.0492e-01, 1.0978e-01, 1.1474e-01, 1.1980e-01, 1.2494e-01, 1.3018e-01,
    1.3552e-01, 1.4094e-01, 1.4645e-01, 1.5204e-01, 1.5773e-01, 1.6349e-01,
    1.6934e-01, 1.7528e-01, 1.8129e-01, 1.8738e-01, 1.9355e-01, 1.9979e-01,
    2.0611e-01, 2.1250e-01, 2.1896e-01, 2.2549e-01, 2.3209e-01, 2.3875e-01,
    2.4548e-01, 2.5227e-01, 2.5912e-01, 2.6604e-01, 2.7300e-01, 2.8003e-01,
    2.8711e-01, 2.9424e-01, 3.0143e-01, 3.0866e-01, 3.1594e-01, 3.2326e-01,
    3.3063e-01, 3.3804e-01, 3.4549e-01, 3.5298e-01, 3.6050e-01, 3.6806e-01,
    3.7566e-01, 3.8328e-01, 3.9093e-01, 3.9861e-01, 4.0631e-01, 4.1404e-01,
    4.2178e-01, 4.2955e-01, 4.3733e-01, 4.4513e-01, 4.5295e-01, 4.6077e-01,
    4.6860e-01, 4.7645e-01, 4.8429e-01, 4.9215e-01, 5.0000e-01, 5.0785e-01,
    5.1571e-01, 5.2355e-01, 5.3140e-01, 5.3923e-01, 5.4705e-01, 5.5487e-01,
    5.6267e-01, 5.7045e-01, 5.7822e-01, 5.8596e-01, 5.9369e-01, 6.0139e-01,
    6.0907e-01, 6.1672e-01, 6.2435e-01, 6.3194e-01, 6.3950e-01, 6.4702e-01,
    6.5451e-01, 6.6196e-01, 6.6937e-01, 6.7674e-01, 6.8406e-01, 6.9134e-01,
    6.9857e-01, 7.0576e-01, 7.1289e-01, 7.1997e-01, 7.2700e-01, 7.3396e-01,
    7.4088e-01, 7.4773e-01, 7.5452e-01, 7.6125e-01, 7.6791e-01, 7.7451e-01,
    7.8104e-01, 7.8750e-01, 7.9389e-01, 8.0021e-01, 8.0645e-01, 8.1262e-01,
    8.1871e-01, 8.2472e-01, 8.3066e-01, 8.3651e-01, 8.4227e-01, 8.4796e-01,
    8.5355e-01, 8.5906e-01, 8.6448e-01, 8.6982e-01, 8.7506e-01, 8.8020e-01,
    8.8526e-01, 8.9022e-01, 8.9508e-01, 8.9984e-01, 9.0451e-01, 9.0907e-01,
    9.1354e-01, 9.1790e-01, 9.2216e-01, 9.2632e-01, 9.3037e-01, 9.3432e-01,
    9.3815e-01, 9.4188e-01, 9.4550e-01, 9.4901e-01, 9.5241e-01, 9.5570e-01,
    9.5888e-01, 9.6194e-01, 9.6489e-01, 9.6772e-01, 9.7044e-01, 9.7304e-01,
    9.7553e-01, 9.7790e-01, 9.8015e-01, 9.8228e-01, 9.8429e-01, 9.8618e-01,
    9.8796e-01, 9.8961e-01, 9.9114e-01, 9.9255e-01, 9.9384e-01, 9.9501e-01,
    9.9606e-01, 9.9698e-01, 9.9778e-01, 9.9846e-01, 9.9901e-01, 9.9944e-01,
    9.9975e-01, 9.9994e-01, 1.0000e+00, 9.9994e-01, 9.9975e-01, 9.9944e-01,
    9.9901e-01, 9.9846e-01, 9.9778e-01, 9.9698e-01, 9.9606e-01, 9.9501e-01,
    9.9384e-01, 9.9255e-01, 9.9114e-01, 9.8961e-01, 9.8796e-01, 9.8618e-01,
    9.8429e-01, 9.8228e-01, 9.8015e-01, 9.7790e-01, 9.7553e-01, 9.7304e-01,
    9.7044e-01, 9.6772e-01, 9.6489e-01, 9.6194e-01, 9.5888e-01, 9.5570e-01,
    9.5241e-01, 9.4901e-01, 9.4550e-01, 9.4188e-01, 9.3815e-01, 9.3432e-01,
    9.3037e-01, 9.2632e-01, 9.2216e-01, 9.1790e-01, 9.1354e-01, 9.0907e-01,
    9.0451e-01, 8.9984e-01, 8.9508e-01, 8.9022e-01, 8.8526e-01, 8.8020e-01,
    8.7506e-01, 8.6982e-01, 8.6448e-01, 8.5906e-01, 8.5355e-01, 8.4796e-01,
    8.4227e-01, 8.3651e-01, 8.3066e-01, 8.2472e-01, 8.1871e-01, 8.1262e-01,
    8.0645e-01, 8.0021e-01, 7.9389e-01, 7.8750e-01, 7.8104e-01, 7.7451e-01,
    7.6791e-01, 7.6125e-01, 7.5452e-01, 7.4773e-01, 7.4088e-01, 7.3396e-01,
    7.2700e-01, 7.1997e-01, 7.1289e-01, 7.0576e-01, 6.9857e-01, 6.9134e-01,
    6.8406e-01, 6.7674e-01, 6.6937e-01, 6.6196e-01, 6.5451e-01, 6.4702e-01,
    6.3950e-01, 6.3194e-01, 6.2434e-01, 6.1672e-01, 6.0907e-01, 6.0139e-01,
    5.9369e-01, 5.8596e-01, 5.7822e-01, 5.7045e-01, 5.6267e-01, 5.5487e-01,
    5.4705e-01, 5.3923e-01, 5.3140e-01, 5.2355e-01, 5.1571e-01, 5.0785e-01,
    5.0000e-01, 4.9215e-01, 4.8429e-01, 4.7645e-01, 4.6860e-01, 4.6077e-01,
    4.5295e-01, 4.4513e-01, 4.3733e-01, 4.2955e-01, 4.2178e-01, 4.1404e-01,
    4.0631e-01, 3.9861e-01, 3.9093e-01, 3.8328e-01, 3.7565e-01, 3.6806e-01,
    3.6050e-01, 3.5298e-01, 3.4549e-01, 3.3804e-01, 3.3063e-01, 3.2326e-01,
    3.1594e-01, 3.0866e-01, 3.0143e-01, 2.9424e-01, 2.8711e-01, 2.8003e-01,
    2.7300e-01, 2.6604e-01, 2.5912e-01, 2.5227e-01, 2.4548e-01, 2.3875e-01,
    2.3209e-01, 2.2549e-01, 2.1896e-01, 2.1250e-01, 2.0611e-01, 1.9979e-01,
    1.9355e-01, 1.8738e-01, 1.8129e-01, 1.7528e-01, 1.6934e-01, 1.6349e-01,
    1.5773e-01, 1.5204e-01, 1.4645e-01, 1.4094e-01, 1.3552e-01, 1.3018e-01,
    1.2494e-01, 1.1980e-01, 1.1474e-01, 1.0978e-01, 1.0492e-01, 1.0016e-01,
    9.5491e-02, 9.0925e-02, 8.6460e-02, 8.2096e-02, 7.7836e-02, 7.3680e-02,
    6.9629e-02, 6.5684e-02, 6.1847e-02, 5.8117e-02, 5.4497e-02, 5.0986e-02,
    4.7586e-02, 4.4298e-02, 4.1123e-02, 3.8060e-02, 3.5112e-02, 3.2278e-02,
    2.9560e-02, 2.6957e-02, 2.4472e-02, 2.2103e-02, 1.9853e-02, 1.7721e-02,
    1.5708e-02, 1.3815e-02, 1.2042e-02, 1.0389e-02, 8.8564e-03, 7.4453e-03,
    6.1558e-03, 4.9882e-03, 3.9426e-03, 3.0195e-03, 2.2190e-03, 1.5413e-03,
    9.8664e-04, 5.5507e-04, 2.4673e-04, 6.1691e-05
};


// Simple and reliable FFT for N=400


void Whisper::_preprocess_audio(buffer<bf16>& mel_features, std::vector<float>& audio) {
    const int SAMPLE_RATE = 16000;
    const int N_FFT = 400;
    const int HOP_LENGTH = 160;
    const int CHUNK_LENGTH = 30;
    const int n_mels = (int)this->mel_filters.start.size();
    const int N_SAMPLES = SAMPLE_RATE * CHUNK_LENGTH; // 480000

    // --- Pad/trim ---
    std::vector<float> x = audio;
    
    if ((int)x.size() > N_SAMPLES){
        x.resize(N_SAMPLES);
    }
    else if ((int)x.size() < N_SAMPLES){
        x.resize(N_SAMPLES, 0.0f);
    }
    
    // --- Reflection padding for proper STFT alignment ---
    // Pad so that t-th frame is centered at time t * hop_length
    int pad = N_FFT / 2;  // 200 samples
    
    std::vector<float> padded;
    padded.reserve(pad + x.size() + pad);
    
    // Left reflection padding: take x[0:pad] and reverse
    // This corresponds to x[0], x[1], ..., x[pad-1] in reverse order
    for (int i = pad - 1; i >= 0; --i) {
        padded.push_back(x[i]);
    }
    
    // Original signal
    padded.insert(padded.end(), x.begin(), x.end());
    
    // Right reflection padding: take x[size-pad:size] and reverse
    // This corresponds to x[size - 2], x[size-pad - 3], ..., x[size- pad] in reverse order

    for (int i = 0; i < pad - 1; i++) {
        padded.push_back(x[x.size() - 2 - i]);
    }


    // --- Correct number of frames ---
    // Standard STFT frame calculation: (padded_length - window_size) / hop_length + 1
    int n_frames = (static_cast<int>(padded.size()) - N_FFT) / HOP_LENGTH + 1; // = 3000
    int n_bins = N_FFT / 2 + 1;

    buffer<float> spec_buffer(n_bins * n_frames);
    tensor_2d<float> spec_tensor(spec_buffer, n_frames);
    std::vector<float> fft_buffer(N_FFT);

    for (int f = 0; f < n_frames; ++f) {
        // Frame f starts at position f * HOP_LENGTH in the padded signal
        // This ensures proper alignment with the reference implementation
        int start = f * HOP_LENGTH;
        
        // Bounds checking to prevent crashes
        if (start + N_FFT > static_cast<int>(padded.size())) {
            std::cerr << "Error: FFT frame " << f << " would exceed padded array bounds" << std::endl;
            std::cerr << "start: " << start << ", N_FFT: " << N_FFT << ", padded size: " << padded.size() << std::endl;
            throw std::runtime_error("FFT frame exceeds padded array bounds");
        }
        
        // AVX-optimized multiplication: process 8 floats at a time
        // N_FFT = 400, which is divisible by 8, so no remainder handling needed
        for (int i = 0; i < N_FFT; i += 8) {
            // Load 8 floats from padded array (starting at start + i)
            __m256 padded_vec = _mm256_loadu_ps(&padded[start + i]);
            
            // Load 8 floats from hann_window array
            __m256 hann_vec = _mm256_loadu_ps(&hann_window[i]);
            
            // Multiply the vectors
            __m256 result_vec = _mm256_mul_ps(padded_vec, hann_vec);
            
            // Store the result back to fft_buffer
            _mm256_storeu_ps(&fft_buffer[i], result_vec);
        }

        auto power = fft_400->compute_power(fft_buffer);
  
        for (int k = 0; k < n_bins; ++k) {
            spec_tensor[k][f] = power[k];
        }
    }

    // the spec_tensor is 201 x 3000
    // use n_mels x 201 to multiply with 201 x 3000 to get n_mels x 3000
    // --- Apply mel filters ---
    buffer<float> mel_spec(n_frames * n_mels);
    tensor_2d<float> mel_spec_tensor(mel_spec, n_frames);

    for (int f = 0; f < n_frames; ++f) {
        const float *mel_val = this->mel_filters.weights.data();
        for (int m = 0; m < n_mels; ++m) {
            float s = 0.0f;
            for (int k = 0; k < this->mel_filters.count[m]; ++k){
                int mel_idx = this->mel_filters.start[m] + k;
                s += spec_tensor[mel_idx][f] * (*mel_val++);
            }
            mel_spec_tensor[m][f] = s;
        }
    }

    // --- Log + normalize ---
    float global_max = -std::numeric_limits<float>::infinity();
    buffer<float> log_spec(n_frames * n_mels);
    tensor_2d<float> log_spec_tensor(log_spec, n_frames);
    for (int f = 0; f < n_frames; ++f) {
        for (int m = 0; m < n_mels; ++m) {
            float v = std::log10(std::max(mel_spec_tensor[m][f], 1e-10f));
            log_spec_tensor[m][f] = v;
            global_max = std::max(global_max, v);
        }
    }
    
    for (int f = 0; f < n_frames; ++f) {
        for (int m = 0; m < n_mels; ++m) {
            float v = std::max(log_spec_tensor[m][f], global_max - 8.0f);
            v = (v + 4.0f) / 4.0f;
            mel_features[m * n_frames + f] = (bf16)v;
        }
    }
}
// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_embedding_gemma2.cpp
/// \brief EmbeddingGemma2: request parsing, image / audio preprocessing as the model's processor does it, and the
///        Matryoshka dimensions
#include "AutoEmbeddingModel/modeling_embedding_gemma2.hpp"
#include "image_process_utils/imageproc.hpp"
#include "base64.hpp"
#include "build_features.hpp"
#include "lodepng/lodepng.h"
#include <webp/decode.h>
#ifndef FLM_NO_AUDIO
#include "audio/audio_reader.hpp"
#include "audio_process_utils/audioproc.hpp"
#include "audio_process_utils/audioprocAVX512.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

namespace {

constexpr int kPatch = 16;
constexpr int kPooling = 3;
constexpr int kMaxPatches = EmbeddingGemma2::kImageSoftTokens * kPooling * kPooling;

[[noreturn]] void bad(const std::string& why) { throw std::invalid_argument("EmbeddingGemma 2: " + why); }

std::string from_base64(const std::string& data, const char* what) {
    try {
        return base64::from_base64(data);
    } catch (const std::exception&) {
        bad(std::string("the ") + what + " is not valid base64");
    }
}

/// RGBA over a white background, as the processor's convert_rgb does (PIL alpha_composite, integer rounding)
void composite_over_white(const uint8_t* rgba, size_t pixels, std::vector<uint8_t>& rgb) {
    rgb.resize(pixels * 3);
    for (size_t i = 0; i < pixels; i++) {
        const uint32_t a = rgba[i * 4 + 3];
        for (int c = 0; c < 3; c++) {
            const uint32_t t = 128 * (rgba[i * 4 + c] * a + 255 * (255 - a)) + (0x80 << 7);
            rgb[i * 3 + c] = static_cast<uint8_t>((((t >> 8) + t) >> 8) >> 7);
        }
    }
}

/// decode to 8-bit RGB (HWC); PNG and WebP keep their alpha for the composite
bool decode_rgb(ImageReader& reader, const std::string& bytes, image_data_t& out) {
    const auto* p = reinterpret_cast<const uint8_t*>(bytes.data());
    const bool png = bytes.size() >= 8 && std::memcmp(p, "\x89PNG\r\n\x1a\n", 8) == 0;
    const bool webp = bytes.size() >= 12 && std::memcmp(p, "RIFF", 4) == 0 && std::memcmp(p + 8, "WEBP", 4) == 0;
    if (!png && !webp) return reader.load_image_bytes(bytes, out);
    std::string why;
    if (!reader.validate_image_bytes(bytes, why)) return false;   // format, integrity and the pixel limit
    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
    if (png) {
        unsigned char* rgba = nullptr;
        unsigned uw = 0, uh = 0;
        if (lodepng_decode32(&rgba, &uw, &uh, p, bytes.size()) != 0 || !rgba) {
            std::free(rgba);
            return false;
        }
        w = static_cast<int>(uw);
        h = static_cast<int>(uh);
        composite_over_white(rgba, static_cast<size_t>(w) * h, rgb);
        std::free(rgba);
    } else {
        uint8_t* rgba = WebPDecodeRGBA(p, bytes.size(), &w, &h);
        if (!rgba) return false;
        composite_over_white(rgba, static_cast<size_t>(w) * h, rgb);
        WebPFree(rgba);
    }
    return reader.from_rgb8(rgb.data(), h, w, out);
}

/// one axis of the processor's resize (torchvision bicubic, antialias, on uint8): per output pixel the first input
/// pixel and kernel weights in fixed point, quantized as torchvision's uint8 path does it
struct ResizeTaps {
    int taps = 0, precision = 0;
    std::vector<int> first, count;
    std::vector<int32_t> weights;   // [out][taps]
};

ResizeTaps bicubic_taps(int in, int out) {
    const double scale = static_cast<double>(in) / out;
    const double support = scale >= 1.0 ? 2.0 * scale : 2.0;
    const double inv_scale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const auto cubic = [](double x) {
        constexpr double a = -0.5;
        x = std::abs(x);
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
        return 0.0;
    };
    ResizeTaps t;
    t.taps = static_cast<int>(std::ceil(2.0 * support)) + 1;
    t.first.resize(out);
    t.count.resize(out);
    std::vector<double> w(static_cast<size_t>(out) * t.taps, 0.0);
    double w_max = 0.0;
    for (int i = 0; i < out; i++) {
        const double center = scale * (i + 0.5);
        const int lo = std::max(static_cast<int>(center - support + 0.5), 0);
        const int n = std::min(static_cast<int>(center + support + 0.5), in) - lo;
        double* row = w.data() + static_cast<size_t>(i) * t.taps;
        double total = 0.0;
        for (int j = 0; j < n; j++) total += row[j] = cubic((j + lo - center + 0.5) * inv_scale);
        for (int j = 0; j < n; j++) w_max = std::max(w_max, row[j] /= total);
        t.first[i] = lo;
        t.count[i] = n;
    }
    // the most fractional bits that keep the largest weight in int16
    while (t.precision < 22 && static_cast<int>(0.5 + w_max * (1 << (t.precision + 1))) < (1 << 15)) t.precision++;
    const double one = static_cast<double>(1 << t.precision);
    t.weights.resize(w.size());
    for (size_t k = 0; k < w.size(); k++)
        t.weights[k] = static_cast<int32_t>(w[k] < 0.0 ? std::ceil(w[k] * one - 0.5) : std::floor(w[k] * one + 0.5));
    return t;
}

uint8_t fixed_to_u8(int32_t sum, int precision) {
    return static_cast<uint8_t>(std::clamp((sum + (1 << (precision - 1))) >> precision, 0, 255));
}

/// planar RGB resize, bit for bit the processor's: the horizontal pass, rounded to uint8, then the vertical pass
std::vector<uint8_t> resize_like_processor(const uint8_t* src, int width, int height, int tw, int th) {
    const ResizeTaps h = bicubic_taps(width, tw), v = bicubic_taps(height, th);
    std::vector<uint8_t> mid(static_cast<size_t>(3) * height * tw), dst(static_cast<size_t>(3) * th * tw);
    const auto horizontal = [&](int r0, int r1) {
        for (int r = r0; r < r1; r++) {
            const uint8_t* in = src + static_cast<size_t>(r) * width;
            uint8_t* out = mid.data() + static_cast<size_t>(r) * tw;
            for (int x = 0; x < tw; x++) {
                const int32_t* w = h.weights.data() + static_cast<size_t>(x) * h.taps;
                const uint8_t* p = in + h.first[x];
                int32_t sum = 0;
                for (int j = 0; j < h.count[x]; j++) sum += w[j] * p[j];
                out[x] = fixed_to_u8(sum, h.precision);
            }
        }
    };
    // the horizontal pass dominates for a large photo (~20 ms single-threaded at 12 MP): split its rows over threads
    const int rows = 3 * height;
    const int64_t work = static_cast<int64_t>(rows) * tw * h.taps;
    const int threads = work < (int64_t(1) << 24) ? 1 :
        static_cast<int>(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u));
    if (threads == 1) {
        horizontal(0, rows);
    } else {
        std::vector<std::thread> pool;
        for (int t = 1; t < threads; t++) pool.emplace_back(horizontal, rows * t / threads, rows * (t + 1) / threads);
        horizontal(0, rows / threads);
        for (std::thread& t : pool) t.join();
    }
    std::vector<int32_t> acc(tw);
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < th; y++) {
            std::fill(acc.begin(), acc.end(), 0);
            const int32_t* w = v.weights.data() + static_cast<size_t>(y) * v.taps;
            for (int j = 0; j < v.count[y]; j++) {
                const uint8_t* in = mid.data() + (static_cast<size_t>(c) * height + v.first[y] + j) * tw;
                for (int x = 0; x < tw; x++) acc[x] += w[j] * in[x];
            }
            uint8_t* out = dst.data() + (static_cast<size_t>(c) * th + y) * tw;
            for (int x = 0; x < tw; x++) out[x] = fixed_to_u8(acc[x], v.precision);
        }
    return dst;
}

/// the processor's aspect-ratio-preserving size: at most kMaxPatches patches, sides multiples of 48
std::pair<int, int> target_size(int width, int height) {
    const double factor = std::sqrt(static_cast<double>(kMaxPatches) * kPatch * kPatch / (static_cast<double>(width) * height));
    const int side = kPooling * kPatch;
    int th = static_cast<int>(std::floor(factor * height / side)) * side;
    int tw = static_cast<int>(std::floor(factor * width / side)) * side;
    const int max_side = (kMaxPatches / (kPooling * kPooling)) * side;
    if (th == 0 && tw == 0) bad("the image is too small or too narrow to resize");
    if (th == 0) {
        th = side;
        tw = std::min(static_cast<int>(std::floor(static_cast<double>(width) / height)) * side, max_side);
    } else if (tw == 0) {
        tw = side;
        th = std::min(static_cast<int>(std::floor(static_cast<double>(height) / width)) * side, max_side);
    }
    if (static_cast<int64_t>(th) * tw > static_cast<int64_t>(kMaxPatches) * kPatch * kPatch)
        bad("the image's aspect ratio is too extreme");
    return {tw, th};
}

#ifndef FLM_NO_AUDIO
#if defined(__GNUC__) || defined(__clang__)
#define EG2_AVX512 __attribute__((target("avx512f,fma")))
#else
#define EG2_AVX512
#endif

/// the filter bank [freq_bins][bins] by filter, and per filter the 16-bin blocks holding a nonzero weight
struct MelBlocks {
    std::vector<float> columns;           // [bins][freq_bins]
    std::vector<std::vector<int>> blocks;  // per filter: the first bin of each nonzero 16-bin block
};

MelBlocks mel_blocks(const std::vector<float>& filters, int freq_bins, int bins) {
    MelBlocks mb;
    mb.columns.resize(static_cast<size_t>(bins) * freq_bins);
    mb.blocks.resize(bins);
    for (int m = 0; m < bins; m++) {
        float* col = mb.columns.data() + static_cast<size_t>(m) * freq_bins;
        for (int b = 0; b < freq_bins; b++) col[b] = filters[static_cast<size_t>(b) * bins + m];
        for (int b = 0; b + 16 <= freq_bins; b += 16)
            if (std::any_of(col + b, col + b + 16, [](float w) { return w != 0.0f; })) mb.blocks[m].push_back(b);
    }
    return mb;
}

/// audioproc's AVX-512 mel projection (FMA over 16-bin blocks, one lane reduction, then the scalar tail) over each
/// filter's nonzero blocks only. The magnitudes are finite and non-negative, so a skipped block would add exact zeros:
/// the result is bit-identical. The dense version gathers every weight and, with the frontend built without OpenMP,
/// takes ~55 ms for a 30 s clip.
EG2_AVX512 void mel_project_avx512(const float* magnitude, const MelBlocks& mb, float* out, int frames, int freq_bins,
                                   int bins) {
    const int tail = freq_bins / 16 * 16;
    for (int f = 0; f < frames; f++) {
        const float* spec = magnitude + static_cast<size_t>(f) * freq_bins;
        float* dst = out + static_cast<size_t>(f) * bins;
        for (int m = 0; m < bins; m++) {
            const float* col = mb.columns.data() + static_cast<size_t>(m) * freq_bins;
            __m512 sum = _mm512_setzero_ps();
            for (int b : mb.blocks[m]) sum = _mm512_fmadd_ps(_mm512_loadu_ps(spec + b), _mm512_loadu_ps(col + b), sum);
            float s = _mm512_reduce_add_ps(sum);
            for (int b = tail; b < freq_bins; b++) s += spec[b] * col[b];
            dst[m] = s;
        }
    }
}
#endif

}  // namespace

std::string EmbeddingGemma2::task_prefix(const std::string& task) {
    if (task.empty() || task == "query") return "task: search result | query: ";
    if (task == "none") return "";
    if (task == "document") return "title: none | text: ";
    if (task == "clustering") return "task: clustering | query: ";
    if (task == "classification") return "task: classification | query: ";
    if (task == "code_retrieval") return "task: code retrieval | query: ";
    // the model's own prompts send summarization to sentence similarity
    if (task == "sentence_similarity" || task == "summarization") return "task: sentence similarity | query: ";
    if (task == "question_answering") return "task: question answering | query: ";
    if (task == "fact_checking") return "task: fact checking | query: ";
    throw std::invalid_argument("Unsupported EmbeddingGemma 2 task: " + task);
}

EmbeddingGemma2::EmbeddingGemma2(flm_rt::device* npu_device_inst)
    : AutoEmbeddingModel(npu_device_inst, "embed-gemma2:740m") {}

EmbeddingGemma2::~EmbeddingGemma2() = default;

void EmbeddingGemma2::load_model(std::string model_path, json model_info, bool enable_preemption) {
    this->_shared_load_model(model_path, model_info, enable_preemption, [this](LM_Config& config, npu_xclbin_manager* npu) {
        auto e = std::make_unique<embedding_gemma2_npu>(config, npu);
        engine = e.get();
        return e;
    });
}

std::vector<float> EmbeddingGemma2::run(const Sequence& seq) { return engine->embed_f32(seq.ids, seq.spans); }
std::vector<float> EmbeddingGemma2::encode_images(const eg2_image_payload_t& images) { return engine->encode_images(images); }
std::vector<float> EmbeddingGemma2::encode_audios(const eg2_audio_payload_t& audios) { return engine->encode_audios(audios); }
bool EmbeddingGemma2::has_vision() const { return engine && engine->has_vision(); }
bool EmbeddingGemma2::has_audio() const { return engine && engine->has_audio(); }

void EmbeddingGemma2::add_image(const std::string& url, eg2_image_payload_t& payload) {
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0)
        bad("image_url must be a data URI or base64, not a remote URL");
    const size_t comma = url.rfind("data:", 0) == 0 ? url.find(',') : std::string::npos;
    if (url.rfind("data:", 0) == 0 && comma == std::string::npos) bad("the image data URI has no data");
    const std::string bytes = from_base64(comma == std::string::npos ? url : url.substr(comma + 1), "image");
    image_data_t hwc, chw;
    if (!decode_rgb(image_reader, bytes, hwc)) {
        std::string why = "the image could not be decoded";
        image_reader.validate_image_bytes(bytes, why);
        bad(why);
    }
    const bool reordered = image_reader.reorder_hwc_to_chw(hwc, chw);
    image_reader.recycle(hwc);
    if (!reordered) bad("the image could not be decoded");
    const int width = chw.width, height = chw.height;
    const auto [tw, th] = target_size(width, height);
    std::vector<uint8_t> resized;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(chw.pixels.data());
    if (tw != width || th != height) {
        resized = resize_like_processor(src, width, height, tw, th);
        src = resized.data();
    }
    std::vector<float> scaled(static_cast<size_t>(tw) * th * 3);
    imgproc::rescale_and_normalize_optimized(src, scaled.data(), tw, th, 3, true, 1.0f / 255.0f, false, 0.0f, 1.0f);
    image_reader.recycle(chw);

    // patches [kMaxPatches][16 * 16 * 3] (y, x, channel), zero-padded; positions (x, y), -1 for the padding
    const int ph = th / kPatch, pw = tw / kPatch, n = ph * pw;
    constexpr int per_patch = kPatch * kPatch * 3;
    std::vector<bf16> pixels(static_cast<size_t>(kMaxPatches) * per_patch, bf16(0.0f));
    std::vector<int> grid(static_cast<size_t>(kMaxPatches) * 2, -1);
    for (int py = 0; py < ph; py++)
        for (int px = 0; px < pw; px++) {
            const int patch = py * pw + px;
            grid[patch * 2] = px;
            grid[patch * 2 + 1] = py;
            bf16* dst = pixels.data() + static_cast<size_t>(patch) * per_patch;
            for (int y = 0; y < kPatch; y++)
                for (int x = 0; x < kPatch; x++)
                    for (int c = 0; c < 3; c++)
                        dst[(y * kPatch + x) * 3 + c] =
                            bf16(scaled[(static_cast<size_t>(c) * th + py * kPatch + y) * tw + px * kPatch + x]);
        }
    payload.image_patch__element_per_patch.push_back({kMaxPatches, per_patch});
    payload.valid_patch_size_per_image.push_back(static_cast<uint32_t>(n));
    payload.pixel_values.push_back(std::move(pixels));
    payload.image_grid_pairs_per_image.push_back(std::move(grid));
    payload.num_soft_tokens_per_image.push_back(static_cast<unsigned>(n / (kPooling * kPooling)));
    payload.num_images++;
}

void EmbeddingGemma2::add_audio(const std::string& data, eg2_audio_payload_t& payload) {
#ifdef FLM_NO_AUDIO
    (void)data;
    (void)payload;
    throw std::invalid_argument(flm::kNoAudioMessage);
#else
    const std::string bytes = from_base64(data, "audio");
    AudioReader reader;
    audio_data_t audio;
    if (!reader.load_audio_from_memory(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), audio, kAudioRate,
                                       MonoDownmixMode::MEAN))
        bad("the audio could not be decoded");
    // the feature extractor truncates to 30 s
    const size_t frames = std::min(audio.num_frames, static_cast<size_t>(kMaxAudioSeconds * kAudioRate));

    // log-mel spectrogram: 20 ms Hann frames every 10 ms, semicausal padding, 512-point FFT, 128 bins up to 8 kHz
    constexpr int frame_length = kAudioRate / 50, hop = kAudioRate / 100, fft_length = 512, bins = 128;
    constexpr int freq_bins = fft_length / 2 + 1;
    const int pad_left = frame_length / 2;
    const int padded = static_cast<int>(frames) + pad_left;
    const int num_frames = (padded - (frame_length + 1)) / hop + 1;
    if (num_frames <= 0) bad("the audio is too short");
    std::vector<float> wave(padded, 0.0f);
    std::memcpy(wave.data() + pad_left, audio.samples.data(), frames * sizeof(float));
    const std::vector<float> window = audioproc::window_function_optimized(frame_length, "hann", true);
    const std::vector<float> filters =
        audioproc::mel_filter_bank_optimized(freq_bins, bins, 0.0f, 8000.0f, kAudioRate, false, false);
    std::vector<float> framed(static_cast<size_t>(num_frames) * frame_length);
    audioproc::apply_window_frames_optimized(wave.data(), window.data(), framed.data(), num_frames, frame_length, hop);
    std::vector<float> magnitude(static_cast<size_t>(num_frames) * freq_bins);
    audioproc::rfft_magnitude_batch_optimized(framed.data(), magnitude.data(), num_frames, frame_length, fft_length);
    std::vector<float> mel(static_cast<size_t>(num_frames) * bins), log_mel(mel.size());
    if (audioproc::avx512::has_avx512f()) {
        static const MelBlocks blocks = mel_blocks(filters, freq_bins, bins);
        mel_project_avx512(magnitude.data(), blocks, mel.data(), num_frames, freq_bins, bins);
    } else {
        audioproc::mel_spectrogram_optimized(magnitude.data(), filters.data(), mel.data(), num_frames, freq_bins, bins);
    }
    audioproc::log_mel_floor_optimized(mel.data(), log_mel.data(), mel.size(), 1e-3f);
    std::vector<bf16> features(log_mel.size());
    for (size_t i = 0; i < log_mel.size(); i++) features[i] = bf16(log_mel[i]);

    // two stride-2 convolutions (kernel 3, padding 1)
    int tokens = num_frames;
    for (int i = 0; i < 2; i++) tokens = (tokens + 2 - 3) / 2 + 1;
    payload.mel_spectrograms.push_back(std::move(features));
    payload.mel_spectrogram_frames_per_audio.push_back(num_frames);
    payload.mel_spectrogram_bins_per_audio.push_back(bins);
    payload.num_soft_tokens_per_audio.push_back(std::min(static_cast<unsigned>(tokens), kAudioSoftTokens));
    payload.num_audios++;
#endif
}

EmbeddingGemma2::Sequence EmbeddingGemma2::build_sequence(const json& input, EmbeddingPolicy policy) {
    const json* task_value = input.is_object() && input.contains("task") ? &input.at("task") : nullptr;
    const std::string task = task_value && !task_value->is_null() ? task_value->get<std::string>() : std::string();
    std::string prefix = task_prefix(task);
    if (input.is_object() && input.contains("title") && !input.at("title").is_null()) {
        if (task != "document") throw std::invalid_argument("title requires the document task");
        prefix = "title: " + input.at("title").get<std::string>() + " | text: ";
    }
    Sequence seq;
    seq.ids.push_back(kBos);
    const auto add_text = [&](const std::string& text) {
        if (text.empty()) return;
        for (int id : tokenizer->encode(text)) {
            if (id == kImage || id == kAudio || id == kBoi || id == kEoi || id == kBoa || id == kEoa)
                bad("the text must not contain image or audio tokens; send image_url / input_audio parts");
            seq.ids.push_back(id);
        }
    };

    const bool media = input.is_object() && input.contains("content");
    if (!media) {
        add_text(prefix + (input.is_object() ? input.at("text") : input).get<std::string>());
        if (static_cast<int>(seq.ids.size()) > kMaxTokens - 1) {
            if (policy == EmbeddingPolicy::OpenAI)
                bad("the input exceeds the 8192-token limit including the task prefix and special tokens");
            seq.ids.resize(kMaxTokens - 1);
        }
        seq.ids.push_back(kEos);
        return seq;
    }

    // a task applies to media items only when given; adjacent text is tokenized together, as one string
    if (!task_value || task_value->is_null()) prefix.clear();
    const json& parts = input.at("content");
    if (!parts.is_array() || parts.empty()) bad("content must be a non-empty array of parts");
    eg2_image_payload_t images;
    eg2_audio_payload_t audios;
    struct Slot { bool image; size_t index; size_t pos; };
    std::vector<Slot> slots;
    std::string pending = prefix;
    for (const json& part : parts) {
        if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) bad("each content part needs a type");
        const std::string type = part.at("type").get<std::string>();
        if (type == "text") {
            pending += part.at("text").get<std::string>();
            continue;
        }
        add_text(pending);
        pending.clear();
        if (type == "image_url") {
            if (!has_vision()) bad("this model package has no vision tower");
            const json& image = part.at("image_url");
            add_image((image.is_object() ? image.at("url") : image).get<std::string>(), images);
            seq.ids.push_back(kBoi);
            slots.push_back({true, images.num_images - 1, seq.ids.size()});
            seq.ids.insert(seq.ids.end(), images.num_soft_tokens_per_image.back(), kImage);
            seq.ids.push_back(kEoi);
        } else if (type == "input_audio") {
            if (!has_audio()) bad("this model package has no audio tower");
            add_audio(part.at("input_audio").at("data").get<std::string>(), audios);
            seq.ids.push_back(kBoa);
            slots.push_back({false, audios.num_audios - 1, seq.ids.size()});
            seq.ids.insert(seq.ids.end(), audios.num_soft_tokens_per_audio.back(), kAudio);
            seq.ids.push_back(kEoa);
        } else {
            bad("unsupported content part type '" + type + "' (text, image_url or input_audio)");
        }
        if (static_cast<int>(seq.ids.size()) > kMaxTokens - 1)
            bad("the input exceeds the 8192-token limit including media and special tokens");
    }
    add_text(pending);
    seq.ids.push_back(kEos);
    if (static_cast<int>(seq.ids.size()) > kMaxTokens)
        bad("the input exceeds the 8192-token limit including media and special tokens");

    // the towers, all images then all audio clips, into one buffer the spans point at
    size_t image_rows = 0, audio_rows = 0;
    for (unsigned n : images.num_soft_tokens_per_image) image_rows += n;
    for (unsigned n : audios.num_soft_tokens_per_audio) audio_rows += n;
    seq.media.reserve((image_rows + audio_rows) * kHidden);
    if (images.num_images) seq.media = encode_images(images);
    if (audios.num_audios) {
        std::vector<float> a = encode_audios(audios);
        seq.media.insert(seq.media.end(), a.begin(), a.end());
    }
    if (seq.media.size() != (image_rows + audio_rows) * kHidden)
        throw std::runtime_error("EmbeddingGemma 2: the media towers returned an unexpected size");
    std::vector<size_t> image_at(images.num_images + 1, 0), audio_at(audios.num_audios + 1, image_rows);
    for (unsigned i = 0; i < images.num_images; i++) image_at[i + 1] = image_at[i] + images.num_soft_tokens_per_image[i];
    for (unsigned i = 0; i < audios.num_audios; i++) audio_at[i + 1] = audio_at[i] + audios.num_soft_tokens_per_audio[i];
    for (const Slot& s : slots) {
        const size_t row = s.image ? image_at[s.index] : audio_at[s.index];
        const size_t rows = (s.image ? image_at : audio_at)[s.index + 1] - row;
        if (rows) seq.spans.push_back({static_cast<int>(s.pos), static_cast<int>(rows), seq.media.data() + row * kHidden});
    }
    return seq;
}

EmbeddingResult EmbeddingGemma2::embed(const json& request, std::function<bool()> cancelled, EmbeddingPolicy policy) {
    if (cancelled()) throw EmbeddingCancelled();
    uint32_t dimensions = 0;
    if (request.contains("dimensions") && !request.at("dimensions").is_null()) {
        const auto& value = request.at("dimensions");
        if (!value.is_number_integer() || value.get<int64_t>() <= 0 || value.get<uint64_t>() > UINT32_MAX)
            throw std::invalid_argument("dimensions must be a positive uint32");
        dimensions = value.get<uint32_t>();
    }
    const bool reduce = dimensions && dimensions != kNativeDim;
    if (reduce && (policy != EmbeddingPolicy::OpenAI || (dimensions != 128 && dimensions != 256 && dimensions != 512)))
        throw std::invalid_argument(policy == EmbeddingPolicy::OpenAI ?
            "EmbeddingGemma 2 dimensions must be 128, 256, 512 or 768" :
            "This embedding implementation only supports 768 dimensions");

    const Sequence seq = build_sequence(request.at("input"), policy);
    if (cancelled()) throw EmbeddingCancelled();
    std::vector<float> y = run(seq);
    if (y.size() != kNativeDim) throw std::runtime_error("EmbeddingGemma 2 returned an unexpected output size");
    if (reduce) {
        y.resize(dimensions);
        double sum_squares = 0;
        for (float v : y) sum_squares += static_cast<double>(v) * v;
        if (!(sum_squares > 0) || !std::isfinite(sum_squares))
            throw std::runtime_error("EmbeddingGemma 2 produced an invalid vector for normalization");
        const double norm = std::sqrt(sum_squares);
        for (float& v : y) v = static_cast<float>(v / norm);
    }
    return {std::move(y), seq.ids.size()};
}

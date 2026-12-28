// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file test_embedding_gemma2_request.cpp
/// \brief EmbeddingGemma 2 requests without an NPU: task prefixes, the 8192-token limit, interleaved image and audio
///        parts and their spans, and the processor's image and audio sizes (the counts come from the model's own
///        processor)
#include "AutoEmbeddingModel/modeling_embedding_gemma2.hpp"
#include "base64.hpp"
#include "lodepng/lodepng.h"
#include "oga/oga_image_bytes.hpp"
#include "../phi4_core/test_support.hpp"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>

namespace {
// the stand-in tokenizer: one id per byte (byte + 10), so no text id is special; "<image>" stands for the
// tokenizer meeting the image placeholder
std::vector<std::string> encoded;

class TestEG2 : public EmbeddingGemma2 {
public:
    bool vision = true, audio = true;
    Sequence last;
    eg2_image_payload_t images;
    eg2_audio_payload_t audios;
    int image_calls = 0, audio_calls = 0, runs = 0;

    TestEG2() : EmbeddingGemma2(nullptr) { tokenizer = std::make_unique<Tokenizer>(""); }

protected:
    std::vector<float> run(const Sequence& seq) override {
        runs++;
        last = seq;   // the spans point into media: rebase them onto the copy
        for (size_t i = 0; i < seq.spans.size(); i++) {
            TEST_REQUIRE(seq.spans[i].data >= seq.media.data() &&
                         seq.spans[i].data + size_t(seq.spans[i].rows) * kHidden <= seq.media.data() + seq.media.size());
            last.spans[i].data = last.media.data() + (seq.spans[i].data - seq.media.data());
        }
        std::vector<float> y(kNativeDim, 0.0f);
        y[0] = 3.0f;
        y[1] = 4.0f;
        y[767] = 12.0f;
        return y;
    }
    // row r of image i holds i + 1, row r of clip i holds 100 + i
    std::vector<float> encode_images(const eg2_image_payload_t& p) override {
        image_calls++;
        images = p;
        std::vector<float> rows;
        for (unsigned i = 0; i < p.num_images; i++) rows.insert(rows.end(), size_t(p.num_soft_tokens_per_image[i]) * kHidden, float(i + 1));
        return rows;
    }
    std::vector<float> encode_audios(const eg2_audio_payload_t& p) override {
        audio_calls++;
        audios = p;
        std::vector<float> rows;
        for (unsigned i = 0; i < p.num_audios; i++) rows.insert(rows.end(), size_t(p.num_soft_tokens_per_audio[i]) * kHidden, float(100 + i));
        return rows;
    }
    bool has_vision() const override { return vision; }
    bool has_audio() const override { return audio; }
};

std::string png_uri(unsigned w, unsigned h, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    std::vector<uint8_t> rgba(size_t(w) * h * 4);
    for (size_t i = 0; i < size_t(w) * h; i++) {
        rgba[i * 4] = r;
        rgba[i * 4 + 1] = g;
        rgba[i * 4 + 2] = b;
        rgba[i * 4 + 3] = a;
    }
    unsigned char* png = nullptr;
    size_t size = 0;
    TEST_REQUIRE(lodepng_encode32(&png, &size, rgba.data(), w, h) == 0);
    std::string bytes(reinterpret_cast<char*>(png), size);
    std::free(png);
    return "data:image/png;base64," + base64::to_base64(bytes);
}

/// an opaque PNG with fine detail in every channel, so every tap of the resize counts
std::string pattern_png_uri(unsigned w, unsigned h) {
    std::vector<uint8_t> rgba(size_t(w) * h * 4);
    for (unsigned y = 0; y < h; y++)
        for (unsigned x = 0; x < w; x++) {
            uint8_t* p = rgba.data() + (size_t(y) * w + x) * 4;
            p[0] = uint8_t(x * 7 + y * 3);
            p[1] = uint8_t(x * x + y * 13);
            p[2] = uint8_t((x ^ y) * 5);
            p[3] = 255;
        }
    unsigned char* png = nullptr;
    size_t size = 0;
    TEST_REQUIRE(lodepng_encode32(&png, &size, rgba.data(), w, h) == 0);
    std::string bytes(reinterpret_cast<char*>(png), size);
    std::free(png);
    return "data:image/png;base64," + base64::to_base64(bytes);
}

/// a 16 kHz mono 16-bit WAV of a 440 Hz tone, base64
std::string wav_b64(double seconds) {
    const uint32_t n = uint32_t(seconds * 16000), data = n * 2;
    std::string w = "RIFF";
    const auto u32 = [&](uint32_t v) { w.append(reinterpret_cast<const char*>(&v), 4); };
    const auto u16 = [&](uint16_t v) { w.append(reinterpret_cast<const char*>(&v), 2); };
    u32(36 + data);
    w += "WAVEfmt ";
    u32(16), u16(1), u16(1), u32(16000), u32(32000), u16(2), u16(16);
    w += "data";
    u32(data);
    for (uint32_t i = 0; i < n; i++) u16(uint16_t(int16_t(3276.0 * std::sin(i * 2 * M_PI * 440 / 16000))));
    return base64::to_base64(w);
}

json image_part(const std::string& url) { return {{"type", "image_url"}, {"image_url", {{"url", url}}}}; }
json audio_part(const std::string& data) { return {{"type", "input_audio"}, {"input_audio", {{"data", data}, {"format", "wav"}}}}; }
json text_part(const std::string& text) { return {{"type", "text"}, {"text", text}}; }

size_t count(const std::vector<int>& ids, int id) { return size_t(std::count(ids.begin(), ids.end(), id)); }

void test_text() {
    TestEG2 model;
    const std::pair<const char*, const char*> tasks[] = {
        {"query", "task: search result | query: "},
        {"document", "title: none | text: "},
        {"clustering", "task: clustering | query: "},
        {"classification", "task: classification | query: "},
        {"code_retrieval", "task: code retrieval | query: "},
        {"sentence_similarity", "task: sentence similarity | query: "},
        {"summarization", "task: sentence similarity | query: "},
        {"question_answering", "task: question answering | query: "},
        {"fact_checking", "task: fact checking | query: "},
        {"none", ""},
    };
    for (const auto& [task, prefix] : tasks) {
        encoded.clear();
        const auto r = model.embed({{"input", {{"text", "hi"}, {"task", task}}}});
        TEST_REQUIRE(encoded.size() == 1 && encoded[0] == std::string(prefix) + "hi");
        TEST_REQUIRE(model.last.ids.front() == 2 && model.last.ids.back() == 1 && model.last.spans.empty());
        TEST_REQUIRE(r.prompt_tokens == encoded[0].size() + 2 && r.values.size() == 768);
    }
    encoded.clear();
    model.embed({{"input", "hi"}});
    TEST_REQUIRE(encoded[0] == "task: search result | query: hi");
    model.embed({{"input", {{"text", "hi"}, {"task", "document"}, {"title", "T"}}}});
    TEST_REQUIRE(encoded.back() == "title: T | text: hi");
    RequireThrows<std::invalid_argument>([&] { model.embed({{"input", {{"text", "hi"}, {"title", "T"}}}}); });
    RequireThrows<std::invalid_argument>([&] { model.embed({{"input", {{"text", "hi"}, {"task", "Retrieval"}}}}); });
    RequireContains(RequireThrows<std::invalid_argument>([&] { model.embed({{"input", "<image>"}}); }), "image or audio tokens");

    // Matryoshka dimensions: OpenAI requests only, renormalised
    const auto openai = [&](json req) { return model.embed(req, [] { return false; }, EmbeddingPolicy::OpenAI); };
    for (int dim : {128, 256, 512}) {
        const auto r = openai({{"input", "hi"}, {"dimensions", dim}});
        TEST_REQUIRE(r.values.size() == size_t(dim) && r.values[0] == 0.6f && r.values[1] == 0.8f);
    }
    TEST_REQUIRE(openai({{"input", "hi"}, {"dimensions", 768}}).values[767] == 12.0f);
    RequireThrows<std::invalid_argument>([&] { openai({{"input", "hi"}, {"dimensions", 100}}); });
    RequireThrows<std::invalid_argument>([&] { model.embed({{"input", "hi"}, {"dimensions", 128}}); });

    // 8192 tokens with bos and eos: OpenAI rejects one more before inference, the legacy route truncates
    const json fits = {{"input", {{"text", std::string(8190, 'a')}, {"task", "none"}}}};
    TEST_REQUIRE(openai(fits).prompt_tokens == 8192);
    const json over = {{"input", {{"text", std::string(8191, 'a')}, {"task", "none"}}}};
    const int runs = model.runs;
    RequireThrows<std::invalid_argument>([&] { openai(over); });
    TEST_REQUIRE(model.runs == runs);
    TEST_REQUIRE(model.embed(over).prompt_tokens == 8192 && model.last.ids.back() == 1);
}

void test_media() {
    TestEG2 model;
    // text, an image, text, a clip, text: adjacent text is one string, the media sit between their boundaries
    encoded.clear();
    const json input = {{"content", {text_part("a "), text_part("b"), image_part(png_uri(48, 48, 0, 0, 0, 128)),
                                     text_part("c"), audio_part(wav_b64(1.0)), text_part("d")}}};
    const auto r = model.embed({{"input", input}});
    TEST_REQUIRE((encoded == std::vector<std::string>{"a b", "c", "d"}));   // no prefix without a task
    const auto& ids = model.last.ids;
    TEST_REQUIRE(model.image_calls == 1 && model.audio_calls == 1);
    TEST_REQUIRE(count(ids, 258880) == 256 && count(ids, 258881) == 25);
    // bos, "a b", <|image>, 256 x <|image|>, <image|>, "c", <|audio>, 25 x <|audio|>, <audio|>, "d", eos
    TEST_REQUIRE(ids.size() == 1 + 3 + 258 + 1 + 27 + 1 + 1 && r.prompt_tokens == ids.size());
    TEST_REQUIRE(ids[4] == 255999 && ids[5] == 258880 && ids[261] == 258882 && ids[263] == 256000 && ids[289] == 258883);
    TEST_REQUIRE(model.last.spans.size() == 2);
    TEST_REQUIRE(model.last.spans[0].pos == 5 && model.last.spans[0].rows == 256 && model.last.spans[0].data[0] == 1.0f);
    TEST_REQUIRE(model.last.spans[1].pos == 264 && model.last.spans[1].rows == 25 && model.last.spans[1].data[0] == 100.0f);
    TEST_REQUIRE(model.last.spans[1].data == model.last.media.data() + 256 * 512);

    // the image: 48 x 48 resizes to 768 x 768, 2304 of 2520 patches, (x, y) positions, then padding; RGBA over white
    const auto& im = model.images;
    TEST_REQUIRE(im.num_images == 1 && im.valid_patch_size_per_image[0] == 2304 && im.num_soft_tokens_per_image[0] == 256);
    TEST_REQUIRE(im.pixel_values[0].size() == 2520u * 768 && im.image_patch__element_per_patch[0].first == 2520);
    const auto& grid = im.image_grid_pairs_per_image[0];
    TEST_REQUIRE(grid[0] == 0 && grid[1] == 0 && grid[2] == 1 && grid[3] == 0 && grid[2 * 48] == 0 && grid[2 * 48 + 1] == 1);
    TEST_REQUIRE(grid[2 * 2303] == 47 && grid[2 * 2303 + 1] == 47 && grid[2 * 2304] == -1 && grid.back() == -1);
    TEST_REQUIRE(std::fabs(float(im.pixel_values[0][0]) - 127.0f / 255) < 4e-3f);
    TEST_REQUIRE(float(im.pixel_values[0][2304 * 768]) == 0.0f);
    // the audio: 99 mel frames of 128 bins
    TEST_REQUIRE(model.audios.mel_spectrogram_frames_per_audio[0] == 99 && model.audios.mel_spectrogram_bins_per_audio[0] == 128);
    TEST_REQUIRE(model.audios.mel_spectrograms[0].size() == 99u * 128);

    // more sizes, as the processor counts them: aspect ratio kept, at most 280 soft tokens; 30 s of audio at most
    const std::tuple<unsigned, unsigned, size_t> sizes[] = {{96, 32, 252}, {64, 640, 260}};
    for (const auto& [w, h, soft] : sizes) {
        model.embed({{"input", {{"content", {image_part(png_uri(w, h, 0, 0, 0, 0))}}}}});
        TEST_REQUIRE(count(model.last.ids, 258880) == soft);
        TEST_REQUIRE(float(model.images.pixel_values[0][0]) == 1.0f);   // transparent over white
    }
    // the resize is the processor's bit for bit (torchvision bicubic, antialias, on uint8): the FNV-1a hash of the
    // resized planar RGB, read back from the patches, against torchvision's, enlarged and reduced
    std::map<uint16_t, uint8_t> level;   // bf16(k / 255) -> k
    for (int k = 0; k < 256; k++) {
        const bf16 v(float(k) * (1.0f / 255.0f));
        uint16_t bits;
        std::memcpy(&bits, &v, 2);
        TEST_REQUIRE(level.emplace(bits, uint8_t(k)).second);
    }
    const std::tuple<unsigned, unsigned, uint64_t> resizes[] = {{50, 30, 0x0bd8ddc381eeb530ull},
                                                                {1200, 700, 0x63f864f4bf3e03c6ull}};
    for (const auto& [w, h, hash] : resizes) {
        model.embed({{"input", {{"content", {image_part(pattern_png_uri(w, h))}}}}});
        const auto& pv = model.images.pixel_values[0];
        constexpr unsigned tw = 1008, th = 576, pw = tw / 16;   // both sizes resize to 1008 x 576
        TEST_REQUIRE(model.images.valid_patch_size_per_image[0] == pw * (th / 16));
        uint64_t fnv = 0xcbf29ce484222325ull;
        for (unsigned c = 0; c < 3; c++)
            for (unsigned y = 0; y < th; y++)
                for (unsigned x = 0; x < tw; x++) {
                    uint16_t bits;
                    std::memcpy(&bits, &pv[size_t((y / 16) * pw + x / 16) * 768 + ((y % 16) * 16 + x % 16) * 3 + c], 2);
                    const auto it = level.find(bits);
                    TEST_REQUIRE(it != level.end());
                    fnv = (fnv ^ it->second) * 0x100000001b3ull;
                }
        TEST_REQUIRE(fnv == hash);
    }

    const std::pair<double, size_t> clips[] = {{31.0, 750}, {0.05, 1}};
    for (const auto& [seconds, soft] : clips) {
        model.embed({{"input", {{"content", {audio_part(wav_b64(seconds))}}}}});
        TEST_REQUIRE(count(model.last.ids, 258881) == soft);
    }

    // two images then a clip: every image goes through the tower in one call, then the clips; spans in order
    model.image_calls = model.audio_calls = 0;
    const std::string small = png_uri(48, 48, 9, 9, 9, 255);
    model.embed({{"input", {{"content", {image_part(small), audio_part(wav_b64(1.0)), image_part(small)}}, {"task", "query"}}}});
    TEST_REQUIRE(model.image_calls == 1 && model.audio_calls == 1 && model.images.num_images == 2);
    const auto& s = model.last.spans;
    TEST_REQUIRE(s.size() == 3 && s[0].data[0] == 1.0f && s[1].data[0] == 100.0f && s[2].data[0] == 2.0f);
    TEST_REQUIRE(s[0].pos < s[1].pos && s[1].pos < s[2].pos);
    TEST_REQUIRE(encoded.back() == "task: search result | query: ");   // the prefix goes first when a task is given

    // raw base64 works as well as a data URI; a bare image_url string too
    const std::string b64 = small.substr(small.find(',') + 1);
    model.embed({{"input", {{"content", {{{"type", "image_url"}, {"image_url", b64}}}}}}});
    TEST_REQUIRE(count(model.last.ids, 258880) == 256);
}

void test_media_errors() {
    TestEG2 model;
    const auto fails = [&](const json& content, const char* why) {
        const int runs = model.runs;
        RequireContains(RequireThrows<std::invalid_argument>([&] { model.embed({{"input", {{"content", content}}}}); }), why);
        TEST_REQUIRE(model.runs == runs);
    };
    fails(json::array({image_part("https://example.com/a.png")}), "remote URL");
    fails(json::array({image_part("data:image/png;base64")}), "no data");
    fails(json::array({image_part("data:image/png;base64,%%%")}), "base64");
    fails(json::array({image_part("data:image/png;base64," + base64::to_base64("not an image"))}), "image");
    fails(json::array({audio_part(base64::to_base64("not audio"))}), "audio could not be decoded");
    fails(json::array({{{"type", "video_url"}, {"video_url", {{"url", "x"}}}}}), "unsupported content part");
    fails(json::array(), "non-empty array");
    fails(json::array({text_part("<image>")}), "image or audio tokens");
    fails(json::array({text_part(std::string(8000, 'a')), image_part(png_uri(48, 48, 0, 0, 0, 255))}), "8192-token");
    model.vision = false;
    fails(json::array({image_part(png_uri(48, 48, 0, 0, 0, 255))}), "no vision tower");
    model.audio = false;
    fails(json::array({audio_part(wav_b64(1.0))}), "no audio tower");
    // text parts need no tower
    model.embed({{"input", {{"content", json::array({text_part("text")})}}}});
    TEST_REQUIRE(model.last.ids.size() == 6 && model.last.spans.empty());
}

// ImageReader::webp_to_png, which feeds the OGA image processors (oga_image_bytes.hpp): they read no WebP on Linux
void test_webp_to_png() {
    ImageReader reader;
    // 64x64, one color; the same file as RED_WEBP in openai_api_test/test_images.py
    const std::string webp = base64::from_base64("UklGRiIAAABXRUJQVlA4TBUAAAAvP8APAAcQ9Y/+B4CE8P+9FtH/1A8A");
    image_data_t want, got;
    TEST_REQUIRE(reader.load_image_bytes(webp, want));
    std::string data = webp;
    TEST_REQUIRE(reader.webp_to_png(data));
    TEST_REQUIRE(data.compare(0, 8, "\x89PNG\r\n\x1a\n", 8) == 0);
    TEST_REQUIRE(reader.load_image_bytes(data, got));
    TEST_REQUIRE(got.width == want.width && got.height == want.height);
    TEST_REQUIRE(std::memcmp(got.pixels.data(), want.pixels.data(), size_t(want.width) * want.height * 3) == 0);
    // a PNG, and anything that is not a WebP, passes through unchanged
    const std::string png = data;
    TEST_REQUIRE(reader.webp_to_png(data) && data == png);
    std::string other = "not an image";
    TEST_REQUIRE(reader.webp_to_png(other) && other == "not an image");
    std::string broken = webp.substr(0, 30);
    TEST_REQUIRE(!reader.webp_to_png(broken));

    // OGA wiring: ImageBytesFromBase64 and ImageBytesFromFile convert WebP and refuse bad files with HTTP 400
    const std::string from_b64 = flm::oga::ImageBytesFromBase64(
        "data:image/webp;base64,UklGRiIAAABXRUJQVlA4TBUAAAAvP8APAAcQ9Y/+B4CE8P+9FtH/1A8A");
    TEST_REQUIRE(from_b64.compare(0, 8, "\x89PNG\r\n\x1a\n", 8) == 0);
    {
        bool threw = false;
        try {
            (void)flm::oga::ImageBytesFromBase64(base64::to_base64(broken));
        } catch (const ModelRequestError& e) {
            threw = true;
            TEST_REQUIRE(e.http_code() == 400);
        }
        TEST_REQUIRE(threw);
    }
    const auto tmp = std::filesystem::temp_directory_path() / "flm_test_oga_image_bytes.jpg";
    {
        std::ofstream out(tmp, std::ios::binary);
        out.write(webp.data(), static_cast<std::streamsize>(webp.size()));
    }
    TEST_REQUIRE(flm::oga::ImageBytesFromFile(tmp.string()).compare(0, 8, "\x89PNG\r\n\x1a\n", 8) == 0);
    {
        std::ofstream out(tmp, std::ios::binary);
        const char gif[] = "GIF89a\x01\x00\x01\x00\x00\x00\x00;";
        out.write(gif, sizeof(gif) - 1);
    }
    {
        bool threw = false;
        try {
            (void)flm::oga::ImageBytesFromFile(tmp.string());
        } catch (const ModelRequestError& e) {
            threw = true;
            TEST_REQUIRE(e.http_code() == 400);
        }
        TEST_REQUIRE(threw);
    }
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}
}  // namespace

SafeTensors::~SafeTensors() = default;
Tokenizer::Tokenizer(const std::string&) {}
Tokenizer::~Tokenizer() {}
std::vector<int> Tokenizer::encode(const std::string& text) {
    encoded.push_back(text);
    if (text.find("<image>") != std::string::npos) return {258880};
    std::vector<int> ids;
    for (unsigned char c : text) ids.push_back(int(c) + 10);
    return ids;
}
void AutoEmbeddingModel::_shared_load_model(std::string, json, bool, const EngineFactory&) {
    throw std::logic_error("the request test must not load weights");
}
// the engine itself never runs here: TestEG2 overrides every call the frontend makes
embedding_gemma2_npu::embedding_gemma2_npu(LM_Config, npu_xclbin_manager*) : _impl(nullptr) { std::abort(); }
embedding_gemma2_npu::~embedding_gemma2_npu() {}
void embedding_gemma2_npu::load_weights(Q4NX&) { std::abort(); }
buffer<bf16> embedding_gemma2_npu::embed(std::vector<int>&) { std::abort(); }
std::vector<float> embedding_gemma2_npu::embed_f32(const std::vector<int>&, const std::vector<eg2_embed_span>&,
                                                   std::vector<std::vector<float>>*) { std::abort(); }
std::vector<float> embedding_gemma2_npu::encode_images(const eg2_image_payload_t&) { std::abort(); }
std::vector<float> embedding_gemma2_npu::encode_audios(const eg2_audio_payload_t&) { std::abort(); }
bool embedding_gemma2_npu::has_vision() const { std::abort(); }
bool embedding_gemma2_npu::has_audio() const { std::abort(); }

int main() {
    RunTest(test_text, "text: task prefixes, dimensions and the token limit");
    RunTest(test_media, "interleaved images and audio, spans and processor sizes");
    RunTest(test_media_errors, "media errors before inference");
    RunTest(test_webp_to_png, "a WebP becomes a PNG of the same pixels");
    return FailureCount() == 0 ? 0 : 1;
}

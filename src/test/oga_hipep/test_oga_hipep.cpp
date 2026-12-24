// Copyright (c) 2026 Advanced Micro Devices, Inc.

/// \file test_oga_hipep.cpp
/// \brief Host-only tests of the oga-hipep engine, package discovery and backend checks
/// \note The OGA C API is a fake defined here: it records every call and
///       answers GetLogits with values that describe the generator's own
///       token sequence, so a test can tell which state the logits came from.
#include "AutoModel/batch_backend.hpp"
#include "oga/oga_api.hpp"
#include "oga/oga_engine.hpp"
#include "oga/oga_hipep_backend.hpp"
#include "test_support.hpp"
#include "../../common/oga/oga_runtime_install.hpp"

#include <windows.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

struct OgaResult {
    std::string error;
};
struct OgaConfig {};
struct OgaModel {};
struct OgaGeneratorParams {
    double max_length = 0;
    /// \brief the batch_size search option, when it was set
    std::optional<double> batch_size;
    /// \brief the do_sample search option, when it was set
    std::optional<bool> do_sample;
};
struct OgaGenerator {
    /// \brief the tokens the model state has seen, which the logits describe
    std::vector<std::int32_t> tokens;
    double max_length = 0;
    /// \brief a generator made with batch_size: the tokens each of its rows has seen
    std::vector<std::vector<std::int32_t>> rows;
    /// \brief what OgaGenerator_SetLogits gave it, for the next OgaGenerator_GenerateNextToken
    std::optional<std::vector<float>> set_logits;
    /// \brief the length of the last OgaGenerator_SnapshotState
    std::optional<std::size_t> snapshot;
    /// \brief true after OgaGenerator_RewindTo until new tokens are appended
    bool rewound = false;
    /// \brief OgaGenerator_AppendTokens calls it has taken
    int runs = 0;
    /// \brief token count of the first and latest AppendTokens calls
    std::size_t first_run_len = 0;
    std::size_t last_run_len = 0;
};
struct OgaImages {
    std::size_t count = 0;
};
struct OgaMultiModalProcessor {};
struct OgaTensor {
    OgaElementType type = OgaElementType_float32;
    std::vector<std::int64_t> shape;
    std::vector<std::byte> data;
};
struct OgaNamedTensors {
    std::map<std::string, OgaTensor> tensors;
};
namespace {

constexpr std::uint32_t kVocab = 64;
constexpr int kMergedToken = 20;
constexpr int kSplitTokenOne = 21;
constexpr int kSplitTokenTwo = 22;
constexpr int kImageToken = 40;
constexpr int kVisionStart = 41;
constexpr std::int64_t kPatchValues = 4;

/// \brief what the fake OGA saw and how it answers next
struct FakeOga {
    /// \brief what one OgaGenerator_SetInputs call was given
    struct Inputs {
        std::vector<std::int32_t> ids;
        /// \brief the shape of input_ids: [rows, tokens of a row]
        std::vector<std::int64_t> ids_shape;
        std::vector<std::int64_t> pixel_shape;
        std::vector<std::uint16_t> pixels;
        std::vector<std::int64_t> grids;
        std::vector<std::int64_t> image_tokens;
        /// \brief target_sizes, which a MiniCPM-V prompt has in place of image_grid_thw
        std::vector<std::int32_t> sizes;
    };

    int generators_created = 0;
    int generators_live = 0;
    int results_destroyed = 0;
    int get_logits_calls = 0;
    double last_max_length = 0;
    /// \brief the batch_size and do_sample of the last generator made, when its params set them
    std::optional<double> last_batch_size;
    std::optional<bool> last_do_sample;
    /// \brief the token each row was given by each OgaGenerator_GenerateNextToken call
    std::vector<std::vector<std::int32_t>> generated;
    std::vector<std::vector<std::int32_t>> appends;
    std::optional<std::string> fail_next_append;
    std::vector<Inputs> set_inputs;
    int snapshots = 0;
    std::optional<std::string> fail_next_snapshot;
    /// \brief the length of each OgaGenerator_RewindTo call
    std::vector<std::size_t> rewinds;
    std::optional<std::string> fail_next_rewind;
    bool fail_get_logits_after_rewind = false;
    OgaElementType logits_type = OgaElementType_float32;
    /// \brief a generator's first run gives all-zero logits, as Laguna 2.1's does
    bool zero_first_run_logits = false;
    /// \brief models Laguna 2.1: all-zero logits whenever first run >= 8 and current run >= 8
    bool zero_when_unsplit_at_least_8 = false;
    std::int64_t logits_rows = 0;  ///< 0: rank 2 [1, vocab]; n: rank 3 [1, n, vocab]
    std::int64_t logits_width = kVocab;
    /// \brief custom float32 values for the last row when non-empty
    std::vector<float> custom_fp32_row;
    /// \brief raw 16-bit values for the last row's first entries, for f16/bf16
    std::vector<std::uint16_t> raw_head;
    /// \brief handles destroyed, in the order they happened
    std::vector<std::string> events;
    /// \brief the decoder's providers, which a config starts with from the package
    std::vector<std::string> providers{"CPU"};
    std::vector<std::string> overlays;
    std::string device = "AMDGPU";
    /// \brief each OgaRegisterExecutionProviderLibrary call, as name and path
    std::vector<std::pair<std::string, std::string>> registrations;
    /// \brief each OgaConfigSetProviderOption call
    struct ProviderOption {
        std::string provider;
        std::string key;
        std::string value;
    };
    std::vector<ProviderOption> provider_options;
    /// \brief prompts handed to OgaProcessorProcessImages
    std::vector<std::string> processed_prompts;
    /// \brief image counts handed to OgaLoadImagesFromBuffers
    std::vector<std::size_t> loaded_images;
    /// \brief the input_ids OgaProcessorProcessImages returns
    std::vector<std::int32_t> processor_ids{7, 8, 9};
    std::optional<std::string> fail_registration;
};

FakeOga g_fake;

void RecordEvent(std::string event) { g_fake.events.push_back(std::move(event)); }

/// \brief the logits the fake model gives a sequence: [count, last, sum, 0, ...]
std::vector<float> SequenceLogits(const std::vector<std::int32_t>& tokens) {
    std::vector<float> row(kVocab, 0.0f);
    row[0] = static_cast<float>(tokens.size());
    row[1] = tokens.empty() ? -1.0f : static_cast<float>(tokens.back());
    float sum = 0;
    for (const auto token : tokens) sum += static_cast<float>(token);
    row[2] = sum;
    return row;
}

OgaResult* Error(std::string text) { return new OgaResult{std::move(text)}; }

const char* OGA_API_CALL FakeResultGetError(const OgaResult* result) { return result->error.c_str(); }
void OGA_API_CALL FakeDestroyResult(OgaResult* result) {
    ++g_fake.results_destroyed;
    delete result;
}
void OGA_API_CALL FakeDestroyString(const char*) {}
void OGA_API_CALL FakeRegisterExecutionProviderLibrary(const char* name, const char* path) {
    if (g_fake.fail_registration) throw std::runtime_error(*g_fake.fail_registration);
    g_fake.registrations.emplace_back(name, path);
}
OgaResult* OGA_API_CALL FakeCreateConfig(const char*, OgaConfig** out) {
    *out = new OgaConfig;
    return nullptr;
}
OgaResult* OGA_API_CALL FakeConfigClearProviders(OgaConfig*) {
    g_fake.providers.clear();
    return nullptr;
}
OgaResult* OGA_API_CALL FakeConfigAppendProvider(OgaConfig*, const char* provider) {
    g_fake.providers.emplace_back(provider);
    return nullptr;
}
OgaResult* OGA_API_CALL FakeConfigSetProviderOption(OgaConfig*, const char* provider, const char* key,
                                                    const char* value) {
    g_fake.provider_options.push_back({provider, key, value});
    return nullptr;
}
OgaResult* OGA_API_CALL FakeConfigOverlay(OgaConfig*, const char* json) {
    g_fake.overlays.emplace_back(json);
    return nullptr;
}
void OGA_API_CALL FakeDestroyConfig(OgaConfig* config) { delete config; }
OgaResult* OGA_API_CALL FakeCreateModelFromConfig(const OgaConfig*, OgaModel** out) {
    *out = new OgaModel;
    return nullptr;
}
OgaResult* OGA_API_CALL FakeModelGetDeviceType(const OgaModel*, const char** out) {
    *out = g_fake.device.c_str();
    return nullptr;
}
void OGA_API_CALL FakeDestroyModel(OgaModel* model) {
    RecordEvent("destroy_model");
    delete model;
}
OgaResult* OGA_API_CALL FakeCreateGeneratorParams(const OgaModel*, OgaGeneratorParams** out) {
    *out = new OgaGeneratorParams;
    return nullptr;
}
OgaResult* OGA_API_CALL FakeSetSearchNumber(OgaGeneratorParams* params, const char* name, double value) {
    if (std::string(name) == "batch_size") {
        if (value < 1) return Error("batch_size below 1");
        params->batch_size = value;
        return nullptr;
    }
    if (std::string(name) != "max_length") return Error("unexpected search option");
    params->max_length = value;
    return nullptr;
}
OgaResult* OGA_API_CALL FakeSetSearchBool(OgaGeneratorParams* params, const char* name, bool value) {
    if (std::string(name) != "do_sample") return Error("unexpected search option");
    params->do_sample = value;
    return nullptr;
}
void OGA_API_CALL FakeDestroyGeneratorParams(OgaGeneratorParams* params) { delete params; }
OgaResult* OGA_API_CALL FakeCreateGenerator(const OgaModel*, const OgaGeneratorParams* params,
                                            OgaGenerator** out) {
    ++g_fake.generators_created;
    ++g_fake.generators_live;
    g_fake.last_max_length = params->max_length;
    g_fake.last_batch_size = params->batch_size;
    g_fake.last_do_sample = params->do_sample;
    *out = new OgaGenerator{{}, params->max_length};
    if (params->batch_size) (*out)->rows.resize(static_cast<std::size_t>(*params->batch_size));
    return nullptr;
}
void OGA_API_CALL FakeDestroyGenerator(OgaGenerator* generator) {
    --g_fake.generators_live;
    RecordEvent("destroy_generator");
    delete generator;
}
OgaResult* OGA_API_CALL FakeAppendTokens(OgaGenerator* generator, const std::int32_t* ids, size_t count) {
    if (g_fake.fail_next_append) {
        auto text = *g_fake.fail_next_append;
        g_fake.fail_next_append.reset();
        return Error(text);
    }
    g_fake.appends.emplace_back(ids, ids + count);
    if (!generator->rows.empty()) {
        // a batch: as many tokens for each row, one row after the other
        if (count % generator->rows.size()) return Error("the tokens do not divide over the batch");
        const std::size_t length = count / generator->rows.size();
        for (std::size_t row = 0; row < generator->rows.size(); ++row)
            generator->rows[row].insert(generator->rows[row].end(), ids + row * length, ids + (row + 1) * length);
        return generator->rows.front().size() > static_cast<std::size_t>(generator->max_length)
                   ? Error("past max_length") : nullptr;
    }
    if (generator->runs == 0) generator->first_run_len = count;
    generator->last_run_len = count;
    ++generator->runs;
    generator->tokens.insert(generator->tokens.end(), ids, ids + count);
    generator->rewound = false;
    if (generator->tokens.size() > static_cast<std::size_t>(generator->max_length))
        return Error("past max_length");
    return nullptr;
}
OgaResult* OGA_API_CALL FakeGetLogits(OgaGenerator* generator, OgaTensor** out) {
    ++g_fake.get_logits_calls;
    if (g_fake.fail_get_logits_after_rewind && generator->rewound)
        return Error("live GetLogits called after rewind without appending tokens");
    auto* tensor = new OgaTensor;
    tensor->type = g_fake.logits_type;
    if (!generator->rows.empty()) {
        // a batch: [rows, 1, vocab], each row's logits describing that row's own tokens
        tensor->shape = {static_cast<std::int64_t>(generator->rows.size()), 1, g_fake.logits_width};
        std::vector<float> values;
        for (const auto& row : generator->rows) {
            auto of_row = SequenceLogits(row);
            of_row.resize(static_cast<std::size_t>(g_fake.logits_width), 0.0f);
            values.insert(values.end(), of_row.begin(), of_row.end());
        }
        tensor->data.resize(values.size() * sizeof(float));
        std::memcpy(tensor->data.data(), values.data(), tensor->data.size());
        *out = tensor;
        return nullptr;
    }
    const std::int64_t rows = g_fake.logits_rows ? g_fake.logits_rows : 1;
    tensor->shape = g_fake.logits_rows ? std::vector<std::int64_t>{1, rows, g_fake.logits_width}
                                       : std::vector<std::int64_t>{1, g_fake.logits_width};
    const auto count = static_cast<std::size_t>(rows * g_fake.logits_width);
    const bool force_zero = (g_fake.zero_first_run_logits && generator->runs == 1) ||
                            (g_fake.zero_when_unsplit_at_least_8 && generator->first_run_len >= 8 &&
                             generator->last_run_len >= 8);
    const auto last = force_zero ? std::vector<float>(static_cast<std::size_t>(g_fake.logits_width), 0.0f)
                                 : (!g_fake.custom_fp32_row.empty() ? g_fake.custom_fp32_row
                                                                    : SequenceLogits(generator->tokens));
    if (g_fake.logits_type == OgaElementType_float32) {
        std::vector<float> values(count, 99.0f);
        const std::size_t width = static_cast<std::size_t>(g_fake.logits_width);
        const std::size_t copy_len = std::min(last.size(), width);
        for (std::size_t i = 0; i < copy_len; ++i)
            values[count - width + i] = last[i];
        tensor->data.resize(count * sizeof(float));
        std::memcpy(tensor->data.data(), values.data(), tensor->data.size());
    } else {
        // Earlier rows hold 65504 (0x7bff), so reading the wrong row shows.
        std::vector<std::uint16_t> values(count, 0x7bff);
        std::fill(values.end() - g_fake.logits_width, values.end(), std::uint16_t{0});
        for (std::size_t i = 0; i < g_fake.raw_head.size(); ++i)
            values[count - g_fake.logits_width + i] = g_fake.raw_head[i];
        tensor->data.resize(count * sizeof(std::uint16_t));
        std::memcpy(tensor->data.data(), values.data(), tensor->data.size());
    }
    *out = tensor;
    return nullptr;
}
OgaResult* OGA_API_CALL FakeTensorGetType(OgaTensor* tensor, OgaElementType* out) {
    *out = tensor->type;
    return nullptr;
}
OgaResult* OGA_API_CALL FakeTensorGetShapeRank(OgaTensor* tensor, size_t* out) {
    *out = tensor->shape.size();
    return nullptr;
}
OgaResult* OGA_API_CALL FakeTensorGetShape(OgaTensor* tensor, std::int64_t* dims, size_t count) {
    if (count != tensor->shape.size()) return Error("rank mismatch");
    std::copy(tensor->shape.begin(), tensor->shape.end(), dims);
    return nullptr;
}
OgaResult* OGA_API_CALL FakeTensorGetData(OgaTensor* tensor, void** out) {
    *out = tensor->data.data();
    return nullptr;
}
void OGA_API_CALL FakeDestroyTensor(OgaTensor* tensor) { delete tensor; }

std::size_t ElementSize(OgaElementType type) {
    switch (type) {
    case OgaElementType_int32:
    case OgaElementType_float32: return 4;
    case OgaElementType_int64: return 8;
    case OgaElementType_float16:
    case OgaElementType_bfloat16: return 2;
    default: return 0;
    }
}
OgaResult* OGA_API_CALL FakeCreateTensorFromBuffer(void* data, const std::int64_t* shape, size_t rank,
                                                   OgaElementType type, OgaTensor** out) {
    // The engine has OGA own every tensor it hands over.
    if (data) return Error("the fake allocates every tensor itself");
    if (!ElementSize(type)) return Error("unexpected element type");
    auto* tensor = new OgaTensor;
    tensor->type = type;
    tensor->shape.assign(shape, shape + rank);
    std::size_t count = 1;
    for (std::size_t i = 0; i < rank; ++i) count *= static_cast<std::size_t>(shape[i]);
    tensor->data.resize(count * ElementSize(type));
    *out = tensor;
    return nullptr;
}
OgaResult* OGA_API_CALL FakeCreateNamedTensors(OgaNamedTensors** out) {
    *out = new OgaNamedTensors;
    return nullptr;
}
OgaResult* OGA_API_CALL FakeNamedTensorsSet(OgaNamedTensors* named, const char* name, OgaTensor* tensor) {
    named->tensors[name] = *tensor;
    return nullptr;
}
void OGA_API_CALL FakeDestroyNamedTensors(OgaNamedTensors* named) { delete named; }

template <typename T>
std::vector<T> Values(const OgaTensor& tensor) {
    std::vector<T> values(tensor.data.size() / sizeof(T));
    std::memcpy(values.data(), tensor.data.data(), values.size() * sizeof(T));
    return values;
}
OgaResult* OGA_API_CALL FakeSetInputs(OgaGenerator* generator, const OgaNamedTensors* named) {
    // As in OGA, only a generator's first call can carry images.
    if (!generator->tokens.empty()) return Error("SetInputs on a generator that has run tokens");
    const auto& t = named->tensors;
    for (const char* name : {"input_ids", "pixel_values"})
        if (!t.count(name)) return Error(std::string("no ") + name);
    const OgaTensor& ids = t.at("input_ids");
    const OgaTensor& pixels = t.at("pixel_values");
    // a generator made with batch_size takes that many rows, any other one
    const auto rows = static_cast<std::int64_t>(std::max<std::size_t>(generator->rows.size(), 1));
    if (ids.type != OgaElementType_int32 || ids.shape.size() != 2 || ids.shape[0] != rows)
        return Error("input_ids is not int32 [" + std::to_string(rows) + ", n]");
    FakeOga::Inputs inputs;
    inputs.ids_shape = ids.shape;
    if (t.count("target_sizes")) {
        // a MiniCPM-V prompt: the patches of every image side by side, and one count of image tokens
        if (t.count("image_grid_thw")) return Error("image_grid_thw next to target_sizes");
        if (!t.count("num_image_tokens")) return Error("no num_image_tokens");
        const OgaTensor& sizes = t.at("target_sizes");
        const OgaTensor& counts = t.at("num_image_tokens");
        if (pixels.type != OgaElementType_float16 || pixels.shape.size() != 4 || pixels.shape[0] != 1)
            return Error("pixel_values is not float16 [1, channels, patch, width]");
        if (sizes.type != OgaElementType_int32 || sizes.shape.size() != 2 || sizes.shape[1] != 2)
            return Error("target_sizes is not int32 [images, 2]");
        if (counts.type != OgaElementType_int64 || counts.shape != std::vector<std::int64_t>{1})
            return Error("num_image_tokens is not int64 [1]");
        inputs.sizes = Values<std::int32_t>(sizes);
        inputs.image_tokens = Values<std::int64_t>(counts);
    } else if (!t.count("image_grid_thw") && !t.count("num_image_tokens")) {
        // a text prompt's batch of one image without pixels
        if (pixels.type != OgaElementType_float16 || pixels.shape != std::vector<std::int64_t>{1, 0, 0})
            return Error("pixel_values is not float16 [1, 0, 0]");
    } else {
        for (const char* name : {"image_grid_thw", "num_image_tokens"})
            if (!t.count(name)) return Error(std::string("no ") + name);
        const OgaTensor& grids = t.at("image_grid_thw");
        const OgaTensor& counts = t.at("num_image_tokens");
        if (pixels.type != OgaElementType_float16 || pixels.shape.size() != 2)
            return Error("pixel_values is not float16 [patches, values]");
        if (grids.type != OgaElementType_int64 || grids.shape.size() != 2 || grids.shape[1] != 3)
            return Error("image_grid_thw is not int64 [images, 3]");
        if (counts.type != OgaElementType_int64 || counts.shape.size() != 1 || counts.shape[0] != grids.shape[0])
            return Error("num_image_tokens is not int64 [images]");
        inputs.grids = Values<std::int64_t>(grids);
        inputs.image_tokens = Values<std::int64_t>(counts);
    }
    inputs.ids = Values<std::int32_t>(ids);
    inputs.pixel_shape = pixels.shape;
    inputs.pixels = Values<std::uint16_t>(pixels);
    if (!generator->rows.empty()) {
        const auto length = static_cast<std::size_t>(ids.shape[1]);
        for (std::size_t row = 0; row < generator->rows.size(); ++row)
            generator->rows[row].assign(inputs.ids.begin() + row * length, inputs.ids.begin() + (row + 1) * length);
        g_fake.set_inputs.push_back(std::move(inputs));
        return length > static_cast<std::size_t>(generator->max_length) ? Error("past max_length") : nullptr;
    }
    generator->tokens = inputs.ids;
    generator->rewound = false;
    g_fake.set_inputs.push_back(std::move(inputs));
    if (generator->tokens.size() > static_cast<std::size_t>(generator->max_length))
        return Error("past max_length");
    return nullptr;
}
/// \note As OGA: the tensor replaces the logits the next token is chosen from, and must have their shape.
OgaResult* OGA_API_CALL FakeSetLogits(OgaGenerator* generator, OgaTensor* tensor) {
    const std::vector<std::int64_t> shape{static_cast<std::int64_t>(generator->rows.size()), 1, g_fake.logits_width};
    if (generator->rows.empty() || tensor->type != OgaElementType_float32 || tensor->shape != shape)
        return Error("SetLogits is not given float32 logits of the shape GetLogits returns");
    generator->set_logits = Values<float>(*tensor);
    return nullptr;
}
/// \note As OGA with do_sample off: each row goes on with the largest of its logits, those of
///       OgaGenerator_SetLogits when it was called since the last token.
OgaResult* OGA_API_CALL FakeGenerateNextToken(OgaGenerator* generator) {
    if (generator->rows.empty()) return Error("GenerateNextToken on a generator without batch_size");
    if (generator->rows.front().size() >= static_cast<std::size_t>(generator->max_length))
        return Error("past max_length");
    const auto width = static_cast<std::size_t>(g_fake.logits_width);
    std::vector<std::int32_t> step;
    for (std::size_t row = 0; row < generator->rows.size(); ++row) {
        std::vector<float> logits = generator->set_logits
            ? std::vector<float>(generator->set_logits->begin() + row * width,
                                 generator->set_logits->begin() + (row + 1) * width)
            : SequenceLogits(generator->rows[row]);
        const auto token = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        generator->rows[row].push_back(token);
        step.push_back(token);
    }
    generator->set_logits.reset();
    g_fake.generated.push_back(std::move(step));
    return nullptr;
}
OgaResult* OGA_API_CALL FakeSnapshotState(OgaGenerator* generator) {
    if (g_fake.fail_next_snapshot) {
        auto text = *g_fake.fail_next_snapshot;
        g_fake.fail_next_snapshot.reset();
        return Error(text);
    }
    ++g_fake.snapshots;
    generator->snapshot = generator->tokens.size();
    return nullptr;
}
OgaResult* OGA_API_CALL FakeRewindTo(OgaGenerator* generator, size_t length) {
    g_fake.rewinds.push_back(length);
    if (g_fake.fail_next_rewind) {
        auto text = *g_fake.fail_next_rewind;
        g_fake.fail_next_rewind.reset();
        return Error(text);
    }
    // OGA 0.19 can bring a hybrid model's recurrent state back only from its snapshot.
    if (generator->snapshot != length || length > generator->tokens.size())
        return Error("no snapshot at length " + std::to_string(length));
    generator->tokens.resize(length);
    generator->rewound = true;
    return nullptr;
}

OgaResult* OGA_API_CALL FakeLoadImages(const void**, const size_t*, size_t count, OgaImages** out) {
    g_fake.loaded_images.push_back(count);
    *out = new OgaImages{count};
    return nullptr;
}
void OGA_API_CALL FakeDestroyImages(OgaImages* images) { delete images; }
OgaResult* OGA_API_CALL FakeCreateProcessor(const OgaModel*, OgaMultiModalProcessor** out) {
    *out = new OgaMultiModalProcessor;
    return nullptr;
}
void OGA_API_CALL FakeDestroyProcessor(OgaMultiModalProcessor* processor) { delete processor; }
OgaResult* OGA_API_CALL FakeProcessImages(const OgaMultiModalProcessor*, const char* prompt, const OgaImages*,
                                          OgaNamedTensors** out) {
    g_fake.processed_prompts.emplace_back(prompt);
    auto* named = new OgaNamedTensors;
    OgaTensor ids;
    ids.type = OgaElementType_int32;
    const std::vector<std::int32_t>& tokens = g_fake.processor_ids;
    ids.shape = {1, static_cast<std::int64_t>(tokens.size())};
    ids.data.resize(tokens.size() * sizeof(std::int32_t));
    std::memcpy(ids.data.data(), tokens.data(), ids.data.size());
    named->tensors.emplace("input_ids", std::move(ids));
    OgaTensor pixels;
    pixels.type = OgaElementType_float16;
    pixels.shape = {1, 0, 0};
    named->tensors.emplace("pixel_values", std::move(pixels));
    *out = named;
    return nullptr;
}
OgaResult* OGA_API_CALL FakeNamedTensorsGet(OgaNamedTensors* named, const char* name, OgaTensor** out) {
    const auto it = named->tensors.find(name);
    if (it == named->tensors.end()) return Error(std::string("no ") + name);
    *out = &it->second;
    return nullptr;
}

std::map<std::string, void*> FakeSymbols() {
    return {
        {"OgaResultGetError", reinterpret_cast<void*>(&FakeResultGetError)},
        {"OgaDestroyResult", reinterpret_cast<void*>(&FakeDestroyResult)},
        {"OgaDestroyString", reinterpret_cast<void*>(&FakeDestroyString)},
        {"OgaRegisterExecutionProviderLibrary", reinterpret_cast<void*>(&FakeRegisterExecutionProviderLibrary)},
        {"OgaCreateConfig", reinterpret_cast<void*>(&FakeCreateConfig)},
        {"OgaConfigClearProviders", reinterpret_cast<void*>(&FakeConfigClearProviders)},
        {"OgaConfigAppendProvider", reinterpret_cast<void*>(&FakeConfigAppendProvider)},
        {"OgaConfigSetProviderOption", reinterpret_cast<void*>(&FakeConfigSetProviderOption)},
        {"OgaConfigOverlay", reinterpret_cast<void*>(&FakeConfigOverlay)},
        {"OgaDestroyConfig", reinterpret_cast<void*>(&FakeDestroyConfig)},
        {"OgaCreateModelFromConfig", reinterpret_cast<void*>(&FakeCreateModelFromConfig)},
        {"OgaModelGetDeviceType", reinterpret_cast<void*>(&FakeModelGetDeviceType)},
        {"OgaDestroyModel", reinterpret_cast<void*>(&FakeDestroyModel)},
        {"OgaCreateGeneratorParams", reinterpret_cast<void*>(&FakeCreateGeneratorParams)},
        {"OgaGeneratorParamsSetSearchNumber", reinterpret_cast<void*>(&FakeSetSearchNumber)},
        {"OgaDestroyGeneratorParams", reinterpret_cast<void*>(&FakeDestroyGeneratorParams)},
        {"OgaCreateGenerator", reinterpret_cast<void*>(&FakeCreateGenerator)},
        {"OgaDestroyGenerator", reinterpret_cast<void*>(&FakeDestroyGenerator)},
        {"OgaGenerator_AppendTokens", reinterpret_cast<void*>(&FakeAppendTokens)},
        {"OgaGenerator_GetLogits", reinterpret_cast<void*>(&FakeGetLogits)},
        {"OgaTensorGetType", reinterpret_cast<void*>(&FakeTensorGetType)},
        {"OgaTensorGetShapeRank", reinterpret_cast<void*>(&FakeTensorGetShapeRank)},
        {"OgaTensorGetShape", reinterpret_cast<void*>(&FakeTensorGetShape)},
        {"OgaTensorGetData", reinterpret_cast<void*>(&FakeTensorGetData)},
        {"OgaDestroyTensor", reinterpret_cast<void*>(&FakeDestroyTensor)},
        {"OgaCreateTensorFromBuffer", reinterpret_cast<void*>(&FakeCreateTensorFromBuffer)},
        {"OgaCreateNamedTensors", reinterpret_cast<void*>(&FakeCreateNamedTensors)},
        {"OgaNamedTensorsSet", reinterpret_cast<void*>(&FakeNamedTensorsSet)},
        {"OgaDestroyNamedTensors", reinterpret_cast<void*>(&FakeDestroyNamedTensors)},
        {"OgaGenerator_SetInputs", reinterpret_cast<void*>(&FakeSetInputs)},
        {"OgaGenerator_SnapshotState", reinterpret_cast<void*>(&FakeSnapshotState)},
        {"OgaGenerator_RewindTo", reinterpret_cast<void*>(&FakeRewindTo)},
        {"OgaGeneratorParamsSetSearchBool", reinterpret_cast<void*>(&FakeSetSearchBool)},
        {"OgaGenerator_GenerateNextToken", reinterpret_cast<void*>(&FakeGenerateNextToken)},
        {"OgaGenerator_SetLogits", reinterpret_cast<void*>(&FakeSetLogits)},
        {"OgaLoadImagesFromBuffers", reinterpret_cast<void*>(&FakeLoadImages)},
        {"OgaDestroyImages", reinterpret_cast<void*>(&FakeDestroyImages)},
        {"OgaCreateMultiModalProcessor", reinterpret_cast<void*>(&FakeCreateProcessor)},
        {"OgaDestroyMultiModalProcessor", reinterpret_cast<void*>(&FakeDestroyProcessor)},
        {"OgaProcessorProcessImages", reinterpret_cast<void*>(&FakeProcessImages)},
        {"OgaNamedTensorsGet", reinterpret_cast<void*>(&FakeNamedTensorsGet)},
    };
}

std::shared_ptr<const flm::oga::OgaApi> FakeApi(std::map<std::string, void*> symbols = FakeSymbols(),
                                                flm::oga::Package package = {}) {
    return flm::oga::OgaApi::ResolveForTest(
        [symbols](std::string_view name) -> void* {
            const auto it = symbols.find(std::string(name));
            return it == symbols.end() ? nullptr : it->second;
        },
        std::move(package));
}

/// \brief the fake API of a package whose DLLs are in `bin`
std::shared_ptr<const flm::oga::OgaApi> FakeApiIn(std::filesystem::path bin) {
    return FakeApi(FakeSymbols(), {"test", std::move(bin), {0, 17, 0, 0}});
}

/// \brief an engine over `api`, with a model that is a fresh fake
std::unique_ptr<flm::oga::OgaEngine> ConstructOn(std::shared_ptr<const flm::oga::OgaApi> api,
                                                 std::uint32_t max_length = 32,
                                                 std::uint32_t context_limit = 64,
                                                 std::optional<flm::oga::OgaVisionConfig> vision = std::nullopt,
                                                 bool batch = false) {
    flm::oga::OgaApi::Owned<OgaModel> model(new OgaModel, {&FakeDestroyModel});
    return std::make_unique<flm::oga::OgaEngine>(std::move(api), std::move(model), "Test", kVocab,
                                                 context_limit, max_length, std::move(vision), false,
                                                 flm::oga::OgaSlotLimits{}, batch);
}

/// \brief a fresh fake and an engine over an OGA of `version`
std::unique_ptr<flm::oga::OgaEngine> MakeEngineOn(flm::oga::FileVersion version,
                                                  std::map<std::string, void*> symbols = FakeSymbols()) {
    g_fake = FakeOga{};
    return ConstructOn(FakeApi(std::move(symbols), {"test", {}, version}));
}

/// \brief 2x2 patches to an image token, 4 values to a patch
flm::oga::OgaVisionConfig VisionConfig() {
    flm::oga::OgaVisionConfig config;
    config.image_token_id = kImageToken;
    config.vision_start_token_id = kVisionStart;
    config.spatial_merge_size = 2;
    config.patch_values = kPatchValues;
    return config;
}

/// \brief a fresh fake and an engine over it that runs images
std::unique_ptr<flm::oga::OgaEngine> MakeVisionEngine(flm::oga::FileVersion version = {0, 17, 0, 0}) {
    g_fake = FakeOga{};
    return ConstructOn(FakeApi(FakeSymbols(), {"test", {}, version}), 64, 128, VisionConfig());
}

/// \brief an image of `h` x `w` patches, every value `fill`
flm::oga::OgaImage Image(std::int64_t h, std::int64_t w, std::uint16_t fill = 0x3c00) {
    flm::oga::OgaImage image;
    image.grid_h = h;
    image.grid_w = w;
    image.pixels.assign(static_cast<std::size_t>(h * w * kPatchValues), fill);
    return image;
}

/// \brief `before`, then the vision start and image tokens of `image`, then `after`
std::vector<int> WithImage(std::vector<int> before, const flm::oga::OgaImage& image,
                           const std::vector<int>& after) {
    before.push_back(kVisionStart);
    before.insert(before.end(), static_cast<std::size_t>(image.grid_h * image.grid_w / 4), kImageToken);
    before.insert(before.end(), after.begin(), after.end());
    return before;
}

std::vector<int> Concat(std::vector<int> first, const std::vector<int>& second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

/// \brief an engine over the fake as `g_fake` is set up now
std::unique_ptr<flm::oga::OgaEngine> Construct(std::uint32_t max_length = 32,
                                               std::uint32_t context_limit = 64) {
    return ConstructOn(FakeApi(), max_length, context_limit);
}

/// \brief a fresh fake and an engine over it
std::unique_ptr<flm::oga::OgaEngine> MakeEngine(std::uint32_t max_length = 32,
                                                std::uint32_t context_limit = 64) {
    g_fake = FakeOga{};
    return Construct(max_length, context_limit);
}

float At(const buffer<bf16>& logits, std::size_t index) { return static_cast<float>(logits[index]); }

/// \brief the state the logits describe: {token count, last token, token sum}
void RequireState(const buffer<bf16>& logits, float count, float last, float sum) {
    TEST_REQUIRE(logits.size() == kVocab);
    TEST_REQUIRE(At(logits, 0) == count);
    TEST_REQUIRE(At(logits, 1) == last);
    TEST_REQUIRE(At(logits, 2) == sum);
}

/// \brief the logits describe a generator that ran exactly `ids`
void RequireRan(const buffer<bf16>& logits, const std::vector<int>& ids) {
    float sum = 0;
    for (const int id : ids) sum += static_cast<float>(id);
    RequireState(logits, static_cast<float>(ids.size()), static_cast<float>(ids.back()),
                 static_cast<float>(bf16(sum)));
}

using Tokens = std::vector<std::int32_t>;

void TestPrefillThenForwardAppendsOnlyTheNewToken() {
    auto engine = MakeEngine();
    std::vector<int> prompt{1, 2, 3};
    RequireState(engine->prefill(prompt), 3, 3, 6);
    RequireState(engine->forward(4), 4, 4, 10);
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(g_fake.appends == (std::vector<Tokens>{{1, 2, 3}, {4}}));
    TEST_REQUIRE(g_fake.last_max_length == 32);
    TEST_REQUIRE(engine->get_current_context_length() == 4);
}

void TestAFirstRunWithoutLogitsRunsAgainWithTheFirstTokenOnItsOwn() {
    auto engine = MakeEngine();
    g_fake.zero_first_run_logits = true;
    std::vector<int> prompt{1, 2, 3};
    RequireRan(engine->prefill(prompt), {1, 2, 3});
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.generators_live == 1);
    TEST_REQUIRE(g_fake.appends == (std::vector<Tokens>{{1, 2, 3}, {1}, {2, 3}}));
    RequireRan(engine->forward(4), {1, 2, 3, 4});
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{4}));

    // every later generator splits its first run without trying the whole prompt first
    engine->clear_context();
    std::vector<int> other{7, 8, 9};
    RequireRan(engine->prefill(other), {7, 8, 9});
    TEST_REQUIRE(g_fake.generators_created == 3);
    TEST_REQUIRE((std::vector<Tokens>(g_fake.appends.end() - 2, g_fake.appends.end()) ==
                  std::vector<Tokens>{{7}, {8, 9}}));
}

void TestRestoreIsBookkeepingAndAContinuationReusesTheGenerator() {
    auto engine = MakeEngine();
    std::vector<int> prompt{1, 2, 3};
    engine->prefill(prompt);
    TEST_REQUIRE(engine->checkpoint() == 3);
    engine->forward(4);
    engine->forward(5);
    const auto appends = g_fake.appends.size();
    TEST_REQUIRE(engine->restore() == 3);
    TEST_REQUIRE(engine->get_current_context_length() == 3);
    TEST_REQUIRE(g_fake.appends.size() == appends);

    std::vector<int> turn{4, 5, 6};
    RequireState(engine->prefill(turn), 6, 6, 21);
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{6}));
}

void TestADivergentPassReplaysEverythingInOneAppend() {
    auto engine = MakeEngine();
    std::vector<int> prompt{1, 2, 3};
    engine->prefill(prompt);
    engine->checkpoint();
    engine->forward(4);
    engine->restore();
    std::vector<int> other{9};
    RequireState(engine->prefill(other), 4, 9, 15);
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.generators_live == 1);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2, 3, 9}));
}

void TestRetokenizedSequenceReplaysUsingTheNewTokenIds() {
    auto engine = MakeEngine();
    std::vector<int> first_encoding{1, 2, 3, kMergedToken};
    engine->prefill(first_encoding);
    engine->clear_context();

    // These ids can decode to equivalent text, but the token sequence changed.
    std::vector<int> retokenized{1, 2, 3, kSplitTokenOne, kSplitTokenTwo, 4};
    RequireState(engine->prefill(retokenized), 6, 4,
                 1 + 2 + 3 + kSplitTokenOne + kSplitTokenTwo + 4);
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.generators_live == 1);
    TEST_REQUIRE(g_fake.appends.back() ==
                 (Tokens{1, 2, 3, kSplitTokenOne, kSplitTokenTwo, 4}));
}

void TestTheSameSequenceAgainReadsTheLiveLogits() {
    auto engine = MakeEngine();
    std::vector<int> prompt{1, 2, 3};
    engine->prefill(prompt);
    engine->clear_context();
    TEST_REQUIRE(engine->get_current_context_length() == 0);
    TEST_REQUIRE(engine->restore() == -1);
    RequireState(engine->prefill(prompt), 3, 3, 6);
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(g_fake.appends.size() == 1);
}

void TestSetContextLengthOnlyMovesTheLogicalEnd() {
    auto engine = MakeEngine();
    std::vector<int> prompt{1, 2, 3, 4};
    engine->prefill(prompt);
    engine->set_context_length(2);
    TEST_REQUIRE(engine->get_current_context_length() == 2);
    TEST_REQUIRE(g_fake.appends.size() == 1);
    RequireContains(RequireThrows<std::runtime_error>([&] { engine->set_context_length(3); }),
                    "cannot rewind past");
    RequireThrows<std::out_of_range>([&] { engine->set_context_length(-1); });
    RequireState(engine->forward(7), 3, 7, 10);
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2, 7}));
}

void TestOverflowThrowsBeforeOgaIsCalled() {
    auto engine = MakeEngine(4);
    std::vector<int> prompt{1, 2, 3};
    engine->prefill(prompt);
    engine->forward(4);
    const auto appends = g_fake.appends.size();
    RequireContains(RequireThrows<std::out_of_range>([&] { engine->forward(5); }),
                    "exceeds configured context capacity");
    TEST_REQUIRE(g_fake.appends.size() == appends);
    TEST_REQUIRE(engine->get_current_context_length() == 4);
}

void TestAnOgaErrorDropsTheGeneratorWithoutPoisoningTheEngine() {
    auto engine = MakeEngine();
    std::vector<int> prompt{1, 2, 3};
    engine->prefill(prompt);
    g_fake.fail_next_append = "device lost";
    const auto text = RequireThrows<flm::oga::OgaError>([&] { engine->forward(4); });
    RequireContains(text, "OgaGenerator_AppendTokens failed: device lost");
    TEST_REQUIRE(g_fake.generators_live == 0);
    TEST_REQUIRE(g_fake.results_destroyed == 1);
    TEST_REQUIRE(engine->get_current_context_length() == 3);
    RequireState(engine->forward(4), 4, 4, 10);
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2, 3, 4}));
}

void TestGrowingPastCapacityDropsTheGenerator() {
    auto engine = MakeEngine(8, 64);
    std::vector<int> prompt{1, 2};
    engine->prefill(prompt);
    engine->update_max_length(4);
    TEST_REQUIRE(g_fake.generators_live == 1);
    engine->update_max_length(16);
    TEST_REQUIRE(g_fake.generators_live == 0);
    RequireState(engine->forward(3), 3, 3, 6);
    TEST_REQUIRE(g_fake.last_max_length == 16);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2, 3}));
    RequireThrows<std::out_of_range>([&] { engine->update_max_length(2); });
    RequireThrows<std::out_of_range>([&] { engine->update_max_length(65); });
    RequireThrows<std::out_of_range>([&] { engine->update_max_length(0); });
}

void TestACheckpointLongerThanANewMaximumIsForgotten() {
    auto engine = MakeEngine(8, 64);
    std::vector<int> prompt{1, 2, 3, 4, 5};
    engine->prefill(prompt);
    engine->checkpoint();
    engine->set_context_length(2);
    engine->update_max_length(4);
    TEST_REQUIRE(engine->restore() == -1);
}

void TestFloat16LogitsComeFromTheLastRow() {
    auto engine = MakeEngine();
    g_fake.logits_type = OgaElementType_float16;
    g_fake.logits_rows = 3;
    // 1.0, -2.0, the smallest subnormal, +infinity
    g_fake.raw_head = {0x3c00, 0xc000, 0x0001, 0x7c00};
    std::vector<int> prompt{1};
    const auto logits = engine->prefill(prompt);
    TEST_REQUIRE(At(logits, 0) == 1.0f);
    TEST_REQUIRE(At(logits, 1) == -2.0f);
    TEST_REQUIRE(At(logits, 2) == static_cast<float>(bf16(5.9604645e-8f)));
    TEST_REQUIRE(At(logits, 3) == std::numeric_limits<float>::infinity());
    TEST_REQUIRE(At(logits, 4) == 0.0f);
}

void TestBfloat16LogitsAreCopiedBitForBit() {
    auto engine = MakeEngine();
    g_fake.logits_type = OgaElementType_bfloat16;
    g_fake.raw_head = {0x3f80, 0x4049, 0xff80};
    std::vector<int> prompt{1};
    const auto logits = engine->prefill(prompt);
    TEST_REQUIRE(biovault::get_raw_bits(logits[0]) == 0x3f80);
    TEST_REQUIRE(biovault::get_raw_bits(logits[1]) == 0x4049);
    TEST_REQUIRE(biovault::get_raw_bits(logits[2]) == 0xff80);
}

void TestLogitsOfAnotherWidthOrTypeAreRejected() {
    auto engine = MakeEngine();
    g_fake.logits_width = kVocab + 1;
    std::vector<int> prompt{1};
    RequireContains(RequireThrows<std::runtime_error>([&] { engine->prefill(prompt); }),
                    "logits have shape [1, 65]");
    TEST_REQUIRE(g_fake.generators_live == 0);
    g_fake.logits_width = kVocab;
    g_fake.logits_type = OgaElementType_int32;
    RequireContains(RequireThrows<std::runtime_error>([&] { engine->prefill(prompt); }),
                    "not float32, float16 or bfloat16");
}

void TestCallsTheEngineDoesNotSupportThrow() {
    auto engine = MakeEngine();
    std::vector<int> prompt{1};
    int payload = 0;
    RequireContains(RequireThrows<std::invalid_argument>([&] { engine->prefill(prompt, &payload); }),
                    "vision payload");
    std::vector<int> empty;
    RequireThrows<std::invalid_argument>([&] { engine->prefill(empty); });
    std::vector<int> outside{static_cast<int>(kVocab)};
    RequireContains(RequireThrows<std::out_of_range>([&] { engine->prefill(outside); }),
                    "outside the vocabulary");
    RequireThrows<std::runtime_error>([&] { engine->get_k_cache(0, 0); });
    RequireThrows<std::runtime_error>([&] { engine->get_v_cache(0, 0); });
    TEST_REQUIRE(g_fake.generators_created == 0);
}

void TestAMissingSymbolNamesIt() {
    auto symbols = FakeSymbols();
    symbols.erase("OgaGenerator_GetLogits");
    RequireContains(RequireThrows<std::runtime_error>([&] { FakeApi(symbols); }),
                    "missing OGA symbol: OgaGenerator_GetLogits");
}

// ---- what one request runs, and what a later one runs again -----------------

void TestChunksAndDecodeStepsEachRunOnlyTheirOwnTokens() {
    auto engine = MakeEngine(64);
    std::vector<int> first{1, 2, 3, 4};
    std::vector<int> second{5, 6, 7};
    std::vector<int> third{8, 9};
    engine->prefill(first);
    engine->prefill(second);
    RequireState(engine->prefill(third), 9, 9, 45);
    engine->forward(10);
    RequireState(engine->forward(11), 11, 11, 66);
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(g_fake.appends == (std::vector<Tokens>{{1, 2, 3, 4}, {5, 6, 7}, {8, 9}, {10}, {11}}));
    TEST_REQUIRE(engine->replayed_tokens() == 0);
}

void TestOga017ReplaysTheHistoryAfterARestore() {
    g_fake = FakeOga{};
    auto engine = ConstructOn(FakeApiIn("C:\\hip-ep\\0.5.2"));
    TEST_REQUIRE(!engine->rewinds());
    std::vector<int> prompt{1, 2, 3};
    engine->prefill(prompt);
    engine->checkpoint();
    engine->forward(4);
    engine->restore();
    std::vector<int> turn{5};
    RequireState(engine->prefill(turn), 4, 5, 11);
    TEST_REQUIRE(g_fake.snapshots == 0);
    TEST_REQUIRE(g_fake.rewinds.empty());
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2, 3, 5}));
    TEST_REQUIRE(engine->replayed_tokens() == 3);
}

void TestOga019RewindsToTheCheckpoint() {
    auto engine = MakeEngineOn({0, 19, 0, 0});
    TEST_REQUIRE(engine->rewinds());
    std::vector<int> prompt{1, 2, 3};
    engine->prefill(prompt);
    TEST_REQUIRE(engine->checkpoint() == 3);
    TEST_REQUIRE(g_fake.snapshots == 1);
    engine->forward(4);
    engine->forward(5);
    engine->restore();
    std::vector<int> turn{6};
    RequireState(engine->prefill(turn), 4, 6, 12);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{3}));
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{6}));
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(engine->replayed_tokens() == 0);

    // the snapshot outlives the rewind, so the same checkpoint can be left again
    engine->forward(7);
    engine->restore();
    std::vector<int> again{8};
    RequireState(engine->prefill(again), 4, 8, 14);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{3, 3}));
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(engine->replayed_tokens() == 0);
}

void TestARewindNeedsTheHistoryToKeepTheCheckpoint() {
    auto engine = MakeEngineOn({0, 19, 0, 0});
    std::vector<int> prompt{1, 2, 3};
    engine->prefill(prompt);
    engine->checkpoint();
    engine->forward(4);
    // a history that leaves the checkpoint's tokens replays
    engine->clear_context();
    std::vector<int> other{1, 9, 3, 4};
    RequireState(engine->prefill(other), 4, 4, 17);
    TEST_REQUIRE(g_fake.rewinds.empty());
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(engine->replayed_tokens() == 0);

    // so does one whose checkpoint could not be snapshotted
    g_fake.fail_next_snapshot = "out of memory";
    TEST_REQUIRE(engine->checkpoint() == 4);
    engine->forward(5);
    engine->restore();
    std::vector<int> turn{6};
    RequireState(engine->prefill(turn), 5, 6, 23);
    TEST_REQUIRE(g_fake.rewinds.empty());
    TEST_REQUIRE(g_fake.generators_created == 3);
    TEST_REQUIRE(engine->replayed_tokens() == 4);
}

void TestARefusedRewindReplaysInstead() {
    auto engine = MakeEngineOn({0, 19, 0, 0});
    std::vector<int> prompt{1, 2, 3};
    engine->prefill(prompt);
    engine->checkpoint();
    engine->forward(4);
    engine->restore();
    g_fake.fail_next_rewind = "state lost";
    std::vector<int> turn{5};
    RequireState(engine->prefill(turn), 4, 5, 11);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{3}));
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.generators_live == 1);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2, 3, 5}));
    TEST_REQUIRE(engine->replayed_tokens() == 3);
}

void TestARefusedRewindEndsTheRewinds() {
    auto engine = MakeEngineOn({0, 19, 0, 0});
    std::vector<int> prompt{1, 2, 3};
    engine->prefill(prompt);
    engine->checkpoint();
    engine->forward(4);
    engine->restore();
    g_fake.fail_next_rewind = "Requested length of rewind is greater than the current length.";
    std::vector<int> turn{5};
    engine->prefill(turn);
    TEST_REQUIRE(!engine->rewinds());

    // later checkpoints take no snapshot, so their turns replay without asking OGA to rewind
    TEST_REQUIRE(engine->checkpoint() == 4);
    engine->forward(6);
    engine->restore();
    std::vector<int> again{7};
    RequireState(engine->prefill(again), 5, 7, 18);
    TEST_REQUIRE(g_fake.snapshots == 1);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{3}));
    TEST_REQUIRE(g_fake.generators_created == 3);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2, 3, 5, 7}));
    TEST_REQUIRE(engine->replayed_tokens() == 7);
}

void TestTheRewindEntryPointsAreOptional() {
    auto symbols = FakeSymbols();
    symbols.erase("OgaGenerator_SnapshotState");
    symbols.erase("OgaGenerator_RewindTo");
    const auto api = FakeApi(symbols, {"test", {}, {0, 19, 0, 0}});
    TEST_REQUIRE(api->functions().generator_snapshot_state == nullptr);
    TEST_REQUIRE(api->functions().generator_rewind_to == nullptr);
    g_fake = FakeOga{};
    auto engine = ConstructOn(api);
    TEST_REQUIRE(!engine->rewinds());
    std::vector<int> prompt{1, 2};
    engine->prefill(prompt);
    engine->checkpoint();
    engine->forward(3);
    engine->restore();
    std::vector<int> turn{4};
    RequireState(engine->prefill(turn), 3, 4, 7);
    TEST_REQUIRE(g_fake.snapshots == 0);
    TEST_REQUIRE(g_fake.generators_created == 2);
}

// ---- several conversations: one generator slot each ---------------------------

/// \brief a fresh fake and an engine over OGA 0.19 that keeps up to `slots` generators
std::unique_ptr<flm::oga::OgaEngine> MakeSlotsEngine(std::size_t slots, std::uint32_t max_length = 32) {
    g_fake = FakeOga{};
    flm::oga::OgaApi::Owned<OgaModel> model(new OgaModel, {&FakeDestroyModel});
    flm::oga::OgaSlotLimits limits;
    limits.count = slots;
    return std::make_unique<flm::oga::OgaEngine>(FakeApi(FakeSymbols(), {"test", {}, {0, 19, 0, 0}}),
                                                 std::move(model), "Test", kVocab, 64, max_length,
                                                 std::nullopt, false, limits);
}

/// \brief what the frontend does for a prompt that does not continue its history:
///        clear the context, then prefill the whole prompt and checkpoint it
buffer<bf16> NewPrompt(flm::oga::OgaEngine& engine, std::vector<int> prompt) {
    engine.clear_context();
    auto logits = engine.prefill(prompt);
    engine.checkpoint();
    return logits;
}

void TestTwoConversationsTakingTurnsEachKeepTheirSlot() {
    auto engine = MakeSlotsEngine(2);
    TEST_REQUIRE(engine->slot_limit() == 2);
    NewPrompt(*engine, {1, 2, 3});
    engine->forward(4);
    NewPrompt(*engine, {7, 8, 9});
    engine->forward(10);
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.generators_live == 2);
    const auto reused = engine->reused_tokens();

    // A2 continues A's generator, which still holds A1 and its reply
    RequireState(NewPrompt(*engine, {1, 2, 3, 4, 5}), 5, 5, 15);
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{5}));
    TEST_REQUIRE(engine->reused_tokens() - reused == 4);
    TEST_REQUIRE(engine->replayed_tokens() == 0);

    // B2 rewinds B's generator to B1's checkpoint
    RequireState(NewPrompt(*engine, {7, 8, 9, 11}), 4, 11, 35);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{3}));
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{11}));
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(engine->reused_tokens() - reused == 7);
}

void TestTheLeastRecentlyUsedSlotIsRebuilt() {
    auto engine = MakeSlotsEngine(2);
    NewPrompt(*engine, {1, 2});   // A
    NewPrompt(*engine, {5, 6});   // B
    NewPrompt(*engine, {1, 2, 3});  // A again: B is now the least recently used
    NewPrompt(*engine, {9});      // C takes B's slot
    TEST_REQUIRE(g_fake.generators_created == 3);
    TEST_REQUIRE(g_fake.generators_live == 2);
    RequireState(NewPrompt(*engine, {1, 2, 3, 4}), 4, 4, 10);
    TEST_REQUIRE(g_fake.generators_created == 3);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{4}));
    // B is gone, so it replays; it takes C's slot, the least recently used
    RequireState(NewPrompt(*engine, {5, 6, 7}), 3, 7, 18);
    TEST_REQUIRE(g_fake.generators_created == 4);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{5, 6, 7}));
    RequireState(NewPrompt(*engine, {1, 2, 3, 4, 8}), 5, 8, 18);
    TEST_REQUIRE(g_fake.generators_created == 4);
}

void TestOneSlotKeepsOneGenerator() {
    auto engine = MakeSlotsEngine(1);
    NewPrompt(*engine, {1, 2, 3});
    NewPrompt(*engine, {7, 8});
    TEST_REQUIRE(g_fake.generators_live == 1);
    RequireState(NewPrompt(*engine, {1, 2, 3, 4}), 4, 4, 10);
    TEST_REQUIRE(g_fake.generators_created == 3);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2, 3, 4}));
}

void TestTheSamePromptAgainRunsNothing() {
    auto engine = MakeSlotsEngine(1);
    NewPrompt(*engine, {1, 2, 3});
    engine->forward(4);
    const auto appends = g_fake.appends.size();
    const auto reused = engine->reused_tokens();
    // the logits saved with the checkpoint, not the live generator's [1, 2, 3, 4]
    RequireState(NewPrompt(*engine, {1, 2, 3}), 3, 3, 6);
    TEST_REQUIRE(g_fake.appends.size() == appends);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{3}));
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(engine->reused_tokens() - reused == 3);
    TEST_REQUIRE(engine->replayed_tokens() == 0);
    // and decoding goes on from the checkpoint
    RequireState(engine->forward(5), 4, 5, 11);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{5}));

    // twice in a row, with nothing decoded in between, still runs nothing
    NewPrompt(*engine, {1, 2, 3});
    const auto again = g_fake.appends.size();
    RequireState(NewPrompt(*engine, {1, 2, 3}), 3, 3, 6);
    TEST_REQUIRE(g_fake.appends.size() == again);
}

void TestAChunkedPromptReachesALongerSlot() {
    auto engine = MakeSlotsEngine(2);
    NewPrompt(*engine, {1, 2, 3, 4, 5, 6});
    engine->forward(7);
    NewPrompt(*engine, {20, 21});
    const auto reused = engine->reused_tokens();
    const auto appends = g_fake.appends.size();

    // the frontend sends A2 in two chunks, the first shorter than A's checkpoint
    engine->clear_context();
    const std::vector<int> a2{1, 2, 3, 4, 5, 6, 8, 9};
    engine->expect_prefill(a2);
    std::vector<int> head(a2.begin(), a2.begin() + 4);
    std::vector<int> tail(a2.begin() + 4, a2.end());
    engine->prefill(head);  // its logits are not used
    TEST_REQUIRE(g_fake.appends.size() == appends);
    TEST_REQUIRE(g_fake.generators_created == 2);
    RequireRan(engine->prefill(tail), a2);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{6}));
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{8, 9}));
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(engine->reused_tokens() - reused == 6);
    TEST_REQUIRE(engine->get_current_context_length() == 8);

    // a prompt that leaves what it said it would send is matched on its own tokens
    engine->clear_context();
    engine->expect_prefill({20, 21, 22, 23});
    std::vector<int> other{1, 2, 3, 4, 5, 6, 8, 9, 10};
    RequireRan(engine->prefill(other), other);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{10}));
}

void TestAChunkedExactRetryRewindsOnceAndReturnsSavedLogits() {
    auto engine = MakeSlotsEngine(2);
    NewPrompt(*engine, {1, 2, 3, 4, 5, 6});
    engine->forward(7);
    const auto reused = engine->reused_tokens();
    const auto appends = g_fake.appends.size();
    const int snapshots = g_fake.snapshots;
    g_fake.fail_get_logits_after_rewind = true;

    // 1. first chunked exact retry (4 + 2) after decode: must rewind once and return snapshot_logits,
    //    never calling live GetLogits on the rewound generator.
    const auto run_chunked_retry = [&](std::size_t split) {
        engine->clear_context();
        const std::vector<int> retry{1, 2, 3, 4, 5, 6};
        engine->expect_prefill(retry);
        std::vector<int> head(retry.begin(), retry.begin() + static_cast<std::ptrdiff_t>(split));
        std::vector<int> tail(retry.begin() + static_cast<std::ptrdiff_t>(split), retry.end());
        engine->prefill(head);
        return engine->prefill(tail);
    };

    const int logits_before_first = g_fake.get_logits_calls;
    RequireState(run_chunked_retry(4), 6, 6, 21);
    TEST_REQUIRE(g_fake.get_logits_calls == logits_before_first);
    TEST_REQUIRE(g_fake.appends.size() == appends);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{6}));
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(engine->reused_tokens() - reused == 6);
    TEST_REQUIRE(engine->replayed_tokens() == 0);
    TEST_REQUIRE(engine->get_current_context_length() == 6);

    // 2. calling checkpoint() on the rewound slot keeps the snapshot without calling live GetLogits or SnapshotState,
    //    and a second immediate chunked retry reuses the same snapshot with zero extra rewind/append/GetLogits.
    TEST_REQUIRE(engine->checkpoint() == 6);
    TEST_REQUIRE(g_fake.snapshots == snapshots);
    TEST_REQUIRE(g_fake.get_logits_calls == logits_before_first);
    RequireState(run_chunked_retry(3), 6, 6, 21);
    TEST_REQUIRE(g_fake.get_logits_calls == logits_before_first);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{6}));
    TEST_REQUIRE(g_fake.appends.size() == appends);
    TEST_REQUIRE(engine->reused_tokens() - reused == 12);

    // 3. decoding advances past the snapshot; a third chunked retry rewinds again and still returns snapshot_logits.
    RequireState(engine->forward(8), 7, 8, 29);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{8}));
    const auto appends_after_decode = g_fake.appends.size();
    const int logits_before_third = g_fake.get_logits_calls;
    RequireState(run_chunked_retry(2), 6, 6, 21);
    TEST_REQUIRE(g_fake.get_logits_calls == logits_before_third);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{6, 6}));
    TEST_REQUIRE(g_fake.appends.size() == appends_after_decode);
    TEST_REQUIRE(engine->reused_tokens() - reused == 18);
    TEST_REQUIRE(engine->replayed_tokens() == 0);
}

void TestMultiSlotInterleavedExactRetryKeepsEachPromptSnapshot() {
    auto engine = MakeSlotsEngine(2);
    NewPrompt(*engine, {1, 2, 3, 4});
    engine->forward(7);
    NewPrompt(*engine, {20, 21, 22});
    engine->forward(9);
    TEST_REQUIRE(g_fake.generators_created == 2);
    const auto appends = g_fake.appends.size();
    const auto reused = engine->reused_tokens();
    g_fake.fail_get_logits_after_rewind = true;
    const int logits_before = g_fake.get_logits_calls;

    // A/B/A: retrying A (chunked 2 + 2) rewinds slot 1 without disturbing slot 2 or calling live GetLogits
    engine->clear_context();
    const std::vector<int> prompt_a{1, 2, 3, 4};
    engine->expect_prefill(prompt_a);
    std::vector<int> a_head{1, 2};
    std::vector<int> a_tail{3, 4};
    engine->prefill(a_head);
    RequireState(engine->prefill(a_tail), 4, 4, 10);
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.appends.size() == appends);
    TEST_REQUIRE(g_fake.get_logits_calls == logits_before);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{4}));
    TEST_REQUIRE(engine->reused_tokens() - reused == 4);

    // Retrying B right after A still hits slot 2's own snapshot
    engine->clear_context();
    std::vector<int> prompt_b{20, 21, 22};
    RequireState(engine->prefill(prompt_b), 3, 22, 63);
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.appends.size() == appends);
    TEST_REQUIRE(g_fake.get_logits_calls == logits_before);
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{4, 3}));
    TEST_REQUIRE(engine->reused_tokens() - reused == 7);
    TEST_REQUIRE(engine->replayed_tokens() == 0);
}

void TestAnOgaErrorDropsOnlyItsSlot() {
    auto engine = MakeSlotsEngine(2);
    NewPrompt(*engine, {1, 2, 3});
    NewPrompt(*engine, {7, 8});
    g_fake.fail_next_append = "device lost";
    RequireThrows<flm::oga::OgaError>([&] { engine->forward(9); });
    TEST_REQUIRE(g_fake.generators_live == 1);
    RequireState(NewPrompt(*engine, {1, 2, 3, 4}), 4, 4, 10);
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{4}));
}

void TestTheSlotCountFitsTheBudget() {
    flm::oga::OgaSlotLimits limits;
    limits.count = 4;
    limits.budget_bytes = 4096ull << 20;
    limits.bytes_per_position = 32 << 10;
    // the 9B package: 1 GiB a slot at 32k, 4 GiB at 128k; the first slot is outside the budget
    TEST_REQUIRE(flm::oga::SlotsWithin(limits, 32768) == 4);
    TEST_REQUIRE(flm::oga::SlotsWithin(limits, 65536) == 3);
    TEST_REQUIRE(flm::oga::SlotsWithin(limits, 131072) == 2);
    TEST_REQUIRE(flm::oga::SlotsWithin(limits, 262144) == 1);
    limits.budget_bytes = 0;
    TEST_REQUIRE(flm::oga::SlotsWithin(limits, 8) == 1);
    limits.bytes_per_position = 0;  // a size the package does not tell
    TEST_REQUIRE(flm::oga::SlotsWithin(limits, 32768) == 4);
    limits.count = 0;
    TEST_REQUIRE(flm::oga::SlotsWithin(limits, 32768) == 1);

    // a larger maximum length lowers the limit, and drops the slots too small for it
    g_fake = FakeOga{};
    flm::oga::OgaApi::Owned<OgaModel> model(new OgaModel, {&FakeDestroyModel});
    flm::oga::OgaSlotLimits engine_limits;
    engine_limits.count = 3;
    engine_limits.budget_bytes = 64;
    engine_limits.bytes_per_position = 1;
    flm::oga::OgaEngine engine(FakeApi(FakeSymbols(), {"test", {}, {0, 19, 0, 0}}), std::move(model),
                               "Test", kVocab, 64, 32, std::nullopt, false, engine_limits);
    TEST_REQUIRE(engine.slot_limit() == 3);
    NewPrompt(engine, {1});
    NewPrompt(engine, {2});
    NewPrompt(engine, {3});
    TEST_REQUIRE(g_fake.generators_live == 3);
    engine.clear_context();
    engine.update_max_length(64);
    TEST_REQUIRE(engine.slot_limit() == 2);
    TEST_REQUIRE(g_fake.generators_live == 0);
    // a smaller one drops the larger slots too: next to others they would overrun the budget
    NewPrompt(engine, {1});
    NewPrompt(engine, {2});
    TEST_REQUIRE(g_fake.generators_live == 2);
    engine.clear_context();
    engine.update_max_length(32);
    TEST_REQUIRE(engine.slot_limit() == 3);
    TEST_REQUIRE(g_fake.generators_live == 0);
    NewPrompt(engine, {1});
    TEST_REQUIRE(g_fake.last_max_length == 32);
}

void TestAnImagePromptRunsInOneSetInputs() {
    auto engine = MakeVisionEngine();
    const auto image = Image(4, 4);
    flm::oga::OgaVisionInput vision{{image}};
    std::vector<int> prompt = WithImage({1}, image, {2});
    RequireRan(engine->prefill(prompt, &vision), prompt);
    // no warm-up pass before it: OGA 0.19 gives the same image features without one
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
    const auto& run = g_fake.set_inputs[0];
    TEST_REQUIRE(run.ids == prompt);
    TEST_REQUIRE(run.pixel_shape == (std::vector<std::int64_t>{16, kPatchValues}));
    TEST_REQUIRE(run.pixels == image.pixels);
    TEST_REQUIRE(run.grids == (std::vector<std::int64_t>{1, 4, 4}));
    TEST_REQUIRE(run.image_tokens == (std::vector<std::int64_t>{4}));
    TEST_REQUIRE(g_fake.appends.empty());
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(g_fake.generators_live == 1);

    // what follows the image continues the same generator
    std::vector<int> more{3, 4};
    RequireRan(engine->prefill(more), Concat(prompt, more));
    RequireRan(engine->forward(5), Concat(prompt, {3, 4, 5}));
    TEST_REQUIRE(g_fake.appends == (std::vector<Tokens>{{3, 4}, {5}}));
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(engine->replayed_tokens() == 0);
}

void TestAnImageRunCanStartAChunk() {
    auto engine = MakeVisionEngine();
    const auto image = Image(2, 2);
    flm::oga::OgaVisionInput vision{{image}};
    std::vector<int> head{1, kVisionStart};
    std::vector<int> rest{kImageToken, 2};
    engine->prefill(head);
    RequireRan(engine->prefill(rest, &vision), Concat(head, rest));
    TEST_REQUIRE(g_fake.set_inputs.back().ids == Concat(head, rest));
    TEST_REQUIRE(engine->replayed_tokens() == 2);
}

void TestANewImageReplaysTheHistoryWithEveryImage() {
    auto engine = MakeVisionEngine();
    const auto first = Image(4, 4, 0x3c00);
    const auto second = Image(2, 4, 0x4000);
    flm::oga::OgaVisionInput one{{first}};
    flm::oga::OgaVisionInput two{{second}};
    std::vector<int> turn1 = WithImage({1}, first, {2});
    engine->prefill(turn1, &one);
    engine->forward(3);
    std::vector<int> turn2 = WithImage({4}, second, {5});
    const auto all = Concat(Concat(turn1, {3}), turn2);
    RequireRan(engine->prefill(turn2, &two), all);
    // the first turn and the replay
    TEST_REQUIRE(g_fake.set_inputs.size() == 2);
    const auto& replay = g_fake.set_inputs.back();
    TEST_REQUIRE(replay.ids == all);
    TEST_REQUIRE(replay.grids == (std::vector<std::int64_t>{1, 4, 4, 1, 2, 4}));
    TEST_REQUIRE(replay.image_tokens == (std::vector<std::int64_t>{4, 2}));
    TEST_REQUIRE(replay.pixel_shape == (std::vector<std::int64_t>{24, kPatchValues}));
    auto pixels = first.pixels;
    pixels.insert(pixels.end(), second.pixels.begin(), second.pixels.end());
    TEST_REQUIRE(replay.pixels == pixels);
    TEST_REQUIRE(g_fake.generators_live == 1);
    TEST_REQUIRE(engine->replayed_tokens() == turn1.size() + 1);
}

void TestARestoredCheckpointBringsBackItsImages() {
    auto engine = MakeVisionEngine();
    const auto image = Image(4, 4);
    flm::oga::OgaVisionInput vision{{image}};
    std::vector<int> prompt = WithImage({1}, image, {2});
    engine->prefill(prompt, &vision);
    engine->checkpoint();
    engine->forward(3);
    engine->forward(4);
    engine->restore();
    std::vector<int> turn{5};
    const auto expected = Concat(prompt, turn);
    RequireRan(engine->prefill(turn), expected);
    TEST_REQUIRE(g_fake.set_inputs.size() == 2);
    TEST_REQUIRE(g_fake.set_inputs.back().ids == expected);
    TEST_REQUIRE(g_fake.set_inputs.back().pixels == image.pixels);
    TEST_REQUIRE(engine->replayed_tokens() == prompt.size());

    // a cleared context leaves no image to give a new generator
    engine->clear_context();
    std::vector<int> text{1, 2};
    RequireRan(engine->prefill(text), text);
    TEST_REQUIRE(g_fake.set_inputs.size() == 2);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2}));
}

void TestOga019DoesNotRewindPastANewImage() {
    auto engine = MakeVisionEngine({0, 19, 0, 0});
    std::vector<int> text{1, 2};
    engine->prefill(text);
    engine->checkpoint();
    TEST_REQUIRE(g_fake.snapshots == 1);
    engine->forward(3);
    engine->restore();
    const auto image = Image(2, 2);
    flm::oga::OgaVisionInput vision{{image}};
    std::vector<int> turn = WithImage({4}, image, {5});
    RequireRan(engine->prefill(turn, &vision), Concat(text, turn));
    TEST_REQUIRE(g_fake.rewinds.empty());
    TEST_REQUIRE(g_fake.set_inputs.back().ids == Concat(text, turn));
    TEST_REQUIRE(engine->replayed_tokens() == 2);
}

void TestAnotherImageOfTheSameSizeRebuildsTheGenerator() {
    auto engine = MakeVisionEngine();
    const auto first = Image(4, 4, 0x3c00);
    const auto second = Image(4, 4, 0x4000);
    flm::oga::OgaVisionInput one{{first}};
    flm::oga::OgaVisionInput two{{second}};
    std::vector<int> prompt = WithImage({1}, first, {2});
    engine->prefill(prompt, &one);
    engine->forward(3);
    // the same tokens, but not the image the generator ran
    engine->clear_context();
    std::vector<int> again = Concat(prompt, {3, 4});
    RequireRan(engine->prefill(again, &two), again);
    TEST_REQUIRE(g_fake.set_inputs.size() == 2);
    TEST_REQUIRE(g_fake.set_inputs.back().pixels == second.pixels);
    TEST_REQUIRE(g_fake.generators_live == 1);
    TEST_REQUIRE(engine->replayed_tokens() == 0);

    // equal pixels in another payload continue it
    engine->clear_context();
    flm::oga::OgaVisionInput copy{{second}};
    std::vector<int> more = Concat(again, {5});
    RequireRan(engine->prefill(more, &copy), more);
    TEST_REQUIRE(g_fake.set_inputs.size() == 2);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{5}));
}

void TestOga019DoesNotRewindToAnotherImageOfTheSameSize() {
    auto engine = MakeVisionEngine({0, 19, 0, 0});
    const auto first = Image(4, 4, 0x3c00);
    const auto second = Image(4, 4, 0x4000);
    flm::oga::OgaVisionInput one{{first}};
    flm::oga::OgaVisionInput two{{second}};
    std::vector<int> prompt = WithImage({1}, first, {2});
    engine->prefill(prompt, &one);
    engine->checkpoint();
    TEST_REQUIRE(g_fake.snapshots == 1);
    engine->forward(3);
    engine->clear_context();
    std::vector<int> turn = Concat(prompt, {4});
    RequireRan(engine->prefill(turn, &two), turn);
    TEST_REQUIRE(g_fake.rewinds.empty());
    TEST_REQUIRE(g_fake.set_inputs.back().ids == turn);
    TEST_REQUIRE(g_fake.set_inputs.back().pixels == second.pixels);
}

void TestImageRunsAndImagesMustAgree() {
    auto engine = MakeVisionEngine();
    const auto image = Image(4, 4);
    flm::oga::OgaVisionInput one{{image}};
    const std::vector<int> prompt = WithImage({1}, image, {2});
    const auto fails = [&](std::vector<int> ids, flm::oga::OgaVisionInput* vision) {
        return RequireThrows<std::invalid_argument>([&] { engine->prefill(ids, vision); });
    };
    RequireContains(fails(prompt, nullptr), "more runs of image tokens than its 0 image(s)");
    RequireContains(fails({1, 2}, &one), "has 0 runs of image tokens for 1 image(s)");
    RequireContains(fails({1, kImageToken, kImageToken, kImageToken, kImageToken, 2}, &one),
                    "image 1 does not follow a vision start token");
    RequireContains(fails(WithImage({1}, Image(2, 4), {2}), &one),
                    "image 1 has 4 image tokens, but its run in the prompt has 2");
    flm::oga::OgaVisionInput odd{{Image(3, 4)}};
    RequireContains(fails(prompt, &odd), "image 1 has an invalid grid");
    flm::oga::OgaVisionInput thin{{image}};
    thin.images[0].pixels.pop_back();
    RequireContains(fails(prompt, &thin), "image 1 has 63 pixel values, not 64");
    TEST_REQUIRE(g_fake.generators_created == 0);
    TEST_REQUIRE(engine->get_current_context_length() == 0);
}

void TestTheImagesOfAPromptHaveNoSharedPatchBudget() {
    g_fake = FakeOga{};
    auto engine = ConstructOn(FakeApi(FakeSymbols(), {"test", {}, {0, 19, 0, 0}}), 4096, 4096, VisionConfig());
    // 4096 patches each, 8192 in one vision pass
    const auto big = Image(64, 64);
    flm::oga::OgaVisionInput one{{big}};
    std::vector<int> turn1 = WithImage({1}, big, {2});
    engine->prefill(turn1, &one);
    // a second image rebuilds the generator with both, each as it came
    std::vector<int> turn2 = WithImage({3}, big, {4});
    engine->prefill(turn2, &one);
    // (the fake's bf16 logits cannot count this many tokens exactly: check the inputs)
    TEST_REQUIRE(engine->get_current_context_length() == static_cast<int>(turn1.size() + turn2.size()));
    TEST_REQUIRE(g_fake.set_inputs.back().ids == Concat(turn1, turn2));
    TEST_REQUIRE(g_fake.set_inputs.back().image_tokens == (std::vector<std::int64_t>{1024, 1024}));
    TEST_REQUIRE(g_fake.set_inputs.back().pixel_shape == (std::vector<std::int64_t>{8192, kPatchValues}));
}

void TestSetContextLengthKeepsWholeImagesOnly() {
    auto engine = MakeVisionEngine();
    const auto image = Image(4, 4);
    flm::oga::OgaVisionInput vision{{image}};
    std::vector<int> prompt = WithImage({1}, image, {2});
    engine->prefill(prompt, &vision);
    RequireContains(RequireThrows<std::invalid_argument>([&] { engine->set_context_length(4); }),
                    "cannot keep part of an image");
    TEST_REQUIRE(engine->get_current_context_length() == static_cast<int>(prompt.size()));
    engine->set_context_length(6);
    engine->set_context_length(2);
    std::vector<int> text{3};
    RequireRan(engine->prefill(text), {1, kVisionStart, 3});
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, kVisionStart, 3}));
}

void TestAPackageWithoutVisionTakesNoImages() {
    auto engine = MakeEngine();
    const auto image = Image(2, 2);
    flm::oga::OgaVisionInput vision{{image}};
    std::vector<int> prompt = WithImage({1}, image, {2});
    RequireContains(RequireThrows<std::invalid_argument>([&] { engine->prefill(prompt, &vision); }),
                    "does not run a vision payload");
    // without a vision model the image token is text like any other
    RequireRan(engine->prefill(prompt), prompt);
    TEST_REQUIRE(g_fake.set_inputs.empty());
}

void TestAnInvalidVisionConfigurationIsRefused() {
    g_fake = FakeOga{};
    auto config = VisionConfig();
    config.image_token_id = static_cast<int>(kVocab);
    RequireContains(RequireThrows<std::invalid_argument>([&] { ConstructOn(FakeApi(), 32, 64, config); }),
                    "vision configuration is invalid");
    config = VisionConfig();
    config.vision_start_token_id = config.image_token_id;
    RequireThrows<std::invalid_argument>([&] { ConstructOn(FakeApi(), 32, 64, config); });
    config = VisionConfig();
    config.spatial_merge_size = 0;
    RequireThrows<std::invalid_argument>([&] { ConstructOn(FakeApi(), 32, 64, config); });
    config = VisionConfig();
    config.patch_values = 0;
    RequireThrows<std::invalid_argument>([&] { ConstructOn(FakeApi(), 32, 64, config); });
}

// ---- the packed layout of a MiniCPM-V package --------------------------------

constexpr std::int64_t kPackedPatch = 2;
constexpr std::int64_t kPackedChannels = 2;
constexpr std::int64_t kPackedPatchValues = kPackedChannels * kPackedPatch * kPackedPatch;

/// \brief 2x2 patches to an image token, patches of 2 channels of 2x2 pixels, and no vision start token
flm::oga::OgaVisionConfig PackedConfig() {
    flm::oga::OgaVisionConfig config;
    config.layout = flm::oga::OgaVisionLayout::kPackedPatches;
    config.image_token_id = kImageToken;
    config.spatial_merge_size = 2;
    config.patch_size = kPackedPatch;
    config.patch_values = kPackedPatchValues;
    return config;
}

/// \note Built for batches, as the backend of a family registered with BackendFeature::kChatBatch builds it.
std::unique_ptr<flm::oga::OgaEngine> MakePackedEngine(flm::oga::FileVersion version = {0, 19, 0, 0}) {
    g_fake = FakeOga{};
    return ConstructOn(FakeApi(FakeSymbols(), {"test", {}, version}), 64, 128, PackedConfig(), /*batch=*/true);
}

/// \brief a view of `h` x `w` patches whose values count up from `first`: patch, then channel, row and column
flm::oga::OgaImage PackedView(std::int64_t h, std::int64_t w, std::uint16_t first) {
    flm::oga::OgaImage view;
    view.grid_h = h;
    view.grid_w = w;
    view.pixels.resize(static_cast<std::size_t>(h * w * kPackedPatchValues));
    std::iota(view.pixels.begin(), view.pixels.end(), first);
    return view;
}

/// \brief the pixel_values of `views`: [1, channels, patch, patches * patch], one patch after the other along the width
std::vector<std::uint16_t> PackedPixelsOf(const std::vector<flm::oga::OgaImage>& views) {
    std::int64_t patches = 0;
    for (const auto& view : views) patches += view.grid_h * view.grid_w;
    const std::int64_t width = patches * kPackedPatch;
    std::vector<std::uint16_t> packed(static_cast<std::size_t>(kPackedChannels * kPackedPatch * width));
    std::int64_t patch = 0;
    for (const auto& view : views)
        for (std::int64_t p = 0; p < view.grid_h * view.grid_w; ++p, ++patch)
            for (std::int64_t c = 0; c < kPackedChannels; ++c)
                for (std::int64_t y = 0; y < kPackedPatch; ++y)
                    for (std::int64_t x = 0; x < kPackedPatch; ++x)
                        packed[static_cast<std::size_t>((c * kPackedPatch + y) * width + patch * kPackedPatch + x)] =
                            view.pixels[static_cast<std::size_t>(((p * kPackedChannels + c) * kPackedPatch + y) *
                                                                     kPackedPatch + x)];
    return packed;
}

/// \brief `count` image tokens
std::vector<int> ImageRun(std::size_t count) { return std::vector<int>(count, kImageToken); }

void TestAPackedPromptPutsThePatchesOfEveryViewSideBySide() {
    auto engine = MakePackedEngine();
    const auto whole = PackedView(4, 4, 100);
    const auto slice = PackedView(2, 4, 1000);
    flm::oga::OgaVisionInput vision{{whole, slice}};
    // a run of image tokens per view, the first one where the prompt starts: no token marks them
    std::vector<int> prompt = Concat(Concat(ImageRun(4), {1}), Concat(ImageRun(2), {2}));
    RequireRan(engine->prefill(prompt, &vision), prompt);
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
    const auto& run = g_fake.set_inputs[0];
    TEST_REQUIRE(run.ids == prompt);
    TEST_REQUIRE(run.pixel_shape == (std::vector<std::int64_t>{1, kPackedChannels, kPackedPatch, 24 * kPackedPatch}));
    TEST_REQUIRE(run.pixels == PackedPixelsOf({whole, slice}));
    // the first patch's first row, then the second patch's
    TEST_REQUIRE((std::vector<std::uint16_t>(run.pixels.begin(), run.pixels.begin() + 4) ==
                  std::vector<std::uint16_t>{100, 101, 108, 109}));
    TEST_REQUIRE(run.sizes == (std::vector<std::int32_t>{4, 4, 2, 4}));
    // one total, not one count per view
    TEST_REQUIRE(run.image_tokens == (std::vector<std::int64_t>{6}));
    TEST_REQUIRE(run.grids.empty());
    TEST_REQUIRE(g_fake.appends.empty());

    // what follows the views continues the same generator
    RequireRan(engine->forward(3), Concat(prompt, {3}));
    TEST_REQUIRE(g_fake.appends == (std::vector<Tokens>{{3}}));
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(engine->replayed_tokens() == 0);
}

void TestANewPackedViewReplaysTheHistoryWithEveryView() {
    auto engine = MakePackedEngine();
    const auto first = PackedView(4, 4, 100);
    const auto second = PackedView(2, 2, 1000);
    flm::oga::OgaVisionInput one{{first}};
    flm::oga::OgaVisionInput two{{second}};
    std::vector<int> turn1 = Concat({1}, Concat(ImageRun(4), {2}));
    engine->prefill(turn1, &one);
    engine->checkpoint();
    engine->forward(3);
    // OGA takes pictures only in a generator's first call, so the rewind is not taken
    engine->restore();
    std::vector<int> turn2 = Concat({4}, Concat(ImageRun(1), {5}));
    const auto all = Concat(turn1, turn2);
    RequireRan(engine->prefill(turn2, &two), all);
    TEST_REQUIRE(g_fake.rewinds.empty());
    TEST_REQUIRE(g_fake.set_inputs.size() == 2);
    const auto& replay = g_fake.set_inputs.back();
    TEST_REQUIRE(replay.ids == all);
    TEST_REQUIRE(replay.sizes == (std::vector<std::int32_t>{4, 4, 2, 2}));
    TEST_REQUIRE(replay.image_tokens == (std::vector<std::int64_t>{5}));
    TEST_REQUIRE(replay.pixels == PackedPixelsOf({first, second}));
    TEST_REQUIRE(g_fake.generators_live == 1);

    // a text turn after the checkpoint rewinds to it, views and all
    engine->checkpoint();
    engine->forward(6);
    engine->restore();
    std::vector<int> turn3{7};
    RequireRan(engine->prefill(turn3), Concat(all, turn3));
    TEST_REQUIRE(g_fake.rewinds == (std::vector<std::size_t>{all.size()}));
    TEST_REQUIRE(g_fake.set_inputs.size() == 2);
}

void TestPackedRunsAndViewsMustAgree() {
    auto engine = MakePackedEngine();
    const auto view = PackedView(4, 4, 100);
    flm::oga::OgaVisionInput one{{view}};
    const std::vector<int> prompt = Concat({1}, Concat(ImageRun(4), {2}));
    const auto fails = [&](std::vector<int> ids, flm::oga::OgaVisionInput* vision) {
        return RequireThrows<std::invalid_argument>([&] { engine->prefill(ids, vision); });
    };
    RequireContains(fails(prompt, nullptr), "more runs of image tokens than its 0 image(s)");
    RequireContains(fails({1, 2}, &one), "has 0 runs of image tokens for 1 image(s)");
    RequireContains(fails(Concat({1}, Concat(ImageRun(2), {2})), &one),
                    "image 1 has 4 image tokens, but its run in the prompt has 2");
    // two views in one run: the tokens that close a view and open the next are missing
    flm::oga::OgaVisionInput pair{{view, view}};
    RequireContains(fails(Concat({1}, Concat(ImageRun(8), {2})), &pair),
                    "image 1 has 4 image tokens, but its run in the prompt has 8");
    flm::oga::OgaVisionInput odd{{PackedView(3, 4, 100)}};
    RequireContains(fails(prompt, &odd), "image 1 has an invalid grid");
    // target_sizes has no place for frames
    flm::oga::OgaVisionInput frames{{view}};
    frames.images[0].grid_t = 2;
    frames.images[0].pixels.resize(frames.images[0].pixels.size() * 2);
    RequireContains(fails(prompt, &frames), "image 1 has an invalid grid");
    flm::oga::OgaVisionInput thin{{view}};
    thin.images[0].pixels.pop_back();
    RequireContains(fails(prompt, &thin), "image 1 has 127 pixel values, not 128");
    TEST_REQUIRE(g_fake.generators_created == 0);
    TEST_REQUIRE(engine->get_current_context_length() == 0);
}

void TestAnInvalidPackedVisionConfigurationIsRefused() {
    g_fake = FakeOga{};
    const auto refused = [](const flm::oga::OgaVisionConfig& config) {
        RequireContains(RequireThrows<std::invalid_argument>([&] { ConstructOn(FakeApi(), 32, 64, config); }),
                        "vision configuration is invalid");
    };
    // no vision start token is fine: OGA finds the views by their image tokens
    TEST_REQUIRE(ConstructOn(FakeApi(), 32, 64, PackedConfig()) != nullptr);
    auto config = PackedConfig();
    config.image_token_id = -1;
    refused(config);
    config = PackedConfig();
    config.spatial_merge_size = 0;
    refused(config);
    config = PackedConfig();
    config.patch_size = 0;
    refused(config);
    // a patch row must hold whole channels of patch_size x patch_size pixels
    config = PackedConfig();
    config.patch_values = kPackedPatchValues + 1;
    refused(config);
}

// ---- a batch: prompts of one length as the rows of one generator ---------------

/// \brief what a pick was shown: the fake's logits of a row are [count, last, sum, 0, ...] of that row's tokens
struct Shown {
    std::size_t row;
    float count, last, sum;
    bool operator==(const Shown&) const = default;
};

void TestABatchRunsEveryRowToItsOwnEnd() {
    auto engine = MakePackedEngine();
    TEST_REQUIRE(engine->batch_limit() == 8);
    // a conversation the engine holds, which the batch must leave alone
    std::vector<int> held{1, 2, 3};
    engine->prefill(held);
    TEST_REQUIRE(g_fake.generators_live == 1);

    const auto first = PackedView(4, 4, 100);
    const auto second = PackedView(4, 4, 1000);
    flm::oga::OgaVisionInput one{{first}};
    flm::oga::OgaVisionInput two{{second}};
    const std::vector<int> a = Concat({1}, Concat(ImageRun(4), {2}));
    const std::vector<int> b = Concat({3}, Concat(ImageRun(4), {5}));
    // row 0 goes on with 10, then 11, and ends when it is asked a third time; row 1 goes on with 12 and ends
    std::vector<Shown> shown;
    std::map<std::size_t, std::vector<int>> script{{0, {10, 11}}, {1, {12}}};
    std::map<std::size_t, std::size_t> asked;
    const auto times = engine->RunBatch({{a, &one}, {b, &two}},
        [&](std::size_t row, const float* logits, std::size_t count) -> std::optional<int> {
            TEST_REQUIRE(count == kVocab);
            shown.push_back({row, logits[0], logits[1], logits[2]});
            const std::size_t at = asked[row]++;
            return at < script[row].size() ? std::optional<int>(script[row][at]) : std::nullopt;
        });

    // one generator of two rows that does not sample, given both prompts and their views in one call
    TEST_REQUIRE(g_fake.last_batch_size == 2.0);
    TEST_REQUIRE(g_fake.last_do_sample == false);
    TEST_REQUIRE(g_fake.last_max_length == 64);
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
    const auto& run = g_fake.set_inputs[0];
    TEST_REQUIRE(run.ids_shape == (std::vector<std::int64_t>{2, 6}));
    TEST_REQUIRE(run.ids == Concat(a, b));
    TEST_REQUIRE(run.pixel_shape == (std::vector<std::int64_t>{1, kPackedChannels, kPackedPatch, 32 * kPackedPatch}));
    TEST_REQUIRE(run.pixels == PackedPixelsOf({first, second}));
    TEST_REQUIRE(run.sizes == (std::vector<std::int32_t>{4, 4, 4, 4}));
    TEST_REQUIRE(run.image_tokens == (std::vector<std::int64_t>{8}));

    // Each row is shown the logits of its own tokens. A row that ended is asked no more, and runs on
    // with its last token while another row goes on.
    const float sum_a = 1 + 4 * kImageToken + 2, sum_b = 3 + 4 * kImageToken + 5;
    TEST_REQUIRE(shown == (std::vector<Shown>{{0, 6, 2, sum_a},
                                              {1, 6, 5, sum_b},
                                              {0, 7, 10, sum_a + 10},
                                              {1, 7, 12, sum_b + 12},
                                              {0, 8, 11, sum_a + 21}}));
    TEST_REQUIRE(g_fake.generated == (std::vector<Tokens>{{10, 12}, {11, 12}}));
    TEST_REQUIRE(times.steps == 2);

    // the batch's generator is gone, and the conversation goes on in its own
    TEST_REQUIRE(g_fake.generators_live == 1);
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(engine->get_current_context_length() == 3);
    RequireRan(engine->forward(4), {1, 2, 3, 4});
    TEST_REQUIRE(g_fake.generators_created == 2);
}

void TestABatchOfTextRowsRunsWithoutViews() {
    auto engine = MakePackedEngine();
    std::vector<std::vector<int>> replies(3);
    // the last token of the row, one higher each time, until it reaches 8
    const flm::oga::OgaBatchPick count_up = [&](std::size_t row, const float* logits, std::size_t) -> std::optional<int> {
        const int next = static_cast<int>(logits[1]) + 1;
        if (next > 8) return std::nullopt;
        replies[row].push_back(next);
        return next;
    };
    const std::vector<flm::oga::OgaBatchRow> rows{{{1, 2}, nullptr}, {{3, 4}, nullptr}, {{5, 6}, nullptr}};
    engine->RunBatch(rows, count_up);
    // as a conversation of text: tokens, which OGA splits over the rows, and no image batch
    TEST_REQUIRE(g_fake.set_inputs.empty());
    TEST_REQUIRE(g_fake.appends == (std::vector<Tokens>{{1, 2, 3, 4, 5, 6}}));
    TEST_REQUIRE(g_fake.last_batch_size == 3.0);
    TEST_REQUIRE(replies == (std::vector<std::vector<int>>{{3, 4, 5, 6, 7, 8}, {5, 6, 7, 8}, {7, 8}}));
    // the rows that ended ran on with their last token for as long as row 0 went on
    TEST_REQUIRE(g_fake.generated.size() == 6);
    TEST_REQUIRE(g_fake.generated.back() == (Tokens{8, 8, 8}));
    TEST_REQUIRE(g_fake.generators_live == 0);

    // a package whose text carries an image batch without pixels gives it to a batch too
    g_fake = FakeOga{};
    flm::oga::OgaApi::Owned<OgaModel> model(new OgaModel, {&FakeDestroyModel});
    flm::oga::OgaEngine with_empty(FakeApi(FakeSymbols(), {"test", {}, {0, 19, 0, 0}}), std::move(model), "Test",
                                   kVocab, 128, 64, PackedConfig(), /*empty_image_batch=*/true,
                                   flm::oga::OgaSlotLimits{}, /*batch=*/true);
    replies.assign(3, {});
    with_empty.RunBatch(rows, count_up);
    TEST_REQUIRE(g_fake.appends.empty());
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
    TEST_REQUIRE(g_fake.set_inputs[0].ids_shape == (std::vector<std::int64_t>{3, 2}));
    TEST_REQUIRE(g_fake.set_inputs[0].pixel_shape == (std::vector<std::int64_t>{1, 0, 0}));
    TEST_REQUIRE(replies == (std::vector<std::vector<int>>{{3, 4, 5, 6, 7, 8}, {5, 6, 7, 8}, {7, 8}}));
}

void TestBatchRowsMustBePromptsOfOneLength() {
    auto engine = MakePackedEngine();
    const auto view = PackedView(4, 4, 100);
    flm::oga::OgaVisionInput one{{view}};
    const flm::oga::OgaBatchPick never = [](std::size_t, const float*, std::size_t) -> std::optional<int> {
        throw std::logic_error("a refused batch asks for no token");
    };
    const auto refused = [&](const std::vector<flm::oga::OgaBatchRow>& rows) {
        return RequireThrows<std::invalid_argument>([&] { engine->RunBatch(rows, never); });
    };
    RequireContains(refused({{{1, 2, 3}, nullptr}, {{1, 2}, nullptr}}),
                    "batch rows must be prompts of one length, not of 3 and 2 tokens");
    RequireContains(refused({}), "runs a batch of 1 to 8 rows, not 0");
    RequireContains(refused(std::vector<flm::oga::OgaBatchRow>(9, {{1, 2}, nullptr})), "runs a batch of 1 to 8 rows, not 9");
    RequireContains(refused({{{}, nullptr}}), "contains no token IDs");
    // every row's runs of image tokens and its own views must agree
    const std::vector<int> prompt = Concat({1}, Concat(ImageRun(4), {2}));
    RequireContains(refused({{prompt, &one}, {prompt, nullptr}}), "more runs of image tokens than its 0 image(s)");
    const auto out_of_range = [&](const std::vector<flm::oga::OgaBatchRow>& rows) {
        return RequireThrows<std::out_of_range>([&] { engine->RunBatch(rows, never); });
    };
    RequireContains(out_of_range({{{1, 2}, nullptr}, {{1, static_cast<int>(kVocab)}, nullptr}}),
                    "is outside the vocabulary of 64");
    RequireContains(out_of_range({{std::vector<int>(65, 1), nullptr}}), "exceeds configured context capacity");
    TEST_REQUIRE(g_fake.generators_created == 0);
}

void TestABatchStopsAtTheMaximumLength() {
    auto engine = MakePackedEngine();
    int asked = 0;
    // 62 tokens of prompt, and a row that never ends: positions 62 and 63 are run, the next is past max_length 64
    RequireContains(RequireThrows<std::out_of_range>([&] {
                        engine->RunBatch({{std::vector<int>(62, 1), nullptr}},
                                         [&](std::size_t, const float*, std::size_t) -> std::optional<int> {
                                             ++asked;
                                             return 7;
                                         });
                    }),
                    "exceeds configured context capacity");
    TEST_REQUIRE(asked == 3);
    TEST_REQUIRE(g_fake.generated.size() == 2);
    // a token outside the vocabulary is the pick's error, and it too leaves no generator behind
    RequireContains(RequireThrows<std::out_of_range>([&] {
                        engine->RunBatch({{{1, 2}, nullptr}},
                                         [](std::size_t, const float*, std::size_t) -> std::optional<int> {
                                             return static_cast<int>(kVocab);
                                         });
                    }),
                    "is outside the vocabulary of 64");
    TEST_REQUIRE(g_fake.generators_live == 0);
}

void TestOnlyAnEngineBuiltForBatchesOnAnOgaWithTheBatchCallsRunsABatch() {
    const flm::oga::OgaBatchPick end = [](std::size_t, const float*, std::size_t) { return std::optional<int>(); };
    const auto batch_oga = [] { return FakeApi(FakeSymbols(), {"test", {}, {0, 19, 0, 0}}); };
    const auto refuses = [&](flm::oga::OgaEngine& engine) {
        TEST_REQUIRE(engine.batch_limit() == 0);
        RequireContains(RequireThrows<std::runtime_error>([&] { engine.RunBatch({{{1, 2}, nullptr}}, end); }),
                        "does not run a batch");
        TEST_REQUIRE(g_fake.generators_created == 0);
    };
    // an OGA without one of the three calls a batch needs
    for (const char* missing : {"OgaGeneratorParamsSetSearchBool", "OgaGenerator_GenerateNextToken", "OgaGenerator_SetLogits"}) {
        g_fake = FakeOga{};
        auto symbols = FakeSymbols();
        symbols.erase(missing);
        refuses(*ConstructOn(FakeApi(symbols, {"test", {}, {0, 19, 0, 0}}), 64, 128, PackedConfig(), /*batch=*/true));
    }
    // An engine that was not built for batches runs none, whatever its package and its OGA: the
    // engine of every family that is not registered for them.
    g_fake = FakeOga{};
    refuses(*ConstructOn(batch_oga(), 64, 128));
    refuses(*ConstructOn(batch_oga(), 64, 128, VisionConfig()));
    refuses(*ConstructOn(batch_oga(), 64, 128, PackedConfig()));
    // Built for them: a package of text runs rows, and one whose images go as patch rows does not,
    // as only the packed inputs are shaped for several rows.
    TEST_REQUIRE(ConstructOn(batch_oga(), 64, 128, std::nullopt, /*batch=*/true)->batch_limit() == 8);
    refuses(*ConstructOn(batch_oga(), 64, 128, VisionConfig(), /*batch=*/true));

    // the rows share the slots' budget: 64 positions of 1 byte each are a row
    g_fake = FakeOga{};
    const auto limit_with = [](std::uint64_t budget) {
        flm::oga::OgaApi::Owned<OgaModel> model(new OgaModel, {&FakeDestroyModel});
        flm::oga::OgaSlotLimits limits;
        limits.budget_bytes = budget;
        limits.bytes_per_position = 1;
        return flm::oga::OgaEngine(FakeApi(FakeSymbols(), {"test", {}, {0, 19, 0, 0}}), std::move(model), "Test",
                                   kVocab, 128, 64, PackedConfig(), false, limits, /*batch=*/true).batch_limit();
    };
    TEST_REQUIRE(limit_with(0) == 1);
    TEST_REQUIRE(limit_with(3 * 64 + 63) == 3);
    TEST_REQUIRE(limit_with(64 * 64) == 8);
}

void TestFloatToHalfRoundsToNearestEven() {
    using flm::oga::FloatToHalf;
    TEST_REQUIRE(FloatToHalf(1.0f) == 0x3c00);
    TEST_REQUIRE(FloatToHalf(-2.0f) == 0xc000);
    TEST_REQUIRE(FloatToHalf(-0.5f) == 0xb800);
    TEST_REQUIRE(FloatToHalf(0.0f) == 0x0000);
    TEST_REQUIRE(FloatToHalf(-0.0f) == 0x8000);
    TEST_REQUIRE(FloatToHalf(65504.0f) == 0x7bff);
    // halfway between the largest float16 and the next power of two
    TEST_REQUIRE(FloatToHalf(65520.0f) == 0x7c00);
    TEST_REQUIRE(FloatToHalf(std::numeric_limits<float>::infinity()) == 0x7c00);
    const auto nan = FloatToHalf(std::numeric_limits<float>::quiet_NaN());
    TEST_REQUIRE((nan & 0x7c00) == 0x7c00 && (nan & 0x03ff) != 0);
    // ties go to the even mantissa
    TEST_REQUIRE(FloatToHalf(1.0f + 0x1p-11f) == 0x3c00);
    TEST_REQUIRE(FloatToHalf(1.0f + 3 * 0x1p-11f) == 0x3c02);
    TEST_REQUIRE(FloatToHalf(0x1p-14f) == 0x0400);
    TEST_REQUIRE(FloatToHalf(0x1p-24f) == 0x0001);
    TEST_REQUIRE(FloatToHalf(0x1p-25f) == 0x0000);
    TEST_REQUIRE(FloatToHalf(3 * 0x1p-25f) == 0x0002);
}

// ---- OGA lifetime: a new API after the last owner went ----------------------
// OgaShutdown() is never called: on hip-ep 0.5.2 a generator created after it
// crashes inside onnxruntime.dll (see OgaApi::GetOrCreate).

std::vector<std::string> Events() { return g_fake.events; }

std::size_t CountOf(const std::vector<std::string>& events, const std::string& event) {
    return static_cast<std::size_t>(std::count(events.begin(), events.end(), event));
}

void TestAFreshApiAfterFullReleaseWorksAgain() {
    g_fake = FakeOga{};
    int loads = 0;
    const auto load = [&loads] {
        ++loads;
        return FakeApi();
    };
    auto api = flm::oga::OgaApi::GetOrCreateWith(load);
    TEST_REQUIRE(loads == 1);
    // While one is held, the same API comes back and nothing loads again.
    TEST_REQUIRE(flm::oga::OgaApi::GetOrCreateWith(load).get() == api.get());
    TEST_REQUIRE(loads == 1);

    std::vector<int> prompt{1, 2, 3};
    auto engine = ConstructOn(api);
    RequireState(engine->prefill(prompt), 3, 3, 6);
    engine.reset();
    api.reset();
    // Every handle of the first engine is gone before the next API loads.
    TEST_REQUIRE(CountOf(Events(), "destroy_model") == 1);

    auto again = flm::oga::OgaApi::GetOrCreateWith(load);
    TEST_REQUIRE(loads == 2);
    auto second = ConstructOn(again);
    RequireState(second->prefill(prompt), 3, 3, 6);
    second.reset();
    again.reset();
    TEST_REQUIRE(CountOf(Events(), "destroy_model") == 2);
}

// ---- the AMDGPU EP: registration and model creation -------------------------

void TestTheEpLibraryIsRegisteredUnderTheNameOgaLooksUp() {
    g_fake = FakeOga{};
    flm::oga::RegisterAmdGpuProvider(*FakeApiIn("C:\\hip-ep\\0.5.2"));
    TEST_REQUIRE(g_fake.registrations.size() == 1);
    TEST_REQUIRE(g_fake.registrations[0].first == "AMDGPUExecutionProvider");
    TEST_REQUIRE(g_fake.registrations[0].second == "C:\\hip-ep\\0.5.2\\hipgpu.dll");
}

void TestARefusedRegistrationNamesTheLibrary() {
    g_fake = FakeOga{};
    g_fake.fail_registration = "Error loading \"hipgpu.dll\" which depends on \"amdhip64_7.dll\"";
    const auto text = RequireThrows<std::runtime_error>(
        [] { flm::oga::RegisterAmdGpuProvider(*FakeApiIn("C:\\hip-ep\\0.5.2")); });
    RequireContains(text, "failed to register 'C:\\hip-ep\\0.5.2\\hipgpu.dll' as AMDGPUExecutionProvider");
    RequireContains(text, "depends on \"amdhip64_7.dll\"");
}

void TestANonAsciiLibraryPathIsRefusedBeforeOgaSeesIt() {
    // Under a UTF-8 code page OGA reads both of its conversions of the path alike.
    if (GetACP() == CP_UTF8) return;
    g_fake = FakeOga{};
    const auto text = RequireThrows<std::runtime_error>(
        [] { flm::oga::RegisterAmdGpuProvider(*FakeApiIn(std::filesystem::path(u8"C:\\用户\\hip-ep"))); });
    TEST_REQUIRE(g_fake.registrations.empty());
    RequireContains(text, "needs an ASCII path");
}

void TestOpenModelPutsTheDecoderOnTheRegisteredEpAlone() {
    g_fake = FakeOga{};
    const auto api = FakeApi();
    TEST_REQUIRE(flm::oga::OpenModel(*api, "C:\\model") != nullptr);
    TEST_REQUIRE(g_fake.providers == (std::vector<std::string>{"AMDGPUExecutionProvider"}));
    TEST_REQUIRE(g_fake.overlays.size() == 1);
    RequireContains(g_fake.overlays[0], R"("decoder":{"session_options":{"session.disable_cpu_ep_fallback":"1"}})");
}

void TestAStagedImagePromptIsTheNextPrefill() {
    auto engine = MakeEngine();
    const std::vector<std::string> images{"PNG_FAKE", "JPEGFAKE"};
    const auto ids = engine->StagePromptImages("see <image> and <image>", images);
    TEST_REQUIRE(ids == (std::vector<int>{7, 8, 9}));
    TEST_REQUIRE(g_fake.loaded_images == (std::vector<std::size_t>{2}));
    TEST_REQUIRE(g_fake.processed_prompts.size() == 1);
    TEST_REQUIRE(g_fake.processed_prompts[0] == "see <image> and <image>");
    // Clearing the text history must keep the staged processor inputs.
    engine->clear_context();
    std::vector<int> prompt = ids;
    engine->prefill(prompt);
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
    TEST_REQUIRE(g_fake.set_inputs[0].ids == (std::vector<std::int32_t>{7, 8, 9}));
    TEST_REQUIRE(g_fake.appends.empty());
    TEST_REQUIRE(g_fake.generators_created == 1);
}

void TestADroppedOrRefusedStageDoesNotReachTheNextPrefill() {
    auto engine = MakeEngine();
    // A request that stopped before its prefill drops its stage: the next text prompt runs as text.
    engine->StagePromptImages("see <image>", {"PNG_FAKE"});
    engine->DropStagedPrompt();
    std::vector<int> text{1, 2};
    engine->prefill(text);
    TEST_REQUIRE(g_fake.set_inputs.empty());
    TEST_REQUIRE(g_fake.appends == (std::vector<Tokens>{{1, 2}}));

    // A prefill that does not match the stage is refused, and takes the stage with it.
    engine->clear_context();
    engine->StagePromptImages("see <image>", {"PNG_FAKE"});
    std::vector<int> suffix{8, 9};
    RequireContains(RequireThrows<std::runtime_error>([&] { engine->prefill(suffix); }),
                    "whole sequence");
    std::vector<int> again{1, 2};
    engine->prefill(again);
    TEST_REQUIRE(g_fake.set_inputs.empty());
}

/// \brief what the gemma4-12b frontend does for an image prompt: stage it, clear the
///        history, prefill the processor's whole sequence and checkpoint it
buffer<bf16> RunStagedPrompt(flm::oga::OgaEngine& engine) {
    std::vector<int> ids = engine.StagePromptImages("see <image>", {"PNG_FAKE"});
    engine.clear_context();
    auto logits = engine.prefill(ids);
    engine.DropStagedPrompt();
    engine.checkpoint();
    return logits;
}

void TestAStagedImagePromptTakesTheLeastRecentlyUsedSlot() {
    auto engine = MakeSlotsEngine(2);
    NewPrompt(*engine, {1, 2, 3});  // A
    engine->forward(4);
    NewPrompt(*engine, {4, 5});     // B: A is now the least recently used
    // the image prompt [7, 8, 9] gets a new generator in A's slot, and B keeps its own
    RequireState(RunStagedPrompt(*engine), 3, 9, 24);
    TEST_REQUIRE(g_fake.generators_created == 3);
    TEST_REQUIRE(g_fake.generators_live == 2);
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
    TEST_REQUIRE(g_fake.set_inputs.back().ids == (std::vector<std::int32_t>{7, 8, 9}));
    TEST_REQUIRE(engine->get_current_context_length() == 3);
    // decoding continues the image slot
    RequireState(engine->forward(10), 4, 10, 34);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{10}));

    // B continues its generator
    RequireState(NewPrompt(*engine, {4, 5, 6}), 3, 6, 15);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{6}));
    TEST_REQUIRE(g_fake.generators_created == 3);
    // so does the image conversation's next turn, without the processor
    RequireState(NewPrompt(*engine, {7, 8, 9, 10, 11}), 5, 11, 45);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{11}));
    TEST_REQUIRE(g_fake.generators_created == 3);
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
    // A was replaced, so it replays, in B's slot, now the least recently used
    RequireState(NewPrompt(*engine, {1, 2, 3, 4}), 4, 4, 10);
    TEST_REQUIRE(g_fake.generators_created == 4);
    TEST_REQUIRE(g_fake.generators_live == 2);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2, 3, 4}));
}

void TestAStagedImagePromptAlwaysBuildsANewGenerator() {
    auto engine = MakeSlotsEngine(2);
    RunStagedPrompt(*engine);
    // The same ids again: the slot has already run all of them, and sampling needs the logits
    // of the last prompt token, so the processor's inputs run in a new generator.
    RunStagedPrompt(*engine);
    TEST_REQUIRE(g_fake.generators_created == 2);
    TEST_REQUIRE(g_fake.set_inputs.size() == 2);
    TEST_REQUIRE(g_fake.appends.empty());
}

void TestAStagedPromptThatExtendsASlotWithTheSameImagesAppendsTheRest() {
    auto engine = MakeSlotsEngine(2);
    RunStagedPrompt(*engine);
    engine->forward(10);
    // The next turn of the same conversation: the same image, and the tokens the slot ran first.
    g_fake.processor_ids = {7, 8, 9, 10, 11, 12};
    const std::uint64_t reused_before = engine->reused_tokens();
    std::vector<int> ids = engine->StagePromptImages("see <image> again", {"PNG_FAKE"});
    engine->clear_context();
    RequireState(engine->prefill(ids), 6, 12, 57);
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{11, 12}));
    TEST_REQUIRE(g_fake.generators_created == 1);
    TEST_REQUIRE(engine->reused_tokens() - reused_before == 4);
    TEST_REQUIRE(engine->get_current_context_length() == 6);

    // Another image under the same tokens: the processor's inputs run in a new generator.
    g_fake.processor_ids = {7, 8, 9, 10, 11, 12, 13};
    ids = engine->StagePromptImages("see <image> again", {"JPEGFAKE"});
    engine->clear_context();
    engine->prefill(ids);
    TEST_REQUIRE(g_fake.set_inputs.size() == 2);
    TEST_REQUIRE(g_fake.generators_created == 2);

    // Tokens that leave the slot's path: a new generator too.
    g_fake.processor_ids = {7, 8, 9, 30, 11, 12, 13, 14};
    ids = engine->StagePromptImages("see <image> again", {"JPEGFAKE"});
    engine->clear_context();
    engine->prefill(ids);
    TEST_REQUIRE(g_fake.set_inputs.size() == 3);
}

void TestAFailedStagedPrefillDropsOnlyItsSlot() {
    auto engine = MakeSlotsEngine(2);
    NewPrompt(*engine, {1, 2, 3});
    NewPrompt(*engine, {4, 5});
    std::vector<int> ids = engine->StagePromptImages("see <image>", {"PNG_FAKE"});
    engine->clear_context();
    g_fake.logits_width = kVocab + 1;
    RequireThrows<std::runtime_error>([&] { engine->prefill(ids); });
    g_fake.logits_width = kVocab;
    TEST_REQUIRE(g_fake.generators_live == 1);
    // the failed prefill left no image tokens behind, and no stage
    TEST_REQUIRE(engine->get_current_context_length() == 0);
    RequireState(NewPrompt(*engine, {4, 5, 6}), 3, 6, 15);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{6}));
    TEST_REQUIRE(g_fake.generators_created == 3);
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
}

void TestStagingImagesNamesAMissingProcessorEntry() {
    auto symbols = FakeSymbols();
    symbols.erase("OgaProcessorProcessImages");
    auto engine = MakeEngineOn({0, 17, 0, 0}, std::move(symbols));
    RequireContains(RequireThrows<std::runtime_error>([&] {
                        engine->StagePromptImages("see <image>", {"PNG_FAKE"});
                    }),
                    "missing OgaProcessorProcessImages");
}

void TestOpenModelRejectsAModelOnAnotherDevice() {
    g_fake = FakeOga{};
    g_fake.device = "CPU";
    const auto api = FakeApi();
    RequireContains(RequireThrows<std::runtime_error>([&] { flm::oga::OpenModel(*api, "C:\\model"); }),
                    "on 'CPU', not on AMDGPU");
    TEST_REQUIRE(CountOf(Events(), "destroy_model") == 1);
}

// ---- package discovery ----------------------------------------------------

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        path = std::filesystem::temp_directory_path() /
               ("flm-oga-hipep-test-" + std::to_string(GetCurrentProcessId()) + "-" +
                std::to_string(counter()++));
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
    static int& counter() {
        static int value = 0;
        return value;
    }
};

void Touch(const std::filesystem::path& file, std::string_view text = "") {
    std::filesystem::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

std::string ReadText(const std::filesystem::path& file) {
    std::ifstream stream(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

const char* kPackageFiles[] = {"onnxruntime-genai.dll", "onnxruntime.dll", "hipgpu.dll"};

std::string Reason(const flm::oga::PackageCandidate& candidate) {
    auto inspected = flm::oga::InspectPackage(candidate);
    TEST_REQUIRE(std::holds_alternative<std::string>(inspected));
    return std::get<std::string>(inspected);
}

void TestDiscoveryReportsWhyEachRootIsRejected() {
    TEST_REQUIRE(Reason({"HIPEP_PKG_ROOT", {}}) == "not set");

    TempDir missing;
    RequireContains(Reason({"HIPEP_PKG_ROOT", missing.path / "absent"}), "is not a directory");

    TempDir partial;
    Touch(partial.path / "bin" / "onnxruntime-genai.dll");
    RequireContains(Reason({"HIPEP_PKG_ROOT", partial.path}), "has no onnxruntime.dll, hipgpu.dll");

    TempDir unversioned;
    for (const char* file : kPackageFiles) Touch(unversioned.path / "bin" / file);
    RequireContains(Reason({"HIPEP_PKG_ROOT", unversioned.path}), "has no file version");
}

void TestDiscoveryAcceptsAVersionedPackageWithoutABinDirectory() {
    TempDir root;
    for (const char* file : kPackageFiles) Touch(root.path / file);
    // Any DLL with a version resource of 0.19 or later stands in for OGA here.
    std::filesystem::copy_file("C:\\Windows\\System32\\version.dll",
                               root.path / "onnxruntime-genai.dll",
                               std::filesystem::copy_options::overwrite_existing);
    auto inspected = flm::oga::InspectPackage({"test", root.path});
    TEST_REQUIRE(std::holds_alternative<flm::oga::Package>(inspected));
    const auto& package = std::get<flm::oga::Package>(inspected);
    TEST_REQUIRE(package.bin == root.path);
    TEST_REQUIRE(package.source == "test");
    TEST_REQUIRE(package.oga_version.major >= 1);
}

void TestFindPackageTakesTheFirstThatQualifiesAndListsEveryRejection() {
    TempDir good;
    for (const char* file : kPackageFiles) Touch(good.path / "bin" / file);
    std::filesystem::copy_file("C:\\Windows\\System32\\version.dll",
                               good.path / "bin" / "onnxruntime-genai.dll",
                               std::filesystem::copy_options::overwrite_existing);
    const auto found = flm::oga::FindPackage({{"first", {}}, {"second", good.path}});
    TEST_REQUIRE(found.source == "second");
    TEST_REQUIRE(found.bin == good.path / "bin");

    TempDir empty;
    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::FindPackage({{"HIPEP_PKG_ROOT", {}}, {"other", empty.path}}); });
    RequireContains(text, "HIPEP_PKG_ROOT: not set");
    RequireContains(text, "other: '" + (empty.path).string() + "' has no onnxruntime-genai.dll");
    RequireContains(text, "set HIPEP_PKG_ROOT");
}

/// \brief the package DLLs in `bin`, with a version resource standing in for OGA
void MakePackageFiles(const std::filesystem::path& bin) {
    for (const char* file : kPackageFiles) Touch(bin / file);
    std::filesystem::copy_file("C:\\Windows\\System32\\version.dll", bin / "onnxruntime-genai.dll",
                               std::filesystem::copy_options::overwrite_existing);
}

/// \brief a complete hip-ep package under `root`, with its DLLs in root\\bin
void MakePackage(const std::filesystem::path& root) { MakePackageFiles(root / "bin"); }

/// \brief a package as hip-ep's amdgpu zips hold it: no bin, the DLLs and hipBLASLt's kernels at the root
void MakeManagedRuntimeLayout(const std::filesystem::path& root) {
    MakePackageFiles(root);
    Touch(root / "amdhip64_7.dll");
    Touch(root / "hipblaslt.dll");
    std::filesystem::create_directories(root / "hipblaslt" / "library");
}

/// \brief a package as hip-ep 0.5.3's hipep_0.5.3_windows.zip holds it: the DLLs and hipBLASLt's kernels in bin
void MakeBinRuntimeLayout(const std::filesystem::path& root) { MakeManagedRuntimeLayout(root / "bin"); }

void ExtractBinRuntime(const std::filesystem::path&, const std::filesystem::path& staging) {
    MakeBinRuntimeLayout(staging);
}

/// \brief what hip-ep 0.5.3's amdgpu-0.5.3.zip extracts to: the package in a folder of its own
void ExtractFolderedRuntime(const std::filesystem::path&, const std::filesystem::path& staging) {
    MakeManagedRuntimeLayout(staging / "amdgpu-9.9.9");
}

/// \brief an environment in which the variables discovery reads have these values; empty is unset
flm::oga::PackageEnvironment Environment(std::filesystem::path root, std::filesystem::path local_app_data,
                                         std::filesystem::path program_files) {
    return [root, local_app_data, program_files](const wchar_t* name) -> std::filesystem::path {
        const std::wstring_view variable(name);
        if (variable == L"HIPEP_PKG_ROOT") return root;
        if (variable == L"LOCALAPPDATA") return local_app_data;
        if (variable == L"ProgramFiles") return program_files;
        return {};
    };
}

std::filesystem::path RealEnvironmentPath(const wchar_t* name) {
    const DWORD needed = GetEnvironmentVariableW(name, nullptr, 0);
    if (needed == 0) return {};
    std::wstring value(needed, L'\0');
    value.resize(GetEnvironmentVariableW(name, value.data(), needed));
    return value;
}

std::string Text(const std::filesystem::path& path) {
    const auto utf8 = path.u8string();
    return std::string(utf8.begin(), utf8.end());
}

struct RuntimeInstallFixture {
    TempDir local;
    TempDir archive_root;
    std::filesystem::path archive_path = archive_root.path / "hipep-test.zip";
    flm::oga::HipEpRuntimeRelease release;
    int downloads = 0;

    RuntimeInstallFixture()
        : release({"9.9.9", "hipep-test.zip", "https://example.invalid/hipep-test.zip", 0, 128,
                   ""}) {
        Touch(archive_path, "tiny test archive");
        release.archive_size = std::filesystem::file_size(archive_path);
        release.sha256 = download_utils::calculate_file_sha256(archive_path.string());
    }

    std::filesystem::path final_dir() const {
        return local.path / "hip-ep" / ("flm-" + release.version);
    }

    std::filesystem::path staging_root() const { return local.path / "hip-ep-install" / "staging"; }

    std::filesystem::path quarantine_root() const { return local.path / "hip-ep-install" / "quarantine"; }

    flm::oga::PackageEnvironment environment(std::filesystem::path root = {}) const {
        return Environment(std::move(root), local.path, {});
    }

    flm::oga::HipEpInstallHooks Hooks(
        std::function<void(const std::filesystem::path&, const std::filesystem::path&)> extract = {}) {
        flm::oga::HipEpInstallHooks hooks;
        hooks.release = release;
        hooks.download = [this](const download_utils::DownloadRequest& request, std::function<void(double)>) {
            ++downloads;
            std::filesystem::create_directories(request.destination.parent_path());
            std::filesystem::copy_file(archive_path, request.destination,
                                       std::filesystem::copy_options::overwrite_existing);
            return true;
        };
        hooks.extract_archive = extract
                                    ? std::move(extract)
                                    : [](const std::filesystem::path&, const std::filesystem::path& staging) {
                                          MakeManagedRuntimeLayout(staging);
                                      };
        hooks.space = [](const std::filesystem::path&) {
            return std::filesystem::space_info{
                static_cast<std::uintmax_t>(1ULL << 30),
                static_cast<std::uintmax_t>(1ULL << 30),
                static_cast<std::uintmax_t>(1ULL << 30)};
        };
        hooks.lock_wait = std::chrono::seconds(5);
        hooks.lock_poll = std::chrono::milliseconds(10);
        return hooks;
    }
};

void TestCandidatesComeFromAmdrtPkgRootOnly() {
    TempDir local;
    MakePackage(local.path / "hip-ep" / "0.5.2");
    const auto set = flm::oga::SearchPackages(Environment("D:\\somewhere\\hip-ep", local.path, {}));
    TEST_REQUIRE(set.candidates.size() == 1);
    TEST_REQUIRE(set.candidates[0].source == "HIPEP_PKG_ROOT");
    TEST_REQUIRE(set.candidates[0].root == std::filesystem::path("D:\\somewhere\\hip-ep"));
    TEST_REQUIRE(set.notes.empty());

    const auto unset = flm::oga::SearchPackages(Environment({}, local.path, {}));
    TEST_REQUIRE(unset.candidates.size() == 1);
    TEST_REQUIRE(unset.candidates[0].source == "%LOCALAPPDATA%\\hip-ep\\0.5.2");
}

void TestDefaultDiscoveryTriesTheNewestVersionFirst() {
    TempDir local;
    TempDir programs;
    MakePackage(local.path / "hip-ep" / "0.9.0");
    MakePackage(local.path / "hip-ep" / "0.10.0");
    MakePackage(programs.path / "hip-ep" / "v0.5.2");
    const auto search = flm::oga::SearchPackages(Environment({}, local.path, programs.path));
    const auto found = flm::oga::FindPackage(search.candidates, search.notes);
    // 0.10.0 is newer than 0.9.0 by number, though it sorts first as text.
    TEST_REQUIRE(found.source == "%LOCALAPPDATA%\\hip-ep\\0.10.0");
    TEST_REQUIRE(found.bin == local.path / "hip-ep" / "0.10.0" / "bin");
}

void TestAFolderNameThatIsNotAVersionIsTriedLast() {
    TempDir local;
    MakePackage(local.path / "hip-ep" / "nightly");
    MakePackage(local.path / "hip-ep" / "0.5.2");
    const auto search = flm::oga::SearchPackages(Environment({}, local.path, {}));
    const auto found = flm::oga::FindPackage(search.candidates, search.notes);
    TEST_REQUIRE(found.source == "%LOCALAPPDATA%\\hip-ep\\0.5.2");
}

void TestTheNewestVersionWinsAcrossBothFolders() {
    TempDir local;
    TempDir programs;
    MakePackage(local.path / "hip-ep" / "0.5.1");
    MakePackage(programs.path / "hip-ep" / "0.5.2");
    const auto search = flm::oga::SearchPackages(Environment({}, local.path, programs.path));
    const auto found = flm::oga::FindPackage(search.candidates, search.notes);
    TEST_REQUIRE(found.source == "%ProgramFiles%\\hip-ep\\0.5.2");
}

void TestAnEqualVersionInBothFoldersPrefersLocalAppData() {
    TempDir local;
    TempDir programs;
    MakePackage(local.path / "hip-ep" / "0.5.2");
    MakePackage(programs.path / "hip-ep" / "0.5.2");
    const auto search = flm::oga::SearchPackages(Environment({}, local.path, programs.path));
    const auto found = flm::oga::FindPackage(search.candidates, search.notes);
    TEST_REQUIRE(found.source == "%LOCALAPPDATA%\\hip-ep\\0.5.2");
}

void TestARejectedVersionIsSkippedForTheNextOne() {
    TempDir local;
    TempDir programs;
    Touch(local.path / "hip-ep" / "0.5.2" / "bin" / "onnxruntime-genai.dll");
    MakePackage(programs.path / "hip-ep" / "0.5.1");
    const auto search = flm::oga::SearchPackages(Environment({}, local.path, programs.path));
    const auto found = flm::oga::FindPackage(search.candidates, search.notes);
    TEST_REQUIRE(found.source == "%ProgramFiles%\\hip-ep\\0.5.1");
}

void TestWhenEveryVersionIsRejectedEachReasonIsListedInOrder() {
    TempDir local;
    TempDir programs;
    Touch(local.path / "hip-ep" / "0.5.2" / "bin" / "onnxruntime-genai.dll");
    Touch(programs.path / "hip-ep" / "0.5.1" / "bin" / "onnxruntime-genai.dll");
    const auto search = flm::oga::SearchPackages(Environment({}, local.path, programs.path));
    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::FindPackage(search.candidates, search.notes); });
    const std::string local_bin = (local.path / "hip-ep" / "0.5.2" / "bin").string();
    const std::string programs_bin = (programs.path / "hip-ep" / "0.5.1" / "bin").string();
    RequireContains(text, "%LOCALAPPDATA%\\hip-ep\\0.5.2: '" + local_bin + "' has no onnxruntime.dll");
    RequireContains(text, "%ProgramFiles%\\hip-ep\\0.5.1: '" + programs_bin + "' has no onnxruntime.dll");
    TEST_REQUIRE(text.find("%LOCALAPPDATA%\\hip-ep\\0.5.2") < text.find("%ProgramFiles%\\hip-ep\\0.5.1"));
}

void TestAnExplicitRootThatIsRejectedDoesNotFallThrough() {
    TempDir local;
    TempDir programs;
    TempDir explicit_root;
    MakePackage(local.path / "hip-ep" / "0.5.2");
    MakePackage(programs.path / "hip-ep" / "0.5.2");
    const auto search =
        flm::oga::SearchPackages(Environment(explicit_root.path, local.path, programs.path));
    TEST_REQUIRE(search.candidates.size() == 1);
    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::FindPackage(search.candidates, search.notes); });
    RequireContains(text, "HIPEP_PKG_ROOT: '" + explicit_root.path.string() + "' has no onnxruntime-genai.dll");
    // The default folders are not named anywhere in the error, so none was tried.
    TEST_REQUIRE(text.find(local.path.string()) == std::string::npos);
    TEST_REQUIRE(text.find(programs.path.string()) == std::string::npos);
}

void TestWhenNoFolderHoldsAPackageTheErrorListsBothFolders() {
    TempDir local;
    TempDir programs;
    const auto search = flm::oga::SearchPackages(Environment({}, local.path, programs.path));
    TEST_REQUIRE(search.candidates.empty());
    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::FindPackage(search.candidates, search.notes); });
    RequireContains(text, "'" + (local.path / "hip-ep").string() + "' does not exist");
    RequireContains(text, "'" + (programs.path / "hip-ep").string() + "' does not exist");
    RequireContains(text, "Install hip-ep 0.5.3 or later (OGA 0.19.0 or later)");
    RequireContains(text, "unzip it into %LOCALAPPDATA%\\hip-ep or %ProgramFiles%\\hip-ep");

    const auto unset = flm::oga::SearchPackages(Environment({}, {}, {}));
    const auto unset_text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::FindPackage(unset.candidates, unset.notes); });
    RequireContains(unset_text, "%LOCALAPPDATA% is not set");
    RequireContains(unset_text, "%ProgramFiles% is not set");
}

void TestProgramFilesIsUsedWhenLocalAppDataHasNothing() {
    TempDir local;
    TempDir programs;
    MakePackage(programs.path / "hip-ep" / "0.5.2");
    const auto search = flm::oga::SearchPackages(Environment({}, local.path, programs.path));
    const auto found = flm::oga::FindPackage(search.candidates, search.notes);
    TEST_REQUIRE(found.source == "%ProgramFiles%\\hip-ep\\0.5.2");
}

void TestAVersionInsideAFolderNameStillWinsByItsNumber() {
    // Extract All names the folder after the zip, so the version is only part of the name.
    TempDir extracted;
    MakePackage(extracted.path / "hip-ep" / "hipep_0.5.2_windows");
    MakePackage(extracted.path / "hip-ep" / "hipep_0.5.3_windows");
    const auto extracted_search = flm::oga::SearchPackages(Environment({}, extracted.path, {}));
    TEST_REQUIRE(flm::oga::FindPackage(extracted_search.candidates, extracted_search.notes).source ==
                 "%LOCALAPPDATA%\\hip-ep\\hipep_0.5.3_windows");

    TempDir decorated;
    MakePackage(decorated.path / "hip-ep" / "0.5.2");
    MakePackage(decorated.path / "hip-ep" / "hip-ep-0.5.3");
    const auto decorated_search = flm::oga::SearchPackages(Environment({}, decorated.path, {}));
    TEST_REQUIRE(flm::oga::FindPackage(decorated_search.candidates, decorated_search.notes).source ==
                 "%LOCALAPPDATA%\\hip-ep\\hip-ep-0.5.3");

    TempDir named;
    MakePackage(named.path / "hip-ep" / "v0.5.2");
    MakePackage(named.path / "hip-ep" / "0.5.3");
    MakePackage(named.path / "hip-ep" / "latest");
    const auto named_search = flm::oga::SearchPackages(Environment({}, named.path, {}));
    TEST_REQUIRE(named_search.candidates.size() == 3);
    TEST_REQUIRE(named_search.candidates.back().source == "%LOCALAPPDATA%\\hip-ep\\latest");
}

void TestAutoInstallCreatesAManagedRuntime() {
    RuntimeInstallFixture fixture;
    const auto package = flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks());
    TEST_REQUIRE(fixture.downloads == 1);
    TEST_REQUIRE(package.source == "%LOCALAPPDATA%\\hip-ep\\flm-9.9.9");
    TEST_REQUIRE(package.bin == fixture.final_dir());
    TEST_REQUIRE(std::filesystem::is_regular_file(fixture.final_dir() / ".flm-hipep-install.json"));
}

void TestAutoInstallTakesAnArchiveThatKeepsItsDllsInBin() {
    RuntimeInstallFixture fixture;
    const auto package =
        flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks(ExtractBinRuntime));
    TEST_REQUIRE(fixture.downloads == 1);
    TEST_REQUIRE(package.source == "%LOCALAPPDATA%\\hip-ep\\flm-9.9.9");
    TEST_REQUIRE(package.bin == fixture.final_dir() / "bin");
    TEST_REQUIRE(std::filesystem::is_regular_file(fixture.final_dir() / ".flm-hipep-install.json"));
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks(ExtractBinRuntime)).bin ==
                 fixture.final_dir() / "bin");
    TEST_REQUIRE(fixture.downloads == 1);
}

void TestAutoInstallTakesAnArchiveThatKeepsItsPackageInAFolder() {
    RuntimeInstallFixture fixture;
    const auto package =
        flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks(ExtractFolderedRuntime));
    TEST_REQUIRE(fixture.downloads == 1);
    TEST_REQUIRE(package.source == "%LOCALAPPDATA%\\hip-ep\\flm-9.9.9");
    TEST_REQUIRE(package.bin == fixture.final_dir());
    TEST_REQUIRE(std::filesystem::is_regular_file(fixture.final_dir() / ".flm-hipep-install.json"));
    TEST_REQUIRE(std::filesystem::is_directory(fixture.final_dir() / "hipblaslt" / "library"));
    TEST_REQUIRE(std::filesystem::is_empty(fixture.staging_root()));
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks(ExtractFolderedRuntime))
                     .bin == fixture.final_dir());
    TEST_REQUIRE(fixture.downloads == 1);

    RuntimeInstallFixture in_bin;
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(
                     in_bin.environment(),
                     in_bin.Hooks([](const std::filesystem::path&, const std::filesystem::path& staging) {
                         MakeBinRuntimeLayout(staging / "hip-ep-9.9.9");
                     }))
                     .bin == in_bin.final_dir() / "bin");
    TEST_REQUIRE(std::filesystem::is_regular_file(in_bin.final_dir() / ".flm-hipep-install.json"));
    TEST_REQUIRE(std::filesystem::is_empty(in_bin.staging_root()));
}

void TestAnArchiveFolderMustHoldTheWholePackage() {
    RuntimeInstallFixture fixture;
    auto hooks = fixture.Hooks([](const std::filesystem::path& archive, const std::filesystem::path& staging) {
        ExtractFolderedRuntime(archive, staging);
        std::filesystem::remove(staging / "amdgpu-9.9.9" / "hipblaslt.dll");
    });
    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks); });
    RequireContains(text, "extracted hip-ep archive is missing");
    RequireContains(text, Text(std::filesystem::path("amdgpu-9.9.9") / "hipblaslt.dll") + "'");
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
    TEST_REQUIRE(std::filesystem::is_empty(fixture.staging_root()));

    // a folder beside the package's folder leaves no single folder to take as the package
    auto two_folders = fixture.Hooks([](const std::filesystem::path& archive, const std::filesystem::path& staging) {
        ExtractFolderedRuntime(archive, staging);
        std::filesystem::create_directories(staging / "docs");
    });
    RequireContains(RequireThrows<std::runtime_error>(
                        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), two_folders); }),
                    "extracted hip-ep archive is missing");
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
    TEST_REQUIRE(std::filesystem::is_empty(fixture.staging_root()));
}

void TestAnArchiveWithABinDirectoryNeedsHipblasltBesideItsDlls() {
    RuntimeInstallFixture fixture;
    auto hooks = fixture.Hooks([](const std::filesystem::path&, const std::filesystem::path& staging) {
        MakeBinRuntimeLayout(staging);
        std::filesystem::rename(staging / "bin" / "hipblaslt", staging / "hipblaslt");
    });
    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks); });
    RequireContains(text, "extracted hip-ep archive is missing");
    RequireContains(text, Text(std::filesystem::path("bin") / "hipblaslt" / "library") + "'");
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
    TEST_REQUIRE(std::filesystem::is_empty(fixture.staging_root()));
}

void TestAutoInstallReusesTheManagedRuntimeWithoutDownloadingAgain() {
    RuntimeInstallFixture fixture;
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()).bin ==
                 fixture.final_dir());
    auto hooks = fixture.Hooks();
    hooks.download = [&](const download_utils::DownloadRequest&, std::function<void(double)>) {
        ++fixture.downloads;
        return false;
    };
    const auto package = flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks);
    TEST_REQUIRE(package.bin == fixture.final_dir());
    TEST_REQUIRE(fixture.downloads == 1);
}

void TestAnExplicitRootStillDisablesAutoInstall() {
    RuntimeInstallFixture fixture;
    auto hooks = fixture.Hooks();
    hooks.download = [&](const download_utils::DownloadRequest&, std::function<void(double)>) {
        ++fixture.downloads;
        return true;
    };
    const auto text = RequireThrows<std::runtime_error>([&] {
        flm::oga::EnsureHipEpPackageForTest(fixture.environment(fixture.local.path / "absent"), hooks);
    });
    TEST_REQUIRE(fixture.downloads == 0);
    RequireContains(text, "HIPEP_PKG_ROOT: '");
}

void TestTheOldPackageRootVariableIsNotReadButWarnedAbout() {
    RuntimeInstallFixture fixture;
    TempDir old_root;
    TempDir programs;
    MakePackage(old_root.path);
    MakePackage(programs.path / "hip-ep" / "0.5.2");
    auto hooks = fixture.Hooks();
    std::vector<std::string> warnings;
    hooks.warn = [&warnings](std::string_view text) { warnings.emplace_back(text); };
    const auto with_old_root = [&](std::filesystem::path root) -> flm::oga::PackageEnvironment {
        return [&old_root, base = Environment(std::move(root), fixture.local.path, programs.path)](
                   const wchar_t* name) -> std::filesystem::path {
            if (std::wstring_view(name) == L"AMDRT_PKG_ROOT") return old_root.path;
            return base(name);
        };
    };

    const auto discovered = flm::oga::EnsureHipEpPackageForTest(with_old_root({}), hooks);
    TEST_REQUIRE(discovered.source == "%ProgramFiles%\\hip-ep\\0.5.2");
    TEST_REQUIRE(warnings.size() == 1);
    RequireContains(warnings[0], "AMDRT_PKG_ROOT ('" + Text(old_root.path) + "') is no longer read");
    RequireContains(warnings[0], "set HIPEP_PKG_ROOT");

    warnings.clear();
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(with_old_root(old_root.path), hooks).source ==
                 "HIPEP_PKG_ROOT");
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks).source ==
                 "%LOCALAPPDATA%\\hip-ep\\flm-9.9.9");
    TEST_REQUIRE(warnings.empty());
}

void TestAutoInstallDoesNotReplaceAnUnownedConflict() {
    RuntimeInstallFixture fixture;
    Touch(fixture.final_dir() / "onnxruntime-genai.dll");
    const auto text = RequireThrows<std::runtime_error>([&] {
        flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks());
    });
    TEST_REQUIRE(fixture.downloads == 0);
    RequireContains(text, "refusing to replace");
}

void TestAutoInstallRepairsABrokenManagedRuntime() {
    RuntimeInstallFixture fixture;
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()).bin ==
                 fixture.final_dir());
    std::filesystem::remove(fixture.final_dir() / "onnxruntime.dll");
    const auto repaired = flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks());
    TEST_REQUIRE(repaired.bin == fixture.final_dir());
    TEST_REQUIRE(fixture.downloads == 1);
    TEST_REQUIRE(std::filesystem::is_directory(fixture.quarantine_root()));
    bool quarantined = false;
    for (const auto& entry : std::filesystem::directory_iterator(fixture.quarantine_root())) {
        if (entry.is_directory()) quarantined = true;
    }
    TEST_REQUIRE(quarantined);
}

void TestAutoInstallFailsWhenTheDownloaderNeedsAnAliasThatDoesNotExist() {
    RuntimeInstallFixture fixture;
    auto hooks = fixture.Hooks();
    hooks.download_path = [](const std::filesystem::path&) -> std::optional<std::filesystem::path> {
        return std::nullopt;
    };
    const auto local = fixture.local.path / std::filesystem::path(u8"用户");
    std::filesystem::create_directories(local);
    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(Environment({}, local, {}), hooks); });
    TEST_REQUIRE(fixture.downloads == 0);
    RequireContains(text, "cannot be represented");
}

void TestAutoInstallStopsWhenDownloadReturnsFalse() {
    RuntimeInstallFixture fixture;
    auto hooks = fixture.Hooks();
    hooks.download = [&](const download_utils::DownloadRequest&, std::function<void(double)>) {
        ++fixture.downloads;
        return false;
    };

    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks); });
    RequireContains(text, "failed to download hip-ep");
    TEST_REQUIRE(fixture.downloads == 1);
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
}

void TestDownloadFailureFallsBackOnlyForModelsWithoutAHigherMinimum() {
    RuntimeInstallFixture fixture;
    const auto installed = fixture.local.path / "hip-ep" / "older";
    MakePackage(installed);
    std::filesystem::copy_file("C:\\Windows\\System32\\version.dll", installed / "bin" / "hipgpu.dll",
                               std::filesystem::copy_options::overwrite_existing);

    const flm::oga::FileVersion preferred{99, 0, 0, 0};
    fixture.release.minimum_ep_version = preferred;
    auto hooks = fixture.Hooks();
    hooks.download = [&](const download_utils::DownloadRequest&, std::function<void(double)>) {
        ++fixture.downloads;
        return false;
    };

    const auto fallback = flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks);
    TEST_REQUIRE(fallback.bin == installed / "bin");
    TEST_REQUIRE(fixture.downloads == 1);

    const auto compatible = flm::oga::EnsureHipEpPackageForTest(
        fixture.environment(), hooks, flm::oga::kLegacyHipEpVersion);
    TEST_REQUIRE(compatible.bin == installed / "bin");
    TEST_REQUIRE(fixture.downloads == 2);

    const auto error = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks, preferred); });
    RequireContains(error, "failed to download hip-ep");
    RequireContains(error, "older than 99.0.0");
    TEST_REQUIRE(fixture.downloads == 3);

    const auto explicit_error = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(installed), hooks, preferred); });
    RequireContains(explicit_error, "older than 99.0.0");
    TEST_REQUIRE(fixture.downloads == 3);
}

void TestDiscoveryPassesOverASkippedHipEpUnlessAModelAsksForIt() {
    RuntimeInstallFixture fixture;
    const auto skipped = fixture.local.path / "hip-ep" / "2.0";
    const auto older = fixture.local.path / "hip-ep" / "1.0";
    MakePackage(skipped);
    MakePackage(older);
    std::filesystem::copy_file("C:\\Windows\\System32\\version.dll", skipped / "bin" / "hipgpu.dll",
                               std::filesystem::copy_options::overwrite_existing);
    const auto version = flm::oga::ReadFileVersion(skipped / "bin" / "hipgpu.dll");
    TEST_REQUIRE(version.has_value());
    fixture.release.skipped_ep_versions = {*version};

    // 2.0 is tried first, as the newer folder, but its hip-ep is skipped.
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()).bin == older / "bin");
    // A model whose minimum is that very version still gets it.
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks(), *version).bin ==
                 skipped / "bin");
    TEST_REQUIRE(fixture.downloads == 0);

    // With nothing else installed, the release is installed next to it rather than the skipped one used.
    std::filesystem::remove_all(older);
    const auto installed = flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks());
    TEST_REQUIRE(installed.bin == fixture.final_dir());
    TEST_REQUIRE(fixture.downloads == 1);
}

void TestAFailedDownloadFallsBackToASkippedHipEpOnlyWhenNoOtherQualifies() {
    RuntimeInstallFixture fixture;
    const auto skipped = fixture.local.path / "hip-ep" / "2.0";
    const auto older = fixture.local.path / "hip-ep" / "1.0";
    MakePackage(skipped);
    MakePackage(older);
    std::filesystem::copy_file("C:\\Windows\\System32\\version.dll", skipped / "bin" / "hipgpu.dll",
                               std::filesystem::copy_options::overwrite_existing);
    const auto version = flm::oga::ReadFileVersion(skipped / "bin" / "hipgpu.dll");
    TEST_REQUIRE(version.has_value());
    // The other package needs a file version of its own, so that only 2.0 is on the list.
    bool distinct = false;
    for (const char* file : {"kernel32.dll", "ntdll.dll", "msvcp140.dll"}) {
        std::error_code error;
        std::filesystem::copy_file(std::filesystem::path("C:\\Windows\\System32") / file, older / "bin" / "hipgpu.dll",
                                   std::filesystem::copy_options::overwrite_existing, error);
        if (error) continue;
        const auto other = flm::oga::ReadFileVersion(older / "bin" / "hipgpu.dll");
        distinct = other && !(flm::oga::AtLeast(*other, *version) && flm::oga::AtLeast(*version, *other));
        if (distinct) break;
    }
    TEST_REQUIRE(distinct);

    fixture.release.minimum_ep_version = flm::oga::FileVersion{99, 0, 0, 0};
    fixture.release.skipped_ep_versions = {*version};
    auto hooks = fixture.Hooks();
    hooks.download = [&](const download_utils::DownloadRequest&, std::function<void(double)>) {
        ++fixture.downloads;
        return false;
    };

    // Neither package meets the release's minimum, and the download fails: 2.0 is the newer
    // folder, but its hip-ep is passed over while 1.0 qualifies.
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks).bin == older / "bin");
    TEST_REQUIRE(fixture.downloads == 1);

    // With nothing else installed, the passed-over package is used rather than none.
    std::filesystem::remove_all(older);
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks).bin == skipped / "bin");
    TEST_REQUIRE(fixture.downloads == 2);
}

void TestAutoInstallRejectsAnArchiveWithTheWrongHash() {
    RuntimeInstallFixture fixture;
    auto hooks = fixture.Hooks();
    hooks.release->sha256 = std::string(64, '0');

    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks); });
    RequireContains(text, "did not match the pinned SHA-256 after download");
    TEST_REQUIRE(fixture.downloads == 1);
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
}

void TestAutoInstallCleansFailedExtractionAndCanRetry() {
    RuntimeInstallFixture fixture;
    auto failing_hooks = fixture.Hooks([](const std::filesystem::path&, const std::filesystem::path& staging) {
        Touch(staging / "partial.txt", "incomplete extraction");
        throw std::runtime_error("extractor failed");
    });

    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), failing_hooks); });
    RequireContains(text, "extractor failed");
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
    TEST_REQUIRE(std::filesystem::is_empty(fixture.staging_root()));

    const auto package = flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks());
    TEST_REQUIRE(package.bin == fixture.final_dir());
    TEST_REQUIRE(fixture.downloads == 1);
    TEST_REQUIRE(std::filesystem::is_empty(fixture.staging_root()));
}

void TestAutoInstallRejectsAnInvalidExtractedLayoutWithoutPromotingIt() {
    RuntimeInstallFixture fixture;
    auto hooks = fixture.Hooks([](const std::filesystem::path&, const std::filesystem::path& staging) {
        std::filesystem::create_directories(staging / "bin");
    });

    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks); });
    RequireContains(text, "extracted hip-ep archive is missing");
    TEST_REQUIRE(fixture.downloads == 1);
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
    TEST_REQUIRE(std::filesystem::is_empty(fixture.staging_root()));
}

void TestAutoInstallCleansStagingWhenTarRejectsAnInvalidArchive() {
    RuntimeInstallFixture fixture;
    auto hooks = fixture.Hooks();
    hooks.extract_archive = flm::oga::testing::ExtractHipEpArchiveWithTar;

    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks); });
    RequireContains(text, "tar.exe failed to extract");
    TEST_REQUIRE(fixture.downloads == 1);
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
    TEST_REQUIRE(std::filesystem::is_empty(fixture.staging_root()));
}

void TestAutoInstallChecksFreeSpaceBeforeDownloading() {
    RuntimeInstallFixture fixture;
    auto hooks = fixture.Hooks();
    hooks.space = [](const std::filesystem::path&) {
        return std::filesystem::space_info{0, 0, 0};
    };

    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks); });
    RequireContains(text, "not enough free space under %LOCALAPPDATA%");
    TEST_REQUIRE(fixture.downloads == 0);
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
}

void TestValidExternalPackagesBypassAutoInstall() {
    RuntimeInstallFixture fixture;
    TempDir explicit_root;
    TempDir programs;
    MakePackage(explicit_root.path);
    MakePackage(programs.path / "hip-ep" / "0.5.2");
    const auto hooks = fixture.Hooks();

    const auto explicit_package = flm::oga::EnsureHipEpPackageForTest(
        fixture.environment(explicit_root.path), hooks);
    TEST_REQUIRE(explicit_package.source == "HIPEP_PKG_ROOT");
    TEST_REQUIRE(explicit_package.bin == explicit_root.path / "bin");

    const auto discovered_package = flm::oga::EnsureHipEpPackageForTest(
        Environment({}, fixture.local.path, programs.path), hooks);
    TEST_REQUIRE(discovered_package.source == "%ProgramFiles%\\hip-ep\\0.5.2");
    TEST_REQUIRE(discovered_package.bin == programs.path / "hip-ep" / "0.5.2" / "bin");
    TEST_REQUIRE(fixture.downloads == 0);
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
}

void TestAutoInstallRepairsAnInstallFromAnotherArchive() {
    RuntimeInstallFixture fixture;
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()).bin ==
                 fixture.final_dir());
    const auto marker_path = fixture.final_dir() / ".flm-hipep-install.json";
    const std::string other_archive_marker = R"({"owner":"FastFlowLM","schema":"flm-hipep-install/v1","runtime":"hip-ep","version":")" +
                                             fixture.release.version +
                                             R"(","archive_sha256":"another-archive"})";
    Touch(marker_path, other_archive_marker);
    std::filesystem::remove(fixture.final_dir() / "onnxruntime.dll");

    const auto repaired = flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks());
    TEST_REQUIRE(repaired.bin == fixture.final_dir());
    TEST_REQUIRE(fixture.downloads == 1);
    RequireContains(ReadText(marker_path), fixture.release.sha256);
    std::vector<std::string> quarantined_markers;
    for (const auto& entry : std::filesystem::directory_iterator(fixture.quarantine_root())) {
        quarantined_markers.push_back(ReadText(entry.path() / ".flm-hipep-install.json"));
    }
    TEST_REQUIRE(quarantined_markers == std::vector<std::string>{other_archive_marker});
}

void TestAutoInstallDoesNotReplaceAnInstallForAnotherVersion() {
    RuntimeInstallFixture fixture;
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()).bin ==
                 fixture.final_dir());
    const auto marker_path = fixture.final_dir() / ".flm-hipep-install.json";
    const std::string other_version_marker =
        R"({"owner":"FastFlowLM","schema":"flm-hipep-install/v1","runtime":"hip-ep","version":"0.0.1","archive_sha256":")" +
        fixture.release.sha256 + R"("})";
    Touch(marker_path, other_version_marker);
    std::filesystem::remove(fixture.final_dir() / "onnxruntime.dll");

    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()); });
    RequireContains(text, "refusing to replace");
    TEST_REQUIRE(ReadText(marker_path) == other_version_marker);
    TEST_REQUIRE(fixture.downloads == 1);
}

// ---- flm uninstall hipep ----------------------------------------------------

std::string MarkerFor(const std::string& version) {
    return R"({"owner":"FastFlowLM","schema":"flm-hipep-install/v1","runtime":"hip-ep","version":")" + version +
           R"(","archive_sha256":"any"})";
}

/// \brief uninstall from the fixture's %LOCALAPPDATA%, require the result, and return what it logged
std::string Uninstall(const RuntimeInstallFixture& fixture, bool clean,
                      const flm::oga::PackageEnvironment& environment = {}) {
    flm::oga::HipEpInstallHooks hooks;
    hooks.release = fixture.release;
    std::string log;
    hooks.log = [&log](std::string_view line) { log.append(line).append("\n"); };
    TEST_REQUIRE(flm::oga::UninstallHipEpPackage(environment ? environment : fixture.environment(), hooks) ==
                 clean);
    return log;
}

void TestUninstallRemovesEveryManagedRuntimeAndTheInstallersFiles() {
    RuntimeInstallFixture fixture;
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()).bin ==
                 fixture.final_dir());
    const auto older = fixture.local.path / "hip-ep" / "flm-8.8.8";
    MakeManagedRuntimeLayout(older);
    Touch(older / ".flm-hipep-install.json", MarkerFor("8.8.8"));
    Touch(fixture.staging_root() / "runtime-1-2" / "partial.txt");
    Touch(fixture.quarantine_root() / "broken-runtime-1-2" / "onnxruntime.dll");

    const std::string log = Uninstall(fixture, true);
    RequireContains(log, "Removed hip-ep 9.9.9");
    RequireContains(log, "Removed hip-ep 8.8.8");
    RequireContains(log, "Removed the installer's files");
    RequireContains(log, "`flm remove <model_tag>` removes one");
    TEST_REQUIRE(!std::filesystem::exists(fixture.local.path / "hip-ep"));
    TEST_REQUIRE(!std::filesystem::exists(fixture.local.path / "hip-ep-install"));

    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()).bin ==
                 fixture.final_dir());
    TEST_REQUIRE(fixture.downloads == 2);
}

void TestUninstallLeavesEveryPackageFlmDidNotInstall() {
    RuntimeInstallFixture fixture;
    TempDir explicit_root;
    TempDir programs;
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()).bin ==
                 fixture.final_dir());
    const auto unzipped = fixture.local.path / "hip-ep" / "0.5.2";
    const auto unmarked = fixture.local.path / "hip-ep" / "flm-1.0.0";
    const auto misnamed = fixture.local.path / "hip-ep" / "flm-2.0.0";
    const auto program_files = programs.path / "hip-ep" / "0.5.2";
    for (const auto& root : {unzipped, unmarked, misnamed, program_files, explicit_root.path}) MakePackage(root);
    Touch(misnamed / ".flm-hipep-install.json", MarkerFor("3.0.0"));

    const std::string log =
        Uninstall(fixture, true, Environment(explicit_root.path, fixture.local.path, programs.path));
    RequireContains(log, "Removed hip-ep 9.9.9");
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
    for (const auto& root : {unzipped, unmarked, misnamed, program_files, explicit_root.path}) {
        TEST_REQUIRE(std::filesystem::is_regular_file(root / "bin" / "onnxruntime.dll"));
    }
    RequireContains(log, "Left the package HIPEP_PKG_ROOT names in place: " + Text(explicit_root.path));
    for (const auto& root : {unzipped, unmarked, misnamed, program_files}) {
        RequireContains(log, "Left " + Text(root) + " in place: flm did not install it");
    }
}

void TestUninstallRemovesNothingWhileAProcessHasTheRuntimeLoaded() {
    RuntimeInstallFixture fixture;
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()).bin ==
                 fixture.final_dir());
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(fixture.local.path)) {
        files.push_back(entry.path());
    }
    // onnxruntime-genai.dll is a copy of version.dll, so this process can load it
    std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)> loaded(
        LoadLibraryW((fixture.final_dir() / "onnxruntime-genai.dll").c_str()), &FreeLibrary);
    TEST_REQUIRE(loaded != nullptr);

    const std::string log = Uninstall(fixture, false);
    RequireContains(log, "hip-ep 9.9.9 is in use, so nothing was removed");
    RequireContains(log, Text(fixture.final_dir() / "onnxruntime-genai.dll"));
    for (const auto& file : files) TEST_REQUIRE(std::filesystem::exists(file));

    loaded.reset();
    RequireContains(Uninstall(fixture, true), "Removed hip-ep 9.9.9");
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
}

void TestUninstallSeesARuntimeInUseThroughItsBinDirectory() {
    RuntimeInstallFixture fixture;
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks(ExtractBinRuntime)).bin ==
                 fixture.final_dir() / "bin");
    const auto genai = fixture.final_dir() / "bin" / "onnxruntime-genai.dll";
    std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&FreeLibrary)> loaded(LoadLibraryW(genai.c_str()),
                                                                                  &FreeLibrary);
    TEST_REQUIRE(loaded != nullptr);

    const std::string log = Uninstall(fixture, false);
    RequireContains(log, "hip-ep 9.9.9 is in use, so nothing was removed");
    RequireContains(log, Text(genai));
    TEST_REQUIRE(std::filesystem::is_regular_file(genai));

    loaded.reset();
    RequireContains(Uninstall(fixture, true), "Removed hip-ep 9.9.9");
    TEST_REQUIRE(!std::filesystem::exists(fixture.final_dir()));
}

void TestUninstallRemovesNothingWhileAnInstallRuns() {
    RuntimeInstallFixture fixture;
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()).bin ==
                 fixture.final_dir());
    // the lock another flm holds while it installs a version this one does not know
    const auto lock_path = fixture.local.path / "hip-ep-install" / "locks" / "7.7.7.lock";
    std::filesystem::create_directories(lock_path.parent_path());
    std::unique_ptr<void, decltype(&CloseHandle)> lock(
        CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr),
        &CloseHandle);
    TEST_REQUIRE(lock.get() != INVALID_HANDLE_VALUE);

    RequireContains(Uninstall(fixture, false),
                    "Another flm process is installing hip-ep 7.7.7, so nothing was removed");
    TEST_REQUIRE(std::filesystem::is_regular_file(fixture.final_dir() / ".flm-hipep-install.json"));
    TEST_REQUIRE(std::filesystem::is_directory(fixture.local.path / "hip-ep-install" / "cache"));

    lock.reset();
    RequireContains(Uninstall(fixture, true), "Removed hip-ep 9.9.9");
    TEST_REQUIRE(!std::filesystem::exists(fixture.local.path / "hip-ep-install"));
}

void TestUninstallWithNothingInstalledChangesNothing() {
    RuntimeInstallFixture fixture;
    RequireContains(Uninstall(fixture, true), "No hip-ep that flm installed is under");
    TEST_REQUIRE(std::filesystem::is_empty(fixture.local.path));
    RequireContains(RequireThrows<std::runtime_error>([&] { Uninstall(fixture, true, Environment({}, {}, {})); }),
                    "%LOCALAPPDATA% is not set");
}

void TestUninstallRemovesWhatAFailedInstallLeft() {
    RuntimeInstallFixture fixture;
    auto hooks = fixture.Hooks([](const std::filesystem::path&, const std::filesystem::path&) {
        throw std::runtime_error("extractor failed");
    });
    RequireThrows<std::runtime_error>([&] { flm::oga::EnsureHipEpPackageForTest(fixture.environment(), hooks); });
    TEST_REQUIRE(std::filesystem::is_regular_file(fixture.local.path / "hip-ep-install" / "cache" /
                                                  fixture.release.archive_name));

    RequireContains(Uninstall(fixture, true), "Removed the installer's files");
    TEST_REQUIRE(std::filesystem::is_empty(fixture.local.path));
}

void TestUninstallRemovesFilesPastMaxPath() {
    RuntimeInstallFixture fixture;
    TEST_REQUIRE(flm::oga::EnsureHipEpPackageForTest(fixture.environment(), fixture.Hooks()).bin ==
                 fixture.final_dir());
    // hipBLASLt's kernel files have long names, and a long %LOCALAPPDATA% takes them past MAX_PATH
    const std::wstring folder(100, L'k');
    std::vector<std::filesystem::path> deep;
    for (const auto& root : {fixture.final_dir() / "hipblaslt" / "library", fixture.staging_root() / "runtime-1-2"}) {
        deep.push_back(std::filesystem::path(LR"(\\?\)" + root.native()) / folder / folder / "TensileLibrary.dat");
        TEST_REQUIRE(deep.back().native().size() > MAX_PATH + 4);
        Touch(deep.back(), "kernel");
        TEST_REQUIRE(std::filesystem::is_regular_file(deep.back()));
    }

    const std::string log = Uninstall(fixture, true);
    RequireContains(log, "Removed hip-ep 9.9.9");
    RequireContains(log, "Removed the installer's files");
    for (const auto& file : deep) TEST_REQUIRE(!std::filesystem::exists(file));
    TEST_REQUIRE(std::filesystem::is_empty(fixture.local.path));
}

// ---- backend checks that run before hip-ep is loaded ------------------------

/// \brief a model directory with just the files the backend reads before loading hip-ep
struct PackageDir {
    TempDir dir;
    LM_Config config;
    /// \param model_extra more members of genai_config.json's model, each after a comma
    /// \param type genai_config.json's model type
    explicit PackageDir(std::uint32_t vocab = kVocab, const char* eos_text = "<|im_end|>",
                        const std::string& model_extra = "", const std::string& type = "qwen3_5") {
        Touch(dir.path / "genai_config.json",
              R"({"model":{"type":")" + type + R"(","vocab_size":)" + std::to_string(kVocab) +
                  R"(,"context_length":128,"eos_token_id":[7])" + model_extra + "}}");
        Touch(dir.path / "tokenizer_config.json",
              std::string(R"({"bos_token":null,"eos_token":")") + eos_text + R"("})");
        Touch(dir.path / "tokenizer.json", R"({"added_tokens":[{"id":5,"content":"<|im_end|>"}]})");
        // a patch row of in_channels * temporal_patch_size * patch_size^2 = kPatchValues
        config._json_config = {
            {"vocab_size", vocab},
            {"vision_config", {{"patch_size", 1}, {"temporal_patch_size", 2}, {"in_channels", 2}}}};
    }
    flm::backend::BackendContext Context(std::uint32_t length = 64, bool preemption = false) const {
        flm::backend::BackendContext context;
        context.model_path = dir.path.string();
        context.config = &config;
        context.context_length = length;
        context.enable_preemption = preemption;
        return context;
    }
};

void TestTheBackendRejectsWhatThePackageCannotRun() {
    const auto factory = flm::oga::hipep_factory();
    PackageDir package;
    RequireContains(RequireThrows<std::invalid_argument>([&] { factory(package.Context(64, true)); }),
                    "does not support preemption");
    RequireContains(RequireThrows<std::out_of_range>([&] { factory(package.Context(0)); }),
                    "context length must be in 1..128");
    RequireThrows<std::out_of_range>([&] { factory(package.Context(129)); });

    PackageDir wider(kVocab + 1);
    RequireContains(RequireThrows<std::runtime_error>([&] { factory(wider.Context()); }),
                    "differs from genai_config.json vocab_size");

    PackageDir unknown_eos(kVocab, "<|unknown|>");
    RequireContains(RequireThrows<std::runtime_error>([&] { factory(unknown_eos.Context()); }),
                    "tokenizer.json has no id for eos_token <|unknown|>");

    PackageDir unnamed_tokens(kVocab, "<|im_end|>", R"(,"vision":{"spatial_merge_size":2})");
    RequireContains(RequireThrows<std::runtime_error>([&] { factory(unnamed_tokens.Context()); }),
                    "has a vision model but does not state image_token_id");
}

constexpr const char* kVisionModel =
    R"(,"image_token_id":40,"vision_start_token_id":41,"vision":{"spatial_merge_size":2})";

void TestTheBackendRunsThePackagesImages() {
    g_fake = FakeOga{};
    auto api = flm::oga::OgaApi::GetOrCreateWith([] { return FakeApi(); });
    PackageDir package(kVocab, "<|im_end|>", kVisionModel);
    auto backend = flm::oga::hipep_factory()(package.Context(64));
    // OGA 0.17 cannot rewind, so a restored checkpoint replays
    TEST_REQUIRE(!backend->keeps_state_on_restore());
    TEST_REQUIRE(backend->matches_token_prefixes());
    const auto image = Image(2, 2);
    flm::oga::OgaVisionInput vision{{image}};
    std::vector<int> prompt = WithImage({1}, image, {2});
    backend->engine().prefill(prompt, &vision);
    // the image runs in the prompt's own SetInputs, with no warm-up before it
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
    TEST_REQUIRE(g_fake.set_inputs[0].ids == prompt);
    TEST_REQUIRE(g_fake.set_inputs[0].pixel_shape == (std::vector<std::int64_t>{4, 4}));
    TEST_REQUIRE(backend->replayed_tokens() == 0);
}

void TestGemma4UnifiedSkipsGraphCaptureAndKeepsThePackagesPresentBuffer() {
    g_fake = FakeOga{};
    const auto api = FakeApi();
    PackageDir package(kVocab, "<|im_end|>",
                       R"(,"image_token_id":40,"vision":{"filename":"vision_encoder/model.onnx"})",
                       "gemma4_unified");
    TEST_REQUIRE(flm::oga::OpenModel(*api, package.dir.path) != nullptr);
    TEST_REQUIRE(g_fake.overlays.size() == 2);
    TEST_REQUIRE(g_fake.overlays[1].find("past_present_share_buffer") == std::string::npos);
    RequireContains(g_fake.overlays[1], R"("enable_graph_capture":"0")");
    RequireContains(g_fake.overlays[1], R"("hip_graph_enable":"0")");
    TEST_REQUIRE(g_fake.provider_options.size() == 6);
    for (const char* key : {"profile", "enable_graph_capture", "hip_graph_enable"}) {
        const auto matches = std::count_if(g_fake.provider_options.begin(), g_fake.provider_options.end(),
                                            [&](const FakeOga::ProviderOption& option) {
                                                return option.key == key;
                                            });
        TEST_REQUIRE(matches == 2);
    }
}

void TestAnotherModelTypeTakesOnlyTheSessionOverlay() {
    g_fake = FakeOga{};
    const auto api = FakeApi();
    PackageDir package;
    TEST_REQUIRE(flm::oga::OpenModel(*api, package.dir.path) != nullptr);
    TEST_REQUIRE(g_fake.overlays.size() == 1);
    TEST_REQUIRE(g_fake.provider_options.empty());
}

void TestTheGemma4UnifiedPackageStillRunsTextWithoutAVisionStartToken() {
    g_fake = FakeOga{};
    auto api = flm::oga::OgaApi::GetOrCreateWith([] { return FakeApi(); });
    PackageDir package(kVocab, "<|im_end|>",
                       R"(,"image_token_id":40,"vision":{"filename":"vision_encoder/model.onnx"})",
                       "gemma4_unified");
    auto backend = flm::oga::hipep_factory()(package.Context(64));
    std::vector<int> text{1, 2};
    backend->engine().prefill(text);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2}));
    const auto image = Image(2, 2);
    flm::oga::OgaVisionInput vision{{image}};
    std::vector<int> prompt = WithImage({1}, image, {2});
    RequireContains(RequireThrows<std::invalid_argument>([&] { backend->engine().prefill(prompt, &vision); }),
                    "does not run a vision payload");
}

void TestTheBackendRunsTheTextOfAnotherTypesVisionPackage() {
    g_fake = FakeOga{};
    auto api = flm::oga::OgaApi::GetOrCreateWith([] { return FakeApi(); });
    // a Gemma 4 package names its image token, and neither a vision start nor a merge size
    PackageDir package(kVocab, "<|im_end|>",
                       R"(,"image_token_id":40,"vision":{"filename":"vision_encoder/model.onnx"})", "gemma4");
    auto backend = flm::oga::hipep_factory()(package.Context(64));
    const auto image = Image(2, 2);
    flm::oga::OgaVisionInput vision{{image}};
    std::vector<int> prompt = WithImage({1}, image, {2});
    RequireContains(RequireThrows<std::invalid_argument>([&] { backend->engine().prefill(prompt, &vision); }),
                    "does not run a vision payload");
    std::vector<int> text{1, 2};
    backend->engine().prefill(text);
    TEST_REQUIRE(g_fake.set_inputs.empty());
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2}));
}

/// \brief a phi3v package as OGA's builder writes one for MiniCPM-V, with the upstream config.json beside it
/// \note A patch is 2 channels of 2x2 pixels, as PackedView makes them.
struct MiniCpmPackageDir : PackageDir {
    /// \param downsample_mode config.json's downsample_mode, nullptr for none
    explicit MiniCpmPackageDir(const char* downsample_mode = "16x")
        : PackageDir(kVocab, "<|im_end|>",
                     R"(,"image_token_id":40,"vision":{"filename":"vision_encoder/model.onnx",)"
                     R"("config_filename":"image_processor.json"})",
                     "phi3v") {
        config._json_config["model_type"] = "minicpmv4_7";
        if (downsample_mode) config._json_config["downsample_mode"] = downsample_mode;
        config._json_config["vision_config"] = {{"patch_size", kPackedPatch}, {"num_channels", kPackedChannels}};
    }
};

void TestTheBackendRunsAMiniCpmPackagesViews() {
    auto api = flm::oga::OgaApi::GetOrCreateWith([] { return FakeApi(); });
    {
        // 16x: one image token for 4x4 patches
        g_fake = FakeOga{};
        MiniCpmPackageDir package;
        auto backend = flm::oga::hipep_factory()(package.Context(64));
        const auto whole = PackedView(4, 8, 100);
        const auto slice = PackedView(4, 4, 1000);
        flm::oga::OgaVisionInput vision{{whole, slice}};
        // as the placeholder has them: no vision start token, and the views apart
        std::vector<int> prompt = Concat(Concat({1}, ImageRun(2)), Concat({2}, Concat(ImageRun(1), {3})));
        backend->engine().prefill(prompt, &vision);
        TEST_REQUIRE(g_fake.set_inputs.size() == 1);
        const auto& run = g_fake.set_inputs[0];
        TEST_REQUIRE(run.ids == prompt);
        TEST_REQUIRE(run.pixel_shape ==
                     (std::vector<std::int64_t>{1, kPackedChannels, kPackedPatch, 48 * kPackedPatch}));
        TEST_REQUIRE(run.pixels == PackedPixelsOf({whole, slice}));
        TEST_REQUIRE(run.sizes == (std::vector<std::int32_t>{4, 8, 4, 4}));
        TEST_REQUIRE(run.image_tokens == (std::vector<std::int64_t>{3}));
        // text alone runs as tokens, without an image batch
        backend->engine().clear_context();
        std::vector<int> text{1, 2};
        backend->engine().prefill(text);
        TEST_REQUIRE(g_fake.set_inputs.size() == 1);
        TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2}));
    }
    {
        // 4x: one image token for 2x2 patches
        g_fake = FakeOga{};
        MiniCpmPackageDir package("4x");
        auto backend = flm::oga::hipep_factory()(package.Context(64));
        const auto view = PackedView(2, 4, 100);
        flm::oga::OgaVisionInput vision{{view}};
        std::vector<int> prompt = Concat({1}, Concat(ImageRun(2), {2}));
        backend->engine().prefill(prompt, &vision);
        TEST_REQUIRE(g_fake.set_inputs.size() == 1);
        TEST_REQUIRE(g_fake.set_inputs[0].sizes == (std::vector<std::int32_t>{2, 4}));
        TEST_REQUIRE(g_fake.set_inputs[0].image_tokens == (std::vector<std::int64_t>{2}));
    }
}

void TestAMiniCpmPackageMustStateItsImageGeometry() {
    g_fake = FakeOga{};
    auto api = flm::oga::OgaApi::GetOrCreateWith([] { return FakeApi(); });
    const auto factory = flm::oga::hipep_factory();
    const auto refused = [&](const PackageDir& package) {
        return RequireThrows<std::runtime_error>([&] { factory(package.Context(64)); });
    };
    MiniCpmPackageDir no_mode(nullptr);
    RequireContains(refused(no_mode), "config.json must state downsample_mode (16x or 4x) and vision_config.patch_size");
    MiniCpmPackageDir other_mode("8x");
    RequireContains(refused(other_mode), "config.json must state downsample_mode");
    MiniCpmPackageDir no_patch;
    no_patch.config._json_config["vision_config"].erase("patch_size");
    RequireContains(refused(no_patch), "config.json must state downsample_mode");
    PackageDir no_token(kVocab, "<|im_end|>", R"(,"vision":{"filename":"vision_encoder/model.onnx"})", "phi3v");
    no_token.config._json_config["model_type"] = "minicpmv4_7";
    no_token.config._json_config["downsample_mode"] = "16x";
    RequireContains(refused(no_token), "has a vision model but does not state image_token_id");
}

void TestOnlyABackendRegisteredForBatchesHasTheBatchInterface() {
    using flm::backend::BackendFeature;
    // a backend states no feature unless its registration names one
    TEST_REQUIRE(!flm::backend::BackendTraits{}.features.has(BackendFeature::kChatBatch));
    TEST_REQUIRE(!flm::oga::hipep_traits().features.has(BackendFeature::kChatBatch));
    TEST_REQUIRE(flm::oga::hipep_traits(BackendFeature::kChatBatch).features.has(BackendFeature::kChatBatch));

    g_fake = FakeOga{};
    auto api = flm::oga::OgaApi::GetOrCreateWith(
        [] { return FakeApi(FakeSymbols(), {"test", {}, {0, 19, 0, 0}}); });
    MiniCpmPackageDir package;
    // Registered without the feature, the same package on the same OGA gets a backend with no
    // batch interface: a frontend finds nothing to run a batch with.
    auto plain = flm::oga::hipep_factory()(package.Context(64));
    TEST_REQUIRE(dynamic_cast<flm::backend::BatchBackend*>(plain.get()) == nullptr);
    plain.reset();

    // the traits of the registration, as BackendRegistry::create gives them to the factory
    auto registered = package.Context(64);
    registered.traits = flm::oga::hipep_traits(BackendFeature::kChatBatch);
    auto backend = flm::oga::hipep_factory()(registered);
    auto* batch = dynamic_cast<flm::backend::BatchBackend*>(backend.get());
    TEST_REQUIRE(batch != nullptr);
    TEST_REQUIRE(batch->batch_rows() >= 1);
    // one row of text, which goes on with 9 and ends when it is asked again
    int asked = 0;
    batch->run_batch({{{1, 2}, nullptr}}, [&](std::size_t row, const float*, std::size_t count) -> std::optional<int> {
        TEST_REQUIRE(row == 0);
        TEST_REQUIRE(count == kVocab);
        return asked++ ? std::optional<int>() : std::optional<int>(9);
    });
    TEST_REQUIRE(asked == 2);
    TEST_REQUIRE(g_fake.last_batch_size == 1.0);
    TEST_REQUIRE(g_fake.generated == (std::vector<Tokens>{{9}}));
    // the batch's generator is gone, and the backend is the one conversation's as before
    TEST_REQUIRE(g_fake.generators_live == 0);
    std::vector<int> text{1, 2};
    backend->engine().prefill(text);
    TEST_REQUIRE(g_fake.generators_live == 1);
}

void TestAnotherPhi3vPackageRunsText() {
    g_fake = FakeOga{};
    auto api = flm::oga::OgaApi::GetOrCreateWith([] { return FakeApi(); });
    // phi3v is OGA's type for any vision, embedding and decoder pipeline: config.json names the model
    MiniCpmPackageDir package;
    package.config._json_config["model_type"] = "phi3_v";
    auto backend = flm::oga::hipep_factory()(package.Context(64));
    const auto view = PackedView(4, 4, 100);
    flm::oga::OgaVisionInput vision{{view}};
    std::vector<int> prompt = Concat({1}, Concat(ImageRun(1), {2}));
    RequireContains(RequireThrows<std::invalid_argument>([&] { backend->engine().prefill(prompt, &vision); }),
                    "does not run a vision payload");
    std::vector<int> text{1, 2};
    backend->engine().prefill(text);
    TEST_REQUIRE(g_fake.set_inputs.empty());
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{1, 2}));
}

void TestAGemma3PackageGivesItsTextAnEmptyImageBatch() {
    g_fake = FakeOga{};
    auto api = flm::oga::OgaApi::GetOrCreateWith([] { return FakeApi(); });
    PackageDir package(kVocab, "<|im_end|>",
                       R"(,"image_token_id":40,"vision":{"filename":"vision.onnx"})", "gemma3");
    auto backend = flm::oga::hipep_factory()(package.Context(64));
    std::vector<int> text{1, 2};
    backend->engine().prefill(text);
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
    TEST_REQUIRE(g_fake.set_inputs[0].ids == text);
    TEST_REQUIRE(g_fake.set_inputs[0].pixel_shape == (std::vector<std::int64_t>{1, 0, 0}));
    TEST_REQUIRE(g_fake.set_inputs[0].pixels.empty());
    // the generator runs on with tokens alone
    backend->engine().forward(3);
    TEST_REQUIRE(g_fake.set_inputs.size() == 1);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{3}));
    // a prompt that leaves the history gets a new generator, and the batch again
    backend->engine().clear_context();
    std::vector<int> other{1, 5};
    backend->engine().prefill(other);
    TEST_REQUIRE(g_fake.set_inputs.size() == 2);
    TEST_REQUIRE(g_fake.set_inputs[1].ids == other);
}

void TestABackendOnOga019KeepsItsStateOnRestore() {
    g_fake = FakeOga{};
    auto api = flm::oga::OgaApi::GetOrCreateWith(
        [] { return FakeApi(FakeSymbols(), {"test", {}, {0, 19, 0, 0}}); });
    PackageDir package;
    auto backend = flm::oga::hipep_factory()(package.Context(64));
    TEST_REQUIRE(backend->keeps_state_on_restore());
}

void TestTheBackendSaysHowToGetHipep() {
    // HIPEP_PKG_ROOT names a folder that does not exist, so the outcome does not depend on
    // what hip-ep this machine has installed, and the real environment is what is read.
    TempDir missing;
    const std::string absent = (missing.path / "absent").string();
    _putenv_s("HIPEP_PKG_ROOT", absent.c_str());
    PackageDir package;
    const auto text = RequireThrows<std::runtime_error>(
        [&] { flm::oga::hipep_factory()(package.Context()); });
    _putenv_s("HIPEP_PKG_ROOT", "");
    RequireContains(text, "HIPEP_PKG_ROOT: '" + absent + "' is not a directory");
    RequireContains(text, "Install hip-ep 0.5.3 or later");
}

void TestConstructionDoesNotRunInference() {
    g_fake = FakeOga{};
    auto engine = Construct();
    TEST_REQUIRE(g_fake.generators_created == 0);
    TEST_REQUIRE(g_fake.appends.empty());
}

void TestBackendCapacityTracksContextUpdates() {
    g_fake = FakeOga{};
    auto api = flm::oga::OgaApi::GetOrCreateWith([] { return FakeApi(); });
    PackageDir package;
    auto backend = flm::oga::hipep_factory()(package.Context(32));
    TEST_REQUIRE(backend->max_decode_length() == 31);
    backend->engine().update_max_length(64);
    TEST_REQUIRE(backend->max_decode_length() == 63);
    backend->engine().update_max_length(16);
    TEST_REQUIRE(backend->max_decode_length() == 15);
}

void TestPrefillAndCheckpointFetchLogitsOnce() {
    auto engine = MakeSlotsEngine(2, 64);

    // 1. Cold 2-chunk prefill + checkpoint(): GetLogits called exactly once.
    std::vector<int> full{1, 2, 3, 4, 5, 6};
    std::vector<int> chunk1{1, 2, 3, 4};
    std::vector<int> chunk2{5, 6};
    engine->expect_prefill(full);
    engine->skip_next_logits();
    const auto skipped = engine->prefill(chunk1);
    TEST_REQUIRE(skipped.size() == 0);
    TEST_REQUIRE(g_fake.get_logits_calls == 0);
    RequireRan(engine->prefill(chunk2), full);
    TEST_REQUIRE(g_fake.get_logits_calls == 1);
    TEST_REQUIRE(engine->checkpoint() == 6);
    TEST_REQUIRE(g_fake.get_logits_calls == 1);

    // Exact retry after decoding rewinds and returns snapshot_logits with 0 extra GetLogits calls.
    RequireRan(engine->forward(7), {1, 2, 3, 4, 5, 6, 7});
    TEST_REQUIRE(g_fake.get_logits_calls == 2);
    engine->clear_context();
    std::vector<int> retry = full;
    RequireRan(engine->prefill(retry), full);
    TEST_REQUIRE(engine->checkpoint() == 6);
    TEST_REQUIRE(g_fake.get_logits_calls == 2);

    // 2. Preamble forward() with skip_next_logits() skips GetLogits; sampled forward() fetches it.
    engine->skip_next_logits();
    TEST_REQUIRE(engine->forward(8).size() == 0);
    TEST_REQUIRE(g_fake.get_logits_calls == 2);
    RequireRan(engine->forward(9), {1, 2, 3, 4, 5, 6, 8, 9});
    TEST_REQUIRE(g_fake.get_logits_calls == 3);

    // 3. Warm 2-chunk continuation + checkpoint(): GetLogits called once.
    const int before_warm = g_fake.get_logits_calls;
    std::vector<int> w1{10, 11};
    std::vector<int> w2{12, 13};
    engine->skip_next_logits();
    TEST_REQUIRE(engine->prefill(w1).size() == 0);
    TEST_REQUIRE(g_fake.get_logits_calls == before_warm);
    RequireRan(engine->prefill(w2), {1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13});
    TEST_REQUIRE(engine->checkpoint() == 12);
    TEST_REQUIRE(g_fake.get_logits_calls == before_warm + 1);

    // 4. Second conversation slot 1-chunk prefill + checkpoint(): GetLogits called once.
    const int before_slot2 = g_fake.get_logits_calls;
    RequireRan(NewPrompt(*engine, {20, 21, 22}), {20, 21, 22});
    TEST_REQUIRE(g_fake.get_logits_calls == before_slot2 + 1);

    // 5. Same-sequence re-prefill reuses cached last_logits with 0 extra GetLogits calls.
    engine->clear_context();
    std::vector<int> same{20, 21, 22};
    RequireRan(engine->prefill(same), same);
    TEST_REQUIRE(g_fake.get_logits_calls == before_slot2 + 1);

    // 5b. forward() invalidates last_logits so re-prefilling A+x fetches fresh logits for A+x.
    RequireRan(engine->forward(23), {20, 21, 22, 23});
    engine->clear_context();
    std::vector<int> same_plus{20, 21, 22, 23};
    RequireRan(engine->prefill(same_plus), same_plus);

    // 5c. Verified engine (>=8-token unsplit prompt already passed) makes 0 GetLogits on cold
    //     2-chunk prefill chunk 1 even when chunk 1 has >=8 tokens.
    auto verified = MakeSlotsEngine(2, 64);
    RequireRan(NewPrompt(*verified, {1, 2, 3, 4, 5, 6, 7, 8}), {1, 2, 3, 4, 5, 6, 7, 8});
    const int before_cold_8 = g_fake.get_logits_calls;
    verified->clear_context();
    std::vector<int> long_full{10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    std::vector<int> long_c1(long_full.begin(), long_full.begin() + 8);
    std::vector<int> long_c2(long_full.begin() + 8, long_full.end());
    verified->expect_prefill(long_full);
    verified->skip_next_logits();
    TEST_REQUIRE(verified->prefill(long_c1).size() == 0);
    TEST_REQUIRE(g_fake.get_logits_calls == before_cold_8);
    RequireRan(verified->prefill(long_c2), long_full);
    TEST_REQUIRE(verified->checkpoint() == 10);
    TEST_REQUIRE(g_fake.get_logits_calls == before_cold_8 + 1);

    // 6. Staged image prompt + checkpoint() calls GetLogits once, and prefix-reuse invalidates
    //    cached last_logits; skip_next_logits() works on both Rebuild and found paths.
    auto staged_engine = MakeSlotsEngine(2, 64);
    const int before_staged = g_fake.get_logits_calls;
    RequireState(RunStagedPrompt(*staged_engine), 3, 9, 24);
    TEST_REQUIRE(g_fake.get_logits_calls == before_staged + 1);

    // Staged Rebuild with skip_next_logits() skips GetLogits; checkpoint() then fetches once.
    const int before_staged_skip = g_fake.get_logits_calls;
    g_fake.processor_ids = {11, 12, 13};
    std::vector<int> s_ids = staged_engine->StagePromptImages("see <image>", {"JPEGFAKE"});
    staged_engine->clear_context();
    staged_engine->skip_next_logits();
    TEST_REQUIRE(staged_engine->prefill(s_ids).size() == 0);
    TEST_REQUIRE(g_fake.get_logits_calls == before_staged_skip);
    TEST_REQUIRE(staged_engine->checkpoint() == 3);
    TEST_REQUIRE(g_fake.get_logits_calls == before_staged_skip + 1);

    // Staged prefix-reuse (`found` branch) with skip_next_logits() invalidates last_logits so
    // checkpoint() fetches the new tail logits (5, 15, 65) rather than stale (3, 13, 36).
    const int before_staged_found = g_fake.get_logits_calls;
    const std::size_t set_inputs_before_found = g_fake.set_inputs.size();
    g_fake.processor_ids = {11, 12, 13, 14, 15};
    std::vector<int> s_ext = staged_engine->StagePromptImages("see <image> more", {"JPEGFAKE"});
    staged_engine->clear_context();
    staged_engine->skip_next_logits();
    TEST_REQUIRE(staged_engine->prefill(s_ext).size() == 0);
    TEST_REQUIRE(g_fake.set_inputs.size() == set_inputs_before_found);
    TEST_REQUIRE(g_fake.appends.back() == (Tokens{14, 15}));
    TEST_REQUIRE(g_fake.get_logits_calls == before_staged_found);
    TEST_REQUIRE(staged_engine->checkpoint() == 5);
    TEST_REQUIRE(g_fake.get_logits_calls == before_staged_found + 1);
    RequireState(staged_engine->forward(16), 6, 16, 81);
    staged_engine->clear_context();
    std::vector<int> retry_ext{11, 12, 13, 14, 15};
    RequireState(staged_engine->prefill(retry_ext), 5, 15, 65);
}

void TestSkipNextLogitsResetsAfterOneCallOrErrorAndPreservesLagunaRecovery() {
    auto engine = MakeSlotsEngine(2, 8);

    // Consumed on validation errors in prefill() and forward().
    engine->skip_next_logits();
    std::vector<int> empty;
    RequireThrows<std::invalid_argument>([&] { engine->prefill(empty); });
    std::vector<int> ok{1, 2};
    RequireRan(engine->prefill(ok), {1, 2});

    engine->skip_next_logits();
    RequireThrows<std::out_of_range>([&] { engine->forward(static_cast<int>(kVocab)); });
    RequireRan(engine->forward(3), {1, 2, 3});

    // Consumed on OGA execution error.
    engine->skip_next_logits();
    g_fake.fail_next_append = "device lost";
    RequireThrows<flm::oga::OgaError>([&] { engine->forward(4); });
    RequireRan(engine->forward(4), {1, 2, 3, 4});

    // Cleared by clear_context(), checkpoint(), restore(), set_context_length(), update_max_length().
    engine->skip_next_logits();
    engine->checkpoint();
    RequireRan(engine->forward(5), {1, 2, 3, 4, 5});

    engine->skip_next_logits();
    TEST_REQUIRE(engine->restore() == 4);
    RequireRan(engine->forward(6), {1, 2, 3, 4, 6});

    engine->skip_next_logits();
    engine->set_context_length(3);
    RequireRan(engine->forward(7), {1, 2, 3, 7});

    engine->skip_next_logits();
    engine->update_max_length(16);
    RequireRan(engine->forward(8), {1, 2, 3, 7, 8});

    engine->skip_next_logits();
    engine->clear_context();
    std::vector<int> fresh{1, 2, 3};
    RequireRan(engine->prefill(fresh), fresh);

    // checkpoint() right after a skipped prefill still fetches logits and saves snapshot_logits.
    auto ckpt_engine = MakeSlotsEngine(1, 16);
    std::vector<int> seq{4, 5, 6};
    ckpt_engine->skip_next_logits();
    TEST_REQUIRE(ckpt_engine->prefill(seq).size() == 0);
    TEST_REQUIRE(g_fake.get_logits_calls == 0);
    TEST_REQUIRE(ckpt_engine->checkpoint() == 3);
    TEST_REQUIRE(g_fake.get_logits_calls == 1);
    RequireRan(ckpt_engine->forward(7), {4, 5, 6, 7});
    ckpt_engine->clear_context();
    std::vector<int> retry_seq{4, 5, 6};
    const int calls_before_retry = g_fake.get_logits_calls;
    RequireRan(ckpt_engine->prefill(retry_seq), {4, 5, 6});
    TEST_REQUIRE(g_fake.get_logits_calls == calls_before_retry);

    // Realistic Laguna 2.1 multi-chunk recovery: >=8-token skipped chunk 1 + <8-token chunk 2.
    // Even though chunk 2 (<8 tokens) would not return all-zero logits on its own, chunk 1
    // probes once on an unverified engine and recovers immediately before chunk 2 runs.
    auto laguna = MakeSlotsEngine(2, 32);
    g_fake.zero_when_unsplit_at_least_8 = true;
    // A short 3-token prompt must NOT mark >=8-token runs as verified.
    std::vector<int> short_ok{20, 21, 22};
    RequireRan(laguna->prefill(short_ok), short_ok);
    laguna->clear_context();
    std::vector<int> c1{1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<int> c2{9, 10, 11};
    laguna->expect_prefill({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    laguna->skip_next_logits();
    TEST_REQUIRE(laguna->prefill(c1).size() == 0);
    RequireRan(laguna->prefill(c2), {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    TEST_REQUIRE(g_fake.generators_created == 3);
    TEST_REQUIRE(g_fake.generators_live == 2);
    TEST_REQUIRE((std::vector<Tokens>(g_fake.appends.end() - 4, g_fake.appends.end()) ==
                  std::vector<Tokens>{{1, 2, 3, 4, 5, 6, 7, 8}, {1}, {2, 3, 4, 5, 6, 7, 8}, {9, 10, 11}}));
    // Subsequent new slot splits immediately without probing.
    laguna->clear_context();
    std::vector<int> next_conv{12, 13, 14, 15, 16, 17, 18, 19};
    RequireRan(laguna->prefill(next_conv), next_conv);
    TEST_REQUIRE((std::vector<Tokens>(g_fake.appends.end() - 2, g_fake.appends.end()) ==
                  std::vector<Tokens>{{12}, {13, 14, 15, 16, 17, 18, 19}}));

    // A later generator whose sampled first run returns all-zero logits still triggers recovery
    // even after an earlier >=8-token generator passed (SOL-1).
    auto mixed = MakeSlotsEngine(2, 32);
    std::vector<int> first_ok{1, 2, 3, 4, 5, 6, 7, 8};
    RequireRan(mixed->prefill(first_ok), first_ok);
    mixed->clear_context();
    g_fake.zero_when_unsplit_at_least_8 = true;
    std::vector<int> second_zero{9, 10, 11, 12, 13, 14, 15, 16};
    RequireRan(mixed->prefill(second_zero), second_zero);
    TEST_REQUIRE((std::vector<Tokens>(g_fake.appends.end() - 2, g_fake.appends.end()) ==
                  std::vector<Tokens>{{9}, {10, 11, 12, 13, 14, 15, 16}}));

    // Multi-slot Laguna race: slot A runs an unsplit short chunk 1 with skip_next_logits(),
    // slot B flips split_first_run_, and resuming slot A (both skipped and non-skipped) must
    // be rejected by ReachOf and rebuilt immediately without appending onto the unsplit slot.
    auto race = MakeSlotsEngine(3, 32);
    g_fake.zero_first_run_logits = true;
    std::vector<int> slot_a{1, 2, 3};
    race->skip_next_logits();
    TEST_REQUIRE(race->prefill(slot_a).size() == 0);
    race->clear_context();
    std::vector<int> slot_a2{4, 5, 6};
    race->skip_next_logits();
    TEST_REQUIRE(race->prefill(slot_a2).size() == 0);
    race->clear_context();
    std::vector<int> slot_b{10, 11, 12};
    RequireRan(race->prefill(slot_b), slot_b);
    // Non-skipped resume of slot A: must take exactly 2 appends ({1}, {2, 3, 4}), never append {4} first.
    race->clear_context();
    const std::size_t appends_before_a = g_fake.appends.size();
    std::vector<int> slot_a_ext{1, 2, 3, 4};
    RequireRan(race->prefill(slot_a_ext), slot_a_ext);
    TEST_REQUIRE(g_fake.appends.size() == appends_before_a + 2);
    TEST_REQUIRE((std::vector<Tokens>(g_fake.appends.end() - 2, g_fake.appends.end()) ==
                  std::vector<Tokens>{{1}, {2, 3, 4}}));
    // Skipped resume of slot A2: ReachOf must still reject the unsplit slot and rebuild split.
    race->clear_context();
    const std::size_t appends_before_a2 = g_fake.appends.size();
    std::vector<int> slot_a2_ext{4, 5, 6, 7};
    race->skip_next_logits();
    TEST_REQUIRE(race->prefill(slot_a2_ext).size() == 0);
    TEST_REQUIRE(g_fake.appends.size() == appends_before_a2 + 2);
    TEST_REQUIRE((std::vector<Tokens>(g_fake.appends.end() - 2, g_fake.appends.end()) ==
                  std::vector<Tokens>{{4}, {5, 6, 7}}));

    // checkpoint() recovery failure cleans up the broken slot (no null generator left in slots_).
    auto ckpt_fail = MakeSlotsEngine(1, 16);
    g_fake.zero_first_run_logits = true;
    std::vector<int> ckpt_seq{1, 2, 3};
    ckpt_fail->skip_next_logits();
    TEST_REQUIRE(ckpt_fail->prefill(ckpt_seq).size() == 0);
    g_fake.fail_next_append = "recovery boom";
    TEST_REQUIRE(ckpt_fail->checkpoint() == 3);
    TEST_REQUIRE(g_fake.generators_live == 0);
    RequireRan(ckpt_fail->forward(4), {1, 2, 3, 4});
    TEST_REQUIRE(g_fake.generators_live == 1);

    // ModelBackend::skip_next_logits() forwards through OgaHipepBackend.
    g_fake = FakeOga{};
    auto api = flm::oga::OgaApi::GetOrCreateWith([] { return FakeApi(); });
    PackageDir package;
    auto backend = flm::oga::hipep_factory()(package.Context(32));
    backend->skip_next_logits();
    std::vector<int> t1{1, 2};
    TEST_REQUIRE(backend->engine().prefill(t1).size() == 0);
    TEST_REQUIRE(g_fake.get_logits_calls == 0);
    RequireRan(backend->engine().forward(3), {1, 2, 3});
    TEST_REQUIRE(g_fake.get_logits_calls == 1);

    // Default ModelBackend::skip_next_logits() stays a no-op (for flm/core backends).
    struct DefaultNoOpBackend final : flm::backend::ModelBackend {
        explicit DefaultNoOpBackend(causal_lm& e) : engine_(e) {}
        causal_lm& engine() override { return engine_; }
        std::string id() const override { return "flm"; }
        causal_lm& engine_;
    };
    auto plain_engine = MakeEngine(32);
    DefaultNoOpBackend noop_backend(*plain_engine);
    flm::backend::ModelBackend& base_ref = noop_backend;
    base_ref.skip_next_logits();
    std::vector<int> p_noop{1, 2};
    RequireRan(base_ref.engine().prefill(p_noop), {1, 2});
    TEST_REQUIRE(g_fake.get_logits_calls == 1);
}

void TestConvertFp32ToBf16MatchesScalarBitForBit() {
    const std::vector<std::uint32_t> specials = {
        0x00000000u, 0x80000000u,                                      // +0, -0
        0x00000001u, 0x007fffffu, 0x80000001u, 0x807fffffu,            // subnormals
        0x00800000u, 0x80800000u,                                      // min normals
        0x3f807fffu, 0x3f808000u, 0x3f808001u,                         // +RNE ties (even)
        0x3f817fffu, 0x3f818000u, 0x3f818001u,                         // +RNE ties (odd)
        0xbf807fffu, 0xbf808000u, 0xbf808001u,                         // -RNE ties (even)
        0xbf817fffu, 0xbf818000u, 0xbf818001u,                         // -RNE ties (odd)
        0x7f7fffffu, 0xff7fffffu,                                      // max normals -> +-Inf
        0x7f800000u, 0xff800000u,                                      // +Inf, -Inf
        0x7f800001u, 0x7fbfffffu, 0x7fc00000u, 0x7fffffffu,            // +sNaN, +qNaN
        0xff800001u, 0xffbfffffu, 0xffc00000u, 0xffffffffu,            // -sNaN, -qNaN
    };

    // Null/empty call is a safe no-op.
    flm::oga::ConvertFp32ToBf16(nullptr, nullptr, 0);

    // Every edge length (all remainders 0..7 mod 8, SIMD chunks + scalar tails) and 248,320 random floats.
    std::mt19937 rng(20261123u);
    std::uniform_int_distribution<std::uint32_t> bits_dist(0u, 0xffffffffu);
    for (const std::size_t n : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4},
                                std::size_t{5}, std::size_t{6}, std::size_t{7}, std::size_t{8},
                                std::size_t{9}, std::size_t{15}, std::size_t{16}, std::size_t{17},
                                std::size_t{63}, std::size_t{64}, std::size_t{65}, std::size_t{248320}}) {
        std::vector<float> input(n);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t raw = i < specials.size() ? specials[i] : bits_dist(rng);
            input[i] = std::bit_cast<float>(raw);
        }
        std::vector<bf16> got(n);
        flm::oga::ConvertFp32ToBf16(input.data(), got.data(), n);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint16_t expected = biovault::get_raw_bits(bf16(input[i]));
            const std::uint16_t actual = biovault::get_raw_bits(got[i]);
            TEST_REQUIRE(actual == expected);
        }
    }

    // End-to-end through OgaEngine::prefill() on a non-multiple-of-8 vocabulary (19).
    constexpr std::uint32_t kOddVocab = 19;
    g_fake = FakeOga{};
    g_fake.logits_type = OgaElementType_float32;
    g_fake.logits_rows = 2;
    g_fake.logits_width = kOddVocab;
    g_fake.custom_fp32_row.resize(kOddVocab);
    for (std::uint32_t i = 0; i < kOddVocab; ++i)
        g_fake.custom_fp32_row[i] = std::bit_cast<float>(specials[i]);
    flm::oga::OgaApi::Owned<OgaModel> model(new OgaModel, {&FakeDestroyModel});
    flm::oga::OgaEngine odd_engine(FakeApi(), std::move(model), "OddVocab", kOddVocab, 32, 16);
    std::vector<int> prompt{1};
    const auto logits = odd_engine.prefill(prompt);
    TEST_REQUIRE(logits.size() == kOddVocab);
    for (std::uint32_t i = 0; i < kOddVocab; ++i) {
        const std::uint16_t expected = biovault::get_raw_bits(bf16(g_fake.custom_fp32_row[i]));
        TEST_REQUIRE(biovault::get_raw_bits(logits[i]) == expected);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--prepare-runtime") {
        try {
            const auto package = flm::oga::EnsureHipEpPackage(RealEnvironmentPath);
            std::cout << Text(package.bin) << "\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << "\n";
            return 1;
        }
    }
#define RUN(name) RunTest(&name, #name)
    RUN(TestConstructionDoesNotRunInference);
    RunTest([] {
        g_fake = {};
        flm::oga::OgaApi::Owned<OgaModel> model(new OgaModel, {&FakeDestroyModel});
        flm::oga::OgaSlotLimits limits;
        limits.count = 4;
        flm::oga::OgaEngine engine(FakeApi(), std::move(model), "MultiAgentSlots", 64, 64, 64,
                                   std::nullopt, false, limits, false);
        TEST_REQUIRE(engine.max_cached_context_tokens() == 0);
        // Agent A fills slot 0 with 20 tokens.
        std::vector<int> agent_a(20, 3);
        (void)engine.prefill(agent_a);
        TEST_REQUIRE(engine.max_cached_context_tokens() == 20);
        // Subagent B runs a short 4-token prompt in slot 1: max_cached_context_tokens must still reflect Agent A (20).
        engine.clear_context();
        std::vector<int> subagent_b{1, 2, 3, 4};
        (void)engine.prefill(subagent_b);
        TEST_REQUIRE(engine.max_cached_context_tokens() == 20);
    }, "OgaEngine::max_cached_context_tokens preserves parent slot length across short subagent turns");
    RUN(TestBackendCapacityTracksContextUpdates);
    RUN(TestPrefillThenForwardAppendsOnlyTheNewToken);
    RUN(TestAFirstRunWithoutLogitsRunsAgainWithTheFirstTokenOnItsOwn);
    RUN(TestRestoreIsBookkeepingAndAContinuationReusesTheGenerator);
    RUN(TestADivergentPassReplaysEverythingInOneAppend);
    RUN(TestRetokenizedSequenceReplaysUsingTheNewTokenIds);
    RUN(TestTheSameSequenceAgainReadsTheLiveLogits);
    RUN(TestSetContextLengthOnlyMovesTheLogicalEnd);
    RUN(TestOverflowThrowsBeforeOgaIsCalled);
    RUN(TestAnOgaErrorDropsTheGeneratorWithoutPoisoningTheEngine);
    RUN(TestGrowingPastCapacityDropsTheGenerator);
    RUN(TestACheckpointLongerThanANewMaximumIsForgotten);
    RUN(TestFloat16LogitsComeFromTheLastRow);
    RUN(TestBfloat16LogitsAreCopiedBitForBit);
    RUN(TestLogitsOfAnotherWidthOrTypeAreRejected);
    RUN(TestCallsTheEngineDoesNotSupportThrow);
    RUN(TestAMissingSymbolNamesIt);
    RUN(TestChunksAndDecodeStepsEachRunOnlyTheirOwnTokens);
    RUN(TestOga017ReplaysTheHistoryAfterARestore);
    RUN(TestOga019RewindsToTheCheckpoint);
    RUN(TestARewindNeedsTheHistoryToKeepTheCheckpoint);
    RUN(TestARefusedRewindReplaysInstead);
    RUN(TestARefusedRewindEndsTheRewinds);
    RUN(TestTheRewindEntryPointsAreOptional);
    RUN(TestTwoConversationsTakingTurnsEachKeepTheirSlot);
    RUN(TestTheLeastRecentlyUsedSlotIsRebuilt);
    RUN(TestOneSlotKeepsOneGenerator);
    RUN(TestTheSamePromptAgainRunsNothing);
    RUN(TestAChunkedPromptReachesALongerSlot);
    RUN(TestAChunkedExactRetryRewindsOnceAndReturnsSavedLogits);
    RUN(TestMultiSlotInterleavedExactRetryKeepsEachPromptSnapshot);
    RUN(TestAnOgaErrorDropsOnlyItsSlot);
    RUN(TestTheSlotCountFitsTheBudget);
    RUN(TestAnImagePromptRunsInOneSetInputs);
    RUN(TestAnImageRunCanStartAChunk);
    RUN(TestANewImageReplaysTheHistoryWithEveryImage);
    RUN(TestARestoredCheckpointBringsBackItsImages);
    RUN(TestOga019DoesNotRewindPastANewImage);
    RUN(TestAnotherImageOfTheSameSizeRebuildsTheGenerator);
    RUN(TestOga019DoesNotRewindToAnotherImageOfTheSameSize);
    RUN(TestImageRunsAndImagesMustAgree);
    RUN(TestTheImagesOfAPromptHaveNoSharedPatchBudget);
    RUN(TestSetContextLengthKeepsWholeImagesOnly);
    RUN(TestAPackageWithoutVisionTakesNoImages);
    RUN(TestAnInvalidVisionConfigurationIsRefused);
    RUN(TestAPackedPromptPutsThePatchesOfEveryViewSideBySide);
    RUN(TestANewPackedViewReplaysTheHistoryWithEveryView);
    RUN(TestPackedRunsAndViewsMustAgree);
    RUN(TestAnInvalidPackedVisionConfigurationIsRefused);
    RUN(TestABatchRunsEveryRowToItsOwnEnd);
    RUN(TestABatchOfTextRowsRunsWithoutViews);
    RUN(TestBatchRowsMustBePromptsOfOneLength);
    RUN(TestABatchStopsAtTheMaximumLength);
    RUN(TestOnlyAnEngineBuiltForBatchesOnAnOgaWithTheBatchCallsRunsABatch);
    RUN(TestFloatToHalfRoundsToNearestEven);
    RUN(TestAFreshApiAfterFullReleaseWorksAgain);
    RUN(TestTheEpLibraryIsRegisteredUnderTheNameOgaLooksUp);
    RUN(TestARefusedRegistrationNamesTheLibrary);
    RUN(TestANonAsciiLibraryPathIsRefusedBeforeOgaSeesIt);
    RUN(TestOpenModelPutsTheDecoderOnTheRegisteredEpAlone);
    RUN(TestGemma4UnifiedSkipsGraphCaptureAndKeepsThePackagesPresentBuffer);
    RUN(TestAnotherModelTypeTakesOnlyTheSessionOverlay);
    RUN(TestAStagedImagePromptIsTheNextPrefill);
    RUN(TestADroppedOrRefusedStageDoesNotReachTheNextPrefill);
    RUN(TestAStagedImagePromptTakesTheLeastRecentlyUsedSlot);
    RUN(TestAStagedImagePromptAlwaysBuildsANewGenerator);
    RUN(TestAStagedPromptThatExtendsASlotWithTheSameImagesAppendsTheRest);
    RUN(TestAFailedStagedPrefillDropsOnlyItsSlot);
    RUN(TestStagingImagesNamesAMissingProcessorEntry);
    RUN(TestTheGemma4UnifiedPackageStillRunsTextWithoutAVisionStartToken);
    RUN(TestOpenModelRejectsAModelOnAnotherDevice);
    RUN(TestDiscoveryReportsWhyEachRootIsRejected);
    RUN(TestDiscoveryAcceptsAVersionedPackageWithoutABinDirectory);
    RUN(TestFindPackageTakesTheFirstThatQualifiesAndListsEveryRejection);
    RUN(TestCandidatesComeFromAmdrtPkgRootOnly);
    RUN(TestDefaultDiscoveryTriesTheNewestVersionFirst);
    RUN(TestAFolderNameThatIsNotAVersionIsTriedLast);
    RUN(TestTheNewestVersionWinsAcrossBothFolders);
    RUN(TestAnEqualVersionInBothFoldersPrefersLocalAppData);
    RUN(TestARejectedVersionIsSkippedForTheNextOne);
    RUN(TestWhenEveryVersionIsRejectedEachReasonIsListedInOrder);
    RUN(TestAnExplicitRootThatIsRejectedDoesNotFallThrough);
    RUN(TestWhenNoFolderHoldsAPackageTheErrorListsBothFolders);
    RUN(TestProgramFilesIsUsedWhenLocalAppDataHasNothing);
    RUN(TestAVersionInsideAFolderNameStillWinsByItsNumber);
    RUN(TestAutoInstallCreatesAManagedRuntime);
    RUN(TestAutoInstallTakesAnArchiveThatKeepsItsDllsInBin);
    RUN(TestAutoInstallTakesAnArchiveThatKeepsItsPackageInAFolder);
    RUN(TestAnArchiveFolderMustHoldTheWholePackage);
    RUN(TestAnArchiveWithABinDirectoryNeedsHipblasltBesideItsDlls);
    RUN(TestAutoInstallReusesTheManagedRuntimeWithoutDownloadingAgain);
    RUN(TestAnExplicitRootStillDisablesAutoInstall);
    RUN(TestTheOldPackageRootVariableIsNotReadButWarnedAbout);
    RUN(TestAutoInstallDoesNotReplaceAnUnownedConflict);
    RUN(TestAutoInstallRepairsABrokenManagedRuntime);
    RUN(TestAutoInstallFailsWhenTheDownloaderNeedsAnAliasThatDoesNotExist);
    RUN(TestAutoInstallStopsWhenDownloadReturnsFalse);
    RUN(TestDownloadFailureFallsBackOnlyForModelsWithoutAHigherMinimum);
    RUN(TestDiscoveryPassesOverASkippedHipEpUnlessAModelAsksForIt);
    RUN(TestAFailedDownloadFallsBackToASkippedHipEpOnlyWhenNoOtherQualifies);
    RUN(TestAutoInstallRejectsAnArchiveWithTheWrongHash);
    RUN(TestAutoInstallCleansFailedExtractionAndCanRetry);
    RUN(TestAutoInstallRejectsAnInvalidExtractedLayoutWithoutPromotingIt);
    RUN(TestAutoInstallCleansStagingWhenTarRejectsAnInvalidArchive);
    RUN(TestAutoInstallChecksFreeSpaceBeforeDownloading);
    RUN(TestValidExternalPackagesBypassAutoInstall);
    RUN(TestAutoInstallRepairsAnInstallFromAnotherArchive);
    RUN(TestAutoInstallDoesNotReplaceAnInstallForAnotherVersion);
    RUN(TestUninstallRemovesEveryManagedRuntimeAndTheInstallersFiles);
    RUN(TestUninstallLeavesEveryPackageFlmDidNotInstall);
    RUN(TestUninstallRemovesNothingWhileAProcessHasTheRuntimeLoaded);
    RUN(TestUninstallSeesARuntimeInUseThroughItsBinDirectory);
    RUN(TestUninstallRemovesNothingWhileAnInstallRuns);
    RUN(TestUninstallWithNothingInstalledChangesNothing);
    RUN(TestUninstallRemovesWhatAFailedInstallLeft);
    RUN(TestUninstallRemovesFilesPastMaxPath);
    RUN(TestTheBackendRejectsWhatThePackageCannotRun);
    RUN(TestTheBackendRunsThePackagesImages);
    RUN(TestTheBackendRunsTheTextOfAnotherTypesVisionPackage);
    RUN(TestTheBackendRunsAMiniCpmPackagesViews);
    RUN(TestAMiniCpmPackageMustStateItsImageGeometry);
    RUN(TestAnotherPhi3vPackageRunsText);
    RUN(TestOnlyABackendRegisteredForBatchesHasTheBatchInterface);
    RUN(TestAGemma3PackageGivesItsTextAnEmptyImageBatch);
    RUN(TestABackendOnOga019KeepsItsStateOnRestore);
    RUN(TestTheBackendSaysHowToGetHipep);
    RUN(TestPrefillAndCheckpointFetchLogitsOnce);
    RUN(TestSkipNextLogitsResetsAfterOneCallOrErrorAndPreservesLagunaRecovery);
    RUN(TestConvertFp32ToBf16MatchesScalarBitForBit);
#undef RUN
    std::cout << "All oga-hipep tests passed\n";
    return 0;
}

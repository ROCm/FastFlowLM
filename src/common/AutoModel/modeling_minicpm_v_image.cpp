/// \file modeling_minicpm_v_image.cpp
/// \brief MiniCPM_V image preprocessing: MiniCPMV4ImageProcessorPil in C++.
/// \author FastFlowLM Team
/// \date 2026-10-05
/// \note Port of the checkpoint's own image_processing_pil_minicpmv4.py and of
///       the placeholder expansion in processing_minicpmv4.py, rule for rule.
///       Every number here (the 448 scale, the factor 4 in ensure_divide, the
///       slice-grid search) changes how many views and tokens an image produces,
///       and the engine checks that the prompt's image rows match its views
///       exactly -- a wrong rule fails loudly there rather than quietly here.
///
///       Layout handed to the engine (minicpm_v_4_7_npu.cpp, _prefill_with_mm): one
///       minicpm_v_image_t per VIEW, and `_data__processed` holding every view's
///       patches back to back -- raster order within a view, each patch flattened
///       (c, kh, kw) as 3*14*14 bf16. That is the NaViT `[3, 14, T*14]` tensor the
///       HF processor emits, transposed per patch.
///
///       The oga-hipep engine (oga_engine.cpp, PackedPixels) gets the same views,
///       one flm::oga::OgaImage each, with the same patches as float16: every
///       pixel rescaled and normalised in the HF processor's own arithmetic, then
///       rounded once to the float16 the vision model takes.

#include "AutoModel/modeling_minicpm_v.hpp"
#include "AutoModel/backend_contract.hpp"
#include "models/minicpm_v_4_7/flm/aie2p/minicpm_v_4_7_npu.hpp"
#include "utils/file_access.hpp"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#ifdef _MSC_VER
#include <windows.h>
#endif
#endif

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

namespace {

// ---- the processor's arithmetic, as Python computes it ------------------------
// Python's round() is half-to-even and int() truncates; nearbyint and a cast
// are those two exactly.

/// `max(round(length / divisor) * divisor, divisor)`
int ensure_divide(double length, int divisor) {
    return std::max((int)std::nearbyint(length / divisor) * divisor, divisor);
}

/// `find_best_resize()`: (height, width) in pixels, multiples of patch*4 -- two
/// successive 2x2 merges. The inputs are floats on the refine path.
void find_best_resize(double height, double width, int scale, int patch, bool allow_upscale,
                      int& best_h, int& best_w) {
    if (height * width > (double)scale * scale || allow_upscale) {
        const double ar = width / height;
        const int h = (int)(scale / std::sqrt(ar));
        const int w = (int)(h * ar);
        height = h;
        width = w;
    }
    best_w = ensure_divide(width, patch * 4);
    best_h = ensure_divide(height, patch * 4);
}

/// `get_sliced_grid()`: (rows, cols) of slices, or false for no slicing.
bool sliced_grid(int h, int w, int max_slices, int scale, int& rows, int& cols) {
    const double log_ratio = std::log((double)w / h);
    const double ratio = (double)w * h / ((double)scale * scale);
    const int multiple = std::min((int)std::ceil(ratio), max_slices);
    if (multiple <= 1) return false;

    rows = cols = 1;
    double min_error = std::numeric_limits<double>::infinity();
    for (int num_slices : {multiple - 1, multiple, multiple + 1}) {
        if (num_slices == 1 || num_slices > max_slices) continue;
        for (int r = 1; r <= num_slices; r++) {
            if (num_slices % r) continue;
            const int c = num_slices / r;
            const double error = std::fabs(log_ratio - std::log((double)c / r));
            if (error < min_error) { rows = r; cols = c; min_error = error; }
            else if (error == min_error && r > rows) { rows = r; cols = c; }
        }
    }
    return true;
}

// ---- Pillow's bicubic resample, bit for bit ------------------------------------
//
// The HF processor resizes the uint8 image with PIL (Image.resize, BICUBIC; the
// output is exactly PIL's, checked). The shared AVX-512 bicubic
// (imgproc::avx512::resize_bicubic_antialias_rgb_planar_avx512) is close but not
// the same function -- it disagrees with PIL by up to 29 uint8 levels at
// high-contrast pixels (relL2 0.013 on the reference photo), and SigLIP
// amplifies that ~9x: image_embeds relL2 0.116 through HF's own fp32 tower,
// more than every device rounding in the tower put together (0.080). So this
// tower gets Pillow's own algorithm (libImaging/Resample.c, ImagingResample):
// double-precision coefficients normalised per output pixel, quantised to
// 22-bit fixed point, a horizontal pass into a CLAMPED uint8 image, then a
// vertical pass.

constexpr int PIL_PRECISION_BITS = 32 - 8 - 2;

/// Which of ImagingResample's two passes runs first. Each one rounds to 8 bits,
/// so the order shows in the result: on a 1495 x 10000 picture 5.9% of the pixel
/// values differ, most by one level and a few at sharp edges by up to 11.
enum class pil_passes {
    /// Pillow up to 12.3.0: the horizontal pass, always. The NPU tower was checked with it.
    horizontal_first,
    /// Pillow 13.0.0: the vertical pass when the height shrinks by more than twice as
    /// many pixels as the width, else the horizontal one.
    pillow_13,
};

double pil_bicubic(double x) {
    constexpr double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

/// precompute_coeffs() + normalize_coeffs_8bpc(): per output pixel, the first
/// input index, the tap count, and ksize fixed-point weights.
int pil_coeffs(int in_size, int out_size, std::vector<int>& bounds, std::vector<int32_t>& kk) {
    const double scale = (double)in_size / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 2.0 * filterscale;   // bicubic support 2
    const int ksize = (int)std::ceil(support) * 2 + 1;
    bounds.assign((size_t)out_size * 2, 0);
    kk.assign((size_t)out_size * ksize, 0);
    std::vector<double> k((size_t)ksize);
    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; x++) {
            const double w = pil_bicubic((x + xmin - center + 0.5) * ss);
            k[(size_t)x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; x++) {
            double w = ww != 0.0 ? k[(size_t)x] / ww : k[(size_t)x];
            kk[(size_t)xx * ksize + x] = w < 0 ? (int32_t)(-0.5 + w * (1 << PIL_PRECISION_BITS))
                                               : (int32_t)(0.5 + w * (1 << PIL_PRECISION_BITS));
        }
        bounds[(size_t)xx * 2] = xmin;
        bounds[(size_t)xx * 2 + 1] = xmax;
    }
    return ksize;
}

inline uint8_t pil_clip8(int32_t v) {
    v >>= PIL_PRECISION_BITS;   // arithmetic: floor, as Pillow's lookup table indexes
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

struct ResizeAxis {
    int input = 0, output = 0, stride = 0;
    std::vector<int> bounds;
    std::vector<int32_t> weights;

    void prepare(int from, int to) {
        if (input == from && output == to) return;
        stride = pil_coeffs(from, to, bounds, weights);
        input = from;
        output = to;
    }
};

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
bool resize_has_avx2() {
#ifdef _MSC_VER
    static const bool supported = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) != 0;
#else
    static const bool supported = __builtin_cpu_supports("avx2");
#endif
    return supported;
}

// Process complete groups of eight columns. The caller handles the scalar tail.
#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((target("avx2"), noinline))
#endif
int vertical_avx2(const uint8_t* row, int width, int taps, const int32_t* weights, uint8_t* out) {
    int x = 0;
    for (; x <= width - 8; x += 8) {
        __m256i sum = _mm256_set1_epi32(1 << (PIL_PRECISION_BITS - 1));
        for (int j = 0; j < taps; ++j) {
            const uint8_t* pixels = row + (size_t)j * width + x;
            const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pixels));
            sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(_mm256_cvtepu8_epi32(bytes),
                                                            _mm256_set1_epi32(weights[j])));
        }
        const __m256i shifted = _mm256_srai_epi32(sum, PIL_PRECISION_BITS);
        const __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(shifted),
                                              _mm256_extracti128_si256(shifted, 1));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + x), _mm_packus_epi16(words, words));
    }
    return x;
}
#endif

/// Planar uint8 [3][h][w] -> [3][oh][ow], identical to PIL's Image.resize(BICUBIC)
/// of the Pillow whose pass order `passes` names.
std::vector<uint8_t> pil_resize_bicubic(const uint8_t* src, int w, int h, int ow, int oh,
                                        pil_passes passes, bool oga_resize) {
    // Video frames often share geometry. Keep only the last axis pair per caller thread.
    struct Axes { ResizeAxis x, y; };
    static thread_local Axes last;
    Axes temporary;
    Axes& axes = oga_resize ? last : temporary;
    axes.x.prepare(w, ow);
    axes.y.prepare(h, oh);
    const auto& bh = axes.x.bounds;
    const auto& bv = axes.y.bounds;
    const auto& kh = axes.x.weights;
    const auto& kv = axes.y.weights;
    const int ksh = axes.x.stride, ksv = axes.y.stride;
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    const bool use_avx2 = oga_resize && resize_has_avx2();
#endif
    const bool need_h = ow != w, need_v = oh != h;
    const bool vertical_first = passes == pil_passes::pillow_13 && h - oh > 0 && h - oh > (w - ow) * 2;

    // Only the input rows the vertical pass reads, as ImagingResample does.
    const int y_first = bv[0];
    const int y_last = bv[(size_t)oh * 2 - 2] + bv[(size_t)oh * 2 - 1];

    // rows [row0, row0 + rows) of a w wide plane -> `rows` rows of ow, clamped to uint8
    const auto horizontal = [&](const uint8_t* in, int row0, int rows, uint8_t* to) {
#pragma omp parallel for schedule(static)
        for (int y = 0; y < rows; y++) {
            const uint8_t* row = in + (size_t)(y + row0) * w;
            for (int xx = 0; xx < ow; xx++) {
                const int xmin = bh[(size_t)xx * 2], xmax = bh[(size_t)xx * 2 + 1];
                const int32_t* k = &kh[(size_t)xx * ksh];
                int32_t ss = 1 << (PIL_PRECISION_BITS - 1);
                for (int x = 0; x < xmax; x++) ss += (int32_t)row[x + xmin] * k[x];
                to[(size_t)y * ow + xx] = pil_clip8(ss);
            }
        }
    };
    // a plane in_w wide whose first row is source row `shift` -> oh rows of in_w, clamped to uint8
    const auto vertical = [&](const uint8_t* in, int in_w, int shift, uint8_t* to) {
#pragma omp parallel for schedule(static)
        for (int yy = 0; yy < oh; yy++) {
            const int ymin = bv[(size_t)yy * 2] - shift, ymax = bv[(size_t)yy * 2 + 1];
            const int32_t* k = &kv[(size_t)yy * ksv];
            int xx = 0;
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
            if (use_avx2)
                xx = vertical_avx2(in + (size_t)ymin * in_w, in_w, ymax, k, to + (size_t)yy * in_w);
#endif
            for (; xx < in_w; xx++) {
                int32_t ss = 1 << (PIL_PRECISION_BITS - 1);
                for (int y = 0; y < ymax; y++) ss += (int32_t)in[(size_t)(y + ymin) * in_w + xx] * k[y];
                to[(size_t)yy * in_w + xx] = pil_clip8(ss);
            }
        }
    };

    std::vector<uint8_t> out((size_t)3 * oh * ow);
    std::vector<uint8_t> tmp;
    for (int c = 0; c < 3; c++) {
        const uint8_t* in = src + (size_t)c * h * w;
        uint8_t* o = out.data() + (size_t)c * oh * ow;
        if (need_h && need_v && vertical_first) {
            tmp.resize((size_t)oh * w);
            vertical(in, w, 0, tmp.data());
            horizontal(tmp.data(), 0, oh, o);
        } else if (need_h && need_v) {
            // the horizontal pass skips the rows the vertical one does not read
            tmp.resize((size_t)(y_last - y_first) * ow);
            horizontal(in, y_first, y_last - y_first, tmp.data());
            vertical(tmp.data(), ow, y_first, o);
        } else if (need_h) {
            horizontal(in, 0, h, o);
        } else if (need_v) {
            vertical(in, w, 0, o);
        } else {
            std::copy(in, in + (size_t)h * w, o);
        }
    }
    return out;
}

/// Append one view's patches -- the region (y0, x0, vh, vw) of a normalised
/// planar [3][H][W] image -- as raster rows of (c, kh, kw).
void patchify(const float* img, int H, int W, int y0, int x0, int vh, int vw, int p,
              std::vector<bf16>& out) {
    const int gh = vh / p, gw = vw / p;
    const size_t row = (size_t)3 * p * p;
    const size_t base = out.size();
    out.resize(base + (size_t)gh * gw * row);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < gh * gw; t++) {
        const int pr = t / gw, pc = t % gw;
        bf16* dst = out.data() + base + (size_t)t * row;
        for (int c = 0; c < 3; c++)
            for (int kh = 0; kh < p; kh++) {
                const float* src = img + ((size_t)c * H + (y0 + pr * p + kh)) * W + x0 + pc * p;
                for (int kw = 0; kw < p; kw++) *dst++ = (bf16)src[kw];
            }
    }
}

/// One float16 per uint8 pixel value and channel: rescale() then normalize() as the HF
/// processor computes them -- a float64 multiply narrowed to float32, then a float32
/// subtract and divide -- rounded to the float16 the vision model takes.
using half_table = std::array<std::array<uint16_t, 256>, 3>;
half_table half_table_of(const minicpm_v_vision_geometry_t& g) {
    half_table table;
    for (size_t c = 0; c < 3; c++)
        for (int v = 0; v < 256; v++) {
            const float rescaled = static_cast<float>(static_cast<double>(v) * g.rescale_factor);
            const float normalized = (rescaled - g.image_mean[c]) / g.image_std[c];
            table[c][(size_t)v] = flm::oga::FloatToHalf(normalized);
        }
    return table;
}

/// One view's patches as float16 -- the region (y0, x0, vh, vw) of a resized planar uint8
/// [3][H][W] image -- in the same order as patchify(): raster rows of (c, kh, kw).
std::vector<uint16_t> patchify_half(const uint8_t* img, int H, int W, int y0, int x0, int vh, int vw, int p,
                                    const half_table& table) {
    const int gh = vh / p, gw = vw / p;
    const size_t row = (size_t)3 * p * p;
    std::vector<uint16_t> out((size_t)gh * gw * row);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < gh * gw; t++) {
        const int pr = t / gw, pc = t % gw;
        uint16_t* dst = out.data() + (size_t)t * row;
        for (size_t c = 0; c < 3; c++)
            for (int kh = 0; kh < p; kh++) {
                const uint8_t* src = img + (c * H + (y0 + pr * p + kh)) * W + x0 + pc * p;
                for (int kw = 0; kw < p; kw++) *dst++ = table[c][src[kw]];
            }
    }
    return out;
}

/// image_mean / image_std of a preprocessor config: one number for every channel, or three.
bool read_channels(const nlohmann::json& config, const char* key, std::array<float, 3>& values) {
    if (!config.contains(key) || config[key].is_null()) return true;
    const nlohmann::json& value = config[key];
    if (value.is_number()) {
        values.fill(value.get<float>());
        return true;
    }
    if (!value.is_array() || value.size() != 3 ||
        !std::all_of(value.begin(), value.end(), [](const nlohmann::json& v) { return v.is_number(); }))
        return false;
    for (size_t c = 0; c < 3; c++) values[c] = value[c].get<float>();
    return true;
}

}  // namespace

void MiniCPM_V::_load_vision_geometry() {
    this->vision_geometry_ = {};
    minicpm_v_vision_geometry_t g;
    if (this->backend_id() != flm::backend::kOgaHipepBackendId) {
        // The NPU engine is this family's only other one (builtin_frontend_requires_builtin_engine),
        // and it read these out of its own config when it was built.
        const auto* eng = reinterpret_cast<const minicpm_v_4_7_npu*>(this->lm_engine);
        g.patch_size = eng->MINICPM_V_PATCH_SIZE;                      // 14
        g.temporal_patch_size = eng->MINICPM_V_TEMPORAL_PATCH_SIZE;    // 1
        g.max_slice_nums = eng->MINICPM_V_MAX_SLICE_NUMS;              // 9
        g.downsample = eng->MINICPM_V_DOWNSAMPLE_FACTOR;               // 16 (or 4)
        g.rescale_factor = eng->MINICPM_V_VISION_RESCALE_FACTOR;
        g.image_mean.fill(eng->MINICPM_V_VISION_RESCALE_IMAGE_MEAN);
        g.image_std.fill(eng->MINICPM_V_VISION_RESCALE_IMAGE_STD);
        this->vision_geometry_ = g;
        return;
    }
    // oga-hipep: the package holds the upstream config.json, which says what the vision model
    // takes, and the Hugging Face preprocessor config. A package of another model runs text.
    if (!this->lm_config ||
        this->lm_config->get<std::string>("model_type", "") != flm::oga::kMiniCpmVModelType) {
        return;
    }
    g.patch_size = cfg_get<unsigned int>(this->lm_config->sub("vision_config"), "patch_size", 0u);
    const std::string downsample = this->lm_config->get<std::string>("downsample_mode", "");
    g.downsample = downsample == "16x" ? 16u : downsample == "4x" ? 4u : 0u;
    // MiniCPMV4_6ImageProcessorPil's defaults, which preprocessor_config.json overrides.
    g.max_slice_nums = 9;
    g.rescale_factor = 1.0 / 255.0;
    g.image_mean.fill(0.5f);
    g.image_std.fill(0.5f);
    const std::filesystem::path path = std::filesystem::path(this->model_path) / "preprocessor_config.json";
    const auto off = [&](const std::string& why) {
        header_print("WARNING", "preprocessor_config.json " << why << "; image input is off");
    };
    flm::file_access::ObserveOpen(path);
    if (std::ifstream file(path, std::ios::binary); file) {
        nlohmann::json config;
        try {
            config = nlohmann::json::parse(file);
        } catch (const nlohmann::json::exception& e) {
            return off(std::string("cannot be parsed: ") + e.what());
        }
        if (!config.is_object()) return off("is not an object");
        // The steps the processor lets a config switch off or change, and this port does not.
        const std::pair<const char*, nlohmann::json> fixed[] = {
            {"do_resize", true}, {"do_rescale", true}, {"do_normalize", true}, {"resample", 3 /* BICUBIC */},
            {"patch_size", g.patch_size}};
        for (const auto& [key, supported] : fixed) {
            if (config.contains(key) && !config[key].is_null() && config[key] != supported)
                return off(std::string("states ") + key + " " + config[key].dump() + ", only " +
                           supported.dump() + " is supported");
        }
        try {
            g.max_slice_nums = cfg_get<unsigned int>(config, "max_slice_nums", g.max_slice_nums);
            g.scale_resolution = cfg_get<unsigned int>(config, "scale_resolution", g.scale_resolution);
            g.rescale_factor = cfg_get<double>(config, "rescale_factor", g.rescale_factor);
            // without slices a picture is its source view alone, as with one slice at most
            if (!cfg_get<bool>(config, "slice_mode", true)) g.max_slice_nums = 1;
        } catch (const nlohmann::json::exception& e) {
            return off(std::string("is not usable: ") + e.what());
        }
        if (!read_channels(config, "image_mean", g.image_mean) || !read_channels(config, "image_std", g.image_std))
            return off("must state image_mean and image_std as a number or three numbers");
    }
    if (!g.valid()) {
        header_print("WARNING", "config.json and preprocessor_config.json do not state the image preprocessing; image input is off");
        return;
    }
    this->vision_geometry_ = g;
}

bool MiniCPM_V::load_image(const std::string& source, bool base64, image_data_t& chw) {
    image_data_t decoded;
    const bool ok = base64 ? image_reader_.load_image_base64(source, decoded)
                           : image_reader_.load_image(source, decoded);
    if (!ok) return false;
    const bool reordered = image_reader_.reorder_hwc_to_chw(decoded, chw);
    image_reader_.recycle(decoded);
    return reordered && chw.width > 0 && chw.height > 0;
}

MiniCPM_V::image_layout MiniCPM_V::preprocess_image(const image_data_t& chw,
                                                    minicpm_v_image_payload_t& payload,
                                                    flm::oga::OgaVisionInput* oga_views, int max_slice_nums) {
    const minicpm_v_vision_geometry_t& g = this->vision_geometry_;
    const int patch = (int)g.patch_size;                                   // 14
    const int engine_slices = (int)g.max_slice_nums;                       // 9
    const int max_slices = max_slice_nums > 0 ? std::min(max_slice_nums, engine_slices) : engine_slices;
    const int divisor = (int)g.downsample;                                 // 16 (or 4)
    const int scale = (int)g.scale_resolution;                             // 448, the processor's default
    // the NPU engine takes one mean and one deviation for all three channels
    const float rescale = (float)g.rescale_factor;
    const float mean = g.image_mean[0];
    const float stdv = g.image_std[0];

    const int H = chw.height, W = chw.width;
    const uint8_t* src = chw.pixels.data();

    image_layout l;
    const bool sliced = sliced_grid(H, W, max_slices, scale, l.rows, l.cols);
    if (!sliced) l.rows = l.cols = 0;
    const size_t before = payload._data__processed.size();

    // resize (Pillow's bicubic, exactly); for the NPU also rescale + normalise to planar fp32
    std::vector<uint8_t> bytes;
    std::vector<float> norm;
    const half_table table = oga_views ? half_table_of(g) : half_table{};
    // An OGA package is checked against the processor on Pillow 13.0.0; the NPU tower keeps
    // the pass order it was checked with.
    const pil_passes passes = oga_views ? pil_passes::pillow_13 : pil_passes::horizontal_first;
    auto resized = [&](int h, int w) {
        bytes = pil_resize_bicubic(src, W, H, w, h, passes, oga_views != nullptr);
        if (oga_views) return;
        norm.resize((size_t)3 * h * w);
        imgproc::avx512::rescale_and_normalize_avx512(bytes.data(), norm.data(), w, h, 3, true, rescale,
                                                      true, mean, stdv);
    };
    auto push_view = [&](int y0, int x0, int vh, int vw, int img_h, int img_w) {
        const int grid_h = vh / patch, grid_w = vw / patch;
        if (oga_views) {
            flm::oga::OgaImage view;
            view.grid_h = grid_h;
            view.grid_w = grid_w;
            view.pixels = patchify_half(bytes.data(), img_h, img_w, y0, x0, vh, vw, patch, table);
            l.values += view.pixels.size();
            oga_views->images.push_back(std::move(view));
            return grid_h * grid_w / divisor;
        }
        patchify(norm.data(), img_h, img_w, y0, x0, vh, vw, patch, payload._data__processed);
        minicpm_v_image_t v{};
        v.height = H;
        v.width = W;
        v.height_resized = vh;
        v.width_resized = vw;
        v.grid_h = grid_h;
        v.grid_w = grid_w;
        payload.images.push_back(v);
        return grid_h * grid_w / divisor;
    };

    // the source view: upscaled only when the image is not sliced
    int sh, sw;
    find_best_resize(H, W, scale, patch, /*allow_upscale=*/!sliced, sh, sw);
    resized(sh, sw);
    l.src_tokens = push_view(0, 0, sh, sw, sh, sw);
    l.views = 1;
    l.tokens = l.src_tokens;

    if (sliced) {
        // get_refine_size(): the whole image resized so it tiles exactly
        const int rw0 = ensure_divide(W, l.cols), rh0 = ensure_divide(H, l.rows);
        int bh, bw;
        find_best_resize((double)rh0 / l.rows, (double)rw0 / l.cols, scale, patch, true, bh, bw);
        const int rh = bh * l.rows, rw = bw * l.cols;
        resized(rh, rw);
        // divide_to_patches(): row-major tiles
        for (int r = 0; r < l.rows; r++)
            for (int c = 0; c < l.cols; c++) {
                l.slice_tokens = push_view(r * bh, c * bw, bh, bw, rh, rw);
                l.tokens += l.slice_tokens;
                l.views++;
            }
    }
    payload.num_images = (unsigned)payload.images.size();
    if (!oga_views) l.values = payload._data__processed.size() - before;
    return l;
}

std::vector<int> MiniCPM_V::image_placeholder(const image_layout& l, int index) {
    constexpr int image_pad = 248056;
    constexpr int image_start = 248078, image_end = 248079;        // <image> </image>
    constexpr int slice_start = 248088, slice_end = 248089;        // <slice> </slice>
    constexpr int image_id_start = 248090, image_id_end = 248091;  // <image_id> </image_id>
    constexpr int newline = 198;

    std::vector<int> t;
    t.push_back(image_id_start);
    for (int d : this->tokenizer->encode(std::to_string(index))) t.push_back(d);
    t.push_back(image_id_end);
    t.push_back(image_start);
    t.insert(t.end(), (size_t)l.src_tokens, image_pad);
    t.push_back(image_end);
    for (int r = 0; r < l.rows; r++) {
        if (r > 0) t.push_back(newline);   // "\n".join over slice rows
        for (int c = 0; c < l.cols; c++) {
            t.push_back(slice_start);
            t.insert(t.end(), (size_t)l.slice_tokens, image_pad);
            t.push_back(slice_end);
        }
    }
    return t;
}

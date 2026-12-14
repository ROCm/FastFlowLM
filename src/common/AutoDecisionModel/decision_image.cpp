// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file decision_image.cpp
/// \brief The Qwen2-VL-style image processor of the decision models, and LFM2-VL's (see the header). torchvision's
///        fixed point needs exact IEEE double arithmetic, so this file turns fast-math off.
#include "AutoDecisionModel/decision_image.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

#include "image_process_utils/imageproc.hpp"

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-fast-math")
#endif

namespace flm::decision_image {

constexpr float RESCALE = 1.0f / 255.0f;
constexpr float IMAGE_MEAN = 0.5f;
constexpr float IMAGE_STD = 0.5f;

namespace {

/// Pillow's resample coefficients for one axis (Resample.c precompute_coeffs, bicubic a = -0.5,
/// antialiased: the kernel widens by the downscale factor), as 22-bit fixed point
/// (normalize_coeffs_8bpc). bounds: per output pixel, first input index and tap count.
void resample_coeffs(int in_size, int out_size, std::vector<int>& bounds, std::vector<int32_t>& coeffs, int& ksize) {
    constexpr int PRECISION_BITS = 32 - 8 - 2;
    const auto bicubic = [](double x) {
        const double a = -0.5;
        x = std::fabs(x);
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
        if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
        return 0.0;
    };
    const double scale = static_cast<double>(in_size) / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 2.0 * filterscale;
    ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    bounds.assign(static_cast<size_t>(out_size) * 2, 0);
    coeffs.assign(static_cast<size_t>(out_size) * ksize, 0);
    std::vector<double> k(ksize);
    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; x++) {
            const double w = bicubic((x + xmin - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; x++) {
            const double w = ww != 0.0 ? k[x] / ww : k[x];
            coeffs[static_cast<size_t>(xx) * ksize + x] =
                static_cast<int32_t>(w < 0 ? w * (1 << PRECISION_BITS) - 0.5 : w * (1 << PRECISION_BITS) + 0.5);
        }
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
}

}  // namespace

/// Pillow's Image.resize((w, h), BICUBIC) of 8-bit RGB, which the processor's resize (torchvision,
/// uint8, bicubic, antialias) reproduces exactly: horizontal pass, then vertical, each rounded and
/// clipped to 8 bits. In and out are RGB, interleaved.
std::vector<uint8_t> pil_resize_bicubic(const uint8_t* src, int in_w, int in_h, int out_w, int out_h) {
    constexpr int PRECISION_BITS = 32 - 8 - 2;
    const auto clip8 = [](int64_t v) -> uint8_t {
        v >>= PRECISION_BITS;
        return static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v);
    };
    // horizontal (skipped when the width stays: Pillow resamples only the axes that change)
    std::vector<uint8_t> mid;
    const uint8_t* rows = src;
    if (out_w != in_w) {
        std::vector<int> b;
        std::vector<int32_t> k;
        int ks = 0;
        resample_coeffs(in_w, out_w, b, k, ks);
        mid.resize(static_cast<size_t>(out_w) * in_h * 3);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < in_h; y++) {
            const uint8_t* line = src + static_cast<size_t>(y) * in_w * 3;
            for (int xx = 0; xx < out_w; xx++) {
                const int xmin = b[xx * 2], n = b[xx * 2 + 1];
                const int32_t* kk = k.data() + static_cast<size_t>(xx) * ks;
                for (int c = 0; c < 3; c++) {
                    int64_t ss = int64_t(1) << (PRECISION_BITS - 1);
                    for (int x = 0; x < n; x++) ss += int64_t(line[(xmin + x) * 3 + c]) * kk[x];
                    mid[(static_cast<size_t>(y) * out_w + xx) * 3 + c] = clip8(ss);
                }
            }
        }
        rows = mid.data();
    }
    if (out_h == in_h) return std::vector<uint8_t>(rows, rows + static_cast<size_t>(out_w) * in_h * 3);
    std::vector<int> b;
    std::vector<int32_t> k;
    int ks = 0;
    resample_coeffs(in_h, out_h, b, k, ks);
    std::vector<uint8_t> out(static_cast<size_t>(out_w) * out_h * 3);
    #pragma omp parallel for schedule(static)
    for (int yy = 0; yy < out_h; yy++) {
        const int ymin = b[yy * 2], n = b[yy * 2 + 1];
        const int32_t* kk = k.data() + static_cast<size_t>(yy) * ks;
        for (int x = 0; x < out_w * 3; x++) {
            int64_t ss = int64_t(1) << (PRECISION_BITS - 1);
            for (int y = 0; y < n; y++) ss += int64_t(rows[static_cast<size_t>(ymin + y) * out_w * 3 + x]) * kk[y];
            out[static_cast<size_t>(yy) * out_w * 3 + x] = clip8(ss);
        }
    }
    return out;
}

/// Append one decoded image's patches (RGB HWC, already decoded) to `out`, resized to grid_h x grid_w patches.
bool preprocess_image(const image_data_t& rgb, int grid_h, int grid_w, std::vector<bf16>& out) {
    const int w = grid_w * PATCH_SIZE, h = grid_h * PATCH_SIZE;
    const std::vector<uint8_t> resized = pil_resize_bicubic(rgb.pixels.data(), rgb.width, rgb.height, w, h);
    const size_t plane = static_cast<size_t>(w) * h, frame = plane * 3;
    std::vector<float> scratch(frame * TEMPORAL_PATCH_SIZE);
    // rescale and normalize, planar (CHW): (x / 255 - mean) / std
    for (size_t i = 0; i < plane; i++) {
        for (int c = 0; c < 3; c++) {
            scratch[c * plane + i] = (static_cast<float>(resized[i * 3 + c]) * RESCALE - IMAGE_MEAN) / IMAGE_STD;
        }
    }
    for (int t = 1; t < TEMPORAL_PATCH_SIZE; t++) std::memcpy(scratch.data() + t * frame, scratch.data(), frame * sizeof(float));
    const size_t at = out.size();
    out.resize(at + frame * TEMPORAL_PATCH_SIZE);
    imgproc::reorder_patches_inplace(scratch.data(), out.data() + at, 1, 1, TEMPORAL_PATCH_SIZE, 3, grid_h, grid_w,
                                     MERGE_SIZE, PATCH_SIZE);
    return true;
}

namespace {

/// one axis of torchvision's uint8 resize: output i reads input [xmin[i], xmin[i] + w[i].size()) with int16 weights of
/// `prec` bits
struct TorchAxis {
    std::vector<int> xmin;
    std::vector<std::vector<int>> w;
    int prec = 0;
};

/// aten's antialiased bicubic weights (Pillow's kernel, a = -0.5, widened by the downscale factor) in double, normalized,
/// then its uint8 path's fixed point: the precision is the largest under 22 bits at which the largest weight of the
/// axis, doubled, stays under 2^15 (Pillow uses 22 bits always, which rounds differently).
TorchAxis torch_axis(int in, int out) {
    const auto bicubic = [](double x) {
        const double a = -0.5;
        x = std::fabs(x);
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
        if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
        return 0.0;
    };
    TorchAxis a;
    const double scale = static_cast<double>(in) / out, support = 2.0 * std::max(scale, 1.0);
    const double inv = scale >= 1.0 ? 1.0 / scale : 1.0;
    std::vector<std::vector<double>> wd(out);
    double wmax = 0;
    for (int i = 0; i < out; ++i) {
        const double center = scale * (i + 0.5);
        const int x0 = std::max(static_cast<int>(center - support + 0.5), 0);
        const int n = std::min(static_cast<int>(center + support + 0.5), in) - x0;
        double total = 0;
        for (int j = 0; j < n; ++j) {
            const double w = bicubic((j + x0 - center + 0.5) * inv);
            wd[i].push_back(w);
            total += w;
        }
        if (total != 0)
            for (double& w : wd[i]) w /= total;
        for (double w : wd[i]) wmax = std::max(wmax, w);
        a.xmin.push_back(x0);
    }
    for (a.prec = 0; a.prec < 22; ++a.prec)
        if (static_cast<int>(0.5 + wmax * (1 << (a.prec + 1))) >= (1 << 15)) break;
    a.w.resize(out);
    for (int i = 0; i < out; ++i)
        for (double w : wd[i]) {
            const double v = w * (1 << a.prec);
            a.w[i].push_back(v < 0 ? static_cast<int>(-0.5 + v) : static_cast<int>(0.5 + v));
        }
    return a;
}

/// one pass along an axis of an 8-bit RGB image; stride: bytes between neighbours along it; lines, line_in, line_out: the
/// other axis. Each output is rounded and clipped to 8 bits, as torch does between its two passes.
void torch_pass(const uint8_t* src, uint8_t* dst, const TorchAxis& a, int out, int stride, int lines, int line_in, int line_out) {
    #pragma omp parallel for schedule(static)
    for (int l = 0; l < lines; ++l)
        for (int i = 0; i < out; ++i)
            for (int c = 0; c < 3; ++c) {
                int64_t acc = int64_t(1) << (a.prec - 1);
                const uint8_t* s = src + static_cast<size_t>(l) * line_in + static_cast<size_t>(a.xmin[i]) * stride + c;
                for (size_t j = 0; j < a.w[i].size(); ++j) acc += int64_t(s[j * stride]) * a.w[i][j];
                acc >>= a.prec;
                dst[static_cast<size_t>(l) * line_out + static_cast<size_t>(i) * stride + c] =
                    static_cast<uint8_t>(acc < 0 ? 0 : acc > 255 ? 255 : acc);
            }
}

/// the crop of rgb (rows of `stride` pixels) at (y0, x0), h x w px -> patches in (dy, dx, channel) order, in [-1, 1]
Lfm2Crop lfm2_patchify(const uint8_t* rgb, int stride, int y0, int x0, int h, int w) {
    // (v - 127.5) / 127.5 in fp32, then bf16; in double and rounded once it is the correctly rounded fp32 quotient
    static const auto norm = [] {
        std::array<bf16, 256> t{};
        for (int v = 0; v < 256; ++v) t[v] = bf16(static_cast<float>((v - 127.5) / 127.5));
        return t;
    }();
    Lfm2Crop c;
    c.ph = h / PATCH_SIZE;
    c.pw = w / PATCH_SIZE;
    c.patches.resize(static_cast<size_t>(c.ph) * c.pw * LFM2_PATCH_DIM);
    for (int py = 0; py < c.ph; ++py)
        for (int px = 0; px < c.pw; ++px) {
            bf16* o = &c.patches[(static_cast<size_t>(py) * c.pw + px) * LFM2_PATCH_DIM];
            for (int dy = 0; dy < PATCH_SIZE; ++dy) {
                const uint8_t* s = rgb + (static_cast<size_t>(y0 + py * PATCH_SIZE + dy) * stride + x0 + px * PATCH_SIZE) * 3;
                for (int k = 0; k < PATCH_SIZE * 3; ++k) o[dy * PATCH_SIZE * 3 + k] = norm[s[k]];
            }
        }
    return c;
}

}  // namespace

std::vector<uint8_t> torch_resize_bicubic(const uint8_t* src, int in_w, int in_h, int out_w, int out_h) {
    std::vector<uint8_t> t(src, src + static_cast<size_t>(in_w) * in_h * 3);
    if (out_w != in_w) {
        std::vector<uint8_t> o(static_cast<size_t>(out_w) * in_h * 3);
        torch_pass(t.data(), o.data(), torch_axis(in_w, out_w), out_w, 3, in_h, in_w * 3, out_w * 3);
        t.swap(o);
    }
    if (out_h != in_h) {
        std::vector<uint8_t> o(static_cast<size_t>(out_w) * out_h * 3);
        torch_pass(t.data(), o.data(), torch_axis(in_h, out_h), out_h, out_w * 3, out_w, 3, 3);
        t.swap(o);
    }
    return t;
}

Lfm2Crops lfm2vl_crops(const image_data_t& rgb) {
    const int width = rgb.width, height = rgb.height;
    constexpr int FACTOR = 32, MAX_PIXELS = 256 * 1024, MIN_PIXELS = 64 * 1024, TILE = 512;
    // smart resize: sides rounded to 32 (Python's round: half to even, as nearbyint), the area kept in [MIN, MAX] px
    const auto round32 = [](double v) { return static_cast<int>(std::nearbyint(v / FACTOR)) * FACTOR; };
    int h = std::max(FACTOR, round32(height)), w = std::max(FACTOR, round32(width));
    if (int64_t(h) * w > MAX_PIXELS) {
        const double beta = std::sqrt(static_cast<double>(height) * width / MAX_PIXELS);
        h = std::max(FACTOR, static_cast<int>(std::floor(height / beta / FACTOR)) * FACTOR);
        w = std::max(FACTOR, static_cast<int>(std::floor(width / beta / FACTOR)) * FACTOR);
    } else if (int64_t(h) * w < MIN_PIXELS) {
        const double beta = std::sqrt(static_cast<double>(MIN_PIXELS) / (static_cast<double>(height) * width));
        h = static_cast<int>(std::ceil(height * beta / FACTOR)) * FACTOR;
        w = static_cast<int>(std::ceil(width * beta / FACTOR)) * FACTOR;
    }
    // too large for one crop (max_pixels_tolerance 2): tiles of the grid closest to the aspect, then the thumbnail
    const bool large = int64_t(std::max(16, round32(height))) * std::max(16, round32(width)) > 2 * int64_t(MAX_PIXELS);
    Lfm2Crops out;
    if (large) {
        // (columns, rows) of 2..10 tiles in upstream's order; on a tie the later one wins when the image covers more than
        // half its tiles
        static const int ratios[][2] = {{1, 2}, {2, 1}, {3, 1}, {1, 3}, {2, 2}, {4, 1}, {1, 4}, {5, 1}, {1, 5},
                                        {1, 6}, {6, 1}, {3, 2}, {2, 3}, {7, 1}, {1, 7}, {4, 2}, {2, 4}, {1, 8},
                                        {8, 1}, {1, 9}, {3, 3}, {9, 1}, {2, 5}, {5, 2}, {10, 1}, {1, 10}};
        int gw = 1, gh = 1;
        double best = std::numeric_limits<double>::max();
        for (const auto& r : ratios) {
            const double diff = std::fabs(static_cast<double>(width) / height - static_cast<double>(r[0]) / r[1]);
            if (diff < best || (diff == best && static_cast<double>(width) * height > 0.5 * TILE * TILE * r[0] * r[1])) {
                gw = r[0];
                gh = r[1];
                best = diff;
            }
        }
        const std::vector<uint8_t> big = torch_resize_bicubic(rgb.pixels.data(), width, height, gw * TILE, gh * TILE);
        out.rows = gh;
        out.cols = gw;
        for (int r = 0; r < gh; ++r)
            for (int c = 0; c < gw; ++c) out.crops.push_back(lfm2_patchify(big.data(), gw * TILE, r * TILE, c * TILE, TILE, TILE));
    }
    const std::vector<uint8_t> thumb = torch_resize_bicubic(rgb.pixels.data(), width, height, w, h);
    out.crops.push_back(lfm2_patchify(thumb.data(), w, 0, 0, h, w));
    return out;
}

}  // namespace flm::decision_image

#if defined(_MSC_VER)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

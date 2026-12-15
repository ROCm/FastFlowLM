// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_image.cpp
/// \brief The crops d1-omni-600M reads of an image (d1o_image_crops): upstream's vision.preprocess, pixel for pixel.
///
/// LFM2-VL's smart resize and tiling, and torchvision's resize of a uint8 tensor (BILINEAR, antialias=True), whose
/// int16 fixed point (aten's uint8 path) this reproduces bit for bit; Pillow's 22-bit scheme differs by 1 on about 2%
/// of pixels. The rounding steps need exact IEEE double arithmetic, so this file turns the build's fast-math off.
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "models/d1o/d1o_npu.hpp"
#include "d1o_simd.hpp"

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-fast-math")
#endif

namespace {

constexpr int PATCH = 16, PATCH_DIM = 3 * PATCH * PATCH, TILE = 512;

/// one axis of the resize: output i reads input [xmin[i], xmin[i] + w[i].size()) with int16 weights of `prec` bits
struct axis_t {
    std::vector<int> xmin;
    std::vector<std::vector<int>> w;
    int prec = 0;
};

/// torch's antialiased bilinear weights (a triangle as wide as the scale when shrinking), in double, then its uint8 path's
/// fixed point: the precision is the largest under 22 bits at which the largest weight of the axis, doubled, stays under
/// 2^15. (Pillow uses 22 bits always, which rounds differently.)
axis_t make_axis(int in, int out) {
    axis_t a;
    const double scale = (double)in / out, support = std::max(scale, 1.0), inv = scale >= 1.0 ? 1.0 / scale : 1.0;
    std::vector<std::vector<double>> wd(out);
    double wmax = 0;
    for (int i = 0; i < out; ++i) {
        const double center = scale * (i + 0.5);
        const int x0 = std::max((int)(center - support + 0.5), 0);
        const int n = std::min((int)(center + support + 0.5), in) - x0;
        double total = 0;
        for (int j = 0; j < n; ++j) {
            const double w = std::max(0.0, 1.0 - std::abs((j + x0 - center + 0.5) * inv));
            wd[i].push_back(w);
            total += w;
        }
        if (total != 0)
            for (double& w : wd[i]) w /= total;
        for (double w : wd[i]) wmax = std::max(wmax, w);
        a.xmin.push_back(x0);
    }
    for (a.prec = 0; a.prec < 22; ++a.prec)
        if ((int)(0.5 + wmax * (1 << (a.prec + 1))) >= (1 << 15)) break;
    a.w.resize(out);
    for (int i = 0; i < out; ++i)
        for (double w : wd[i]) a.w[i].push_back((int)std::floor(0.5 + w * (1 << a.prec)));   // the weights are >= 0
    return a;
}

/// one pass along an axis of an 8-bit RGB image; stride: elements between neighbours along it, lines / line_stride: the
/// other axis. Each output is rounded and clipped to 8 bits, as torch does between its two passes.
void resize_pass(const uint8_t* src, uint8_t* dst, const axis_t& a, int out, int stride_in, int stride_out, int lines, int line_in,
                 int line_out) {
#pragma omp parallel for num_threads(d1o_simd::threads())
    for (int l = 0; l < lines; ++l)
        for (int i = 0; i < out; ++i)
            for (int c = 0; c < 3; ++c) {
                int64_t acc = (int64_t)1 << (a.prec - 1);
                const uint8_t* s = src + (size_t)l * line_in + (size_t)a.xmin[i] * stride_in + c;
                for (size_t j = 0; j < a.w[i].size(); ++j) acc += (int64_t)s[j * stride_in] * a.w[i][j];
                dst[(size_t)l * line_out + (size_t)i * stride_out + c] = (uint8_t)std::clamp<int64_t>(acc >> a.prec, 0, 255);
            }
}

/// an RGB image (rows of w * 3 bytes) resized to oh x ow: the horizontal pass, then the vertical one (an axis whose size
/// does not change is skipped)
std::vector<uint8_t> resize_rgb(const uint8_t* rgb, int w, int h, int ow, int oh) {
    std::vector<uint8_t> t(rgb, rgb + (size_t)w * h * 3);
    if (ow != w) {
        std::vector<uint8_t> o((size_t)ow * h * 3);
        resize_pass(t.data(), o.data(), make_axis(w, ow), ow, 3, 3, h, w * 3, ow * 3);
        t.swap(o);
    }
    if (oh != h) {
        std::vector<uint8_t> o((size_t)ow * oh * 3);
        resize_pass(t.data(), o.data(), make_axis(h, oh), oh, ow * 3, ow * 3, ow, 3, 3);
        t.swap(o);
    }
    return t;
}

/// the crop of rgb (rows of `stride` pixels) at (y0, x0), h x w px -> patches in (dy, dx, channel) order, scaled to [-1, 1]
d1o_crop patchify(const uint8_t* rgb, int stride, int y0, int x0, int h, int w) {
    // tvf.normalize: (v - 127.5) / 127.5 in fp32. Computed in double and rounded once it is the correctly rounded fp32
    // quotient (n / 255 is never within 2^-33 of a float midpoint), whatever the compiler does with the division.
    static const auto norm = [] {
        std::array<float, 256> t{};
        for (int v = 0; v < 256; ++v) t[v] = (float)((v - 127.5) / 127.5);
        return t;
    }();
    d1o_crop c;
    c.ph = h / PATCH;
    c.pw = w / PATCH;
    c.pixels.resize((size_t)c.ph * c.pw * PATCH_DIM);
    for (int py = 0; py < c.ph; ++py)
        for (int px = 0; px < c.pw; ++px) {
            float* o = &c.pixels[((size_t)py * c.pw + px) * PATCH_DIM];
            for (int dy = 0; dy < PATCH; ++dy) {
                const uint8_t* s = rgb + ((size_t)(y0 + py * PATCH + dy) * stride + x0 + px * PATCH) * 3;
                for (int k = 0; k < PATCH * 3; ++k) o[dy * PATCH * 3 + k] = norm[s[k]];
            }
        }
    return c;
}

}  // namespace

std::vector<d1o_crop> d1o_image_crops(const uint8_t* rgb, int width, int height) {
    if (!rgb || width < 1 || height < 1) throw std::invalid_argument("d1o: empty image");
    // LFM2-VL's smart resize: sides rounded to 32 (Python's round: half to even, as nearbyint), the area kept within
    // 64 x 1024 to 256 x 1024 px
    constexpr int factor = 32, maximum = 256 * 1024, minimum = 64 * 1024;
    auto round32 = [&](double v) { return (int)std::nearbyint(v / factor) * factor; };
    int h = std::max(factor, round32(height)), w = std::max(factor, round32(width));
    if ((int64_t)h * w > maximum) {
        const double beta = std::sqrt((double)height * width / maximum);
        h = std::max(factor, (int)std::floor(height / beta / factor) * factor);
        w = std::max(factor, (int)std::floor(width / beta / factor) * factor);
    } else if ((int64_t)h * w < minimum) {
        const double beta = std::sqrt((double)minimum / ((double)height * width));
        h = (int)std::ceil(height * beta / factor) * factor;
        w = (int)std::ceil(width * beta / factor) * factor;
    }
    const bool large = (int64_t)std::max(16, round32(height)) * std::max(16, round32(width)) > 2 * (int64_t)maximum;

    std::vector<d1o_crop> crops;
    if (large) {
        // the grid closest to the aspect; on a tie the later one (in this order, upstream's) wins when the image covers more
        // than half its tiles. (columns, rows), sorted by tile count; the order within a count is upstream's.
        static const int ratios[][2] = {{1, 2}, {2, 1}, {3, 1}, {1, 3}, {2, 2}, {4, 1}, {1, 4}, {5, 1}, {1, 5},
                                        {1, 6}, {6, 1}, {3, 2}, {2, 3}, {7, 1}, {1, 7}, {4, 2}, {2, 4}, {1, 8},
                                        {8, 1}, {1, 9}, {3, 3}, {9, 1}, {2, 5}, {5, 2}, {10, 1}, {1, 10}};
        int gw = 1, gh = 1;
        double best = std::numeric_limits<double>::max();
        for (const auto& r : ratios) {
            const double diff = std::abs((double)width / height - (double)r[0] / r[1]);
            if (diff < best || (diff == best && (double)width * height > 0.5 * TILE * TILE * r[0] * r[1])) {
                gw = r[0];
                gh = r[1];
                best = diff;
            }
        }
        const auto big = resize_rgb(rgb, width, height, gw * TILE, gh * TILE);
        for (int r = 0; r < gh; ++r)
            for (int c = 0; c < gw; ++c) crops.push_back(patchify(big.data(), gw * TILE, r * TILE, c * TILE, TILE, TILE));
    }
    const auto thumb = resize_rgb(rgb, width, height, w, h);
    crops.push_back(patchify(thumb.data(), w, 0, 0, h, w));
    return crops;
}

#if defined(_MSC_VER)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

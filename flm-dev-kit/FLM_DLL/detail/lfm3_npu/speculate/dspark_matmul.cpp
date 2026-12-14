// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include "dspark_matmul.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <immintrin.h>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

#include "npu_utils/npu_utils.hpp"

namespace lfm3_dspark {
namespace {

constexpr int kUnit = 4736, kOutputUnit = 96, kChannels = 16;
constexpr int kInputOffset = 128, kRows = 8, kColumnBlock = 256, kMaxColumns = 3072;
constexpr int kProj8 = 8, kGemmb = 11;
constexpr std::array<npu_tiles, 8> kTiles{IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

size_t align_page(size_t bytes) { return (bytes + 4095) / 4096 * 4096; }

struct channel {
    int slice = 0, first = 0, groups = 0;
    size_t weights = 0, weight_bytes = 0, input = 0;
};

struct input_task {
    int slice, groups;
    size_t offset;
};

struct projection {
    std::vector<dspark_matmul::part> parts;
    std::array<channel, kChannels> channels;
    std::vector<input_task> inputs;
    int cols, rows = 0;
    bool q4k;
    int slices = 1, slice_cols = 0, blocks = 0, header_units = 0, output_units = 0;
    size_t offset = 0, bytes = 0, slice_bytes = 0;
    std::optional<flm_rt::run> run;
};

// Up to 2 BFP16 slices fit in dedicated shim BDs alongside the S2MM BD (avoiding per-channel weight syncs).
bool uses_io_inputs(const projection& p) { return p.q4k || p.slices <= 2; }

void pack_input(uint8_t* dst, const float* src, int rows, const projection& p, int slice) {
    auto* x = reinterpret_cast<uint16_t*>(dst + kInputOffset);
    const __m512i half = _mm512_set1_epi32(0x7fff);
    const __m512i one = _mm512_set1_epi32(1);
    for (int col = 0; col < p.slice_cols; col += 64) {
        for (int row = 0; row < rows; ++row) {
            const float* in = src + static_cast<size_t>(row) * p.cols + static_cast<size_t>(slice) * p.slice_cols + col;
            uint16_t* out = x + row * 64;
            for (int i = 0; i < 64; i += 16) {
                const __m512i u = _mm512_loadu_si512(in + i);
                const __m512i bias = _mm512_add_epi32(half, _mm512_and_si512(_mm512_srli_epi32(u, 16), one));
                const __m256i h = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(u, bias), 16));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), h);
            }
        }
        std::fill(x + rows * 64, x + kRows * 64, uint16_t{0});
        x += kRows * 64;
    }
}

void write_header(uint8_t* dst, int op, int groups, int blocks) {
    std::memset(dst, 0, kInputOffset);
    const std::array<int32_t, 4> header{op, groups, blocks, 1};
    std::memcpy(dst, header.data(), sizeof(header));
}

void wait_short(flm_rt::run& run) {
#if !defined(FLM_USE_HRX)
    // Short NPU projections finish in 0.2-1.5 ms; a brief poll avoids OS interrupt wake-up overhead.
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        const auto st = run.state();
        if (st == ERT_CMD_STATE_COMPLETED) return;
        if (st != ERT_CMD_STATE_NEW && st != ERT_CMD_STATE_QUEUED && st != ERT_CMD_STATE_RUNNING &&
            st != ERT_CMD_STATE_SUBMITTED)
            break;
        if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(20)) break;
        _mm_pause();
    }
#endif
    flm::npu::wait_for_completion(run, "lfm3 DSpark matmul");
}

void q4k_to_npu(uint8_t* dst, const uint8_t* src) {
    // Package planes are interleaved by row. OP_PROJ8 consumes even and odd rows on separate cores.
    for (int half = 0; half < 2; ++half) {
        for (int parity = 0; parity < 2; ++parity) {
            const int plane = 2 * half + parity;
            for (int r = 0; r < 8; ++r) {
                const int row = 16 * half + 2 * r + parity;
                for (int g = 0; g < 8; ++g) {
                    dst[plane * 64 + g * 8 + r] = src[g * 32 + row];
                    dst[256 + plane * 64 + g * 8 + r] = src[256 + g * 32 + row];
                }
                std::memcpy(dst + 4608 + plane * 16 + 2 * r, src + 4608 + 2 * row, 2);
                std::memcpy(dst + 4672 + plane * 16 + 2 * r, src + 4672 + 2 * row, 2);
            }
        }
        for (int kt = 0; kt < 32; ++kt) {
            auto* even = dst + 512 + 2048 * half + 32 * kt;
            auto* odd = even + 1024;
            for (int r = 0; r < 8; ++r) {
                for (int k = 0; k < 8; k += 2) {
                    const auto a = src[512 + (8 * kt + k) * 16 + 8 * half + r];
                    const auto b = src[512 + (8 * kt + k + 1) * 16 + 8 * half + r];
                    even[r * 4 + k / 2] = static_cast<uint8_t>((a & 15) | (b << 4));
                    odd[r * 4 + k / 2] = static_cast<uint8_t>((a >> 4) | (b & 0xf0));
                }
            }
        }
    }
}

void pack_weights(const projection& p, uint8_t* dst) {
    std::vector<const uint8_t*> rows;
    const int row_step = p.q4k ? 32 : 1;
    const size_t stride = p.q4k ? static_cast<size_t>(p.cols / kColumnBlock) * kUnit
                                : static_cast<size_t>(p.cols / 8) * 9;
    for (const auto& part : p.parts)
        for (int row = 0; row < part.rows / row_step; ++row) rows.push_back(part.data + static_cast<size_t>(row) * stride);

    const bool embed_headers = !uses_io_inputs(p);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < kChannels; ++i) {
        const auto& c = p.channels[i];
        auto* out = dst + c.weights;
        if (p.q4k) {
            // One task per channel: [group of 3 row blocks][K block][row block].
            for (int g = c.first; g < c.first + c.groups; ++g)
                for (int k = 0; k < p.blocks; ++k)
                    for (int r = 0; r < 3; ++r, out += kUnit)
                        if (g * 3 + r < p.rows / 32)
                            q4k_to_npu(out, rows[g * 3 + r] + static_cast<size_t>(c.slice * p.blocks + k) * kUnit);
        } else {
            for (int s = 0; s < p.slices; ++s) {
                if (embed_headers) {
                    write_header(out, kGemmb, c.groups, p.blocks);
                    out += static_cast<size_t>(p.header_units) * kUnit;
                }
                for (int g = c.first; g < c.first + c.groups; ++g) {
                    for (int k = 0; k < p.blocks; ++k, out += kUnit) {
                        for (int kt = 0; kt < 32; ++kt) {
                            for (int r = 0; r < 16 && 16 * g + r < p.rows; ++r) {
                                const auto* in = rows[16 * g + r] +
                                    static_cast<size_t>((s * p.blocks + k) * 32 + kt) * 9;
                                std::memcpy(out + (kt * 16 + r) * 9, in, 9);
                            }
                        }
                    }
                }
            }
        }
    }
}

void gen_sequence(npu_sequence& seq, const projection& p, size_t input_base) {
    const bool io_inputs = uses_io_inputs(p);
    const size_t header_bytes = static_cast<size_t>(p.header_units) * kUnit;
    for (int i = 0; i < kChannels; ++i) {
        const auto& c = p.channels[i];
        const auto tile = kTiles[i % 8];
        const int half = i / 8;
        const auto ch = half ? it_channel_1 : it_channel_0;
        const uint32_t output = p.q4k ? c.groups * kRows : p.output_units;
        // S2MM on BD 14/15 leaves BDs 0..5 (ch0) and 6..11 (ch1) free for multi-slice MM2S pairs.
        seq.npu_dma_memcpy_nd(4, 0, S2MM, tile, npu_bd_id(14 + half), ch,
            {0, 0, 0, static_cast<uint32_t>(i * p.output_units * kOutputUnit)},
            {1, 1, 1, output * kOutputUnit}, {0, 0, 0, 1});
        if (p.q4k) {
            seq.npu_dma_memcpy_nd(4, 0, MM2S, tile, npu_bd_id(6 * half), ch,
                {0, 0, 0, static_cast<uint32_t>((input_base + c.input) / 4)},
                {1, 1, 1, static_cast<uint32_t>(header_bytes / 4)}, {0, 0, 0, 1});
            seq.npu_dma_memcpy_nd(1, 1, MM2S, tile, npu_bd_id(6 * half + 1), ch,
                {0, 0, 0, static_cast<uint32_t>(c.weights)}, {1, 1, 1, static_cast<uint32_t>(c.weight_bytes)},
                {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        } else if (io_inputs) {
            for (int s = 0; s < p.slices; ++s) {
                seq.npu_dma_memcpy_nd(4, 0, MM2S, tile, npu_bd_id(6 * half + 2 * s), ch,
                    {0, 0, 0, static_cast<uint32_t>((input_base + p.inputs[s].offset) / 4)},
                    {1, 1, 1, static_cast<uint32_t>(header_bytes / 4)}, {0, 0, 0, 1});
                seq.npu_dma_memcpy_nd(1, 1, MM2S, tile, npu_bd_id(6 * half + 2 * s + 1), ch,
                    {0, 0, 0, static_cast<uint32_t>(c.weights + static_cast<size_t>(s) * p.slice_bytes)},
                    {1, 1, 1, static_cast<uint32_t>(p.slice_bytes)}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
            }
        } else {
            seq.npu_dma_memcpy_nd(1, 1, MM2S, tile, npu_bd_id(6 * half), ch,
                {0, 0, 0, static_cast<uint32_t>(c.weights)}, {1, 1, 1, static_cast<uint32_t>(c.weight_bytes)},
                {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        }
    }
    for (int i = 0; i < kChannels; ++i) seq.npu_dma_wait(kTiles[i % 8], S2MM, i < 8 ? it_channel_0 : it_channel_1);
    seq.cmds2seq();
}

}  // namespace

struct dspark_matmul::Impl {
    explicit Impl(npu_app_manager& manager) : manager(manager) {}
    npu_app_manager& manager;
    buffer<uint8_t> io, weights;
    std::map<std::tuple<int, int, bool>, npu_app> apps;
    std::vector<projection> projections;
    std::vector<uint8_t> scratch;
    size_t weight_bytes = 0, output_bytes = 0, input_bytes = 0, input_base = 0;
};

dspark_matmul::dspark_matmul(npu_xclbin_manager& npu, const std::string& xclbin)
    : impl_(std::make_unique<Impl>(*npu.register_xclbin(xclbin))) {}
dspark_matmul::~dspark_matmul() = default;

int dspark_matmul::add(std::span<const part> parts, int cols, bool q4k) {
    auto& s = *impl_;
    auto& p = s.projections.emplace_back();
    p.parts.assign(parts.begin(), parts.end());
    p.cols = cols;
    p.q4k = q4k;
    for (const auto& part : parts) p.rows += part.rows;
    while (cols / p.slices > kMaxColumns) p.slices *= 2;
    p.slice_cols = cols / p.slices;
    p.blocks = p.slice_cols / kColumnBlock;
    p.header_units = (kInputOffset + p.slice_cols * kRows * 2 + kUnit - 1) / kUnit;
    p.offset = s.weight_bytes;

    const int groups = q4k ? (p.rows + 95) / 96 : (p.rows + 15) / 16;
    const int channels_per_slice = kChannels / p.slices;
    const int pairs = (groups + kChannels - 1) / kChannels;
    const bool io_inputs = uses_io_inputs(p);
    p.slice_bytes = static_cast<size_t>((io_inputs ? 0 : p.header_units) + pairs * p.blocks) * kUnit;
    size_t input_size = 0;
    if (!q4k && io_inputs) {
        for (int s_idx = 0; s_idx < p.slices; ++s_idx) {
            p.inputs.push_back({s_idx, pairs, input_size});
            input_size += static_cast<size_t>(p.header_units) * kUnit;
        }
    }
    for (int i = 0; i < kChannels; ++i) {
        auto& c = p.channels[i];
        if (q4k) {
            const int within_slice = i % channels_per_slice;
            c.slice = i / channels_per_slice;
            c.first = groups * within_slice / channels_per_slice;
            c.groups = groups * (within_slice + 1) / channels_per_slice - c.first;
            c.weight_bytes = static_cast<size_t>(c.groups) * p.blocks * 3 * kUnit;
        } else {
            c.first = i * pairs;
            c.groups = pairs;
            c.weight_bytes = static_cast<size_t>(p.slices) * p.slice_bytes;
        }
        c.weights = p.bytes;
        p.bytes += c.weight_bytes;
        p.output_units = std::max(p.output_units, q4k ? c.groups * kRows : c.groups * p.slices * 2);
        if (q4k) {
            auto found = std::find_if(p.inputs.begin(), p.inputs.end(), [&](const input_task& task) {
                return task.slice == c.slice && task.groups == c.groups;
            });
            if (found == p.inputs.end()) {
                p.inputs.push_back({c.slice, c.groups, input_size});
                c.input = input_size;
                input_size += static_cast<size_t>(p.header_units) * kUnit;
            } else {
                c.input = found->offset;
            }
        }
    }
    s.weight_bytes += align_page(p.bytes);
    s.output_bytes = std::max(s.output_bytes,
        static_cast<size_t>(kChannels) * p.output_units * kOutputUnit * sizeof(float));
    s.input_bytes = std::max(s.input_bytes, input_size);
    return static_cast<int>(s.projections.size()) - 1;
}

void dspark_matmul::upload() {
    auto& s = *impl_;
    s.input_base = align_page(s.output_bytes);
    s.io = s.manager.create_bo_buffer<uint8_t>(s.input_base + s.input_bytes);
    s.weights = s.manager.create_bo_buffer<uint8_t>(s.weight_bytes);
    std::memset(s.weights.data(), 0, s.weight_bytes);
    for (const auto& p : s.projections) pack_weights(p, s.weights.data() + p.offset);
    s.weights.sync_to_device();

    for (auto& p : s.projections) {
        const auto key = std::tuple{p.rows, p.cols, p.q4k};
        auto it = s.apps.find(key);
        if (it == s.apps.end()) {
            it = s.apps.emplace(key, s.manager.create_app()).first;
            gen_sequence(*it->second.seq(), p, s.input_base);
        }
        p.run.emplace(it->second.create_run(s.io, bound_arg{&s.weights, p.offset}));
    }
}

void dspark_matmul::run(int id, const float* x, int rows, float* y) {
    auto& s = *impl_;
    auto& p = s.projections[id];
    const size_t input_bytes = kInputOffset + p.slice_cols * kRows * 2;
    const uint8_t* previous = nullptr;
    int previous_slice = -1;
    for (const auto& task : p.inputs) {
        const size_t offset = s.input_base + task.offset;
        auto* dst = s.io.data() + offset;
        write_header(dst, p.q4k ? kProj8 : kGemmb, task.groups, p.blocks);
        if (task.slice == previous_slice) {
            std::memcpy(dst + kInputOffset, previous + kInputOffset, input_bytes - kInputOffset);
        } else {
            pack_input(dst, x, rows, p, task.slice);
            previous_slice = task.slice;
            previous = dst;
        }
    }
    if (!p.inputs.empty()) s.io.sync_range_to_device_exact(s.input_base, p.inputs.back().offset + input_bytes);
    if (!uses_io_inputs(p)) {
        s.scratch.resize(input_bytes);
        for (int slice = 0; slice < p.slices; ++slice) {
            pack_input(s.scratch.data(), x, rows, p, slice);
            for (const auto& c : p.channels) {
                const size_t offset = p.offset + c.weights + static_cast<size_t>(slice) * p.slice_bytes + kInputOffset;
                std::memcpy(s.weights.data() + offset, s.scratch.data() + kInputOffset, input_bytes - kInputOffset);
                s.weights.sync_range_to_device_exact(offset, input_bytes - kInputOffset);
            }
        }
    }
    p.run->start();
    wait_short(*p.run);
    s.io.sync_range_from_device_exact(0, static_cast<size_t>(kChannels) * p.output_units * kOutputUnit * sizeof(float));

    if (!p.q4k) std::fill_n(y, static_cast<size_t>(rows) * p.rows, 0.0f);
    for (int i = 0; i < kChannels; ++i) {
        const auto& c = p.channels[i];
        const auto* src = reinterpret_cast<const float*>(s.io.data()) +
            static_cast<size_t>(i) * p.output_units * kOutputUnit;
        if (p.q4k) {
            for (int g = 0; g < c.groups; ++g) {
                const int first = (c.first + g) * 96;
                const int n = std::min(96, p.rows - first);
                for (int t = 0; t < rows; ++t) {
                    auto* dest = y + static_cast<size_t>(t) * p.rows + first;
                    const auto* row = src + static_cast<size_t>(g * kRows + t) * kOutputUnit;
                    if (c.slice == 0) std::copy_n(row, n, dest);
                    else for (int j = 0; j < n; ++j) dest[j] += row[j];
                }
            }
        } else {
            for (int slice = 0; slice < p.slices; ++slice) {
                for (int g = 0; g < c.groups; ++g) {
                    for (int j = 0; j < 16 && (c.first + g) * 16 + j < p.rows; ++j) {
                        const auto* out = src +
                            static_cast<size_t>((slice * c.groups + g) * 2 + j / 8) * kOutputUnit + (j % 8) * kRows;
                        const size_t col = static_cast<size_t>((c.first + g) * 16 + j);
                        for (int t = 0; t < rows; ++t) y[static_cast<size_t>(t) * p.rows + col] += out[t];
                    }
                }
            }
        }
    }
}

}  // namespace lfm3_dspark

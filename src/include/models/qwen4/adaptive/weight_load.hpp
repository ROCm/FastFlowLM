/// \file weight_load.hpp
/// \brief Read immutable projection spans from the leased first shard.
#pragma once

#include "models/qwen4/adaptive/hipep_ple.hpp"
#include "models/qwen4/adaptive/reads.hpp"

namespace flm::qwen4::adaptive {

struct WeightLoad {
    uint64_t file, bytes, dest;
    std::optional<PleTile> tile;
};

/// Read each sector of a tensor once. Neither GGUF tensor starts nor widening
/// tiles are sector-aligned. Accumulate only the live slice of a tile in a
/// pre-admitted device window. Do not reuse it until the widening split drains.
inline Drain load_weight(auto& queue, const WeightLoad& load, Condition pressure,
                         std::stop_token stop, auto& work) {
    constexpr uint64_t end = 14806671456ULL; // token table, not a load-time weight
    const auto [file, bytes, dest, tile] = load;
    const uint64_t width = tile ? widen_bytes(*tile) : kReadBytes;
    if (file < 11006560 || !bytes || bytes > 349634560 || file > end - bytes || dest % 256 ||
        dest > UINT64_MAX - bytes * 2 ||
        (tile && (*tile == PleTile::Projection ? bytes % width || bytes > 32 * width :
                  (*tile != PleTile::Taps && *tile != PleTile::IndexKey) || bytes != width)))
        throw std::invalid_argument("invalid Qwen4 weight load");

    constexpr uint64_t mask = kReadAlignment - 1;
    const auto last = (file + bytes + mask) & ~mask;
    std::vector<ReadRange> batch;
    for (uint64_t pos = file & ~mask; pos < last; pos += kReadBytes)
        batch.push_back({pos, std::min<uint64_t>(kReadBytes, last - pos), {}});
    return queue.read(0, batch, pressure, stop, [&](const ReadRange& r, auto data) {
        const auto start = std::max(r.offset, file);
        const auto count = std::min(r.offset + r.bytes, file + bytes) - start;
        auto src = data.subspan(start - r.offset, count);
        uint64_t pos = start - file;
        if (!tile) return work.prepared(dest + pos, src);
        while (!src.empty()) {
            if (stop.stop_requested()) return Drain::Cancelled;
            const auto n = std::min<uint64_t>(width - pos % width, src.size());
            auto rc = work.stage(pos % width, src.first(n));
            if (rc != Drain::Complete) return rc;
            pos += n;
            src = src.subspan(n);
            if (!(pos % width)) {
                if (stop.stop_requested()) return Drain::Cancelled;
                rc = work.widen(*tile, dest + 2 * (pos - width));
                if (rc != Drain::Complete) return rc;
            }
        }
        return Drain::Complete;
    });
}

} // namespace flm::qwen4::adaptive

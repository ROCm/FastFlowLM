/// \file iq4_rows.hpp
/// \brief Plan compact IQ4_NL row reads for the pinned Qwen4 UD-IQ2_M shards.
#pragma once

#include "models/qwen4/adaptive/vocabulary.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace flm::qwen4::adaptive {

/// Exactly one token or sixteen PLE lookups. The authenticated package owns the
/// files. Read only unique rows into a zeroed 1152-byte window and bind it as
/// one weight. Only indices() determines the order consumed by GET_ROWS.
class Iq4Window {
public:
    struct Read {
        uint64_t file_offset, packed_offset, bytes;
    };

    static Iq4Window token(int32_t id) {
        // The last 243 rows of the 248320-row table are tokenizer padding.
        return Iq4Window(std::array{id}, kTextRows, 14806671456ULL);
    }
    static constexpr Iq4Window ple(const std::array<int32_t, 16>& ids) {
        return Iq4Window(ids, 160003584, 192);
    }

    /// Plan the 16 file reads for one token. The caller supplies preceding
    /// consumed IDs in chronological order. Only the last two matter, even
    /// across tiles or after replay. Position limits belong to admission.
    /// This is address calculation only: HIP EP decodes the packed rows.
    static constexpr Iq4Window ple_for(int32_t current, std::span<const int32_t> prior) {
        // Pinned qwen4exp.ple metadata. The last 498 storage rows are padding.
        constexpr uint64_t multipliers[] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
        constexpr int32_t offsets[] = {
            0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
            80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
            160003086};
        constexpr int32_t boundary = 248044; // PLE history cut, not the Chat end-of-turn ID
        if (current < 0 || current >= kTextRows)
            throw std::invalid_argument("invalid Qwen4 PLE token");
        std::array<int32_t, 16> rows{};
        uint64_t mixed = multipliers[0] * current;
        bool cut = false;
        for (size_t back = 1; back <= 2; ++back) {
            const auto id = prior.size() < back ? boundary : prior[prior.size() - back];
            if (id < 0 || id >= kTextRows) throw std::invalid_argument("invalid Qwen4 PLE history");
            cut = cut || id == boundary;
            mixed ^= multipliers[back] * (cut ? boundary : id);
            for (size_t h = (back - 1) * 8; h < back * 8; ++h)
                rows[h] = offsets[h] + static_cast<int32_t>(mixed % (offsets[h + 1] - offsets[h]));
        }
        return ple(rows);
    }

    int shard() const { return table_rows_ == 1 ? 0 : 1; }
    int64_t table_rows() const { return static_cast<int64_t>(table_rows_); }
    int64_t width() const { return 2048 / table_rows(); }
    constexpr std::span<const Read> reads() const { return {reads_.data(), unique_}; }
    // Four streams start with the same token embedding. Select the sole
    // packed row four times, not four file reads or four packed weights.
    constexpr std::span<const int32_t> indices() const {
        return {indices_.data(), table_rows_ == 1 ? 4 : table_rows_};
    }

private:
    template<size_t N>
    constexpr Iq4Window(const std::array<int32_t, N>& ids, int32_t limit, uint64_t base) : table_rows_(N) {
        static_assert(N == 1 || N == 16);
        constexpr uint64_t bytes = 1152 / N; // 18 bytes per block of 32 values
        for (size_t i = 0; i < N; ++i) {
            if (ids[i] < 0 || ids[i] >= limit)
                throw std::invalid_argument("invalid Qwen4 IQ4_NL row");
            const auto offset = base + bytes * ids[i];
            size_t slot = 0;
            while (slot < unique_ && reads_[slot].file_offset != offset) ++slot;
            if (slot == unique_) reads_[unique_++] = {offset, slot * bytes, bytes};
            indices_[i] = static_cast<int32_t>(slot);
        }
    }

    size_t table_rows_, unique_ = 0;
    std::array<Read, 16> reads_{};
    std::array<int32_t, 16> indices_{};
};

} // namespace flm::qwen4::adaptive

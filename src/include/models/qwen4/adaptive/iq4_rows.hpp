/// \file iq4_rows.hpp
/// \brief Plan compact IQ4_NL row reads for the pinned Qwen4 UD-IQ2_M shards.
#pragma once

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
        return Iq4Window(std::array{id}, 248077, 14806671456ULL);
    }
    static Iq4Window ple(const std::array<int32_t, 16>& ids) {
        return Iq4Window(ids, 160003584, 192);
    }

    int shard() const { return count_ == 1 ? 0 : 1; }
    int64_t width() const { return count_ == 1 ? 2048 : 128; }
    std::span<const Read> reads() const { return {reads_.data(), unique_}; }
    std::span<const int32_t> indices() const { return {indices_.data(), count_}; }

private:
    template<size_t N>
    Iq4Window(const std::array<int32_t, N>& ids, int32_t limit, uint64_t base) : count_(N) {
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

    size_t count_, unique_ = 0;
    std::array<Read, 16> reads_{};
    std::array<int32_t, 16> indices_{};
};

} // namespace flm::qwen4::adaptive

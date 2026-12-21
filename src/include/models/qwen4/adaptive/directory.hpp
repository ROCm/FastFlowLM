/// \file directory.hpp
/// \brief Pinned Qwen4 GGUF v3 geometry. Header identity is not payload trust.
#pragma once

#include "models/qwen4/adaptive/routed_ir.hpp"
#include "picosha2.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <stop_token>
#include <string_view>
#include <utility>

namespace flm::qwen4::adaptive {

/// Read a bounded prefix from each already leased object. Only the exact
/// padded header digests authorize the directory positions below. Do not
/// interpret an arbitrary metadata length, tensor count or data address.
class GgufDirectory {
    struct Part {
        uint64_t length, count, directory, base;
        std::string_view digest;
    };
    static constexpr Part parts[]{
        {15092736096ULL, 911, 10948108, 11006560,
         "f82df46bf84e1a2c6e94901bd71850f84957b4b1d6ad4bc2915c568252ad14f9"},
        {11520258240ULL, 1, 106, 192,
         "32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad"}};

    using Input = std::span<const unsigned char>;
    template<class T>
    static T consume(Input& bytes) {
        static_assert(std::endian::native == std::endian::little);
        if (bytes.size() < sizeof(T)) throw std::runtime_error("short Qwen4 GGUF directory");
        T x;
        std::memcpy(&x, bytes.data(), sizeof(T));
        bytes = bytes.subspan(sizeof(T));
        return x;
    }

    static std::pair<uint64_t, uint64_t> block(int32_t type) {
        switch (type) {
        case 0: return {1, 4};
        case 1: case 30: return {1, 2};
        case 8: return {32, 34};
        case 12: return {256, 144};
        case 13: return {256, 176};
        case 14: return {256, 210};
        case 18: return {256, 98};
        case 20: return {32, 18};
        case 21: return {256, 110};
        case 22: return {256, 82};
        default: throw std::runtime_error("unsupported Qwen4 GGUF codec");
        }
    }

    void parse(const Part& part, Input data) {
        uint64_t cursor = part.base;
        for (uint64_t i = 0; i < part.count; ++i) {
            const auto size = consume<uint64_t>(data);
            if (!size || size > 64 || size > data.size()) throw std::runtime_error("invalid GGUF name");
            Weight w{std::string(reinterpret_cast<const char*>(data.data()), size), 0, {1, 1, 1}, cursor, 0};
            data = data.subspan(size);
            const auto rank = consume<uint32_t>(data);
            if (!rank || rank > w.ne.size()) throw std::runtime_error("invalid GGUF rank");
            for (size_t j = 0; j < rank; ++j) w.ne[j] = consume<uint64_t>(data);
            w.type = consume<int32_t>(data);
            const auto [elements, bytes] = block(w.type);
            if (w.ne[0] % elements || consume<uint64_t>(data) != cursor - part.base || cursor % 32)
                throw std::runtime_error("invalid Qwen4 GGUF block or file position");
            // This revision has no inter-tensor gaps and is in physical order.
            w.bytes = bytes;
            for (auto n : {w.ne[0] / elements, w.ne[1], w.ne[2]}) {
                if (!n || n > (part.length - cursor) / w.bytes)
                    throw std::runtime_error("invalid Qwen4 GGUF extent");
                w.bytes *= n;
            }
            cursor += w.bytes;
            records_.push_back(std::move(w));
        }
        if (cursor != part.length || data.size() >= 32)
            throw std::runtime_error("wrong Qwen4 GGUF directory end");
    }

public:
    /// read(shard, offset, span) must fill the entire span or throw.
    GgufDirectory(std::array<uint64_t, 2> sizes, auto&& read, std::stop_token stop = {}) {
        if (sizes[0] != parts[0].length || sizes[1] != parts[1].length)
            throw std::invalid_argument("wrong Qwen4 GGUF sizes or order");
        std::array<unsigned char, 65536> buffer;
        records_.reserve(parts[0].count + parts[1].count);
        for (size_t i = 0; i < sizes.size(); ++i) {
            const auto& p = parts[i];
            picosha2::hash256_one_by_one hash;
            // The last read holds the complete directory while we verify the prefix.
            for (uint64_t pos = 0; pos < p.base;) {
                if (stop.stop_requested()) throw std::runtime_error("Qwen4 directory cancelled");
                const auto end = pos < p.directory ? p.directory : p.base;
                const auto n = std::min<uint64_t>(end - pos, buffer.size());
                read(i, pos, std::span(buffer).first(n));
                if (!pos) {
                    Input prefix = std::span(buffer).first(n);
                    if (consume<uint32_t>(prefix) != 0x46554747 || consume<uint32_t>(prefix) != 3 ||
                        consume<uint64_t>(prefix) != p.count)
                        throw std::runtime_error("invalid Qwen4 GGUF version or count");
                }
                hash.process(buffer.begin(), buffer.begin() + n);
                pos += n;
            }
            hash.finish();
            if (stop.stop_requested()) throw std::runtime_error("Qwen4 directory cancelled");
            if (p.base - p.directory > buffer.size() || picosha2::get_hash_hex_string(hash) != p.digest)
                throw std::runtime_error("unrecognized Qwen4 GGUF header");
            parse(p, std::span(buffer).first(p.base - p.directory));
        }
    }

    std::span<const Weight> records() const { return records_; }

private:
    std::vector<Weight> records_;
};

} // namespace flm::qwen4::adaptive

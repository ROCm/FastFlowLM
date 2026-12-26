/// \file d1io_reference.hpp
/// \brief Scalar witness for the host split-ABI fixture, not a HIP arithmetic reference.
#pragma once

#include "header_input.hpp"

#include <algorithm>
#include <cstring>
#include <map>

namespace d1io_reference {

struct FileSlice {
    uint64_t offset, bytes;
    bool operator==(const FileSlice&) const = default;
};
struct Term {
    std::array<FileSlice, 3> projections;
    float coefficient;
    bool operator==(const Term&) const = default;
};
using Row = std::array<Term, 8>;
using Bank = std::map<uintptr_t, FileSlice>;
struct Planes {
    std::array<uintptr_t, 3> base;
    std::array<uint64_t, 3> stride;
    int64_t slots;
};

inline Row observe(const Bank& bank, const Planes& planes, std::span<const int32_t, 8> ids,
                   std::span<const float, 8> coefficients) {
    Row row{};
    for (size_t rank = 0; rank < row.size(); ++rank) {
        const auto slot = ids[rank];
        TEST_REQUIRE(slot >= 0 && slot < planes.slots);
        for (size_t p = 0; p < planes.base.size(); ++p) {
            const auto& slice = bank.at(planes.base[p] + slot * planes.stride[p]);
            TEST_REQUIRE(slice.bytes == planes.stride[p]);
            row[rank].projections[p] = slice;
        }
        row[rank].coefficient = coefficients[rank];
    }
    return row;
}

inline float scalar(const Row& row) {
    const auto value = [](FileSlice slice) { return 1 + (slice.offset / 32) % 31; };
    float sum = 0;
    for (const auto& [projections, coefficient] : row) {
        const auto [gate, up, down] = projections;
        // Exact dyadic arithmetic. The three tags affect the witness differently.
        sum += coefficient * static_cast<float>(value(gate) * (2 * value(up) + 1) + 3 * value(down));
    }
    return sum;
}

inline void require_serial(const Row& observed, const Row& serial) {
    for (size_t rank = 0; rank < serial.size(); ++rank)
        if (observed[rank] != serial[rank])
            throw std::runtime_error("D1io serial mismatch at Top-8 rank " + std::to_string(rank));
}

inline void bad_routes() {
    const Planes planes{{0x1000, 0x2000, 0x3000}, {64, 64, 96}, 8};
    std::array<int32_t, 8> ids{6, 0, 7, 2, 4, 5, 3, 1};
    std::array<float, 8> coefficients{16, 12, 10, 8, 7, 5, 4, 2};
    Bank bank;
    Row serial{};
    for (size_t rank = 0; rank < serial.size(); ++rank) {
        coefficients[rank] /= 64;
        serial[rank].coefficient = coefficients[rank];
        for (size_t p = 0; p < planes.base.size(); ++p) {
            const FileSlice slice{0x8000 + 0x400 * rank + 0x80 * p, planes.stride[p]};
            serial[rank].projections[p] = slice;
            bank.emplace(planes.base[p] + ids[rank] * planes.stride[p], slice);
        }
    }
    const auto bound = [&] { return observe(bank, planes, ids, coefficients); };
    const auto reject = [&] {
        RequireContains(RequireThrows<std::runtime_error>([&] { require_serial(bound(), serial); }),
                        "D1io serial mismatch at Top-8 rank");
    };
    require_serial(bound(), serial);
    std::swap(ids[0], ids[1]);
    std::swap(coefficients[0], coefficients[1]);
    TEST_REQUIRE(scalar(bound()) == scalar(serial)); // a sum-only check would pass
    reject();
    std::swap(ids[0], ids[1]); // correct slots but swapped coefficients
    reject();
    std::swap(coefficients[0], coefficients[1]);
    // Even an in-bounds, equally sized read can bind the wrong projection.
    auto& gate = bank.at(planes.base[0] + ids[0] * planes.stride[0]);
    auto& up = bank.at(planes.base[1] + ids[0] * planes.stride[1]);
    std::swap(gate, up);
    reject();
    std::swap(gate, up);
    // Same physical address and length, but an old expert's up projection.
    up = serial[1].projections[1];
    reject();
}

inline constexpr std::array<int, 34> kPrompt{
    41, 5, 901, 248076, 7, 1601, 91, 16, 5, 23, 2, 311, 47, 83, 9, 180, 56,
    93, 15, 28, 511, 14, 271, 65, 41, 87, 705, 17, 13, 121, 68, 31, 96, 77};

class Witness {
    static constexpr size_t layers = 40;
    static constexpr size_t feature_bytes = 2048 * sizeof(float);
    static constexpr std::array<size_t, 3> widths{33, 1, 1}, past{0, 33, 34};
    using Projections = std::array<FileSlice, 3>;
    using Directory = flm::qwen4::adaptive::GgufDirectory;
    using Weight = flm::qwen4::adaptive::Weight;
    struct Activity { size_t reads = 0, uploads = 0, overwrites = 0; };
    std::array<Activity, 3> activity_{};
    std::array<Projections, layers> files_{};
    uint64_t token_base_ = 0;
    Bank bank_;
    size_t routes_ = 0, tokens_ = 0;
    bool filling_ = false;
    struct Read { FileSlice range; bool used; };
    std::vector<Read> reads_; // of this layer, delivered or still being copied
    void *routed_out_ = nullptr, *shared_out_ = nullptr, *last_residual_ = nullptr;

    size_t step() const { return (routes_ - 1) / layers; }
    size_t layer() const { return (routes_ - 1) % layers; }
    size_t last_feature() const { return (widths.at(step()) - 1) * feature_bytes; }

    template<class T>
    static T load(const void* ptr, size_t offset = 0) {
        T value;
        std::memcpy(&value, static_cast<const std::byte*>(ptr) + offset, sizeof(T));
        return value;
    }
    template<class T>
    static void store(void* ptr, size_t offset, T value) {
        std::memcpy(static_cast<std::byte*>(ptr) + offset, &value, sizeof(T));
    }
    static int32_t expert(size_t step, size_t layer, size_t row, size_t rank) {
        constexpr std::array<int32_t, 8> ids{205, 17, 161, 41, 109, 77, 233, 133};
        // Fill all 256 early slots during bulk prefill. The tail reorders hits;
        // decode at the last early layer adds exactly one new expert.
        if (step == 2 && layer == 7 && rank == 3) return 249;
        const auto group = step == 0 && layer < 8 ? static_cast<int32_t>(row % 4) : 0;
        return ids[(rank + row + layer + step) % ids.size()] + group;
    }
    static float coefficient(size_t rank) {
        constexpr std::array<float, 8> numerators{16, 12, 10, 8, 7, 5, 4, 2};
        return numerators[rank] / 64;
    }
    Row serial(size_t step, size_t layer, size_t row) const {
        Row result{};
        for (size_t rank = 0; rank < result.size(); ++rank) {
            const auto id = expert(step, layer, row, rank);
            // Index the directory by logical expert ID, never by a slot or dispatch.
            auto projections = files_[layer];
            for (auto& part : projections) part.offset += id * part.bytes;
            result[rank] = {projections, coefficient(rank)};
        }
        return result;
    }
    static int logit_id(float sum) { return 1024 + static_cast<int>(64 * sum) % 4096; }

public:
    explicit Witness(const Directory& directory) {
        const auto find = [&](const std::string& name) -> const Weight& {
            const auto records = directory.records();
            const auto it = std::ranges::find(records, name, &Weight::name);
            TEST_REQUIRE(it != records.end());
            return *it;
        };
        token_base_ = find("token_embd.weight").offset;
        for (size_t i = 0; i < files_.size(); ++i) {
            size_t p = 0;
            for (const auto* part : {"gate", "up", "down"}) {
                const auto& w = find("blk." + std::to_string(i) + ".ffn_" + part + "_exps.weight");
                files_[i][p++] = {w.offset, w.bytes / 256};
            }
        }
    }

    void read(size_t shard, uint64_t offset, std::span<std::byte> bytes) {
        TEST_REQUIRE(bytes.size() % 32 == 0);
        if (filling_) {
            TEST_REQUIRE(shard == 0);
            reads_.push_back({{offset, bytes.size()}, false});
            ++activity_.at(step()).reads;
        }
        // Stamp the reused read page, not the destinations. Each possible
        // 32-byte-aligned slice carries its own absolute origin.
        for (size_t i = 0; i < bytes.size(); i += 32)
            store(bytes.data(), i, shard == 0 ? offset + i : UINT64_MAX);
    }
    void upload(uintptr_t destination, std::span<const std::byte> bytes) {
        TEST_REQUIRE(filling_ && bytes.size() >= 32 && bytes.size() % 32 == 0);
        const auto tag = load<uint64_t>(bytes.data());
        const auto read = std::ranges::find_if(reads_, [&](const Read& r) {
            return tag >= r.range.offset && tag + bytes.size() <= r.range.offset + r.range.bytes;
        });
        TEST_REQUIRE(read != reads_.end());
        TEST_REQUIRE(load<uint64_t>(bytes.data(), bytes.size() - 32) == tag + bytes.size() - 32);
        read->used = true;
        auto& counts = activity_.at(step());
        ++counts.uploads;
        if (!bank_.insert_or_assign(destination, FileSlice{tag, bytes.size()}).second) ++counts.overwrites;
    }

    int expected_sample(size_t step) const { return logit_id(scalar(serial(step, layers - 1, 0))); }
    void token(const void* packed) {
        TEST_REQUIRE(tokens_ <= kPrompt.size());
        const auto id = tokens_ < kPrompt.size() ? kPrompt[tokens_] : expected_sample(1);
        TEST_REQUIRE(load<uint64_t>(packed) == token_base_ + 1152ULL * id);
        ++tokens_;
    }
    void positions(size_t rows, const void* rope, const void* kv) const {
        const auto phase = routes_ / layers;
        TEST_REQUIRE(rows == widths.at(phase));
        for (size_t i = 0; i < rows; ++i) {
            TEST_REQUIRE(load<int32_t>(rope, i * sizeof(int32_t)) == static_cast<int32_t>(past[phase] + i));
            TEST_REQUIRE(load<int64_t>(kv, i * sizeof(int64_t)) == static_cast<int64_t>(past[phase] + i));
        }
    }
    void router(size_t rows, void* ids, void* coefficients) {
        ++routes_;
        TEST_REQUIRE(!filling_ && !routed_out_ && !shared_out_ && rows == widths.at(step()));
        for (size_t row = 0; row < rows; ++row)
            for (size_t rank = 0; rank < 8; ++rank) {
                const auto offset = (row * 8 + rank) * 4;
                store(ids, offset, expert(step(), layer(), row, rank));
                store(coefficients, offset, coefficient(rank));
            }
        reads_.clear();
        filling_ = true;
    }
    void routed(size_t rows, const Planes& planes, const void* ids, const void* coefficients, void* out) {
        TEST_REQUIRE(filling_ && rows == widths.at(step()) && std::ranges::all_of(reads_, &Read::used));
        filling_ = false;
        for (size_t row = 0; row < rows; ++row) {
            const auto bound = observe(bank_, planes, load<std::array<int32_t, 8>>(ids, row * 32),
                                       load<std::array<float, 8>>(coefficients, row * 32));
            require_serial(bound, serial(step(), layer(), row));
            if (layer() == layers - 1 && row + 1 == rows) {
                store(out, last_feature(), scalar(bound));
                routed_out_ = out;
            }
        }
    }
    // Carry just one scalar across the last routed -> shared -> combine ->
    // head handoff. No shared-expert, attention or recurrent math is emulated.
    void shared(void* const* args) {
        if (!routed_out_) return;
        TEST_REQUIRE(args[14] == routed_out_);
        store(args[15], last_feature(), load<float>(args[14], last_feature()));
        routed_out_ = nullptr;
        shared_out_ = args[15];
    }
    void combine(void* const* args) {
        if (!shared_out_) return;
        TEST_REQUIRE(args[0] == shared_out_);
        last_residual_ = static_cast<std::byte*>(args[3]) + 4 * last_feature();
        store(last_residual_, 0, load<float>(args[0], last_feature()));
        shared_out_ = nullptr;
    }
    int head(const void* residual) {
        TEST_REQUIRE(routes_ % layers == 0 && last_residual_ && residual == last_residual_);
        last_residual_ = nullptr;
        return logit_id(load<float>(residual));
    }
    void finish() const {
        TEST_REQUIRE(routes_ == 3 * layers && tokens_ == kPrompt.size() + 1 && !filling_);
        const auto& [bulk, tail, decode] = activity_;
        TEST_REQUIRE(bulk.reads && bulk.uploads == 3 * (8 * 32 + 32 * 8) && !bulk.overwrites);
        TEST_REQUIRE(!tail.reads && !tail.uploads);
        TEST_REQUIRE(decode.reads == 3 && decode.uploads == 3 && decode.overwrites == 3);
    }
};

} // namespace d1io_reference

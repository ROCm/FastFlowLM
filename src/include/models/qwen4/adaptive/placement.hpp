/// \file placement.hpp
/// \brief One fixed expert bank per authenticated Qwen4 package generation.
#pragma once

#include "models/qwen4/adaptive/execution.hpp"
#include "models/qwen4/adaptive/layout.hpp"
#include "models/qwen4/adaptive/routed_ir.hpp"

#include <algorithm>
#include <bit>
#include <optional>
#include <tuple>

namespace flm::qwen4::adaptive {

enum class Source { Ddr, File };

struct Pick {
    int32_t expert;
    float coefficient;
};

struct Copy {
    Binding span;
    Source source;
    // Source when retained; optional retention destination on a file miss.
    std::optional<uint64_t> host_offset;
};

struct ReadRange {
    uint64_t offset, bytes;
    std::vector<size_t> copies; // destinations in the dispatch, not new route indices
};

struct Dispatch {
    uint64_t ticket;
    RoutedRegion region;
    std::vector<Copy> copies;

    /// Plan only file misses. Alignment padding is charged to the read ring,
    /// never copied into an expert. No implicit fallback to a file mapping.
    std::vector<ReadRange> reads(uint64_t alignment, uint64_t max_read) const {
        constexpr uint64_t shard_bytes = 15092736096ULL;
        if (!std::has_single_bit(alignment) || alignment > shard_bytes)
            throw std::invalid_argument("invalid read alignment");
        std::vector<size_t> order;
        for (size_t i = 0; i < copies.size(); ++i)
            if (copies[i].source == Source::File) order.push_back(i);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return copies[a].span.file_offset < copies[b].span.file_offset;
        });
        std::vector<ReadRange> result;
        uint64_t previous_end = 0;
        for (const auto i : order) {
            const auto& span = copies[i].span;
            if (!span.bytes || span.bytes > shard_bytes || span.file_offset > shard_bytes - span.bytes)
                throw std::invalid_argument("invalid expert file span");
            const auto start = span.file_offset & ~(alignment - 1);
            const auto end = (span.file_offset + span.bytes + alignment - 1) & ~(alignment - 1);
            if (start < 11006560 || end > shard_bytes || end - start > max_read)
                throw std::invalid_argument("expert read outside shard or ring");
            if (result.empty() || previous_end != span.file_offset || end - result.back().offset > max_read)
                result.push_back({start, 0, {}});
            result.back().bytes = end - result.back().offset;
            result.back().copies.push_back(i);
            previous_end = span.file_offset + span.bytes;
        }
        return result;
    }
};

/// Single-owner metadata. One outstanding dispatch protects all of its source
/// and destination slots through the last reader, transfer and device user.
/// Only finish(Complete) publishes new bindings. No storage is allocated here
/// beyond bookkeeping; the load-time envelope owns the actual buffers.
class FixedBank {
    struct Entry {
        int key = -1; // layer * 256 + expert
        uint64_t last = 0;
        uint64_t last_decode = 0;
    };
    struct Assignment {
        int slot = -1;
        bool hit = false;
    };
    using Mapping = std::array<Assignment, kExpertsPerLayer>;

    // Pin all hits first, including those appearing after the first miss.
    // `busy` is a ticket whose slots a kernel may still read.
    Mapping assign(const std::vector<Entry>& bank, int layer, std::span<const int> order,
                   Phase phase, bool optional, Condition pressure, uint64_t busy = 0) const {
        Mapping result{};
        if (order.empty() || bank.empty()) return result;
        std::bitset<kExpertsPerLayer> wanted;
        for (const auto id : order) wanted.set(id);
        // Prefer a decode hit for one model traversal, not forever. A mandatory
        // execution miss can still displace it when the entire class is hot.
        const auto recent = [&](const Entry& entry) {
            return entry.last_decode && ticket_ - entry.last_decode < kRoutedLayers;
        };
        size_t missing = order.size();
        std::vector<int> victims;
        victims.reserve(bank.size());
        for (size_t i = 0; i < bank.size(); ++i) {
            const auto& entry = bank[i];
            const int id = entry.key - layer * kExpertsPerLayer;
            if (id >= 0 && id < kExpertsPerLayer && wanted.test(id)) {
                result[id] = {static_cast<int>(i), true};
                --missing;
            } else if (busy && entry.last == busy) {
                continue;
            } else if (!optional || (pressure == Condition::Normal &&
                                     (phase == Phase::Decode || !recent(entry)))) {
                victims.push_back(static_cast<int>(i));
            }
        }
        if (!optional && victims.size() < missing) throw std::logic_error("insufficient execution slots");
        const auto priority = [&](int i) { return std::tuple{recent(bank[i]), bank[i].last, i}; };
        const auto count = std::min(missing, victims.size());
        std::partial_sort(victims.begin(), victims.begin() + count, victims.end(),
                          [&](int a, int b) { return priority(a) < priority(b); });
        size_t next = 0;
        for (const int id : order)
            if (!result[id].hit && next < count) result[id].slot = victims[next++];
        return result;
    }

public:
    FixedBank(Layout layout, size_t retention_slots) : layout_(layout) {
        if (retention_slots > layout_.max_retention_slots())
            throw std::invalid_argument("invalid fixed Qwen4 bank");
        host_.resize(retention_slots);
    }
    FixedBank(const FixedBank&) = delete;
    FixedBank& operator=(const FixedBank&) = delete;

    /// weights must come from this bank's immutable authenticated directory.
    /// The borrowed dispatch is valid up to finish(), not across requests.
    const Dispatch& begin(int layer, const Weights& weights, std::span<const Pick> input,
                          Phase phase, Condition pressure) {
        return begin(layer, weights, input, phase, pressure, 0);
    }

    /// Every expert of a layer, before its router has chosen. The kernels of
    /// the dispatch before this one may still run, so its slots stay. Only the
    /// late slots have room for that; null for any other layer.
    const Dispatch* ahead(int layer, const Weights& weights, Condition pressure) {
        static_assert(kLateSlots >= 2 * kExpertsPerLayer);
        if (layout_.group(layer) != RoutedGroup::Late) return nullptr;
        std::array<Pick, kExpertsPerLayer> all;
        for (int i = 0; i < kExpertsPerLayer; ++i) all[i] = {i, 0.125f};
        return &begin(layer, weights, all, Phase::Prefill, pressure, ticket_);
    }

private:
    const Dispatch& begin(int layer, const Weights& weights, std::span<const Pick> input,
                          Phase phase, Condition pressure, uint64_t busy) {
        if (pending_ || poisoned_ || ticket_ == std::numeric_limits<uint64_t>::max())
            throw std::logic_error("Qwen4 bank unavailable");
        if ((pressure != Condition::Normal && pressure != Condition::Pressure) ||
            (phase != Phase::Decode && phase != Phase::Prefill) ||
            input.empty() || input.size() % 8 || input.size() > 2048 * 8 ||
            (phase == Phase::Decode && input.size() != 8))
            throw std::invalid_argument("inadmissible Qwen4 dispatch");

        const auto* bank = hot_bank(layer);
        std::bitset<kExpertsPerLayer> seen;
        std::vector<int> bank_order;
        for (const auto& pick : input) {
            if (pick.expert < 0 || pick.expert >= kExpertsPerLayer) throw std::invalid_argument("invalid expert ID");
            if (bank && !seen.test(pick.expert)) bank_order.push_back(pick.expert);
            seen.set(pick.expert);
        }
        const bool decode = phase == Phase::Decode;
        const auto slots = bank ? assign(*bank, layer, bank_order, phase, false, pressure, busy) : Mapping{};
        std::vector<Route> routes;
        routes.reserve(input.size());
        for (const auto& [expert, coefficient] : input)
            routes.push_back({expert, bank ? slots[expert].slot : expert, coefficient});
        Dispatch next{ticket_ + 1, RoutedRegion(layout_.id, layer, weights, routes), {}};
        std::vector<int> misses;
        for (const int id : bank_order)
            if (!slots[id].hit) misses.push_back(id);
        const auto ddr = assign(host_, layer, misses, phase, true, pressure);
        for (size_t i = 0; i < bank_order.size(); ++i) {
            const auto id = bank_order[i];
            if (slots[id].hit) continue;
            const auto& entry = ddr[id];
            uint64_t offset = 0;
            for (const auto& span : next.region.bindings().subspan(i * 3, 3)) {
                Copy copy{span, entry.hit ? Source::Ddr : Source::File, {}};
                if (entry.slot >= 0) copy.host_offset = entry.slot * kHostSlotBytes + offset;
                next.copies.push_back(copy);
                offset += span.bytes;
            }
        }
        pending_.emplace(std::move(next));
        ++ticket_;
        layer_ = layer;
        decode_ = decode;
        slots_ = slots;
        ddr_ = ddr;
        return *pending_;
    }

public:
    void finish(uint64_t ticket, Drain outcome) {
        if (!pending_ || ticket != ticket_ || poisoned_)
            throw std::logic_error("stale Qwen4 dispatch");
        if (outcome != Drain::Complete && outcome != Drain::Cancelled) {
            poisoned_ = true;
            return; // retain all outstanding claims until teardown
        }
        const auto update = [&](std::vector<Entry>& bank, const Mapping& assignments) {
            for (int id = 0; id < kExpertsPerLayer; ++id) {
                const auto [slot, hit] = assignments[id];
                if (slot < 0) continue;
                auto& entry = bank[slot];
                if (outcome == Drain::Complete)
                    entry = {layer_ * kExpertsPerLayer + id, ticket, decode_ ? ticket : hit ? entry.last_decode : 0};
                else if (!hit)
                    entry = {}; // a cancelled fill may have overwritten the old binding
            }
        };
        if (auto* bank = hot_bank(layer_)) {
            update(*bank, slots_);
            update(host_, ddr_);
        }
        pending_.reset();
    }

private:
    std::vector<Entry>* hot_bank(int layer) {
        const auto group = layout_.group(layer);
        if (group == RoutedGroup::Resident) return nullptr;
        return group == RoutedGroup::Early ? &early_ : &late_;
    }

    RoutedLayout layout_;
    std::vector<Entry> early_{kExpertsPerLayer}, late_{kLateSlots}, host_;
    std::optional<Dispatch> pending_;
    uint64_t ticket_ = 0;
    int layer_ = 0;
    bool decode_ = false, poisoned_ = false;
    Mapping slots_{}, ddr_{};
};

} // namespace flm::qwen4::adaptive

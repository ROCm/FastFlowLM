/// \file routed_ir.hpp
/// \brief FLM's routed FFN region for the two-shard Qwen4-35B-A3B UD-IQ2_M package.
#pragma once

#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace flm::qwen4::adaptive {

enum class Layout { D1io, Cio };

inline constexpr uint64_t kBlocks = 2048 * 512 / 256;
inline constexpr uint64_t kEarlyBytes = 256 * kBlocks * (82 + 82 + 98);
// One retained host slot must also accommodate the larger, late codec class.
inline constexpr uint64_t kHostSlotBytes = kBlocks * (98 + 98 + 110);
inline constexpr int kLateSlots = ((1ULL << 30) - kEarlyBytes) / kHostSlotBytes;
static_assert(kLateSlots >= 256);

/// Contiguous GGUF data in shard zero. Offsets already include the data base.
/// The directory reader, not this region, is responsible for package identity.
struct Weight {
    std::string name;
    int32_t type;
    std::array<uint64_t, 3> ne;
    uint64_t offset, bytes;
    bool operator==(const Weight&) const = default;
};
using Weights = std::array<Weight, 3>; // gate, up, down

/// Exact directory contract of the pinned UD-IQ2_M revision. File order is
/// 0..7, 10..15, 8, 9, 16..39 for both the gate/up pairs and the down group.
/// A class, an aligned range and even valid adjacency do not identify a layer.
inline Weights routed_weights(int layer) {
    if (layer < 0 || layer >= 40) throw std::invalid_argument("invalid Qwen4 routed layer");
    constexpr uint64_t iq2 = 256 * kBlocks * 82, iq3xxs = 256 * kBlocks * 98, iq3s = 256 * kBlocks * 110;
    constexpr uint64_t pairs = 359859296, late_pairs = pairs + 8 * 2 * iq2;
    constexpr uint64_t downs = late_pairs + 32 * 2 * iq3xxs, late_downs = downs + 8 * iq3xxs;
    static_assert(late_downs + 32 * iq3s == 12825330784ULL);
    constexpr int first_late[] = {6, 7, 0, 1, 2, 3, 4, 5};
    const bool early = layer < 8;
    const int rank = early ? layer : layer < 16 ? first_late[layer - 8] : layer - 8;
    const auto pair_bytes = early ? iq2 : iq3xxs;
    const auto down_bytes = early ? iq3xxs : iq3s;
    const auto gate = (early ? pairs : late_pairs) + rank * 2 * pair_bytes;
    const auto down = (early ? downs : late_downs) + rank * down_bytes;
    const auto prefix = "blk." + std::to_string(layer) + ".ffn_";
    // GGUF codes, not private kernel type numbers.
    return {{{prefix + "gate_exps.weight", early ? 22 : 18, {2048, 512, 256}, gate, pair_bytes},
             {prefix + "up_exps.weight", early ? 22 : 18, {2048, 512, 256}, gate + pair_bytes, pair_bytes},
             {prefix + "down_exps.weight", early ? 18 : 21, {512, 2048, 256}, down, down_bytes}}};
}

/// One global router decision, in original token then Top-8 order. A slot is
/// the physical matrix index for all three projections, not a new expert ID.
struct Route {
    int32_t expert, slot;
    float coefficient;
};

/// A required binding, not proof of residency or a request to issue I/O.
struct Binding {
    uint64_t file_offset, device_offset, bytes;
};

/// One immutable dispatch. The caller must keep the selected slots pinned
/// until the consumer drains. No second softmax, sorting or CPU miss path.
class RoutedRegion {
public:
    RoutedRegion(Layout layout, int layer, const Weights& weights, std::span<const Route> routes)
        : weights_(routed_weights(layer)) {
        if (layout != Layout::D1io && layout != Layout::Cio)
            throw std::invalid_argument("unsupported Qwen4 layout");
        if (routes.empty() || routes.size() % 8 || routes.size() > 2048 * 8)
            throw std::invalid_argument("expected 1 to 2048 complete Top-8 rows");

        // The two codec classes have different plane strides. Reserve enough
        // early slots even for a prompt that touches all 256 experts, then
        // fit complete late slots in the remainder of the fixed 1 GiB bank.
        const bool resident = layout == Layout::Cio && layer >= 36;
        const bool early = layer < 8;
        slots_ = resident || early ? 256 : kLateSlots;
        std::array<uint64_t, 3> planes{};
        uint64_t next = early ? 0 : kEarlyBytes;
        for (size_t p = 0; p < weights_.size(); ++p) {
            const auto& w = weights_[p];
            if (weights[p] != w) throw std::invalid_argument("invalid Qwen4 projection: " + w.name);
            planes[p] = next;
            next += slots_ * (w.bytes / 256);
        }

        std::array<int32_t, 256> assigned;
        assigned.fill(-1);
        std::bitset<kLateSlots> occupied;
        ids_.reserve(routes.size());
        coefficients_.reserve(routes.size());
        while (!routes.empty()) {
            std::bitset<256> seen;
            double sum = 0;
            for (const auto& [expert, slot, coefficient] : routes.first(8)) {
                if (expert < 0 || expert >= 256 || seen[expert] || slot < 0 || slot >= slots_ ||
                    (resident && slot != expert) || !std::isfinite(coefficient) ||
                    coefficient < 0 || coefficient > 1)
                    throw std::invalid_argument("invalid Qwen4 Top-8 decision");
                seen.set(expert);
                sum += coefficient;
                if (assigned[expert] == -1) {
                    if (occupied[slot]) throw std::invalid_argument("aliased Qwen4 expert slots");
                    assigned[expert] = slot;
                    occupied.set(slot);
                    if (!resident) {
                        for (size_t p = 0; p < weights_.size(); ++p) {
                            const auto bytes = weights_[p].bytes / 256;
                            bindings_.push_back({weights_[p].offset + expert * bytes,
                                                 planes[p] + slot * bytes, bytes});
                        }
                    }
                } else if (assigned[expert] != slot) {
                    throw std::invalid_argument("Qwen4 expert moved during a dispatch");
                }
                ids_.push_back(slot);
                coefficients_.push_back(coefficient);
            }
            if (std::abs(sum - 1.0) > 1e-5)
                throw std::invalid_argument("expected normalized Qwen4 Top-8 coefficients");
            routes = routes.subspan(8);
        }
    }

    int slots() const { return slots_; }
    const Weights& weights() const { return weights_; }
    std::span<const Binding> bindings() const { return bindings_; }
    std::span<const int32_t> ids() const { return ids_; }
    std::span<const float> coefficients() const { return coefficients_; }

private:
    Weights weights_;
    int slots_;
    std::vector<Binding> bindings_;
    std::vector<int32_t> ids_;
    std::vector<float> coefficients_;
};

} // namespace flm::qwen4::adaptive

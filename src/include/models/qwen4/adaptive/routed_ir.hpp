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
};
using Weights = std::array<Weight, 3>; // gate, up, down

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
        : weights_(weights) {
        if ((layout != Layout::D1io && layout != Layout::Cio) || layer < 0 || layer >= 40)
            throw std::invalid_argument("unsupported Qwen4 layout or active layer");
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
            const char* role = p == 0 ? "gate" : p == 1 ? "up" : "down";
            const auto name = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";
            // GGUF type codes, not HIP's private kernel format numbers.
            const int type = early ? (p == 2 ? 18 : 22) : (p == 2 ? 21 : 18);
            const auto bytes = kBlocks * (type == 22 ? 82 : type == 18 ? 98 : 110);
            const auto shape = p == 2
                ? std::array<uint64_t, 3>{512, 2048, 256} : std::array<uint64_t, 3>{2048, 512, 256};
            // This revision's 120 active routed tensors form one contiguous
            // interval in shard zero. Never add an unchecked directory offset.
            if (w.name != name || w.type != type || w.ne != shape || w.bytes != 256 * bytes ||
                w.offset % 32 || w.offset < 359859296 || w.offset > 12825330784ULL - w.bytes)
                throw std::invalid_argument("invalid Qwen4 projection: " + name);
            planes[p] = next;
            next += slots_ * bytes;
        }
        // In this package each gate/up pair is adjacent, followed later by
        // down. Non-overlap alone would allow interchanging gate and up.
        if (weights_[1].offset != weights_[0].offset + weights_[0].bytes ||
            weights_[2].offset < weights_[1].offset + weights_[1].bytes)
            throw std::invalid_argument("invalid Qwen4 projection order or overlap");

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

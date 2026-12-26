/// \file layout.hpp
/// \brief Fixed routed storage and graph classes for Qwen4-35B-A3B UD-IQ2_M.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace flm::qwen4::adaptive {

/// The value is the number of last layers whose experts all stay on the GPU.
/// Any count up to the late layers is valid; the product loads D1io.
enum class Layout { D1io = 0, Cio = 4 };

inline constexpr int kRoutedLayers = 40, kEarlyLayers = 8, kExpertsPerLayer = 256;
inline constexpr uint64_t kHotBankBytes = 1ULL << 30;
inline constexpr uint64_t kBlocks = 2048 * 512 / 256;
inline constexpr uint64_t kIq2PlaneBytes = kExpertsPerLayer * kBlocks * 82;
inline constexpr uint64_t kIq3xxsPlaneBytes = kExpertsPerLayer * kBlocks * 98;
inline constexpr uint64_t kIq3sPlaneBytes = kExpertsPerLayer * kBlocks * 110;
inline constexpr uint64_t kEarlyBytes = 2 * kIq2PlaneBytes + kIq3xxsPlaneBytes;
inline constexpr uint64_t kLateLayerBytes = 2 * kIq3xxsPlaneBytes + kIq3sPlaneBytes;
static_assert(kEarlyBytes + kLateLayerBytes <= kHotBankBytes);
// A host slot must fit either codec class.
inline constexpr uint64_t kHostSlotBytes = kLateLayerBytes / kExpertsPerLayer;
inline constexpr int kLateSlots = (kHotBankBytes - kEarlyBytes) / kHostSlotBytes;
static_assert(kLateLayerBytes >= kEarlyBytes && kLateSlots >= kExpertsPerLayer);

inline constexpr bool early_layer(int layer) {
    if (layer < 0 || layer >= kRoutedLayers) throw std::invalid_argument("invalid Qwen4 routed layer");
    return layer < kEarlyLayers;
}

// Graph keys are representative layers, not the first layer in each class.
enum class RoutedGroup { Early = 0, Late = kEarlyLayers, Resident = kRoutedLayers - 1 };

class RoutedLayout {
    static constexpr RoutedGroup all[] = {RoutedGroup::Early, RoutedGroup::Late, RoutedGroup::Resident};
    constexpr int cold_layers() const { return kRoutedLayers - static_cast<int>(id); }

public:
    const Layout id;

    explicit constexpr RoutedLayout(Layout layout) : id(layout) {
        if (static_cast<int>(id) < 0 || cold_layers() < kEarlyLayers) throw std::invalid_argument("invalid Qwen4 routed layout");
    }

    constexpr RoutedGroup group(int layer) const {
        if (early_layer(layer)) return RoutedGroup::Early;
        return layer < cold_layers() ? RoutedGroup::Late : RoutedGroup::Resident;
    }

    constexpr std::span<const RoutedGroup> groups() const {
        return std::span{all}.first(cold_layers() == kRoutedLayers ? 2 : 3);
    }

    constexpr uint32_t max_retention_slots() const { return cold_layers() * kExpertsPerLayer; }
    constexpr uint64_t resident_bytes() const { return (kRoutedLayers - cold_layers()) * kLateLayerBytes; }

    constexpr size_t compile_budget(size_t rows) const {
        // Two load tiles and the head; thirteen common splits per width.
        return 3 + rows * (13 + groups().size());
    }
};

} // namespace flm::qwen4::adaptive

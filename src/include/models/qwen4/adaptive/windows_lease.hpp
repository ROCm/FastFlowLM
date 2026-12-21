/// \file windows_lease.hpp
/// \brief Fixed Windows allocations owned by one admitted, monitored HIP EP session.
#pragma once

#include "models/qwen4/adaptive/generation.hpp"

#include <functional>

namespace flm::qwen4::adaptive {

/// The monitor/retire callbacks retain the qualified modules and context.
/// Never resolve a DLL or construct an unmonitored session from a model folder.
class WindowsLease {
public:
    struct Session {
        HipepApi ep;
        HipCopyApi hip;
        hipError_t (*allocate)(void**, size_t);
        decltype(&hipFree) free;
        std::function<HeldSample(Stage)> observe;
        std::function<bool()> retire; // true only after independent release confirmation
    };

    WindowsLease(FixedReservation reserved, std::stop_token hard, uint32_t read_ms, uint32_t drain_ms,
                 Session session)
        : reservation_(std::move(reserved)), hard_(hard), read_ms_(read_ms), drain_ms_(drain_ms),
          session_(std::move(session)) {}
    WindowsLease(const WindowsLease&) = delete;
    WindowsLease& operator=(const WindowsLease&) = delete;

    HeldSample observe(Stage stage) const { return session_.observe(stage); }

    /// Called only after ownership has transferred to the exclusive generation.
    GenerationBinding bind(const Initialization& first, uint64_t checked_ms, std::stop_token stop) {
        if (std::exchange(attempted_, true) || retired_) throw std::logic_error("Qwen4 lease already used");
        const auto& profile = reservation_.profile();
        const auto& ep = session_.ep;
        const auto& hip = session_.hip;
        if (!reservation_.postdates(checked_ms) || first.application.identity != profile.plans.generation ||
            first.hard_stop != hard_ || !read_ms_ || !drain_ms_ || read_ms_ == INFINITE || drain_ms_ == INFINITE ||
            !ep.context || !ep.version || !ep.supports || !ep.find || !ep.compile || !ep.run ||
            ep.max_compile_calls != profile.max_compile_calls || !hip.select || !hip.fence || !hip.copy ||
            !hip.zero || !session_.allocate || !session_.free || !session_.observe || !session_.retire)
            throw std::invalid_argument("unqualified Qwen4 Windows lease");
        const auto check = [&] { check_text_stop(stop, !hard_.stop_possible() || hard_.stop_requested()); };
        // No part of this lease's payload is reflected before allocation.
        FixedReservation::require_all([&](Stage stage) {
            check();
            auto sample = observe(stage);
            sample.visible.fill(0);
            return reservation_.recheck(stage, sample);
        });
        check();
        if (ep.version() != HIPEP_BACKEND_ABI_VERSION || hip.select(profile.device) != hipSuccess)
            throw std::runtime_error("cannot select qualified Qwen4 HIP EP device");
        const auto allocate = [&](size_t i, size_t bytes) {
            check();
            if (session_.allocate(&device_[i], bytes) != hipSuccess || !device_[i]) {
                if (device_[i]) uncertain_ = true;
                throw std::runtime_error("Qwen4 device allocation failed");
            }
            return DeviceRange(device_[i], bytes);
        };
        const auto fixed = allocate(0, WeightPlan::bytes(profile.layout));
        const auto bank = allocate(1, 1ULL << 30);
        if (fixed.overlaps(bank)) {
            uncertain_ = true;
            throw std::runtime_error("aliased Qwen4 device allocations");
        }
        const auto arena = allocate(2, reservation_.arena_bytes());
        if (fixed.overlaps(arena) || bank.overlaps(arena)) {
            uncertain_ = true;
            throw std::runtime_error("aliased Qwen4 device allocations");
        }
        check();
        staging_ = std::make_unique_for_overwrite<std::byte[]>(kReadBytes);
        output_ = std::make_unique_for_overwrite<float[]>(kStoredRows);
        const size_t bytes = reservation_.retained_bytes();
        if (bytes) retained_ = std::make_unique_for_overwrite<std::byte[]>(bytes);
        check();
        return {profile.plans, profile.layout, profile.device, ep, hip, fixed, bank,
                {static_cast<std::byte*>(arena.at(0, arena.size())), arena.size()},
                {staging_.get(), kReadBytes}, {retained_.get(), bytes}, {output_.get(), kStoredRows},
                reservation_, read_ms_, drain_ms_, hard_};
    }

    bool quiescent() const noexcept {
        const auto& hip = session_.hip;
        return !uncertain_ && hip.select && hip.fence &&
               hip.select(reservation_.profile().device) == hipSuccess && hip.fence() == hipSuccess;
    }

    bool release() noexcept {
        if (retired_) return true;
        if (uncertain_ || !session_.retire) return false;
        if (std::ranges::any_of(device_, [](void* p) { return p != nullptr; })) {
            if (!session_.free || !quiescent()) return false;
            for (auto it = device_.rbegin(); it != device_.rend(); ++it) {
                if (!*it) continue;
                // A failed free may have released storage. Never resubmit it
                // or permit a second generation to spend its charge.
                if (session_.free(*it) != hipSuccess) {
                    uncertain_ = true;
                    return false;
                }
                *it = nullptr;
            }
        }
        staging_.reset();
        retained_.reset();
        output_.reset();
        try { retired_ = session_.retire(); }
        catch (...) { uncertain_ = true; }
        return retired_;
    }

private:
    const FixedReservation reservation_;
    const std::stop_token hard_;
    const uint32_t read_ms_, drain_ms_;
    const Session session_;
    std::array<void*, 3> device_{};
    std::unique_ptr<std::byte[]> staging_, retained_;
    std::unique_ptr<float[]> output_;
    bool attempted_ = false, retired_ = false, uncertain_ = false;
};

} // namespace flm::qwen4::adaptive

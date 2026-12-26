/// \file hip_transfers.hpp
/// \brief Bounded explicit transfers for the serial Qwen4 reference path.
#pragma once

#include "models/qwen4/adaptive/reads.hpp"
#include <hip/hip_runtime_api.h>

#include <cstring>

namespace flm::qwen4::adaptive {

inline bool overlaps_storage(const void* x, size_t nx, const void* y, size_t ny) {
    if (!nx || !ny) return false;
    const auto a = reinterpret_cast<uintptr_t>(x), b = reinterpret_cast<uintptr_t>(y);
    return a < b ? b - a < nx : a - b < ny;
}

/// Opaque device allocation, never a host-dereferenceable weight array.
class DeviceRange {
public:
    DeviceRange(void* base, size_t bytes) : start_(reinterpret_cast<uintptr_t>(base)), size_(bytes) {
        if (!start_ || start_ % 256 || !size_ || size_ > UINTPTR_MAX - start_)
            throw std::invalid_argument("invalid Qwen4 device range");
    }
    size_t size() const { return size_; }
    void* at(size_t offset, size_t bytes) const {
        if (!bytes || bytes > size_ || offset > size_ - bytes)
            throw std::invalid_argument("Qwen4 device range exceeded");
        return reinterpret_cast<void*>(start_ + offset);
    }
    bool overlaps(const DeviceRange& other) const {
        return start_ < other.start_ + other.size_ && other.start_ < start_ + size_;
    }
    bool overlaps(std::span<const std::byte> other) const {
        return overlaps_storage(at(0, size_), size_, other.data(), other.size());
    }

private:
    uintptr_t start_;
    size_t size_;
};

/// The prepared weights: one allocation, then one per resident layer. An
/// offset runs through them in order; no weight straddles two.
class DeviceBlocks {
public:
    DeviceBlocks(DeviceRange first) : blocks_{first}, size_(first.size()) {}
    void append(DeviceRange block) {
        blocks_.push_back(block);
        size_ += block.size();
    }
    size_t size() const { return size_; }
    const std::vector<DeviceRange>& blocks() const { return blocks_; }
    void* at(size_t offset, size_t bytes) const {
        for (const auto& block : blocks_) {
            if (offset < block.size()) return block.at(offset, bytes);
            offset -= block.size();
        }
        throw std::invalid_argument("Qwen4 device range exceeded");
    }

private:
    std::vector<DeviceRange> blocks_;
    size_t size_;
};

struct HipCopyApi {
    decltype(&hipSetDevice) select;
    decltype(&hipMemset) zero;
    decltype(&hipMemcpyAsync) copy; // on the default stream, or on `side`
    decltype(&hipDeviceSynchronize) fence; // both streams
    // Optional: a second, non-blocking stream for uploads that need not wait
    // for the kernels on the first, and its own fence.
    hipStream_t side = nullptr;
    decltype(&hipStreamSynchronize) side_fence = nullptr;
};

/// One exclusive, separately charged host staging ring. Every upload is copied
/// into it first, so no pending HIP work can keep a ReadQueue slot, stack object
/// or caller's output alive. Uploads, clears and device copies are submitted in
/// order and may still be running on return: settle() before other work uses
/// them, and before reporting that nothing runs. The owner must keep staging and
/// device allocations on uncertain drain.
class HipTransfers {
    using Bytes = std::span<std::byte>;
    using View = std::span<const std::byte>;

    // The next free part of the ring. A full ring drains before it wraps.
    Drain reserve(size_t bytes, Bytes& out) {
        if (locked_) throw std::logic_error("Qwen4 transfer in use or not drained");
        const size_t slice = (bytes + 255) & ~size_t{255};
        if (slice > ring_.size() - used_) {
            const auto rc = settle();
            if (rc != Drain::Complete) return rc;
        }
        out = ring_.subspan(used_, bytes);
        used_ += std::min(slice, ring_.size() - used_);
        return Drain::Complete;
    }

public:
    HipTransfers(HipCopyApi api, int device, Bytes staging)
        : api_(api), device_(device), staging_(staging),
          ring_(api.side ? staging.first(staging.size() / 2) : staging), side_(staging.subspan(ring_.size())) {
        if (!api.select || !api.zero || !api.copy || !api.fence || device < 0 || ring_.size() < kReadBytes ||
            (api.side && (!api.side_fence || side_.size() < kReadBytes)))
            throw std::invalid_argument("invalid Qwen4 transfer resources");
    }
    HipTransfers(const HipTransfers&) = delete;
    HipTransfers& operator=(const HipTransfers&) = delete;

    void check_separate(View data) const {
        if (overlaps_storage(data.data(), data.size(), staging_.data(), staging_.size()))
            throw std::invalid_argument("Qwen4 staging aliases borrowed memory");
    }
    void check_separate(const DeviceRange& device) const {
        if (device.overlaps(staging_)) throw std::invalid_argument("Qwen4 staging aliases device memory");
    }

    bool has_side() const { return api_.side != nullptr; }
    /// Put one HIP call on the ordered default stream. It may still run on return.
    Drain submit(auto&& call) {
        if (locked_) throw std::logic_error("Qwen4 transfer in use or not drained");
        locked_ = true;
        if (api_.select(device_) != hipSuccess || call() != hipSuccess) return Drain::Uncertain;
        pending_ = true;
        locked_ = false;
        return Drain::Complete;
    }
    /// Wait for everything submitted here. A failure keeps the owner locked.
    Drain settle() {
        if (locked_) return Drain::Uncertain;
        if (!pending_) return Drain::Complete;
        locked_ = true;
        if (api_.fence() != hipSuccess) return Drain::Uncertain;
        locked_ = pending_ = false;
        used_ = side_used_ = 0;
        return Drain::Complete;
    }

    Drain upload(void* dst, View src) {
        if (!dst || src.empty() || src.size() > ring_.size())
            throw std::invalid_argument("invalid Qwen4 upload");
        check_separate(src);
        Bytes slot;
        const auto rc = reserve(src.size(), slot);
        if (rc != Drain::Complete) return rc;
        std::memcpy(slot.data(), src.data(), src.size());
        return submit([&] { return api_.copy(dst, slot.data(), src.size(), hipMemcpyHostToDevice, nullptr); });
    }
    /// As upload(), but beside the kernels already submitted: nothing they use
    /// may be written, and what comes later may read it only after settle().
    Drain upload_beside(void* dst, View src) {
        if (!api_.side) throw std::logic_error("no second Qwen4 stream");
        if (!dst || src.empty() || src.size() > side_.size()) throw std::invalid_argument("invalid Qwen4 upload");
        check_separate(src);
        if (src.size() > side_.size() - side_used_) {
            if (submit([&] { return api_.side_fence(api_.side); }) != Drain::Complete) return Drain::Uncertain;
            side_used_ = 0;
        }
        const auto slot = side_.subspan(side_used_, src.size());
        side_used_ += std::min((src.size() + 255) & ~size_t{255}, side_.size() - side_used_);
        std::memcpy(slot.data(), src.data(), src.size());
        return submit([&] { return api_.copy(dst, slot.data(), src.size(), hipMemcpyHostToDevice, api_.side); });
    }
    /// Drains: the result is on the host on return.
    Drain download(Bytes dst, const void* src) {
        if (!src || dst.empty() || dst.size() > ring_.size())
            throw std::invalid_argument("invalid Qwen4 readback");
        check_separate(dst);
        Bytes slot;
        auto rc = reserve(dst.size(), slot);
        if (rc == Drain::Complete)
            rc = submit([&] { return api_.copy(slot.data(), src, dst.size(), hipMemcpyDeviceToHost, nullptr); });
        if (rc == Drain::Complete) rc = settle();
        if (rc == Drain::Complete) std::memcpy(dst.data(), slot.data(), dst.size());
        return rc;
    }
    Drain zero(Bytes dst) {
        if (dst.empty()) throw std::invalid_argument("invalid Qwen4 reset");
        return submit([&] { return api_.zero(dst.data(), 0, dst.size()); });
    }
    Drain copy(Bytes dst, View src) {
        if (dst.empty() || dst.size() != src.size()) throw std::invalid_argument("invalid Qwen4 state copy");
        return submit([&] { return api_.copy(dst.data(), src.data(), src.size(), hipMemcpyDeviceToDevice, nullptr); });
    }

private:
    const HipCopyApi api_;
    const int device_;
    const Bytes staging_, ring_, side_; // the two parts of the first
    size_t used_ = 0, side_used_ = 0;
    bool locked_ = false, pending_ = false;
};

} // namespace flm::qwen4::adaptive

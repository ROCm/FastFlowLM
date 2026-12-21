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

struct HipCopyApi {
    decltype(&hipSetDevice) select;
    decltype(&hipMemset) zero;
    decltype(&hipMemcpy) copy;
    decltype(&hipDeviceSynchronize) fence;
};

/// One exclusive, separately charged host staging buffer. In particular no
/// pending HIP work can keep a ReadQueue slot, stack object or caller's output
/// alive. The owner must keep staging and device allocations on uncertain drain.
class HipTransfers {
    using Bytes = std::span<std::byte>;
    using View = std::span<const std::byte>;

    void claim() {
        if (locked_) throw std::logic_error("Qwen4 transfer in use or not drained");
        locked_ = true;
    }
    Drain submit(auto&& transfer) {
        if (api_.select(device_) != hipSuccess || transfer() != hipSuccess || api_.fence() != hipSuccess)
            return Drain::Uncertain;
        locked_ = false;
        return Drain::Complete;
    }

public:
    HipTransfers(HipCopyApi api, int device, Bytes staging)
        : api_(api), device_(device), staging_(staging) {
        if (!api.select || !api.zero || !api.copy || !api.fence || device < 0 || staging.size() != kReadBytes)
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

    Drain upload(void* dst, View src) {
        if (!dst || src.empty() || src.size() > staging_.size())
            throw std::invalid_argument("invalid Qwen4 upload");
        check_separate(src);
        claim();
        std::memcpy(staging_.data(), src.data(), src.size());
        return submit([&] { return api_.copy(dst, staging_.data(), src.size(), hipMemcpyHostToDevice); });
    }
    Drain download(Bytes dst, const void* src) {
        if (!src || dst.empty() || dst.size() > staging_.size())
            throw std::invalid_argument("invalid Qwen4 readback");
        check_separate(dst);
        claim();
        const auto rc = submit([&] { return api_.copy(staging_.data(), src, dst.size(), hipMemcpyDeviceToHost); });
        if (rc == Drain::Complete) std::memcpy(dst.data(), staging_.data(), dst.size());
        return rc;
    }
    Drain zero(Bytes dst) {
        if (dst.empty()) throw std::invalid_argument("invalid Qwen4 reset");
        claim();
        return submit([&] { return api_.zero(dst.data(), 0, dst.size()); });
    }
    Drain copy(Bytes dst, View src) {
        if (dst.empty() || dst.size() != src.size()) throw std::invalid_argument("invalid Qwen4 state copy");
        claim();
        return submit([&] { return api_.copy(dst.data(), src.data(), src.size(), hipMemcpyDeviceToDevice); });
    }

private:
    const HipCopyApi api_;
    const int device_;
    const Bytes staging_;
    bool locked_ = false;
};

} // namespace flm::qwen4::adaptive

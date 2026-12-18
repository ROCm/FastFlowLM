/// \file direct_reads.hpp
/// \brief Windows direct I/O for the two leased GGUF shards. No path or mapping fallback.
#pragma once

#include "models/qwen4/adaptive/package_files.hpp"
#include "models/qwen4/adaptive/reads.hpp"

namespace flm::qwen4::adaptive {

class DirectReads {
    friend class ReadQueue<DirectReads>;
    using Handle = std::unique_ptr<void, PackageFiles::Close>;
    struct Sources {
        std::shared_ptr<const PackageFiles> package;
        std::array<PackageFiles::File, 2> shards;
    };
    struct alignas(kReadAlignment) Block {
        std::array<std::byte, kReadBytes> bytes;
    };

    [[noreturn]] static void fail(const char* reason) {
        const auto error = static_cast<int>(GetLastError());
        throw std::system_error(error, std::system_category(), reason);
    }

    struct Slot {
        std::shared_ptr<Sources> sources;
        std::unique_ptr<Block> block = std::make_unique_for_overwrite<Block>();
        Handle event{CreateEventW(nullptr, TRUE, FALSE, nullptr)};
        OVERLAPPED at{};
        HANDLE pending = nullptr;
        ULONGLONG start = 0;
        PTP_WAIT retire;

        explicit Slot(const std::shared_ptr<Sources>& held) : sources(held) {
            if (!event) fail("cannot create Qwen4 read event");
            // Preallocate the last-resort cleanup before issuing any reads.
            retire = CreateThreadpoolWait(release, this, nullptr);
            if (!retire) fail("cannot create Qwen4 read retirement wait");
        }
        ~Slot() { CloseThreadpoolWait(retire); }
        static void CALLBACK release(PTP_CALLBACK_INSTANCE, void* slot, PTP_WAIT, TP_WAIT_RESULT) {
            delete static_cast<Slot*>(slot);
        }
    };

    std::array<std::unique_ptr<Slot>, kReadSlots> slots_;
    const DWORD wait_ms_, drain_ms_;

    DirectReads(std::shared_ptr<const PackageFiles> package, DWORD wait_ms, DWORD drain_ms)
        : wait_ms_(wait_ms), drain_ms_(drain_ms) {
        if (!package || !wait_ms || !drain_ms || wait_ms == INFINITE || drain_ms == INFINITE)
            throw std::invalid_argument("invalid Qwen4 direct read limits");
        auto held = std::make_shared<Sources>();
        held->package = std::move(package);
        for (size_t i = 0; i < held->shards.size(); ++i) {
            const auto& verified = held->package->files_[i];
            auto& file = held->shards[i];
            file.adopt(ReOpenFile(verified.handle.get(), GENERIC_READ, FILE_SHARE_READ,
                                  FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING));
            FILE_STORAGE_INFO disk{};
            FILE_ALIGNMENT_INFO device{};
            const auto fits = [](DWORD n) { return n && kReadAlignment % n == 0; };
            if (file.identity != verified.identity ||
                !GetFileInformationByHandleEx(file.handle.get(), FileStorageInfo, &disk, sizeof(disk)) ||
                !GetFileInformationByHandleEx(file.handle.get(), FileAlignmentInfo, &device, sizeof(device)) ||
                !fits(disk.LogicalBytesPerSector) || !fits(disk.PhysicalBytesPerSectorForAtomicity) ||
                !fits(disk.PhysicalBytesPerSectorForPerformance) || (kReadAlignment & device.AlignmentRequirement))
                throw std::runtime_error("unqualified Qwen4 direct read source");
        }
        for (auto& slot : slots_) slot = std::make_unique<Slot>(held);
    }

    uint64_t size(size_t shard) const { return slots_[0]->sources->shards[shard].identity.bytes; }

    void submit(size_t index, size_t shard, uint64_t offset, size_t bytes) {
        auto& s = *slots_[index];
        if (s.pending) throw std::logic_error("Qwen4 direct read slot busy");
        if (!ResetEvent(s.event.get())) fail("cannot reset Qwen4 read event");
        s.at = {};
        s.at.Offset = static_cast<DWORD>(offset);
        s.at.OffsetHigh = static_cast<DWORD>(offset >> 32);
        s.at.hEvent = s.event.get();
        s.start = GetTickCount64();
        const HANDLE file = s.sources->shards[shard].handle.get();
        if (!ReadFile(file, s.block->bytes.data(), static_cast<DWORD>(bytes), nullptr, &s.at) &&
            GetLastError() != ERROR_IO_PENDING)
            fail("Qwen4 direct read submission failed");
        s.pending = file;
    }

    std::span<const std::byte> take(size_t index, std::stop_token stop) {
        auto& s = *slots_[index];
        while (!stop.stop_requested()) {
            const auto elapsed = GetTickCount64() - s.start;
            const DWORD left = elapsed >= wait_ms_ ? 0 : wait_ms_ - static_cast<DWORD>(elapsed);
            const DWORD rc = WaitForSingleObject(s.event.get(), std::min<DWORD>(5, left));
            if (rc == WAIT_TIMEOUT) {
                if (!left) throw std::runtime_error("Qwen4 direct read timed out");
                continue;
            }
            if (rc != WAIT_OBJECT_0) fail("Qwen4 direct read wait failed");
            DWORD got = 0;
            if (!GetOverlappedResult(s.pending, &s.at, &got, FALSE)) fail("Qwen4 direct read failed");
            s.pending = nullptr;
            return {s.block->bytes.data(), got};
        }
        return {};
    }

    bool cancel_and_drain() noexcept {
        const auto start = GetTickCount64();
        for (auto& s : slots_)
            if (s->pending) CancelIoEx(s->pending, &s->at);
        // Cancellation, including ERROR_NOT_FOUND, never proves completion.
        // Each slot has its own manual-reset event, reused only after drain.
        bool drained = true;
        for (auto& s : slots_) {
            if (!s->pending) continue;
            const auto elapsed = GetTickCount64() - start;
            const DWORD left = elapsed >= drain_ms_ ? 0 : drain_ms_ - static_cast<DWORD>(elapsed);
            if (WaitForSingleObject(s->event.get(), left) == WAIT_OBJECT_0) s->pending = nullptr;
            else drained = false;
        }
        return drained;
    }

public:
    ~DirectReads() {
        // A timed-out request still owns its OVERLAPPED, pages and generation.
        // The poisoned owner can never publish or reuse them. A late signal
        // retires only that slot, without touching a destroyed queue or bank.
        for (auto& slot : slots_) {
            if (!slot->pending) continue;
            auto* orphan = slot.release();
            SetThreadpoolWait(orphan->retire, orphan->event.get(), nullptr);
        }
    }
};

} // namespace flm::qwen4::adaptive

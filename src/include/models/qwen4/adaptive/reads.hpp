/// \file reads.hpp
/// \brief Single-owner, bounded reads into reusable staging slots.
#pragma once

#include "models/qwen4/adaptive/iq4_rows.hpp"
#include "models/qwen4/adaptive/placement.hpp"

#include <stop_token>
#include <utility>

namespace flm::qwen4::adaptive {

inline constexpr size_t kReadAlignment = 4096, kReadBytes = 1 << 20, kReadSlots = 16;
/// The most ranges of one batch: every PLE row of the widest tile, apart.
inline constexpr size_t kReadBatch = 16 * TextPlans::max_rows;

/// The transport owns the staging buffers. Each consumer must finish reading
/// its borrowed span before returning, including on error. Async device copies
/// need their own admitted storage or a confirmed fence before return.
template<class Transport>
class ReadQueue {
public:
    explicit ReadQueue(auto&&... args) : io_(std::forward<decltype(args)>(args)...) {}
    ReadQueue(const ReadQueue&) = delete;
    ReadQueue& operator=(const ReadQueue&) = delete;

    /// Aligned bytes submitted by the last batch, including cancelled work.
    /// Not a count of completed bytes, useful payload or physical SSD traffic.
    uint64_t submitted_bytes() const { return submitted_; }

    /// For the exclusive retirement owner after the last read() has returned.
    /// Retry a bounded drain without making a poisoned queue usable again.
    bool drain_for_teardown() noexcept {
        locked_ = true;
        return io_.cancel_and_drain();
    }

    Drain read(size_t shard, std::span<const ReadRange> batch, Condition pressure,
               std::stop_token stop, auto&& consume) {
        if (locked_) throw std::logic_error("Qwen4 reader busy or not drained");
        submitted_ = 0;
        if (shard > 1 || batch.size() > kReadBatch ||
            (pressure != Condition::Normal && pressure != Condition::Pressure))
            throw std::invalid_argument("invalid Qwen4 read batch");
        const auto limit = io_.size(shard);
        for (const auto& r : batch)
            if (!r.bytes || r.bytes > kReadBytes || (r.bytes | r.offset) % kReadAlignment ||
                r.bytes > limit || r.offset > limit - r.bytes)
                throw std::invalid_argument("invalid Qwen4 direct read range");
        if (stop.stop_requested()) return Drain::Cancelled;

        locked_ = true;
        const auto depth = pressure == Condition::Normal ? kReadSlots : 1;
        try {
            size_t next = 0;
            for (size_t i = 0; i < batch.size(); ++i) {
                while (next < batch.size() && next - i < depth) {
                    if (stop.stop_requested()) return abort(Drain::Cancelled);
                    const auto& r = batch[next];
                    io_.submit(next % depth, shard, r.offset, static_cast<size_t>(r.bytes));
                    submitted_ += r.bytes;
                    ++next;
                }
                const auto data = io_.take(i % depth, stop);
                if (stop.stop_requested()) return abort(Drain::Cancelled);
                if (data.size() != batch[i].bytes) throw std::runtime_error("short Qwen4 direct read");
                const auto result = consume(batch[i], data);
                if (result != Drain::Complete) return abort(result);
                if (stop.stop_requested()) return abort(Drain::Cancelled);
            }
            locked_ = false;
            return Drain::Complete;
        } catch (...) {
            if (abort(Drain::Cancelled) == Drain::Uncertain) return Drain::Uncertain;
            throw;
        }
    }

private:
    Drain abort(Drain result) noexcept {
        if (!io_.cancel_and_drain() || result != Drain::Cancelled) return Drain::Uncertain;
        locked_ = false;
        return Drain::Cancelled;
    }

    Transport io_;
    uint64_t submitted_ = 0;
    bool locked_ = false;
};

/// Gather a tile's packed token or PLE rows. `out` is partial unless Complete.
/// Merge overlapping or adjacent sectors, not the order of the local rows.
inline Drain read_rows(auto& queue, size_t shard, std::span<const Iq4Window::Read> rows,
                       std::span<std::byte> out, Condition pressure, std::stop_token stop) {
    std::vector<size_t> order(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].packed_offset > out.size() || rows[i].bytes > out.size() - rows[i].packed_offset)
            throw std::invalid_argument("Qwen4 packed rows exceeded");
        order[i] = i;
    }
    std::ranges::sort(order, {}, [&](size_t i) { return rows[i].file_offset; });
    std::vector<ReadRange> ranges;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[order[i]];
        constexpr uint64_t mask = kReadAlignment - 1;
        const auto start = row.file_offset & ~mask;
        const auto end = (row.file_offset + row.bytes + mask) & ~mask;
        if (ranges.empty() || ranges.back().offset + ranges.back().bytes < start ||
            end - ranges.back().offset > kReadBytes)
            ranges.push_back({start, 0, {}});
        ranges.back().bytes = std::max(ranges.back().bytes, end - ranges.back().offset);
        ranges.back().copies.push_back(order[i]);
    }
    return queue.read(shard, ranges, pressure, stop, [&](const ReadRange& r, auto data) {
        for (const auto i : r.copies) {
            const auto& row = rows[i];
            const auto src = data.subspan(row.file_offset - r.offset, row.bytes);
            std::copy(src.begin(), src.end(), out.begin() + row.packed_offset);
        }
        return Drain::Complete;
    });
}

/// One immutable pairing of file generation, retained DDR and executable bank.
/// The caller owns the storage until the last user drains. A completed copy
/// alone is not a published expert: the routed graph must drain as well.
template<class Transport>
class RoutedStorage {
    static size_t slots(size_t bytes) {
        if (bytes % kHostSlotBytes) throw std::invalid_argument("invalid Qwen4 retained bank length");
        return bytes / kHostSlotBytes;
    }

public:
    RoutedStorage(Layout layout, ReadQueue<Transport>& queue, std::span<std::byte> retained)
        : queue_(queue), retained_(retained), bank_(layout, slots(retained.size())) {}

    /// Load all experts of a layer while earlier kernels run. `work.transfer`
    /// must drain before the layer's own run().
    Drain ahead(int layer, const Weights& weights, Condition pressure, std::stop_token stop, auto& work) {
        const auto* d = bank_.ahead(layer, weights, pressure);
        if (!d) return Drain::Complete;
        const auto ticket = d->ticket;
        Drain rc;
        try {
            rc = fill(*d, pressure, stop, work);
        } catch (...) {
            bank_.finish(ticket, Drain::Uncertain);
            throw;
        }
        bank_.finish(ticket, rc);
        return rc;
    }

    Drain run(int layer, const Weights& weights, std::span<const Pick> picks, Phase phase,
              Condition pressure, std::stop_token stop, auto& work) {
        const auto& d = bank_.begin(layer, weights, picks, phase, pressure);
        const auto ticket = d.ticket;
        Drain rc;
        try {
            rc = fill(d, pressure, stop, work);
            if (rc == Drain::Complete && !stop.stop_requested()) rc = work.routed(d.region);
            if (rc == Drain::Complete && stop.stop_requested()) rc = Drain::Cancelled;
        } catch (...) {
            bank_.finish(ticket, Drain::Uncertain);
            throw;
        }
        bank_.finish(ticket, rc);
        return rc;
    }

private:
    Drain fill(const Dispatch& d, Condition pressure, std::stop_token stop, auto& work) {
        const auto ranges = d.reads(kReadAlignment, kReadBytes);
        const auto result = queue_.read(0, ranges, pressure, stop, [&](const ReadRange& r, auto data) {
            for (const auto i : r.copies) {
                if (stop.stop_requested()) return Drain::Cancelled;
                const auto& [span, source, host] = d.copies[i];
                const auto bytes = data.subspan(span.file_offset - r.offset, span.bytes);
                if (host) std::copy(bytes.begin(), bytes.end(), retained_.begin() + *host);
                const auto rc = [&] {
                    if constexpr (requires { work.transfer(span, bytes); })
                        return work.transfer(span, bytes);
                    else
                        return work.transfer(span.device_offset, bytes);
                }();
                if (rc != Drain::Complete) return rc;
            }
            return Drain::Complete;
        });
        if (result != Drain::Complete) return result;
        for (const auto& [span, source, host] : d.copies) {
            if (source != Source::Ddr) continue;
            if (stop.stop_requested()) return Drain::Cancelled;
            const std::span<const std::byte> bytes = retained_.subspan(*host, span.bytes);
            const auto rc = work.transfer(span.device_offset, bytes);
            if (rc != Drain::Complete) return rc;
        }
        return Drain::Complete;
    }

    ReadQueue<Transport>& queue_;
    std::span<std::byte> retained_;
    FixedBank bank_;
};

} // namespace flm::qwen4::adaptive

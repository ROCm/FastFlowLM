/// \file storage.cpp
/// \brief Direct-to-owner materialization and mock registration of immutable weight subranges.
#include "layout.hpp"

#include <algorithm>
#include <cstring>
#include <map>

namespace flm::hybrid::storage {
namespace {
using namespace detail;
using Buffer = std::vector<std::byte>;
constexpr bool weight(Id id) { return id >= Id::router && id <= Id::shared_down; }

class Owner final : public MockBo {
    struct Borrow { Slice range; Bytes charge; bool registered, drained; };
    mutable Buffer weights, local;
    const std::vector<View> views;
    const Bytes limit;
    Stats counts;
    std::map<Bytes, Borrow> loans;
    Bytes next = 1, registrations = 0;

public:
    Owner(Views layout, Stats initial, Bytes cap)
        : weights(initial.owned + initial.padding), local(initial.private_bytes),
          views(layout.begin(), layout.end()), limit(cap), counts(initial) {}

    Mapping lookup(Bytes root) const override {
        if (root != 1 && (root != 2 || local.empty())) return {};
        return {views.front().bytes.generation, views.front().domain, root == 1 ? weights : local};
    }
    Stats stats() const override { return counts; }

    bool matches(Views disclosed) const {
        if (std::ranges::count_if(disclosed, weight, &View::id) != std::ranges::count_if(views, weight, &View::id))
            return false;
        for (const auto& v : views) {
            if (!weight(v.id)) continue;
            auto it = std::ranges::find(disclosed, v.id, &View::id);
            if (it == disclosed.end() || it->bytes != v.bytes || it->axes != v.axes || it->codec != v.codec ||
                it->pitch != v.pitch || it->access != v.access || it->domain != v.domain) return false;
        }
        return true;
    }

    Loan borrow(const View& v, Slice range, Binding binding, Charge cost) override {
        auto it = std::ranges::find(views, v.id, &View::id);
        if (!weight(v.id) || it == views.end()) return {Error::role};
        if (v.access != Access::read) return {Error::access};
        if (v.domain != it->domain || (binding != Binding::host && v.domain != Domain::shareable))
            return {Error::domain};
        const auto& b = it->bytes;
        if (v.bytes.generation != b.generation || range.generation != b.generation) return {Error::stale};
        if (v.bytes != b || v.axes != it->axes || v.pitch != it->pitch || v.codec != it->codec) return {Error::role};
        if (range.root != b.root || !range.size || range.offset < b.offset ||
            !fits(range.offset - b.offset, range.size, b.size)) return {Error::bounds};
        Bytes charge = 0;
        for (auto amount : {cost.lease, cost.scratch, cost.cache}) {
            if (!fits(charge, amount, limit - counts.committed - counts.temporary)) return {Error::budget};
            charge += amount;
        }
        // Publish the registration and the loan together. A failed import owns nothing.
        if (binding == Binding::fail_registration) return {Error::binding};
        if (binding != Binding::registered && binding != Binding::host) return {Error::unsupported};
        if (!next) return {Error::closed};
        const bool registered = binding == Binding::registered;
        loans.emplace(next, Borrow{range, charge, registered, false});
        if (registered && ++registrations == 1) counts.registered = weights.size();
        ++counts.active;
        counts.temporary += charge;
        counts.temporary_peak = std::max(counts.temporary_peak, counts.temporary);
        return {Error::ok, next++, charge};
    }
    std::span<const std::byte> read(Bytes token) const override {
        auto it = loans.find(token);
        if (it == loans.end() || it->second.drained) return {};
        const auto& b = it->second.range;
        return std::span<const std::byte>(weights).subspan(b.offset, b.size);
    }
    Error drain(Bytes token) override {
        auto it = loans.find(token);
        if (it == loans.end() || it->second.drained) return Error::stale;
        it->second.drained = true;
        return Error::ok;
    }
    Error release(Bytes token) override {
        auto it = loans.find(token);
        if (it == loans.end()) return Error::stale;
        const auto& loan = it->second;
        if (!loan.drained) return Error::busy;
        if (loan.registered && !--registrations) counts.registered = 0;
        counts.temporary -= loan.charge;
        --counts.active;
        loans.erase(it);
        return Error::ok;
    }
};

Opened failure(Error e) { return {e, {}, {}}; }

// Layout and budget checks finish before allocating or invoking the source even once.
Opened materialize(std::vector<View> views, Bytes limit, auto fill) try {
    Stats stats;
    if (views.empty()) return failure(Error::role);
    Bytes weights = prefix;
    for (auto& v : views) {
        auto& b = v.bytes;
        const bool immutable = weight(v.id);
        auto& end = immutable ? weights : stats.private_bytes;
        if (!fits(end, b.size, limit)) return failure(Error::budget);
        b.root = immutable ? 1 : 2;
        b.offset = end;
        end += b.size;
        if (immutable) stats.owned += b.size;
    }
    if (!stats.owned) return failure(Error::role);
    if (!fits(weights, stats.private_bytes, limit) || weights > Buffer{}.max_size() ||
        stats.private_bytes > Buffer{}.max_size()) return failure(Error::budget);
    stats.touched = stats.owned + stats.private_bytes;
    stats.padding = weights - stats.owned;
    stats.committed = weights + stats.private_bytes;
    auto owner = std::make_shared<Owner>(views, stats, limit);
    for (size_t i = 0; i < views.size(); ++i) {
        const auto& b = views[i].bytes;
        if (!fill(i, owner->lookup(b.root).data.subspan(b.offset, b.size))) return failure(Error::failed);
    }
    return {Error::ok, owner, std::move(views)};
} catch (const std::bad_alloc&) {
    return failure(Error::budget);
}
} // namespace

Opened open_weights(const Manifest& m, const Request& r, Bytes limit, const ReadAt& read, std::optional<Row> row) {
    auto report = plan(m, r);
    if (report.error != Error::ok) return failure(report.error);
    if (r.intent != Intent::replay) return failure(Error::unsupported);
    if (!read) return failure(Error::binding);
    if (row) {
        std::erase_if(report.roles, [&](const Role& role) { return role.id != row->id; });
        if (report.roles.empty()) return failure(Error::role);
        auto& role = report.roles.front();
        if (row->index >= role.size / role.pitch) return failure(Error::bounds);
        role.absolute += row->index * role.pitch;
        role.destination.size = role.pitch;
        role.tensor.axes.y = role.tensor.axes.z = 1;
    }
    std::vector<View> views;
    for (const auto& role : report.roles)
        views.push_back({role.id, role.tensor.axes, *codec(role.tensor.encoding), role.pitch,
                         role.destination, Access::read, r.domain});
    return materialize(std::move(views), limit, [&](size_t i, auto dst) { return read(report.roles[i].absolute, dst); });
}

Opened open_region(std::span<const Source> sources, Bytes limit) {
    std::vector<View> views;
    for (const auto& [v, payload] : sources) {
        const auto& b = v.bytes;
        if (v.id < Id::x || v.id > Id::y) return failure(Error::role);
        if (!b.generation || b.generation != sources.front().view.bytes.generation) return failure(Error::stale);
        if (v.domain != sources.front().view.domain || (v.domain != Domain::host && v.domain != Domain::shareable))
            return failure(Error::domain);
        if (weight(v.id) && v.access != Access::read) return failure(Error::access);
        if (!b.root || !b.size || payload.size() != b.size || !fits(b.offset, b.size, UINT64_MAX))
            return failure(Error::bounds);
        for (const auto& prev : views) {
            if (v.id == prev.id) return failure(Error::role);
            const auto& a = prev.bytes;
            if (a.root == b.root && a.offset < b.offset + b.size && b.offset < a.offset + a.size)
                return failure(Error::alias);
        }
        views.push_back(v);
    }
    return materialize(std::move(views), limit, [&](size_t i, auto dst) {
        std::memcpy(dst.data(), sources[i].payload.data(), dst.size());
        return true;
    });
}

Error audit(const Opened& a, const Opened& b, std::span<const std::byte> cache) {
    if (a.error != Error::ok || b.error != Error::ok || !a.memory || !b.memory) return Error::binding;
    if (!cache.empty() || a.memory != b.memory) return Error::alias;
    const auto* owner = dynamic_cast<const Owner*>(a.memory.get());
    if (!owner) return Error::binding;
    return owner->matches(a.views) && owner->matches(b.views) ? Error::ok : Error::alias;
}
} // namespace flm::hybrid::storage

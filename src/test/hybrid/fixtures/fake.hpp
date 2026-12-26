/// \file fake.hpp
/// \brief Deterministic test providers. Not a general decoder or a device simulator.
#pragma once
#include "tensors.hpp"

#include <functional>
#include <map>

namespace fixture {
struct Arena final : Memory {
    mutable Buffer data;
    Bytes generation = 7;
    Domain domain = Domain::shareable;
    bool intact(const Tensors& t) const {
        // Only this owner promises red zones. Padding within writable slices is private.
        for (const auto& [v, payload] : t.sources()) {
            const auto& b = v.bytes;
            if (b.offset < 64 || b.offset > data.size() || b.size > data.size() - b.offset ||
                data.size() - b.offset - b.size < 64) return false;
            for (auto start : {b.offset - 64, b.offset + b.size}) {
                for (Bytes i = 0; i < 64; ++i) if (data[start + i] != std::byte{0xcd}) return false;
            }
            if (v.access == Access::read && std::memcmp(data.data() + b.offset, payload.data(), b.size))
                return false;
        }
        return true;
    }
    Mapping lookup(Bytes root) const override {
        return {generation, domain, root == 1 ? Data(data) : Data{}};
    }
};

inline Opened open_fixture(std::span<const Source> manifest, Bytes limit) {
    auto owner = std::make_shared<Arena>();
    Opened out{Error::ok, owner, {}};
    for (const auto& [v, payload] : manifest) {
        const auto& b = v.bytes;
        if (b.offset > limit || b.size > limit - b.offset || limit - b.offset - b.size < 64)
            return {Error::budget, {}, {}};
        CHECK(payload.size() == b.size);
        owner->data.resize(std::max<Bytes>(owner->data.size(), b.offset + b.size + 64), std::byte{0xcd});
        std::memcpy(owner->data.data() + b.offset, payload.data(), b.size);
        out.views.push_back(v);
    }
    return out;
}

inline float combine(float r, float g, float s) { return r + g * s; }
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// One outstanding region per lease. Delaying complete() advances neither bytes nor fences.
struct Fake : Provider {
    struct Job {
        Opened bound;
        Region step;
        Count rows;
        Ticket ticket{};
        bool submitted = false, done = false, failed = false;
    };
    bool shared_only;
    Profile profile;
    Error fault = Error::ok;
    Bytes sync_bytes = 0;
    int waits = 0;
    int borrows = 0, submits = 0, finishes = 0;
    int routes = 0, reductions = 0, gates = 0, shared = 0, joins = 0;
    std::vector<Count> ids;
    std::vector<float> coefficients;
    std::map<Bytes, Job> jobs;
    std::vector<Ticket> launches;
    std::function<void(Op)> on_submit, on_finish;

    Fake(std::shared_ptr<Memory> m, bool raw, Profile config)
        : Provider(std::move(m)), shared_only(raw), profile(config) {}
    size_t live() const { return jobs.size(); }
    Probe probe(const Plan& p, const Region& step, Views) const override {
        if ((shared_only && step.op != Op::shared_raw) || p.shape.d != width || p.shape.f != width ||
            (p.shape.experts && (p.shape.experts != 4 || p.shape.k != 2))) return {Error::unsupported};
        const auto n = profile.bucket;
        if (!n || p.rows.valid > UINT32_MAX - (n - 1)) return {Error::rows};
        return {Error::ok, (p.rows.valid + n - 1) / n * n, 64, 0, true, profile.sync};
    }
    Loan borrow(const Plan& p, const Region& step, Views views) override {
        if (fault == Error::binding) return {fault};
        auto need = probe(p, step, views);
        if (need.error != Error::ok) return {need.error};
        Job job{{Error::ok, memory, {}}, step, p.rows.valid};
        for (const auto* ids_in_step : {&step.inputs, &step.outputs}) {
            for (Id id : *ids_in_step) {
                const auto& v = get(views, id);
                const auto m = memory->lookup(v.bytes.root);
                if (v.bytes.generation != m.generation) return {Error::stale};
                if (v.domain != m.domain) return {Error::domain};
                job.bound.views.push_back(v);
            }
        }
        const auto token = static_cast<Bytes>(++borrows);
        jobs.emplace(token, std::move(job));
        return {Error::ok, token};
    }
    Submission submit(Bytes lease, Key key, std::span<const Visibility> deps) override {
        if (!jobs.contains(lease)) return {Error::stale};
        auto& j = jobs.at(lease);
        const Ticket ticket{key, j.step.op};
        if (j.submitted || std::ranges::find(launches, ticket) != launches.end()) return {Error::closed};
        // This fake has one scratch slot per op. A different attempt must wait for release.
        for (const auto& [token, existing] : jobs)
            if (existing.submitted && existing.step.op == ticket.op) return {Error::busy};
        if (fault == Error::declined) return {fault};
        for (const auto& v : j.bound.views) {
            if (memory->lookup(v.bytes.root).generation != v.bytes.generation) return {Error::stale};
        }
        if (ticket.op == Op::combine) {
            if (deps.size() != 3) return {Error::invisible};
            for (auto id : j.step.inputs) {
                const auto& v = get(j.bound.views, id);
                const Ticket producer{key, id == Id::s ? Op::shared_raw : Op::routed_and_gate};
                if (!std::ranges::any_of(deps, [&](const Visibility& d) {
                    return d.error == Error::ok && d.ticket == producer && d.reader == Reader::join &&
                           d.bytes == v.bytes;
                })) return {Error::invisible};
            }
        } else if (!deps.empty()) return {Error::graph};
        j.submitted = true;
        j.ticket = ticket;
        launches.push_back(ticket);
        ++submits;
        if (on_submit) on_submit(ticket.op);
        return {Error::ok, ticket};
    }
    Job* find(Ticket t) {
        for (auto& [lease, j] : jobs) if (j.submitted && j.ticket == t) return &j;
        return nullptr;
    }
    Error complete(Ticket t, Wait wait = Wait::drain) override {
        auto* j = find(t);
        if (!j || j->done) return Error::stale;
        if (wait == Wait::poll && fault == Error::busy) return Error::busy;
        if (wait == Wait::drain) ++waits;
        ++finishes;
        j->done = true;
        j->failed = fault == Error::failed;
        for (const auto& v : j->bound.views)
            if (memory->lookup(v.bytes.root).generation != v.bytes.generation) j->failed = true;
        if (j->failed) return Error::failed;
        compute(*j);
        if (on_finish) on_finish(t.op);
        return Error::ok;
    }
    Visibility acquire(Ticket t, Slice range, Reader reader) override {
        auto* j = find(t);
        if (!j || memory->lookup(range.root).generation != range.generation) return {Error::stale};
        if (!j->done) return {Error::busy};
        if (j->failed) return {Error::failed};
        for (auto id : j->step.outputs) {
            const auto& b = get(j->bound.views, id).bytes;
            if (range.root == b.root && range.generation == b.generation && range.offset >= b.offset &&
                range.size && range.size <= b.size && range.offset - b.offset <= b.size - range.size) {
                if (profile.sync == Sync::explicit_sync) sync_bytes += range.size;
                return {Error::ok, t, range, reader};
            }
        }
        return {Error::bounds};
    }
    Error release(Bytes lease) override {
        if (!jobs.contains(lease)) return Error::stale;
        const auto& j = jobs.at(lease);
        if (j.submitted && !j.done) return Error::busy;
        jobs.erase(lease);
        return Error::ok;
    }

    void compute(const Job& j) {
        if (j.step.op == Op::shared_raw) {
            ++shared;
            const auto& raw = get(j.bound.views, j.step.outputs.front());
            auto dispatch = (j.rows + profile.bucket - 1) / profile.bucket * profile.bucket;
            auto dst = bytes(j.bound, raw.id);
            std::fill(dst.data() + j.rows * raw.pitch, dst.data() + dispatch * raw.pitch, std::byte{});
        }
        if (j.step.op == Op::routed_and_gate) { ++routes; ++reductions; ++gates; }
        if (j.step.op == Op::combine) ++joins;
        auto v = [&](Id id) { return bytes(j.bound, id); };
        for (Count i = 0; i < j.rows; ++i) {
            const Bytes row = i * 1024;
            auto out = v(j.step.outputs.front());
            const Bytes dest = i * get(j.bound.views, j.step.outputs.front()).pitch;
            std::fill_n(out.data() + dest, 1024, std::byte{});
            if (j.step.op == Op::combine) {
                for (Count c = 0; c < width; ++c) {
                    auto pos = row + c * 4;
                    put(out, dest + c * 4, combine(read(v(Id::r), pos), read(v(Id::g), i * 4), read(v(Id::s), pos)));
                }
                continue;
            }
            const auto a = read(v(Id::x), row);
            if (j.step.op == Op::shared_raw) {
                auto q8 = [&](Id id, Count c = 0) {
                    auto block = v(id).subspan(c * 272);
                    CHECK(block[1] == std::byte{0x3c});
                    return (1.f + int(block[0]) / 1024.f) * std::bit_cast<std::int8_t>(block[2]);
                };
                auto z = a * q8(Id::shared_gate);
                auto h = z * sigmoid(z) * (a * q8(Id::shared_up));
                for (Count c : {0u, 1u}) put(out, dest + c * 4, h * q8(Id::shared_down, c));
                continue;
            }
            std::array<float, 4> scores{};
            std::array<Count, 4> order{0, 1, 2, 3};
            for (auto e : order) scores[e] = read(v(Id::x), row + 4) * read(v(Id::router), e * 1024 + 4);
            std::stable_sort(order.begin(), order.end(), [&](Count x, Count y) { return scores[x] > scores[y]; });
            float total = 0;
            for (auto& s : scores) { s = std::exp(s); total += s; }
            for (auto& s : scores) s /= total;
            for (Count e : {order[0], order[1]}) {
                float w = scores[e] / (scores[order[0]] + scores[order[1]]);
                ids.push_back(e);
                coefficients.push_back(w);
                auto q4 = [&](Id id) { return int(v(id)[e * width * 144 + 16]) & 15; };
                float z = a * float(q4(Id::gate));
                float h = z * sigmoid(z) * (a * float(q4(Id::up)));
                for (Count c : {0u, 1u}) {
                    auto block = v(Id::down).subspan((e * width + c) * 176);
                    float down = float((int(block[48]) & 15) + 16 * (int(block[16]) & 1));
                    auto pos = row + c * 4;
                    put(out, pos, read(out, pos) + w * h * down);
                }
            }
            put(v(Id::g), i * 4, sigmoid(read(v(Id::x), row + 8) * read(v(Id::scalar), 8)));
        }
    }
};

inline std::unique_ptr<Provider> fake_gpu(std::shared_ptr<Memory> m) {
    return std::make_unique<Fake>(std::move(m), false, Profile{1, Sync::coherent});
}
inline std::unique_ptr<Provider> fake_shared(std::shared_ptr<Memory> m, Profile p) {
    return std::make_unique<Fake>(std::move(m), true, p);
}
} // namespace fixture

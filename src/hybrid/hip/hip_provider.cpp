/// \file hip_provider.cpp
/// \brief Admission, exact mapped-root borrowing and synchronous ticket ownership for h1/v1.
#include "queue.hpp"
#include <algorithm>
#include <optional>

namespace flm::hybrid::v1::hip_moe {
namespace {
struct Layout { Axes axes; Codec codec; Bytes pitch; Access access = Access::read; };
Layout layout(Id id, Shape shape, Count n) {
    const auto [d, f, e, k] = shape;
    using enum Codec;
    switch (id) {
    case Id::x: return {{d, n}, f32, d * 4};
    case Id::scalar: return {{d, 1}, f32, d * 4};
    case Id::router: return {{d, e}, f32, d * 4};
    case Id::gate: case Id::up: return {{d, f, e}, q4_k, d / 256 * 144};
    case Id::down: return {{f, d, e}, q5_k, f / 256 * 176};
    case Id::shared_gate: case Id::shared_up: return {{d, f}, q8_0, d / 32 * 34};
    case Id::shared_down: return {{f, d}, q8_0, f / 32 * 34};
    case Id::r: case Id::s: return {{d, n}, f32, d * 4, Access::read_write};
    case Id::g: return {{1, n}, f32, 4, Access::read_write};
    case Id::y: return {{d, n}, f32, d * 4, Access::write};
    }
    return {}; // only reached for a non-recipe role
}

template<class F>
Error each_view(const Region& step, Views views, F visit) {
    for (auto ids : {&step.inputs, &step.outputs}) {
        for (Id id : *ids) {
            auto it = std::ranges::find(views, id, &View::id);
            if (it == views.end() || std::ranges::count(views, id, &View::id) != 1) return Error::role;
            if (auto err = visit(*it); err != Error::ok) return err;
        }
    }
    return Error::ok;
}

// Bounded by the two shapes and maximum dispatch below. Only one hidden
// activation per selected slot, no per-expert output tensor or weight scratch.
Bytes workspace(Op op, Shape shape, Bytes n) {
    Bytes size = sizeof(unsigned); // device finite flag
    if (op == Op::shared_raw) size += n * shape.f * sizeof(float);
    if (op == Op::routed_and_gate)
        size += n * ((shape.k * shape.f + shape.experts) * sizeof(float) + shape.k * sizeof(Pick));
    return size;
}
} // namespace

Probe requirements(const Plan& p, const Region& step, Views views) {
    const auto [d, f, e, k] = p.shape;
    const auto [first, n, physical] = p.rows;
    if (!(d == 256 && f == 256 && ((!e && !k) || (e == 4 && k == 2))) &&
        !(d == 2048 && f == 512 && e == 256 && k == 8)) return {Error::unsupported};
    if (!n || n > 512 || n > physical || first > UINT32_MAX - n) return {Error::rows};
    if (p.numeric != "h1-f32-v1") return {Error::numeric};
    if (p.tap != Tap::none && !(p.tap == Tap::branches && e)) return {Error::tap};
    if (step.writes_state) return {Error::effect};
    if (p.steps != recipe(p.shape, p.rows, p.budget).steps ||
        std::ranges::find(p.steps, step) == p.steps.end()) return {Error::graph};
    auto err = each_view(step, views, [&](const View& v) {
        const auto spec = layout(v.id, p.shape, n);
        if (v.axes != spec.axes) return Error::shape;
        if (v.codec != spec.codec) return Error::codec;
        if (v.access != spec.access) return Error::access;
        if (v.domain != Domain::host && v.domain != Domain::shareable) return Error::domain;
        const Bytes rows = v.id == Id::x || v.access != Access::read ? physical : v.axes.y * v.axes.z;
        if (v.pitch != spec.pitch || v.bytes.offset % (v.codec == Codec::f32 ? 4 : 2) ||
            v.bytes.size != rows * spec.pitch || v.bytes.offset > UINT64_MAX - v.bytes.size)
            return Error::bounds;
        return Error::ok;
    });
    if (err != Error::ok) return {err};
    const auto size = workspace(step.op, p.shape, n);
    if (size > p.budget) return {Error::budget};
    return {Error::ok, n, size, 0, true, Sync::explicit_sync};
}

namespace {
Error check_mapping(const View& v, Mapping m) {
    const auto b = v.bytes;
    if (!b.generation || m.generation != b.generation) return Error::stale;
    if (v.domain != m.domain) return Error::domain;
    if (b.offset > m.data.size() || b.size > m.data.size() - b.offset) return Error::bounds;
    if (reinterpret_cast<uintptr_t>(m.data.data() + b.offset) % (v.codec == Codec::f32 ? 4 : 2))
        return Error::bounds;
    return Error::ok;
}

struct Root {
    Bytes id{};
    Mapping mapping{};
    void* device{};
    Count refs{};
    bool matches(Mapping m) const {
        return m.data.data() == mapping.data.data() && m.data.size() == mapping.data.size() &&
               m.generation == mapping.generation && m.domain == mapping.domain;
    }
};
struct Bound { View view; Root* root; bool visible = false; };
struct Job {
    Bytes lease{}, scratch{};
    Dispatch args{};
    std::array<Bound, 8> bound{}; // at most six inputs and two outputs
    Count count{};
    std::span<Pick> picks{};
    Ticket ticket{};
    bool submitted{}, done{};
    Error result{};
    std::span<Bound> views() { return {bound.data(), count}; }
};

void assign(Dispatch& a, Id id, void* ptr) {
    auto* data = static_cast<float*>(ptr);
    auto* encoded = static_cast<const unsigned char*>(ptr);
    switch (id) {
    case Id::x: a.x = data; break;
    case Id::router: a.router = data; break;
    case Id::scalar: a.scalar = data; break;
    case Id::gate: case Id::shared_gate: a.gate = encoded; break;
    case Id::up: case Id::shared_up: a.up = encoded; break;
    case Id::down: case Id::shared_down: a.down = encoded; break;
    case Id::r: a.r = data; break;
    case Id::g: a.g = data; break;
    case Id::s: a.s = data; break;
    case Id::y: a.y = data; break;
    }
}

// One driver, one slot per op. Roots are registered once across all three
// leases, even when weights, activations and guards share a single arena.
class Gpu final : public Provider {
    std::unique_ptr<Queue> queue;
    Trace local;
    Trace& trace;
    std::array<Root, 17> roots{}; // 5 + 8 + 4 role references
    std::array<Job, 3> jobs{};
    // Reject an immediate replay after release. As in v1, the caller owns
    // global key uniqueness; no unbounded request history in the adapter.
    std::array<std::optional<Key>, 3> last{};
    Bytes next = 1;

    Job* find(Bytes lease) {
        for (auto& j : jobs) if (lease && j.lease == lease) return &j;
        return nullptr;
    }
    Job* find(Ticket t) {
        for (auto& j : jobs) if (j.submitted && j.ticket == t) return &j;
        return nullptr;
    }
    bool current(Job& j) const {
        for (auto& b : j.views()) if (!b.root->matches(memory->lookup(b.root->id))) return false;
        return true;
    }
    Error bind(Job& j, const View& v, Stage& stage) {
        const auto b = v.bytes;
        auto m = memory->lookup(b.root);
        if (auto err = check_mapping(v, m); err != Error::ok) return err;
        for (auto& other : j.views()) {
            const auto a = other.view.bytes;
            if (a.root == b.root && b.offset < a.offset + a.size && a.offset < b.offset + b.size) return Error::alias;
        }
        auto* host = m.data.data() + b.offset;
        const unsigned align = v.codec == Codec::f32 ? 4 : 2;
        auto it = std::ranges::find_if(roots, [&](const Root& r) { return r.refs && r.id == b.root; });
        if (it == roots.end()) {
            it = std::ranges::find(roots, 0u, &Root::refs);
            if (it == roots.end() || !queue->pin(m.data.data(), m.data.size())) return Error::binding;
            ++stage.registrations;
            *it = {b.root, m, queue->alias(m.data.data())};
            trace.live_registered += m.data.size();
            trace.peak_registered = std::max(trace.peak_registered, trace.live_registered);
        } else if (!it->matches(m)) return Error::stale;
        ++it->refs;
        j.bound[j.count++] = {v, &*it}; // even a failed alias must unwind this pin
        if (!it->device) return Error::binding;
        auto* device = static_cast<std::byte*>(it->device) + b.offset;
        if (reinterpret_cast<uintptr_t>(device) % align) return Error::binding;
        assign(j.args, v.id, device);
        trace.binding(v.id) = {b, host, device};
        return Error::ok;
    }
    Error quarantine() {
        // Loss of both fences or an unregistration failure: never let the
        // caller destroy memory still reachable by a lost device.
        trace.quarantined = true;
        queue->quarantine = memory;
        queue.release(); // fail closed; process teardown owns the lost queue and its roots
        return Error::failed;
    }
    Error drop(Job& j) {
        auto& stage = trace.stage(j.ticket.op);
        auto start = Clock::now();
        if (j.args.invalid) {
            if (!queue->free_scratch(j.args.invalid)) return quarantine();
            ++stage.frees;
            trace.live_scratch -= j.scratch;
        }
        while (j.count) {
            auto& root = *j.bound[--j.count].root;
            if (--root.refs) continue;
            if (!queue->unpin(root.mapping.data.data())) return quarantine();
            ++stage.unregistrations;
            trace.live_registered -= root.mapping.data.size();
        }
        stage.teardown_ms += milliseconds(start);
        j = {};
        return Error::ok;
    }
    bool ready(Job& join, Key key, std::span<const Visibility> deps) {
        if (deps.size() != 3) return false;
        for (auto& input : join.views()) {
            const auto& v = input.view;
            if (v.id == Id::y) continue;
            const Ticket source{key, v.id == Id::s ? Op::shared_raw : Op::routed_and_gate};
            if (!std::ranges::any_of(deps, [&](const Visibility& d) {
                return d.error == Error::ok && d.reader == Reader::join && d.ticket == source && d.bytes == v.bytes;
            })) return false;
            // External SharedRaw receipts come from the caller. Also verify
            // actual acquisition for every producer on our own queue.
            auto& producer = jobs[size_t(source.op)];
            if (v.id == Id::s && !producer.lease && last[size_t(source.op)] != key) continue;
            if (find(source) != &producer || !std::ranges::any_of(producer.views(), [&](const Bound& b) {
                return b.visible && b.view.id == v.id && b.view.bytes == v.bytes;
            })) return false;
        }
        return true;
    }

public:
    Gpu(std::shared_ptr<Memory> m, std::unique_ptr<Queue> q, Trace* t)
        : Provider(std::move(m)), queue(std::move(q)), trace(t ? *t : local) {}
    ~Gpu() override {
        // execute() already drained, even if the caller abandoned a ticket.
        for (auto it = jobs.rbegin(); it != jobs.rend(); ++it) if (queue && it->lease) drop(*it);
    }
    Probe probe(const Plan& p, const Region& step, Views v) const override {
        if (!queue || !memory) return {Error::unsupported};
        auto need = requirements(p, step, v);
        if (need.error != Error::ok) return need;
        if (jobs[size_t(step.op)].lease) return {Error::busy};
        auto err = each_view(step, v, [&](const View& view) {
            return check_mapping(view, memory->lookup(view.bytes.root));
        });
        if (err != Error::ok) return {err};
        if (step.op == Op::routed_and_gate && !trace.picks.empty()) {
            if (trace.picks.size() != size_t(p.rows.valid) * p.shape.k) return {Error::bounds};
            need.extra = trace.picks.size_bytes();
        }
        return need;
    }
    Loan borrow(const Plan& p, const Region& step, Views views) override {
        auto need = probe(p, step, views);
        if (need.error != Error::ok) return {need.error};
        auto& j = jobs[size_t(step.op)];
        auto& stage = trace.stage(step.op);
        const auto [d, f, e, k] = p.shape;
        auto& a = j.args;
        a.d = d;
        a.f = f;
        a.experts = e;
        a.k = k;
        a.rows = need.dispatch;
        j.ticket.op = step.op;
        j.scratch = need.scratch;
        auto start = Clock::now();
        auto err = each_view(step, views, [&](const View& v) { return bind(j, v, stage); });
        stage.register_ms += milliseconds(start);
        if (err == Error::ok) {
            start = Clock::now();
            a.invalid = static_cast<unsigned*>(queue->allocate(j.scratch));
            stage.alloc_ms += milliseconds(start);
            if (!a.invalid) err = Error::binding;
        }
        if (err != Error::ok) return {drop(j) == Error::ok ? err : Error::failed};
        trace.live_scratch += j.scratch;
        trace.peak_scratch = std::max(trace.peak_scratch, trace.live_scratch);
        if (step.op != Op::combine) a.hidden = reinterpret_cast<float*>(a.invalid + 1);
        if (step.op == Op::routed_and_gate) {
            j.picks = trace.picks;
            a.scores = a.hidden + a.rows * k * f;
            a.picks = reinterpret_cast<Pick*>(a.scores + a.rows * e);
        }
        j.lease = next++;
        return {Error::ok, j.lease, need.extra};
    }
    Submission submit(Bytes lease, Key key, std::span<const Visibility> deps) override {
        auto* j = find(lease);
        if (!j || !queue) return {Error::stale};
        auto& previous = last[size_t(j->ticket.op)];
        if (j->submitted || previous == key) return {Error::closed};
        if (!current(*j)) return {Error::stale};
        const auto op = j->ticket.op;
        if (op == Op::combine) {
            if (!ready(*j, key, deps)) return {Error::invisible};
        } else if (!deps.empty()) return {Error::graph};
        previous = key;
        j->ticket.key = key;
        j->submitted = true;
        auto& stage = trace.stage(op);
        ++stage.calls;
        auto start = Clock::now();
        j->result = queue->execute(j->args, stage, j->picks);
        if (j->result == Error::busy) j->result = quarantine();
        stage.execute_ms += milliseconds(start);
        return {Error::ok, j->ticket};
    }
    Error complete(Ticket t, Wait) override {
        auto* j = find(t);
        if (!j || j->done) return Error::stale;
        if (!queue || !current(*j)) j->result = Error::failed;
        j->done = true;
        return j->result;
    }
    Visibility acquire(Ticket t, Slice b, Reader reader) override {
        auto* j = find(t);
        if (!j || !current(*j)) return {Error::stale};
        if (!j->done) return {Error::busy};
        if (!queue || j->result != Error::ok) return {Error::failed};
        for (auto& slot : j->views()) {
            const auto& v = slot.view;
            if (v.access == Access::read || (t.op == Op::combine && v.id != Id::y)) continue;
            auto a = v.bytes;
            if (b.root != a.root || b.generation != a.generation || !b.size || b.size > a.size ||
                b.offset < a.offset || b.offset - a.offset > a.size - b.size) continue;
            if (reader == Reader::join && b == a) slot.visible = true;
            return {Error::ok, t, b, reader};
        }
        return {Error::bounds};
    }
    Error release(Bytes lease) override {
        auto* j = find(lease);
        if (!j) return Error::stale;
        if (!queue) return Error::failed;
        auto& join = jobs[size_t(Op::combine)];
        if ((j->submitted && !j->done) || (join.submitted && !join.done)) return Error::busy;
        return drop(*j);
    }
};
} // namespace

std::unique_ptr<Provider> provider(std::shared_ptr<Memory> m, std::unique_ptr<Queue> q, Trace* trace) {
    return std::make_unique<Gpu>(std::move(m), std::move(q), trace);
}
} // namespace flm::hybrid::v1::hip_moe

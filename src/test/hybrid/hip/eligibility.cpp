/// \file eligibility.cpp
/// \brief Run the actual admission, borrow and ticket paths with no SDK or device arithmetic.
#include "layer.hpp"
#include "queue.hpp"
#include "packed.hpp"
#include <iostream>

using namespace fixture;
namespace gpu = flm::hybrid::v1::hip_moe;

namespace {
void descriptors() {
    auto p = layer::plan();
    auto v = layer::views();
    Bytes weights = 0;
    for (const auto& w : v) if (w.access == Access::read && w.id != Id::x) weights += w.bytes.size;
    CHECK(weights == 491986944);
    for (const auto& step : p.steps) {
        const auto need = gpu::requirements(p, step, v);
        CHECK(need.error == Error::ok && need.dispatch == 5 && need.tight && !need.extra);
        CHECK(need.sync == Sync::explicit_sync);
    }
    auto route = [&] { return gpu::requirements(p, p.steps[1], v).error; };
    auto& gate = get(v, Id::gate);
    auto& down = get(v, Id::down);
    CHECK(gate.pitch == 1152 && down.pitch == 352);
    std::swap(gate.id, down.id);
    CHECK(route() != Error::ok);
    std::swap(gate.id, down.id);
    std::swap(p.steps[1].inputs[3], p.steps[1].inputs[4]);
    CHECK(route() == Error::graph);
    std::swap(p.steps[1].inputs[3], p.steps[1].inputs[4]);
    gate.codec = Codec::q5_k;
    CHECK(route() == Error::codec);
    gate.codec = Codec::q4_k;
    down.pitch = 354;
    CHECK(route() == Error::bounds);
    down.pitch = 352;
    --down.axes.z;
    CHECK(route() == Error::shape);
    ++down.axes.z;
    --down.bytes.size;
    CHECK(route() == Error::bounds);
    ++down.bytes.size;
    p.shape.k = 7;
    CHECK(route() == Error::unsupported);
    p.shape.k = 8;
    p.numeric = "bf16";
    CHECK(route() == Error::numeric);
}

void decoding() {
    // Lane 31 of each group: d=1, dmin=1/2, q=1..8. Hand-packed scales
    // (1,18,35,52,17,34,53,35) and minima (5,22,39,56,50,35,22,52).
    unsigned char q4[144]{0, 0x3c, 0, 0x38, 0x41, 0x92, 0xe3, 0xb4,
                          0xc5, 0x96, 0x67, 0xf8, 0x21, 0x32, 0x65, 0x43};
    unsigned char q5[176]{};
    std::copy_n(q4, 16, q5);
    q4[47] = q5[79] = 0x21;
    q4[79] = q5[111] = 0x43;
    q4[111] = q5[143] = 0x65;
    q4[143] = q5[175] = 0x87;
    struct Witness { unsigned col; unsigned char bit; float low, high; };
    constexpr Witness cases[]{
        {31, 0x01, -1.5f, 14.5f}, {63, 0x02, 25, 313}, {95, 0x04, 85.5f, 645.5f}, {127, 0x08, 180, 1012},
        {159, 0x10, 60, 332}, {191, 0x20, 186.5f, 730.5f}, {223, 0x40, 360, 1208}, {255, 0x80, 254, 814},
    };
    for (auto [col, bit, low, high] : cases) {
        CHECK(gpu::kquant<false>(q4, col) == low);
        q5[47] = static_cast<unsigned char>(~bit); // all other groups have bit 4
        CHECK(gpu::kquant<true>(q5, col) == low);
        q5[47] = bit;
        CHECK(gpu::kquant<true>(q5, col) == high);
    }
    unsigned char tail[68]{};
    tail[34] = 1;
    tail[35] = 0x3c;
    tail[67] = 0xfe;
    CHECK(gpu::q8(tail, 63) == -2.f * (1.f + 1.f / 1024));
    tail[35] = 0x80;
    CHECK(gpu::q8(tail, 63) == 0x1p-23f);
}

// Registration events, not a CPU substitute for the kernels. A completed test
// ticket proves ordering only; these tests never publish a numerical result.
struct Recorder final : gpu::Queue {
    int fail_pin = 0, fail_alias = 0, calls = 0;
    bool fail_alloc = false;
    enum class Fault { none, busy, free_scratch, unpin } fault = Fault::none;
    unsigned free_calls = 0, unpin_calls = 0;
    std::vector<Buffer> scratch;
    Recorder** observer = nullptr;
    ~Recorder() override { if (observer) *observer = nullptr; }
    std::vector<void*> pinned, unpinned;
    Buffer aperture; // address witness only; never populated with weight bytes
    gpu::Dispatch last{};
    bool pin(void* p, Bytes) override {
        if (int(pinned.size()) + 1 == fail_pin) return false;
        pinned.push_back(p);
        return true;
    }
    void* alias(void* p) override {
        if (int(pinned.size()) == fail_alias) return nullptr;
        return aperture.empty() ? p : aperture.data();
    }
    bool unpin(void* p) override {
        ++unpin_calls;
        if (fault == Fault::unpin) return false;
        unpinned.push_back(p);
        return true;
    }
    void* allocate(Bytes n) override { return fail_alloc ? nullptr : scratch.emplace_back(n).data(); }
    bool free_scratch(void* ptr) override {
        ++free_calls;
        if (fault == Fault::free_scratch) return false;
        return std::erase_if(scratch, [ptr](const Buffer& b) { return b.data() == ptr; }) == 1;
    }
    Error execute(const gpu::Dispatch& a, gpu::Stage&, std::span<gpu::Pick>) override {
        last = a;
        ++calls;
        return fault == Fault::busy ? Error::busy : Error::ok;
    }
};

void registration() {
    struct Split final : Memory {
        mutable std::array<Buffer, 5> roots;
        Mapping lookup(Bytes id) const override { return {7, Domain::shareable, roots.at(id - 1)}; }
    };
    auto data = tensors(2, true);
    auto owner = std::make_shared<Split>();
    for (size_t i = 0; i < data.views.size(); ++i) {
        auto& b = data.views[i].bytes;
        b.root = i + 1;
        b.offset = 0;
        owner->roots[i] = std::move(data.payloads[i]);
    }
    auto p = recipe(data.shape, data.rows, budget);
    for (int fault : {1, 2, 3}) {
        auto q = std::make_unique<Recorder>();
        auto& log = *q;
        if (fault == 1) log.fail_pin = 4;
        if (fault == 2) log.fail_alias = 4;
        if (fault == 3) log.fail_alloc = true;
        gpu::Trace trace;
        auto a = gpu::provider(owner, std::move(q), &trace);
        CHECK(a->probe(p, p.steps[0], data.views).error == Error::ok && log.pinned.empty());
        CHECK(a->borrow(p, p.steps[0], data.views).error == Error::binding);
        CHECK(log.pinned.size() == size_t(fault + 2) && log.calls == 0);
        std::ranges::reverse(log.pinned);
        CHECK(log.pinned == log.unpinned && !trace.live_registered && !trace.live_scratch);
    }
}

void quarantine() {
    using Fault = Recorder::Fault;
    for (auto fault : {Fault::busy, Fault::free_scratch, Fault::unpin}) {
        auto data = tensors(2);
        auto b = open_fixture(data.sources(), budget);
        auto p = recipe(data.shape, data.rows, budget);
        std::weak_ptr<Memory> owner = b.memory;
        gpu::Trace trace;
        // Destroy the provider first. Normal Recorder destruction clears the
        // observer; only an abandoned fake (and its stub scratch) needs rescue.
        struct Rescue { Recorder* ptr; ~Rescue() { delete ptr; } } rescue{nullptr};
        auto q = std::make_unique<Recorder>();
        rescue.ptr = q.get();
        q->observer = &rescue.ptr;
        q->fault = fault;
        auto a = gpu::provider(b.memory, std::move(q), &trace);
        const auto& step = p.steps[0];
        const auto need = a->probe(p, step, b.views);
        auto loan = a->borrow(p, step, b.views);
        CHECK(need.error == Error::ok && loan.error == Error::ok);
        auto job = a->submit(loan.lease, {1, 2, 1, 7}, {});
        CHECK(job.error == Error::ok);
        CHECK(a->complete(job.ticket) == (fault == Fault::busy ? Error::failed : Error::ok));
        CHECK(a->release(loan.lease) == Error::failed && trace.quarantined);
        CHECK(a->acquire(job.ticket, get(b.views, Id::s).bytes, Reader::host).error == Error::failed);
        CHECK(a->borrow(p, step, b.views).error == Error::unsupported);
        CHECK(a->release(loan.lease) == Error::failed);
        a.reset();
        b.memory.reset();
        CHECK(rescue.ptr && !owner.expired() && rescue.ptr->quarantine == owner.lock());
        const auto& log = *rescue.ptr;
        CHECK(log.calls == 1 && log.pinned.size() == 1 && log.unpinned.empty());
        CHECK(log.free_calls == (fault == Fault::busy ? 0u : 1u));
        CHECK(log.unpin_calls == (fault == Fault::unpin ? 1u : 0u));
        CHECK(trace.live_registered == trace.peak_registered && trace.live_registered != 0);
        CHECK(trace.live_scratch == (fault == Fault::unpin ? 0 : need.scratch));
        CHECK(log.scratch.size() == (fault == Fault::unpin ? 0u : 1u));
    }
}

void external_shared() {
    for (bool shared_first : {false, true}) {
        Rig r;
        auto& raw = r.other;
        auto& v = r.bound.views;
        auto& p = r.plan;
        auto q = std::make_unique<Recorder>();
        auto& log = *q;
        auto a = gpu::provider(r.bound.memory, std::move(q), nullptr);
        CHECK(admit(p, r.bound, {*a, raw}) == Error::ok);
        auto shared = raw.borrow(p, p.steps[0], v);
        auto route = a->borrow(p, p.steps[1], v);
        auto join = a->borrow(p, p.steps[2], v);
        CHECK(shared.error == Error::ok && route.error == Error::ok && join.error == Error::ok);
        const auto key = r.request.key;
        auto s = raw.submit(shared.lease, key, {});
        auto rg = a->submit(route.lease, key, {});
        CHECK(s.error == Error::ok && rg.error == Error::ok);
        if (shared_first) CHECK(raw.complete(s.ticket) == Error::ok);
        CHECK(a->complete(rg.ticket) == Error::ok);
        const auto range = get(v, Id::s).bytes;
        std::array deps{a->acquire(rg.ticket, get(v, Id::r).bytes, Reader::join),
                        a->acquire(rg.ticket, get(v, Id::g).bytes, Reader::join),
                        raw.acquire(s.ticket, range, Reader::join)};
        if (!shared_first) {
            CHECK(deps[2].error == Error::busy && a->submit(join.lease, key, deps).error == Error::invisible);
            CHECK(raw.complete(s.ticket) == Error::ok);
            deps[2] = raw.acquire(s.ticket, range, Reader::join);
        }
        CHECK(deps[2].error == Error::ok && raw.sync_bytes == range.size);
        ++deps[2].ticket.key.attempt;
        CHECK(a->submit(join.lease, key, deps).error == Error::invisible && log.calls == 1);
        --deps[2].ticket.key.attempt;
        auto y = a->submit(join.lease, key, deps);
        CHECK(y.error == Error::ok && log.calls == 2 && raw.shared == 1 && raw.live() == 1);
        CHECK(static_cast<const void*>(log.last.s) == bytes(r.bound, Id::s).data());
        CHECK(a->complete(y.ticket) == Error::ok);
        CHECK(a->release(join.lease) == Error::ok && a->release(route.lease) == Error::ok);
        CHECK(raw.release(shared.lease) == Error::ok && log.unpinned == log.pinned);
    }
}

void lifetime() {
    Rig r;
    auto q = std::make_unique<Recorder>();
    auto& log = *q;
    gpu::Trace trace;
    auto a = gpu::provider(r.bound.memory, std::move(q), &trace);
    auto& p = r.plan;
    auto& v = r.bound.views;
    p.budget = footprint(v) + 2 * 1024;
    for (const auto& step : p.steps) p.budget += a->probe(p, step, v).scratch;
    CHECK(admit(p, r.bound, {*a, *a}) == Error::ok);
    --p.budget;
    CHECK(admit(p, r.bound, {*a, *a}) == Error::budget);
    ++p.budget;
    auto& w = get(v, Id::shared_down);
    ++w.bytes.offset;
    CHECK(a->borrow(p, p.steps[0], v).error == Error::bounds);
    --w.bytes.offset;
    ++w.bytes.generation;
    CHECK(a->borrow(p, p.steps[0], v).error == Error::stale && log.pinned.empty());
    --w.bytes.generation;
    auto borrow = [&](int i) {
        auto loan = a->borrow(p, p.steps[i], v);
        CHECK(loan.error == Error::ok);
        return loan.lease;
    };
    log.aperture.resize(r.bound.memory->lookup(1).data.size());
    auto alias = [&](Id id) -> const void* { return log.aperture.data() + get(v, id).bytes.offset; };
    auto raw = borrow(0), route = borrow(1), join = borrow(2);
    CHECK(log.pinned.size() == 1 && trace.live_registered == dynamic_cast<Arena&>(*r.bound.memory).data.size());
    const auto key = r.request.key;
    auto s = a->submit(raw, key, {});
    CHECK(log.last.x == alias(Id::x) && log.last.s == alias(Id::s));
    CHECK(log.last.gate == alias(Id::shared_gate) && log.last.up == alias(Id::shared_up));
    CHECK(log.last.down == alias(Id::shared_down) && !log.last.picks && !log.last.g);
    auto rg = a->submit(route, key, {});
    CHECK(log.last.router == alias(Id::router) && log.last.scalar == alias(Id::scalar));
    CHECK(log.last.gate == alias(Id::gate) && log.last.up == alias(Id::up) && log.last.down == alias(Id::down));
    CHECK(s.error == Error::ok && rg.error == Error::ok && log.calls == 2);
    CHECK(a->submit(route, key, {}).error == Error::closed);
    auto range = get(v, Id::s).bytes;
    CHECK(a->acquire(s.ticket, range, Reader::join).error == Error::busy);
    CHECK(a->release(raw) == Error::busy);
    CHECK(a->complete(rg.ticket) == Error::ok && a->complete(s.ticket) == Error::ok);
    CHECK(a->submit(join, key, {}).error == Error::invisible);
    std::array deps{a->acquire(rg.ticket, get(v, Id::r).bytes, Reader::join),
                    a->acquire(rg.ticket, get(v, Id::g).bytes, Reader::join),
                    a->acquire(s.ticket, range, Reader::host)};
    CHECK(a->submit(join, key, deps).error == Error::invisible);
    auto half = range;
    half.size /= 2;
    deps[2] = a->acquire(s.ticket, half, Reader::join);
    CHECK(deps[2].error == Error::ok && a->submit(join, key, deps).error == Error::invisible);
    deps[2] = a->acquire(s.ticket, range, Reader::join);
    auto wrong = key;
    ++wrong.attempt;
    CHECK(a->submit(join, wrong, deps).error == Error::invisible);
    auto y = a->submit(join, key, deps);
    CHECK(y.error == Error::ok && log.calls == 3);
    CHECK(log.last.r == alias(Id::r) && log.last.g == alias(Id::g) && log.last.s == alias(Id::s));
    CHECK(log.last.y == alias(Id::y) && !log.last.hidden);
    CHECK(r.request.decide(Decision::cancelled));
    CHECK(a->release(join) == Error::busy && a->release(route) == Error::busy);
    CHECK(a->complete(y.ticket) == Error::ok && log.unpinned.empty());
    CHECK(a->release(join) == Error::ok && a->release(route) == Error::ok && log.unpinned.empty());
    CHECK(a->release(raw) == Error::ok && log.unpinned == log.pinned);
    CHECK(!trace.live_registered && !trace.live_scratch && a->complete(y.ticket) == Error::stale);
    auto repeated = borrow(0);
    CHECK(a->submit(repeated, key, {}).error == Error::closed && log.calls == 3);
    auto current = a->submit(repeated, wrong, {});
    CHECK(current.error == Error::ok && a->complete(s.ticket) == Error::stale);
    auto& arena = dynamic_cast<Arena&>(*r.bound.memory);
    ++arena.generation;
    CHECK(a->complete(current.ticket) == Error::failed);
    CHECK(a->acquire(current.ticket, range, Reader::host).error == Error::stale);
    CHECK(a->release(repeated) == Error::ok);
    --arena.generation;
    ++wrong.attempt;
    auto expired = borrow(0);
    ++dynamic_cast<Arena&>(*r.bound.memory).generation;
    CHECK(a->submit(expired, wrong, {}).error == Error::stale && a->release(expired) == Error::ok);
}
} // namespace

int main() try {
    descriptors();
    decoding();
    registration();
    quarantine();
    external_shared();
    lifetime();
    std::cout << "hip host eligibility and lease protocol OK (no device)\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

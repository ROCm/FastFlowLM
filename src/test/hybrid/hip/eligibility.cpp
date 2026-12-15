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
    // Sub-block 7: scale 2*16+3, min 3*16+4, high nibble 5, independent qh bit.
    unsigned char block[176]{};
    block[1] = 0x3c;
    block[3] = 0x38;
    block[7] = 0x80;
    block[11] = 0xc0;
    block[15] = 0x43;
    block[143] = 0x50;
    CHECK(gpu::kquant<false>(block, 255) == 35.f * 5 - 52.f / 2);
    block[175] = 0x50;
    CHECK(gpu::kquant<true>(block, 255) == 35.f * 5 - 52.f / 2);
    block[47] = 0x80;
    CHECK(gpu::kquant<true>(block, 255) == 35.f * 21 - 52.f / 2);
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
    bool unpin(void* p) override { unpinned.push_back(p); return true; }
    void* allocate(Bytes n) override { return fail_alloc ? nullptr : new std::byte[n]; }
    bool free_scratch(void* ptr) override { delete[] static_cast<std::byte*>(ptr); return true; }
    Error execute(const gpu::Dispatch& a, gpu::Stage&, std::span<gpu::Pick>) override {
        last = a;
        ++calls;
        return Error::ok;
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
    lifetime();
    std::cout << "hip host eligibility and lease protocol OK (no device)\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

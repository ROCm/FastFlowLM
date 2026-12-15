/// \file admission.hpp
/// \brief Descriptor-only controls; these providers never execute non-fixture arithmetic.
#pragma once
#include "../fixtures/script.hpp"

namespace fixture {
struct Requirements : Fake {
    using Fake::Fake;
    Probe demand{Error::ok, 4, 64, 8, true, Sync::explicit_sync};
    Bytes actual = 8;
    Probe probe(const Plan&, const Region&, Views) const override { return demand; }
    Loan borrow(const Plan& p, const Region& step, Views v) override {
        auto loan = Fake::borrow(p, step, v);
        loan.extra = actual;
        return loan;
    }
};

inline void admission() {
    Rig r;
    auto& v = r.bound.views;
    Requirements raw{r.bound.memory, true, {4, Sync::explicit_sync}};
    auto check = [&] { return admit(r.plan, r.bound, {r.gpu, raw}); };
    r.plan.budget = footprint(v) + 2048 + 3 * 64 + 8;
    CHECK(check() == Error::ok);
    --r.plan.budget;
    CHECK(check() == Error::budget);
    r.plan.budget = budget;
    raw.demand.dispatch = 1;
    CHECK(check() == Error::rows);
    raw.demand.dispatch = 4;
    auto& s = get(v, Id::s);
    s.pitch += 4;
    s.bytes.size += 16;
    CHECK(check() == Error::bounds);
    raw.demand.tight = false;
    // Both the raw writer and GPU reader need to accept the padded stride.
    CHECK(check() == Error::bounds);
    CHECK(admit(r.plan, r.bound, {raw, raw}) == Error::ok);
    s.pitch -= 4;
    s.bytes.size -= 16;
    raw.actual = 9;
    CHECK(scripted(r.plan, r.bound, {r.gpu, raw}, r.request).error == Error::budget);
    CHECK(raw.borrows == 1 && !raw.submits && !raw.live());

    // Four physical rows times this aligned pitch wrap to exactly the declared
    // size. A multiply-and-compare check alone must not admit the descriptor.
    auto& x = get(v, Id::x);
    x.pitch = (Bytes{1} << 62) + 1024;
    CHECK(admit(r.plan, r.bound, {raw, raw}) == Error::bounds);
    x.pitch = 1024;
    // Keep the original allocation but halve F: shared down runs in the reverse
    // direction. Routed down now has a partial K block, which must be refused.
    r.plan.shape.f = 128;
    for (auto id : {Id::gate, Id::up, Id::shared_gate, Id::shared_up}) {
        get(v, id).axes.y = 128;
        get(v, id).bytes.size /= 2;
    }
    get(v, Id::shared_down).axes.x = get(v, Id::down).axes.x = 128;
    CHECK(admit(r.plan, r.bound, {raw, raw}) == Error::codec);
    r.plan.shape.f = 127;
    get(v, Id::shared_gate).axes.y = 127;
    get(v, Id::shared_up).axes.y = 127;
    get(v, Id::shared_gate).bytes.size = get(v, Id::shared_up).bytes.size = 127 * 272;
    get(v, Id::shared_down).axes.x = 127;
    CHECK(admit(r.plan, r.bound, {raw, raw}) == Error::codec);

    // Earlier binding can change availability without a side effect in probe.
    // Do not even attempt a second borrow after a fresh capability refusal.
    struct OneSlot : Fake {
        using Fake::Fake;
        int attempts = 0;
        Probe probe(const Plan& p, const Region& step, Views views) const override {
            return live() ? Probe{Error::unsupported} : Fake::probe(p, step, views);
        }
        Loan borrow(const Plan& p, const Region& step, Views views) override {
            ++attempts;
            return Fake::borrow(p, step, views);
        }
    };
    Rig slots;
    OneSlot single{slots.bound.memory, false, {1, Sync::coherent}};
    CHECK(scripted(slots.plan, slots.bound, {single, slots.other}, slots.request).error == Error::unsupported);
    CHECK(single.attempts == 1 && !single.live() && !slots.other.live() && !slots.other.submits);

    Rig pitched;
    auto& y = get(pitched.bound.views, Id::y);
    y.pitch += 4;
    y.bytes.size += 16;
    Requirements gpu{pitched.bound.memory, false, {1, Sync::coherent}};
    gpu.demand.tight = false;
    auto out = scripted(pitched.plan, pitched.bound, {gpu, pitched.other}, pitched.request);
    compare(pitched.data, out, false);

    Rig host;
    auto& arena = dynamic_cast<Arena&>(*host.bound.memory);
    arena.domain = Domain::host;
    CHECK(admit(host.plan, host.bound, {host.gpu, host.other}) == Error::domain);
    for (auto& view : host.bound.views) view.domain = Domain::host;
    CHECK(admit(host.plan, host.bound, {host.gpu, host.other}) == Error::ok);
    arena.domain = Domain::device_private;
    for (auto& view : host.bound.views) view.domain = Domain::device_private;
    CHECK(admit(host.plan, host.bound, {host.gpu, host.other}) == Error::domain);

    auto dense = tensors(2, true);
    auto bound = open_fixture(dense.sources(), budget);
    auto p = recipe(dense.shape, dense.rows, budget);
    auto provider = fake_gpu(bound.memory);
    p.tap = Tap::branches;
    CHECK(admit(p, bound, {*provider, *provider}) == Error::tap);
}
} // namespace fixture

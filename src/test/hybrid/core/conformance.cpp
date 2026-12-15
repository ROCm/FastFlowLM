/// \file conformance.cpp
/// \brief Exercise the fixed F32 contract, including incorrect yet numerically plausible executions.
#include "h1.hpp"
#include "../fixtures/script.hpp"

#include <iostream>
#include <string_view>

using namespace flm::hybrid::v1;
using namespace fixture;

static void contract() {
    // Link four substitutes, without defining any of the optional factory symbols.
    OpenRegion& open = open_fixture;
    MakeGpu& gpu = fake_gpu;
    MakeShared& shared = fake_shared;
    ExecuteH1& run = scripted;
    for (bool dense : {false, true}) {
        for (auto rows : {1u, 2u, 3u, 4u, 5u, 65u, 512u}) {
            auto data = tensors(rows, dense);
            auto p = recipe(data.shape, data.rows, budget);
            auto bound = open(data.sources(), budget);
            CHECK(bound.error == Error::ok);
            auto a = gpu(bound.memory);
            auto b = shared(bound.memory, {4, Sync::explicit_sync});
            Invocation request{{1, 2, 1, 7}};
            auto out = run(p, bound, {*a, *b}, request);
            CHECK(out.error == Error::ok && out.y && request.decision == Decision::published);
            compare(data, bound, *out.y, dense);
            CHECK(run(p, bound, {*a, *b}, request).error == Error::closed);
        }
    }
    auto data = tensors(2);
    CHECK(open(data.sources(), 1).error == Error::budget);
    CHECK(combine(1, 0.5f, 4) == 3 && combine(-1, 0.5f, -2) == -2);
    CHECK(combine(1, 0.5f, 2) != 3);
}

static void fusion() {
    Rig r;
    r.plan.tap = Tap::raw_shared;
    CHECK(r.run().error == Error::ok);
    r.check_result();
    CHECK(r.gpu.routes == 1 && r.gpu.reductions == 1 && r.gpu.gates == 1 && r.gpu.joins == 1);
    CHECK(r.other.shared == 1 && r.gpu.shared == 0);
    CHECK(r.gpu.ids == expected_ids && r.gpu.coefficients.size() == expected_ids.size());
    compare_weights(r.gpu.coefficients);
    auto reject = [](auto change, Error why) {
        Rig bad;
        change(bad.plan, bad.bound.views);
        CHECK(bad.run().error == why);
        CHECK(!bad.gpu.borrows && !bad.other.borrows && !bad.output.y);
    };
    reject([](Plan& p, auto&) { p.steps.push_back(p.steps[1]); }, Error::graph);
    reject([](Plan& p, auto&) { p.steps.erase(p.steps.begin()); }, Error::graph);
    reject([](Plan& p, auto&) { p.steps[0].inputs[0] = Id::y; }, Error::graph);
    reject([](Plan& p, auto&) { p.steps[0].outputs[0] = Id::r; }, Error::graph);
    reject([](Plan& p, auto&) { p.steps[2].inputs.push_back(Id::g); }, Error::graph);
    reject([](Plan& p, auto&) { p.steps[0].writes_state = true; }, Error::effect);
    reject([](Plan& p, auto&) { p.tap = Tap::intermediate; }, Error::tap);
    reject([](Plan& p, auto&) { p.numeric = "bf16"; }, Error::numeric);
    reject([](Plan& p, auto&) { p.rows.first = UINT32_MAX; }, Error::rows);
    reject([](Plan& p, auto&) { p.rows.physical = 1; }, Error::rows);
    reject([](Plan& p, auto&) { p.shape.k = 5; }, Error::shape);
    reject([](Plan&, auto& v) { get(v, Id::router).axes.x = 4; }, Error::shape);
    reject([](Plan&, auto& v) { get(v, Id::up).id = Id::gate; }, Error::role);
    reject([](Plan&, auto& v) { get(v, Id::down).codec = Codec::q4_k; }, Error::codec);
    reject([](Plan&, auto& v) { get(v, Id::x).pitch = UINT64_MAX; }, Error::bounds);
    reject([](Plan&, auto& v) { get(v, Id::s).bytes.size--; }, Error::bounds);
    reject([](Plan&, auto& v) { get(v, Id::s).bytes.offset = UINT64_MAX - 3; }, Error::bounds);
    reject([](Plan&, auto& v) { get(v, Id::s).bytes = get(v, Id::x).bytes; }, Error::alias);
    reject([](Plan&, auto& v) { get(v, Id::up).access = Access::write; }, Error::access);
    reject([](Plan&, auto& v) { get(v, Id::up).domain = Domain::device_private; }, Error::domain);
    reject([](Plan&, auto& v) { get(v, Id::up).bytes.generation++; }, Error::stale);
    reject([](Plan& p, auto&) { p.budget = 0; }, Error::budget);
    reject([](Plan& p, auto& v) { p.budget = footprint(v); }, Error::budget);
    // 65 valid rows, but a 128-row writer would overwrite the next logical slice.
    auto padded = tensors(65, false, 64);
    auto bound = open_fixture(padded.sources(), budget);
    auto plan = recipe(padded.shape, padded.rows, footprint(bound.views) + 65 * 1024 + 3 * 64);
    Fake a{bound.memory, false, {1, Sync::coherent}}, b{bound.memory, true, {64, Sync::explicit_sync}};
    CHECK(admit(plan, bound, {a, b}) == Error::ok);
    --plan.budget;
    CHECK(admit(plan, bound, {a, b}) == Error::budget);
    ++plan.budget;
    get(bound.views, Id::s).bytes.offset = get(bound.views, Id::x).bytes.offset + 65 * 1024;
    CHECK(admit(plan, bound, {a, b}) == Error::alias && !a.borrows && !b.borrows);
    // Matching root number, epoch and bytes under a second owner are not a loan.
    Fake copy{open_fixture(r.data.sources(), budget).memory, true, {4, Sync::explicit_sync}};
    CHECK(admit(r.plan, r.bound, {r.gpu, copy}) == Error::binding && !copy.borrows);
    Rig unsupported;
    unsupported.other.profile.bucket = 64;
    CHECK(unsupported.run().error == Error::rows && !unsupported.gpu.borrows);
    Rig solo;
    CHECK(solo.run(true).error == Error::ok && solo.gpu.shared == 1 && !solo.other.borrows);
    solo.check_result();
}

static void check_fences() {
    Rig r;
    auto& p = r.plan;
    auto& views = r.bound.views;
    auto& raw = r.other;
    auto& gpu = r.gpu;
    CHECK(admit(p, r.bound, {gpu, raw}) == Error::ok);
    CHECK(raw.probe(p, p.steps[1], views).error == Error::unsupported);
    CHECK(raw.probe(p, p.steps[0], views).sync == Sync::explicit_sync);
    CHECK(gpu.probe(p, p.steps[1], views).sync == Sync::coherent);
    auto a = raw.borrow(p, p.steps[0], views);
    auto b = gpu.borrow(p, p.steps[1], views);
    auto c = gpu.borrow(p, p.steps[2], views);
    const auto key = r.request.key;
    auto s = raw.submit(a.lease, key, {}).ticket;
    auto rg = gpu.submit(b.lease, key, {}).ticket;
    CHECK(raw.submit(a.lease, key, {}).error == Error::closed);
    auto range = get(views, Id::s).bytes;
    CHECK(raw.release(a.lease) == Error::busy);
    CHECK(raw.acquire(s, range, Reader::join).error == Error::busy);
    CHECK(gpu.acquire(rg, get(views, Id::g).bytes, Reader::join).error == Error::busy);
    CHECK(gpu.complete(rg) == Error::ok && raw.complete(s) == Error::ok);
    CHECK(gpu.submit(c.lease, key, {}).error == Error::invisible);
    std::array receipts{gpu.acquire(rg, get(views, Id::r).bytes, Reader::join),
                        gpu.acquire(rg, get(views, Id::g).bytes, Reader::join),
                        raw.acquire(s, range, Reader::host)};
    CHECK(gpu.submit(c.lease, key, receipts).error == Error::invisible);
    auto half = range;
    half.size = 64;
    receipts[2] = raw.acquire(s, half, Reader::join);
    CHECK(!gpu.sync_bytes && raw.sync_bytes == range.size + 64);
    CHECK(receipts[2].error == Error::ok && gpu.submit(c.lease, key, receipts).error == Error::invisible);
    half.offset += range.size;
    CHECK(raw.acquire(s, half, Reader::join).error == Error::bounds);
    receipts[2] = raw.acquire(s, range, Reader::join);
    auto stale = s;
    ++stale.key.generation;
    CHECK(raw.complete(stale) == Error::stale);
    auto next = key;
    ++next.attempt;
    CHECK(gpu.submit(c.lease, next, receipts).error == Error::invisible);
    auto extra = raw.borrow(p, p.steps[0], views);
    CHECK(raw.submit(extra.lease, key, {}).error == Error::closed);
    CHECK(raw.submit(extra.lease, next, {}).error == Error::busy);
    CHECK(raw.release(extra.lease) == Error::ok);
    auto join = gpu.submit(c.lease, key, receipts);
    CHECK(join.error == Error::ok && gpu.complete(join.ticket) == Error::ok);
    CHECK(gpu.release(c.lease) == Error::ok && gpu.release(b.lease) == Error::ok);
    CHECK(raw.release(a.lease) == Error::ok);
    auto fresh = raw.borrow(p, p.steps[0], views);
    auto current = raw.submit(fresh.lease, next, {}).ticket;
    CHECK(raw.complete(s) == Error::stale && raw.release(fresh.lease) == Error::busy);
    CHECK(raw.complete(current) == Error::ok && raw.release(fresh.lease) == Error::ok);
    auto expired = raw.borrow(p, p.steps[0], views);
    auto& arena = dynamic_cast<Arena&>(*r.bound.memory);
    ++next.generation;
    auto old = raw.submit(expired.lease, next, {});
    CHECK(old.error == Error::ok);
    ++arena.generation;
    CHECK(raw.complete(old.ticket) == Error::failed);
    CHECK(raw.acquire(old.ticket, range, Reader::join).error == Error::stale);
    CHECK(raw.borrow(p, p.steps[0], views).error == Error::stale);
    CHECK(raw.release(expired.lease) == Error::ok);
}

static void completion() {
    for (bool reverse : {false, true}) {
        Rig r;
        r.reverse = reverse;
        std::vector<Op> order;
        r.gpu.on_finish = r.other.on_finish = [&](Op op) {
            CHECK(r.gpu.live() == 2 && r.other.live() == 1);
            order.push_back(op);
        };
        CHECK(r.run().error == Error::ok);
        r.check_result();
        CHECK(order.size() == 3 && order.back() == Op::combine);
        CHECK(order.front() == (reverse ? Op::routed_and_gate : Op::shared_raw));
        CHECK(!r.request.decide(Decision::cancelled));
        CHECK(r.gpu.live() == 0 && r.other.live() == 0);
    }
    for (auto error : {Error::binding, Error::declined, Error::failed}) {
        Rig r;
        r.gpu.fault = error;
        CHECK(r.run().error == error && !r.output.y);
        CHECK(!r.gpu.live() && !r.other.live());
        CHECK(r.other.submits == (error == Error::binding ? 0 : 1));
        CHECK(!r.gpu.joins && r.other.finishes == r.other.submits);
    }
    for (auto when : {CancelAt::before, CancelAt::submitted, CancelAt::joined}) {
        Rig r;
        r.cancel(when);
        CHECK(r.run().error == Error::cancelled && !r.output.y);
        CHECK(!r.gpu.live() && !r.other.live());
        CHECK(r.other.submits == (when == CancelAt::before ? 0 : 1));
        CHECK(r.gpu.joins == (when == CancelAt::joined ? 1 : 0));
    }
    check_fences();
}

static void modes() {
    // Only H1 has a runner. Mutable groups and draft agreement are toy controls,
    // not permissions to export state, schedule tasks or perform real verification.
    struct State {
        Count session, lane, branch, group, generation;
        bool operator==(const State&) const = default;
    };
    std::map<Bytes, State> groups;
    auto bind = [&](Bytes root, State who) {
        auto [it, inserted] = groups.emplace(root, who);
        return inserted || it->second == who ? Error::ok : Error::access;
    };
    const State owner{1, 2, 3, 4, 5};
    CHECK(bind(7, owner) == Error::ok && bind(8, {2, 2, 3, 4, 5}) == Error::ok);
    for (auto field : {&State::session, &State::lane, &State::branch, &State::group, &State::generation}) {
        auto foreign = owner;
        ++(foreign.*field);
        CHECK(bind(7, foreign) == Error::access && bind(7, owner) == Error::ok);
    }
    enum class Mode { h1, tasks, speculation };
    Rig r;
    auto run = [&](Mode mode) { return mode == Mode::h1 ? r.run().error : Error::unsupported; };
    CHECK(run(Mode::tasks) == Error::unsupported && run(Mode::speculation) == Error::unsupported);
    CHECK(!r.gpu.borrows && !r.other.borrows && run(Mode::h1) == Error::ok);
    float history_value = 1 + r.output.y->front();
    put(bytes(r.bound, Id::y), 0, 0);
    CHECK(1 + r.output.y->front() == history_value && history_value != 1);
    for (bool cancel : {false, true}) {
        Invocation tx{{1, 2, 1, 7}};
        Count history = 4;
        auto commit = [&](Count draft, Count target) {
            if (draft == target && tx.decide(Decision::published)) history = draft;
        };
        commit(5, 4);
        CHECK(history == 4 && tx.decision == Decision::open);
        if (cancel) CHECK(tx.decide(Decision::cancelled));
        commit(5, 5);
        commit(6, 6);
        CHECK(history == (cancel ? 4u : 5u));
    }
}

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    std::string_view name(argv[1]);
    if (name == "contract") contract();
    else if (name == "fusion") fusion();
    else if (name == "completion") completion();
    else if (name == "modes") modes();
    else return 2;
    std::cout << "h1/v1 host-conformance: " << name << " OK\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

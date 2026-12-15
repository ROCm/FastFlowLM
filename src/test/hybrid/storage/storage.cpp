/// \file storage.cpp
/// \brief Descriptor-only admission, sparse file coordinates and two independent host readers.
#include "storage.hpp"
#include "../fixtures/script.hpp"

#include <iostream>
#include <string_view>

using namespace flm::hybrid::v1;
using namespace flm::hybrid::storage;

static void roles() {
    auto m = qwen4();
    Request r;
    r.intent = Intent::inspect;
    auto all = plan(m, r);
    CHECK(all.error == Error::ok && all.roles.size() == 24 && !all.committed);
    CHECK(all.roles[2].tensor.encoding == Encoding::iq4_xs);
    CHECK(all.roles[10].tensor.encoding == Encoding::q4_k);
    CHECK(all.roles[20].tensor.encoding == Encoding::q6_k);
    CHECK(all.full_payload == 34'579'694'080ULL);
    CHECK(all.full_payload > (Bytes{32} << 30) && all.full_payload > (Bytes{16} << 30));
    CHECK(open_weights(m, r, UINT64_MAX, {}).error == Error::unsupported);
    r.intent = Intent::replay;
    for (Count layer : {0u, 32u}) {
        r.layer = layer;
        auto no = plan(m, r);
        CHECK(no.error == Error::codec && no.roles.size() == 8);
        CHECK(no.roles[2].error == Error::codec && no.roles[5].error == Error::ok);
    }
    r.layer = 8;
    auto yes = plan(m, r);
    CHECK(yes.error == Error::ok && yes.roles.size() == 8 && yes.payload == 491'986'944);
    CHECK(yes.roles[2].pitch == 1152 && yes.roles[4].pitch == 352);
    CHECK(yes.roles[5].size + yes.roles[6].size + yes.roles[7].size == 3'342'336);
    for (const auto& role : yes.roles) {
        CHECK(role.destination.root == 1 && role.destination.generation == 1);
        CHECK(role.destination.size == role.size && role.conversion == Conversion::none);
    }
    auto reject = [&](auto change, Error e) {
        auto copy = m;
        change(copy);
        CHECK(plan(copy, r).error == e);
    };
    reject([](auto& a) { std::swap(a.tensors[10].name, a.tensors[11].name); }, Error::role);
    reject([](auto& a) { a.tensors.pop_back(); }, Error::role);
    reject([](auto& a) { a.tensors.push_back(a.tensors[0]); }, Error::role);
    reject([](auto& a) { a.revision[0] = 'x'; }, Error::binding);
    reject([](auto& a) { a.prefix_sha256.clear(); }, Error::binding);
    reject([](auto& a) { ++a.split_count; }, Error::binding);
    reject([](auto& a) { ++a.tensors[10].shard; }, Error::binding);
    reject([](auto& a) { a.head = a.embedding; }, Error::alias);
    reject([](auto& a) { a.engram_prefix_sha256 = "other"; }, Error::binding);
    reject([](auto& a) { a.tokenizer_revision = "other"; }, Error::binding);
    reject([](auto& a) { a.tensors[10].encoding = Encoding::q5_k; }, Error::codec);
    r.mtp = true;
    CHECK(plan(m, r).error == Error::unsupported);
    r = {};
    r.intent = Intent::full_target;
    CHECK(plan(m, r).error == Error::binding); // no table or tokenizer supplied
    m.engram_prefix_sha256 = "e8ae426228f846d913f42fc8bd0f656d65d37158cf852162cb02f8ae5c4aa9c9";
    m.tokenizer_revision = m.revision;
    CHECK(plan(m, r).error == Error::unsupported);
    r = {};
    r.fallback.codecs = {Codec::f32, Codec::q4_k, Codec::q5_k};
    CHECK(plan(m, r).error == Error::codec);
    r = {};
    r.domain = Domain::host;
    r.shared.needs_bo = true;
    CHECK(plan(m, r).error == Error::domain);
    r.shared.needs_bo = false;
    CHECK(plan(m, r).error == Error::ok);
}

static void bytes() {
    auto m = qwen4();
    auto reject = [&](auto change, Error e) {
        auto copy = m;
        change(copy.tensors[10]);
        CHECK(plan(copy, {}).error == e);
    };
    reject([](auto& t) { --t.axes.x; }, Error::codec);
    reject([](auto& t) { --t.rank; }, Error::shape);
    reject([](auto& t) { t.axes.y = t.axes.z = UINT32_MAX; }, Error::bounds);
    reject([](auto& t) { t.relative = UINT64_MAX - 31; }, Error::bounds);
    reject([](auto& t) { ++t.relative; }, Error::bounds);
    reject([](auto& t) { t.relative = 147'526'144; }, Error::binding);
    reject([&](auto& t) { t.relative = m.tensors[11].relative; }, Error::alias);
    Request bad;
    bad.conversion = Conversion::bf16_scale;
    CHECK(plan(m, bad).error == Error::numeric);
    bad = {};
    bad.scale = 0.5f;
    CHECK(plan(m, bad).error == Error::numeric);
    bad = {};
    bad.numeric = "bf16";
    CHECK(plan(m, bad).error == Error::numeric);
    auto truncated = m;
    --truncated.file_size;
    CHECK(plan(truncated, {}).error == Error::bounds);

    // Sparse file stand-in: the wrapped coordinate is aligned, in bounds and has different bytes.
    int reads = 0;
    auto sparse = [&](Bytes at, std::span<std::byte> dst) {
        ++reads;
        CHECK(dst.size() == 1152);
        CHECK(at == 11'006'560 + 4'442'493'440ULL || at == 11'006'560 + 147'526'144);
        std::ranges::fill(dst, at > UINT32_MAX ? std::byte{0xa5} : std::byte{0x5a});
        return true;
    };
    CHECK(open_weights(m, {}, 4096, sparse).error == Error::budget);
    CHECK(open_weights(m, bad, UINT64_MAX, sparse).error == Error::numeric);
    CHECK(open_weights(m, {}, 4096, sparse, Row{Id::gate, 512 * 256}).error == Error::bounds);
    CHECK(!reads);
    auto bound = open_weights(m, {}, 4096, sparse, Row{Id::gate, 0});
    CHECK(bound.error == Error::ok && reads == 1 && bound.views.size() == 1);
    auto bo = std::dynamic_pointer_cast<MockBo>(bound.memory);
    auto gate = fixture::get(bound.views, Id::gate);
    auto loan = bo->borrow(gate, gate.bytes, Binding::registered);
    CHECK(loan.error == Error::ok && bo->read(loan.lease).front() == std::byte{0xa5});
    CHECK(bo->drain(loan.lease) == Error::ok && bo->release(loan.lease) == Error::ok);
    auto failed = open_weights(tiny(), {}, fixture::budget, [](Bytes, auto) { return false; });
    CHECK(failed.error == Error::failed && !failed.memory && failed.views.empty());
}

static void lease() {
    fixture::conformance(open_region, fixture::fake_gpu, fixture::fake_shared, fixture::scripted);
    auto data = fixture::tensors(2);
    auto src = data.sources();
    auto bound = open_region(src, fixture::budget);
    auto owner = std::dynamic_pointer_cast<MockBo>(bound.memory);
    CHECK(owner && bound.error == Error::ok);
    auto before = owner->stats();
    CHECK(before.owned && before.committed == before.owned + before.padding + before.private_bytes);
    CHECK(before.mapped == 0 && before.touched == fixture::footprint(data.views));
    CHECK(before.padding && before.private_bytes && !before.registered && !before.temporary_peak);
    auto duplicate = open_region(src, fixture::budget);
    CHECK(audit(bound, bound, {}) == Error::ok);
    CHECK(audit(bound, duplicate, {}) == Error::alias); // identical content, even identical local IDs
    CHECK(audit(bound, bound, data.payloads[1]) == Error::alias);
    auto broken = src;
    broken[2].view.bytes = broken[1].view.bytes;
    CHECK(open_region(broken, fixture::budget).error == Error::alias);
    broken = src;
    broken[1].payload = {};
    CHECK(open_region(broken, fixture::budget).error == Error::bounds);
    CHECK(open_region(src, before.committed - 1).error == Error::budget);

    Charge charge{64, 128, 32}; // lease, private scratch, activation cache per request
    const Bytes peak = before.committed + 2 * (64 + 128 + 32);
    for (Bytes limit : {peak - 1, peak}) {
        auto b = open_region(src, limit);
        auto bo = std::dynamic_pointer_cast<MockBo>(b.memory);
        auto v = fixture::get(b.views, Id::shared_down);
        auto range = v.bytes;
        range.offset += v.pitch;
        range.size = v.pitch;
        auto wrong = range;
        ++wrong.generation;
        CHECK(bo->borrow(v, wrong, Binding::host).error == Error::stale);
        wrong = range;
        wrong.size = v.bytes.size;
        CHECK(bo->borrow(v, wrong, Binding::host).error == Error::bounds);
        auto fake = v;
        fake.id = Id::shared_up;
        CHECK(bo->borrow(fake, range, Binding::host).error == Error::role);
        auto a = bo->borrow(v, range, Binding::registered, charge);
        CHECK(a.error == Error::ok && a.extra == 224 && bo->read(a.lease)[2] == std::byte{0xff});
        CHECK(bo->borrow(v, range, Binding::fail_registration, charge).error ==
              (limit == peak ? Error::binding : Error::budget));
        auto live = bo->stats();
        CHECK(live.active == 1 && live.registered == before.owned + before.padding && live.temporary == 224);
        auto c = bo->borrow(v, range, Binding::registered, charge);
        if (limit == peak) {
            CHECK(c.error == Error::ok && c.lease != a.lease);
            CHECK(bo->read(c.lease).data() == bo->read(a.lease).data());
            CHECK(bo->stats().registered == live.registered && bo->stats().temporary_peak == 448);
            CHECK(bo->drain(c.lease) == Error::ok && bo->release(c.lease) == Error::ok);
        } else CHECK(c.error == Error::budget);
        std::weak_ptr<Memory> root = b.memory;
        b = {};
        Invocation call{{1, 1, 1, v.bytes.generation}};
        CHECK(call.decide(Decision::cancelled));
        CHECK(bo->release(a.lease) == Error::busy && !root.expired());
        CHECK(bo->stats().registered == live.registered && bo->read(a.lease)[2] == std::byte{0xff});
        CHECK(bo->drain(a.lease) == Error::ok && bo->release(a.lease) == Error::ok);
        CHECK(bo->release(a.lease) == Error::stale && bo->read(a.lease).empty());
        CHECK(!bo->stats().active && !bo->stats().registered && !bo->stats().temporary);
        bo.reset();
        CHECK(root.expired());
    }
    for (auto& s : src) s.view.domain = Domain::host;
    bound = open_region(src, fixture::budget);
    owner = std::dynamic_pointer_cast<MockBo>(bound.memory);
    auto gate = fixture::get(bound.views, Id::gate);
    CHECK(owner->borrow(gate, gate.bytes, Binding::registered).error == Error::domain);
    auto host = owner->borrow(gate, gate.bytes, Binding::host);
    CHECK(host.error == Error::ok && !owner->stats().registered);
    CHECK(owner->drain(host.lease) == Error::ok && owner->release(host.lease) == Error::ok);
}

int main(int argc, char** argv) try {
    CHECK(argc == 2);
    std::string_view name = argv[1];
    if (name == "roles") roles();
    else if (name == "bytes") bytes();
    else if (name == "lease") lease();
    else CHECK(false);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

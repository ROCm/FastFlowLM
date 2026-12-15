/// \file device.cpp
/// \brief Opt-in device checks. Missing hardware or registration is a failure, never a fake pass.
#include "layer.hpp"
#include <chrono>
#include <iostream>
#include <limits>
#include <string_view>

using namespace fixture;
namespace gpu = flm::hybrid::v1::hip_moe;

namespace {
Bytes hash(Data data) {
    Bytes h = 14695981039346656037ull;
    for (auto b : data) h = (h ^ unsigned(b)) * 1099511628211ull;
    return h;
}

// Separate immutable weights from request-local bytes, then run all three GPU steps.
void two_roots() {
    struct Split final : Memory {
        mutable std::array<Buffer, 2> roots;
        Mapping lookup(Bytes id) const override { return {7, Domain::shareable, roots.at(id - 1)}; }
    };
    auto data = tensors(2);
    auto owner = std::make_shared<Split>();
    Opened b{Error::ok, owner, data.views};
    for (size_t i = 0; i < b.views.size(); ++i) {
        auto& v = b.views[i];
        v.bytes.root = v.access == Access::read && v.id != Id::x ? 1 : 2;
        auto& root = owner->roots.at(v.bytes.root - 1);
        v.bytes.offset = root.size() + 64;
        root.resize(v.bytes.offset + v.bytes.size);
        std::ranges::copy(data.payloads.at(i), root.data() + v.bytes.offset);
    }
    gpu::Trace trace;
    auto a = gpu::observed(owner, trace);
    Invocation call{{4, 1, 1, 7}};
    auto out = scripted(recipe(data.shape, data.rows, budget), b, {*a, *a}, call);
    CHECK(out.error == Error::ok && call.decision == Decision::published);
    compare(data, out, false);
    auto& first = trace.stage(Op::shared_raw);
    CHECK(first.registrations == 2 && first.unregistrations == 2);
    CHECK(trace.peak_registered == owner->roots[0].size() + owner->roots[1].size());
    CHECK(!trace.live_registered && !trace.live_scratch && !trace.quarantined);
    std::cout << "two roots registered=" << trace.peak_registered << " released=2\n";
}

void shared_read() {
    two_roots();
    Rig r;
    auto& b = r.bound;
    auto& p = r.plan;
    auto& step = p.steps[0];
    gpu::Trace proof;
    auto a = gpu::observed(b.memory, proof);
    MakeGpu& factory = make_gpu;
    auto copy = open_fixture(r.data.sources(), budget);
    auto duplicate = factory(copy.memory);
    CHECK(admit(p, b, {*a, *duplicate}) == Error::binding);
    auto& misaligned = get(b.views, Id::shared_gate).bytes.offset;
    ++misaligned;
    CHECK(a->borrow(p, step, b.views).error == Error::bounds && !proof.live_registered);
    --misaligned;
    auto raw = a->borrow(p, step, b.views);
    CHECK(raw.error == Error::ok && !raw.extra);
    const std::array weights{Id::shared_gate, Id::shared_up, Id::shared_down};
    for (auto id : weights) {
        auto& w = proof.binding(id);
        auto& src = get(b.views, id);
        CHECK(w.bytes == src.bytes && w.host == bytes(b, id).data() && w.device);
        CHECK(w.host != bytes(copy, id).data() && hash(bytes(copy, id)) == hash(bytes(b, id)));
        std::cout << "mapped root=" << w.bytes.root << " epoch=" << w.bytes.generation
                  << " offset=" << w.bytes.offset << " length=" << w.bytes.size
                  << " fnv64=" << hash(bytes(b, id)) << '\n';
    }
    auto key = r.request.key;
    auto read_raw = [&](Provider& provider, Bytes lease) {
        auto job = provider.submit(lease, key, {});
        CHECK(job.error == Error::ok && provider.release(lease) == Error::busy);
        CHECK(provider.complete(job.ticket) == Error::ok);
        Snapshot s;
        CHECK(snapshot(provider, job.ticket, b, Id::s, s) == Error::ok);
        CHECK(provider.release(lease) == Error::ok);
        return s;
    };
    // Keep only owner coordinates after unregistration, never the expired mapping witness.
    auto actual = read_raw(*a, raw.lease);
    CHECK(!proof.live_registered && !proof.live_scratch);
    CHECK(bytes(b, Id::s).back() == std::byte{0xff});
    // Distinct invocation and writer lease, exactly the same immutable spans.
    ++key.invocation;
    auto peer = r.other.borrow(p, step, b.views);
    CHECK(peer.error == Error::ok);
    const auto& same = r.other.jobs.at(peer.lease).bound;
    for (auto id : weights) {
        CHECK(get(same.views, id).bytes == get(b.views, id).bytes);
        CHECK(bytes(same, id).data() == bytes(b, id).data());
    }
    auto expected = read_raw(r.other, peer.lease);
    for (Count i = 0; i < actual->size(); ++i) near((*actual)[i], (*expected)[i], i / width, i % width);
    CHECK(dynamic_cast<Arena&>(*b.memory).intact(r.data));
    // Run every projection as the sole GPU provider too, including dense and 512 rows.
    ExecuteH1* solo = [](const Plan& plan, const Opened& o, Providers p, Invocation& call) {
        return scripted(plan, o, {p.gpu, p.gpu}, call);
    };
    conformance(open_fixture, factory, fake_shared, *solo);
}

// Write only into the final owner. Activate the very last channel, block,
// subscale and high bit, plus a router cutoff that would change under BF16.
Opened target() {
    auto owner = std::make_shared<Arena>();
    Opened b{Error::ok, owner, layer::views()};
    const auto end = b.views.back().bytes;
    owner->data.resize(end.offset + end.size + 64, std::byte{0xcd});
    for (const auto& v : b.views) {
        auto dst = bytes(b, v.id);
        std::ranges::fill(dst, v.access == Access::read && v.id != Id::x ? std::byte{} : std::byte{0xff});
    }
    auto x = bytes(b, Id::x);
    for (Count t = 0; t < layer::plan().rows.valid; ++t) {
        auto row = x.subspan(t * 8192, 8192);
        std::ranges::fill(row, std::byte{});
        put(row, 0, t == 0 ? 0.f : 1.f);
        put(row, 4, t == 0 ? 0.f : t % 2 ? 100.f : -100.f);
        put(row, 8, t == 4 ? 1.f : 0.f);
        put(row, 8188, t % 2 ? -.5f : 1.f);
    }
    put(bytes(b, Id::scalar), 4, 1);
    for (auto id : {Id::shared_gate, Id::shared_up, Id::shared_down}) {
        auto w = bytes(b, id).last(34);
        w[0] = id == Id::shared_gate ? std::byte{1} : std::byte{};
        w[1] = std::byte{0x3c};
        w[33] = id == Id::shared_gate ? std::byte{0xfe} : id == Id::shared_up ? std::byte{3} : std::byte{0xff};
    }
    for (Count e = 0; e < layer::e; ++e) {
        auto r = bytes(b, Id::router).subspan(e * 8192, 8192);
        put(r, 0, e < 7 ? 2.f : e == 7 ? 1.f : e == 8 ? 1.f + 1.f / 1024 : 0.f);
        if (e == 255) put(r, 8, 10.f);
        for (auto id : {Id::gate, Id::up, Id::down}) {
            const bool down = id == Id::down;
            auto plane = bytes(b, id).size() / layer::e;
            auto w = bytes(b, id).subspan(e * plane, plane).last(down ? 176 : 144);
            w[1] = std::byte{0x20}; // d = 1/128
            w[3] = std::byte{0x1c}; // dmin = 1/256
            w[7] = std::byte{0x80};
            w[11] = std::byte{0xc0};
            w[15] = std::byte{0x43};
            if (down) w[47] = std::byte{0x80};
            const Count low = down ? e % 13 : id == Id::gate ? 5 : 1 + e % 8;
            w.back() = static_cast<std::byte>(low << 4);
        }
    }
    return b;
}

void routes() {
    auto p = layer::plan();
    auto b = target();
    gpu::Trace trace;
    std::vector<gpu::Pick> picks(p.rows.valid * layer::k);
    trace.picks = picks;
    auto a = gpu::observed(b.memory, trace);
    auto& planes = get(b.views, Id::down).axes.z;
    --planes;
    CHECK(admit(p, b, {*a, *a}) == Error::shape && !trace.live_registered);
    ++planes;
    Invocation request{{3, 1, 1, 7}};
    auto out = exercise(p, b, {*a, *a}, request, true);
    CHECK(out.error == Error::ok && out.r && out.g && out.s && out.y);
    // Algebraic double oracle, independent of the packed reader, selection and reduction.
    auto silu = [](double z) { return z / (1 + std::exp(-z)); };
    for (Count t = 0; t < p.rows.valid; ++t) {
        const double x = t % 2 ? -.5 : 1.;
        const double s = silu(-2 * x * (1 + 1. / 1024)) * (3 * x) * -1;
        const double g = t == 0 ? .5 : t % 2 ? 1 : 0;
        near(out.g->at(t), g, t, 0);
        auto score = [&](Count j) {
            if (t == 0) return 0.;
            if (t == 4) return j == 0 ? 10. : 2.;
            return j == 7 ? 1. + 1. / 1024 : 2.;
        };
        double sum = 0, r = 0, mass = 0;
        for (Count j = 0; j < 8; ++j) sum += std::exp(score(j));
        for (Count j = 0; j < 8; ++j) {
            const Count e = t == 4 ? (j == 0 ? 255 : j - 1) : (t && j == 7 ? 8 : j);
            const auto [id, w] = picks[t * 8 + j];
            if (id != e) throw std::runtime_error("row " + std::to_string(t) + " slot " + std::to_string(j) +
                " expected expert " + std::to_string(e) + " got " + std::to_string(id));
            const double coefficient = std::exp(score(j)) / sum;
            near(w, coefficient, t, e);
            mass += w;
            auto value = [](Count q) { return (35. * q - 26.) / 128; };
            r += coefficient * silu(x * value(5)) * (x * value(1 + e % 8)) * value(16 + e % 13);
        }
        near(float(mass), 1, t, 0);
        for (Count j = 0; j < layer::d; ++j) {
            const auto i = t * layer::d + j;
            const bool last = j + 1 == layer::d;
            near(out.s->at(i), last ? s : 0, t, j);
            near(out.r->at(i), last ? r : 0, t, j);
            near(out.y->at(i), last ? r + g * s : 0, t, j);
        }
    }
    for (auto id : {Id::s, Id::r, Id::g, Id::y}) {
        auto tail = bytes(b, id).subspan(p.rows.valid * get(b.views, id).pitch);
        CHECK(std::ranges::all_of(tail, [](auto x) { return x == std::byte{0xff}; }));
    }
    CHECK(!trace.live_scratch && !trace.live_registered);
    std::cout << "target synthetic: exact F32 eighth=" << picks[15].id << " peak_registered="
              << trace.peak_registered << " peak_scratch=" << trace.peak_scratch << '\n';
}

void control() {
    Rig r;
    r.plan.tap = Tap::branches;
    auto& b = r.bound;
    auto& p = r.plan;
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    std::vector<gpu::Pick> picks(4);
    auto cold = Clock::now();
    gpu::Trace trace;
    auto a = gpu::observed(b.memory, trace);
    std::cout << "gfx1151 h1-f32-v1 blocking provider_setup_ms=" << ms(cold) << '\n';
    std::array<Bytes, size_t(Id::y) + 1> hashes{};
    for (const auto& v : b.views) if (v.access == Access::read) {
        hashes[size_t(v.id)] = hash(bytes(b, v.id));
        std::cout << "immutable role=" << int(v.id) << " fnv64=" << hashes[size_t(v.id)] << '\n';
    }
    Bytes attempt = 0;
    for (int pair = 0; pair < 5; ++pair) {
        Snapshot first;
        for (int arm : {0, 1}) {
            const bool solo = arm == pair % 2;
            trace = {};
            std::ranges::fill(picks, gpu::Pick{UINT32_MAX, std::numeric_limits<float>::quiet_NaN()});
            trace.picks = picks;
            Invocation call{{1, ++attempt, 1, 7}};
            auto start = Clock::now();
            auto out = exercise(p, b, {*a, solo ? *a : r.other}, call, pair % 2 != 0);
            const double elapsed = ms(start);
            CHECK(out.error == Error::ok && call.decision == Decision::published);
            compare(r.data, out, true);
            if (first) {
                for (Count i = 0; i < first->size(); ++i)
                    near(out.y->at(i), first->at(i), i / width, i % width);
            }
            first = out.y;
            std::vector<float> w;
            for (size_t j = 0; j < picks.size(); ++j) {
                CHECK(picks[j].id == expected_ids.at(j));
                w.push_back(picks[j].weight);
            }
            compare_weights(w);
            CHECK(dynamic_cast<Arena&>(*b.memory).intact(r.data));
            for (const auto& v : b.views) if (v.access == Access::read)
                CHECK(hash(bytes(b, v.id)) == hashes[size_t(v.id)]);
            // One 4-byte status per GPU op; route has T*K*F hidden values,
            // T*E logits and T*K picks. Only the solo arm needs shared scratch.
            const Bytes route = 4 + 2 * (2 * width * 4 + 4 * 4 + 2 * sizeof(gpu::Pick));
            CHECK(trace.peak_scratch == route + 4 + (solo ? 4 + 2 * width * 4 : 0));
            CHECK(!trace.live_registered && !trace.live_scratch && !trace.quarantined);
            CHECK(trace.peak_registered == b.memory->lookup(1).data.size());
            const char* phase = pair == 0 ? "first" : pair == 1 ? "warmup" : "repeat";
            std::cout << (solo ? "gpu-only" : "gpu+fixture") << " phase=" << phase << " pair=" << pair
                      << " wall_ms=" << elapsed << " y0=" << out.y->front() << " y1=" << out.y->at(1)
                      << " scratch=" << trace.peak_scratch << " registered=" << trace.peak_registered
                      << " binding=mapped adapter_weight_copy=0 adapter_activation_staging=0\n";
            for (const auto& op : p.steps) {
                auto& s = trace.stage(op.op);
                if (!solo && op.op == Op::shared_raw) { CHECK(!s.calls); continue; }
                const unsigned kernels = op.op == Op::shared_raw ? 2 : op.op == Op::routed_and_gate ? 4 : 1;
                CHECK(s.calls == 1 && s.waits == 1 && s.kernels == kernels && s.frees == 1);
                CHECK(s.sync_copies == (op.op == Op::routed_and_gate ? 2u : 1u) && s.status_bytes == 4);
                CHECK(s.diagnostic_bytes == (op.op == Op::routed_and_gate ? picks.size() * sizeof(gpu::Pick) : 0));
                std::cout << "  op=" << int(op.op) << " kernels=" << s.kernels << " register_ms=" << s.register_ms
                          << " alloc_ms=" << s.alloc_ms << " execute_ms=" << s.execute_ms << " explicit_waits=" << s.waits
                          << " wait_ms=" << s.wait_ms << " sync_copies=" << s.sync_copies
                          << " status_bytes=" << s.status_bytes << " diagnostic_bytes=" << s.diagnostic_bytes
                          << " registrations=" << s.registrations << " unregistrations=" << s.unregistrations
                          << " implicit_sync_hipFree=" << s.frees << " teardown_ms=" << s.teardown_ms << '\n';
            }
        }
    }
    // Cancel while a submitted ticket is outstanding. The provider must still
    // drain, discard the unpublished snapshots, and unregister its last root.
    r.request.key.invocation = ++attempt;
    r.other.on_finish = [&](Op) { CHECK(r.request.decide(Decision::cancelled)); };
    auto out = scripted(p, b, {*a, r.other}, r.request);
    CHECK(out.error == Error::cancelled && !out.y && !out.r && !trace.live_registered && !trace.live_scratch);
    put(bytes(b, Id::x), 0, std::numeric_limits<float>::infinity());
    Invocation bad{{2, 1, 1, 7}};
    CHECK(scripted(p, b, {*a, *a}, bad).error == Error::failed && bad.decision == Decision::discarded);
    CHECK(!trace.live_registered && !trace.live_scratch);
    conformance(open_fixture, make_gpu, fake_shared, scripted);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    if (name == "shared_read") shared_read();
    else if (name == "routes") routes();
    else if (name == "control") control();
    else return 2;
    std::cout << "gfx1151 " << name << " OK\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

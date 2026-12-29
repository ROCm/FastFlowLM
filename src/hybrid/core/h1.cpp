/// \file h1.cpp
/// \brief Admission for exactly two templates. Reject other lowerings rather than guessing equivalence.
#include "h1.hpp"

#include <algorithm>
#include <limits>

namespace flm::hybrid::v1 {
Plan recipe(Shape shape, Rows rows, Bytes budget) {
    using enum Id;
    Plan p{shape, rows, budget, {}};
    const bool moe = shape.experts != 0;
    p.steps.push_back({Op::shared_raw, {x, shared_gate, shared_up, shared_down}, {moe ? s : y}});
    if (moe) {
        p.steps.push_back({Op::routed_and_gate, {x, router, scalar, gate, up, down}, {r, g}});
        p.steps.push_back({Op::combine, {r, g, s}, {y}});
    }
    return p;
}

namespace {
struct Spec { Id id; Axes axes; Codec codec; Access access; };

std::vector<Spec> schema(const Plan& p) {
    const auto [d, f, e, k] = p.shape;
    const Count t = p.rows.valid;
    using enum Id;
    std::vector<Spec> specs{
        {x, {d, t}, Codec::f32, Access::read},
        {shared_gate, {d, f}, Codec::q8_0, Access::read},
        {shared_up, {d, f}, Codec::q8_0, Access::read},
        {shared_down, {f, d}, Codec::q8_0, Access::read},
        {y, {d, t}, Codec::f32, Access::write},
    };
    if (e) {
        specs.insert(specs.end(), {
            {router, {d, e}, Codec::f32, Access::read},
            {scalar, {d, 1}, Codec::f32, Access::read},
            {gate, {d, f, e}, Codec::q4_k, Access::read},
            {up, {d, f, e}, Codec::q4_k, Access::read},
            {down, {f, d, e}, Codec::q5_k, Access::read},
            {r, {d, t}, Codec::f32, Access::read_write},
            {g, {1, t}, Codec::f32, Access::read_write},
            {s, {d, t}, Codec::f32, Access::read_write},
        });
    }
    return specs;
}

Bytes row_bytes(const View& v) {
    const Bytes n = v.axes.x;
    switch (v.codec) {
    case Codec::f32:  return n * 4;
    case Codec::q4_k: return n % 256 ? 0 : n / 256 * 144;
    case Codec::q5_k: return n % 256 ? 0 : n / 256 * 176;
    case Codec::q8_0: return n % 32 ? 0 : n / 32 * 34;
    }
    return 0;
}

Error check_view(const View& v, Spec spec, Rows rows, const Memory& memory) {
    if (v.axes != spec.axes) return Error::shape;
    if (v.codec != spec.codec) return Error::codec;
    if (v.access != spec.access) return Error::access;
    const auto& b = v.bytes;
    const auto root = memory.lookup(b.root);
    if (!b.generation || root.generation != b.generation) return Error::stale;
    if (v.domain != root.domain || v.domain == Domain::device_private) return Error::domain;
    const Bytes width = row_bytes(v);
    const Bytes alignment = v.codec == Codec::f32 ? 4 : 2;
    const Bytes count = (v.id == Id::x || v.access != Access::read)
        ? rows.physical : Bytes{v.axes.y} * v.axes.z;
    if (!width) return Error::codec;
    if (v.pitch < width || v.pitch % alignment || b.offset % alignment ||
        b.offset > root.data.size() || b.size > root.data.size() - b.offset ||
        count > b.size / v.pitch || count * v.pitch != b.size) return Error::bounds;
    return Error::ok;
}
} // namespace

Error admit(const Plan& p, const Opened& opened, Providers providers) {
    if (opened.error != Error::ok) return opened.error;
    if (!opened.memory) return Error::binding;
    const auto [d, f, e, k] = p.shape;
    if (!d || !f || k > e || (!k && e)) return Error::shape;
    const auto [first, valid, physical] = p.rows;
    if (!valid || valid > physical || valid > std::numeric_limits<Count>::max() - first) return Error::rows;
    if (p.numeric != "h1-f32-v1") return Error::numeric;
    if (p.tap != Tap::none && !(p.tap == Tap::branches && e)) return Error::tap;
    for (const auto& step : p.steps) if (step.writes_state) return Error::effect;
    // Equality also proves a single producer per value, no extra external use, and a
    // topological order. V1 keeps all intermediates live through the join.
    if (p.steps != recipe(p.shape, p.rows, p.budget).steps) return Error::graph;
    const auto specs = schema(p);
    const Views views = opened.views;
    if (views.size() != specs.size()) return Error::role;
    auto remaining = p.budget;
    for (auto spec : specs) {
        auto it = std::ranges::find(views, spec.id, &View::id);
        if (it == views.end()) return Error::role;
        auto err = check_view(*it, spec, p.rows, *opened.memory);
        if (err != Error::ok) return err;
        if (it->bytes.size > remaining) return Error::budget;
        remaining -= it->bytes.size;
    }
    // Reserve the immutable host result as well as the private, padded Y. The
    // checked Y extent above bounds this product even for untrusted dimensions.
    const Bytes result = Bytes{valid} * d * sizeof(float);
    if (result > remaining) return Error::budget;
    remaining -= result;
    if (p.tap == Tap::branches) {
        const Bytes scalar = Bytes{valid} * sizeof(float);
        if (scalar > remaining || result > (remaining - scalar) / 2) return Error::budget;
        remaining -= scalar + 2 * result;
    }
    // These roles have no intentional aliases. Include pitch and private tail writes.
    for (auto i = views.begin(); i != views.end(); ++i) {
        const auto& a = i->bytes;
        for (auto j = views.begin(); j != i; ++j) {
            const auto& b = j->bytes;
            if (a.root == b.root && a.offset < b.offset + b.size && b.offset < a.offset + a.size)
                return Error::alias;
        }
    }
    for (const auto& step : p.steps) {
        auto& provider = providers.for_op(step.op);
        if (provider.memory != opened.memory) return Error::binding;
        const auto need = provider.probe(p, step, views);
        if (need.error != Error::ok) return need.error;
        if (need.dispatch < valid || need.dispatch > physical) return Error::rows;
        if (need.tight) {
            for (const auto& v : views) {
                if ((std::ranges::find(step.inputs, v.id) != step.inputs.end() ||
                     std::ranges::find(step.outputs, v.id) != step.outputs.end()) &&
                    v.pitch != row_bytes(v)) return Error::bounds;
            }
        }
        if (need.scratch > remaining || need.extra > remaining - need.scratch) return Error::budget;
        remaining -= need.scratch + need.extra;
    }
    return Error::ok;
}
} // namespace flm::hybrid::v1

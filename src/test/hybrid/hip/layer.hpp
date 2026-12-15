/// \file layer.hpp
/// \brief Synthetic target descriptors. No allocation or model download in the host suite.
#pragma once
#include "../fixtures/script.hpp"
#include "hip_provider.hpp"

namespace layer {
using namespace fixture;
inline constexpr Count d = 2048, f = 512, e = 256, k = 8;
inline Plan plan() {
    auto p = recipe({d, f, e, k}, {29, 5, 8}, 512ull << 20);
    p.tap = Tap::branches;
    return p;
}
inline std::vector<View> views() {
    const auto rows = plan().rows;
    std::vector<View> v;
    Bytes start = 64;
    auto add = [&](Id id, Axes a, Codec codec, Bytes pitch, Access access = Access::read) {
        const Bytes n = id == Id::x || access != Access::read ? rows.physical : a.y * a.z;
        v.push_back({id, a, codec, pitch, {1, 7, start, n * pitch}, access, Domain::shareable});
        start += n * pitch + 64;
    };
    add(Id::x, {d, rows.valid}, Codec::f32, d * 4);
    add(Id::router, {d, e}, Codec::f32, d * 4);
    add(Id::scalar, {d, 1}, Codec::f32, d * 4);
    for (auto id : {Id::gate, Id::up}) add(id, {d, f, e}, Codec::q4_k, 1152);
    add(Id::down, {f, d, e}, Codec::q5_k, 352);
    for (auto id : {Id::shared_gate, Id::shared_up}) add(id, {d, f}, Codec::q8_0, 2176);
    add(Id::shared_down, {f, d}, Codec::q8_0, 544);
    for (auto id : {Id::r, Id::s}) add(id, {d, rows.valid}, Codec::f32, d * 4, Access::read_write);
    add(Id::g, {1, rows.valid}, Codec::f32, 4, Access::read_write);
    add(Id::y, {d, rows.valid}, Codec::f32, d * 4, Access::write);
    return v;
}
} // namespace layer

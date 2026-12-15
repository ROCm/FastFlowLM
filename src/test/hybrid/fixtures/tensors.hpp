/// \file tensors.hpp
/// \brief h1/v1 synthetic little-endian blocks and independent scalar expectations.
#pragma once
#include "h1.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(\
    std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " #expr); } while (false)

namespace fixture {
using namespace flm::hybrid::v1;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
inline constexpr Bytes budget = 32 << 20;
inline constexpr Count width = 256;
inline constexpr std::array<float, 4> router{1, 1 + 1.f / 1024, 2, -1};

inline auto& get(auto& views, Id id) {
    auto it = std::ranges::find(views, id, &View::id);
    CHECK(it != views.end());
    return *it;
}
inline Bytes footprint(Views views) {
    Bytes bytes = 0;
    for (const auto& v : views) bytes += v.bytes.size;
    return bytes;
}
using Buffer = std::vector<std::byte>;
using Data = std::span<std::byte>;
inline void put(Data data, Bytes offset, float value) {
    CHECK(offset + 4 <= data.size());
    std::memcpy(data.data() + offset, &value, 4);
}
inline float read(Data data, Bytes offset) {
    CHECK(offset + 4 <= data.size());
    float value;
    std::memcpy(&value, data.data() + offset, 4);
    return value;
}
struct Tensors {
    Shape shape;
    Rows rows;
    std::vector<View> views;
    std::vector<Buffer> payloads;
    std::vector<Source> sources() const {
        std::vector<Source> result;
        for (size_t i = 0; i < views.size(); ++i) result.push_back({views[i], payloads[i]});
        return result;
    }
};

// Only hidden channel 0 is active. Every other block is exactly zero. Q4_K/Q5_K:
// d=1, dmin=0, first subscale=1. Q5_K bit 4 lives in qh, not the low nibble.
inline Tensors tensors(Count valid, bool dense = false, Count bucket = 4) {
    Tensors t{{width, width, dense ? 0u : 4u, dense ? 0u : 2u},
              {11, valid, (valid + bucket - 1) / bucket * bucket}, {}, {}};
    Bytes offset = 64;
    auto add = [&](Id id, Axes axes, Codec codec, Bytes pitch, Access access = Access::read) -> Data {
        const bool activation = id == Id::x || access != Access::read;
        const Bytes size = pitch * (activation ? t.rows.physical : axes.y * axes.z);
        t.views.push_back({id, axes, codec, pitch, {1, 7, offset, size}, access, Domain::shareable});
        offset += size + 64;
        return t.payloads.emplace_back(size, activation ? std::byte{0xff} : std::byte{});
    };
    auto x = add(Id::x, {width, valid}, Codec::f32, 1024);
    for (Count i = 0; i < valid; ++i) {
        const Bytes row = i * 1024;
        std::fill_n(x.data() + row, 1024, std::byte{});
        put(x, row, i % 2 ? -0.5f : 1.f);
        put(x, row + 4, i % 4 == 0 ? 0.f : i % 4 == 3 ? -1.f : 1.f);
        put(x, row + 8, i % 3 == 0 ? 0.f : i % 3 == 1 ? 100.f : -100.f);
    }
    for (auto id : {Id::shared_gate, Id::shared_up, Id::shared_down}) {
        auto w = add(id, {width, width}, Codec::q8_0, 272);
        w[0] = id == Id::shared_gate ? std::byte{1} : std::byte{};
        w[1] = std::byte{0x3c}; // FP16 1+2^-10 or 1
        w[2] = id == Id::shared_up ? std::byte{0xfe} : std::byte{1};
        if (id == Id::shared_down) {
            w[2] = std::byte{2};
            w[273] = std::byte{0x3c};
            w[274] = std::byte{0xff};
        }
    }
    if (!dense) {
        auto route = add(Id::router, {width, 4}, Codec::f32, 1024);
        for (Count i = 0; i < 4; ++i) put(route, i * 1024 + 4, router[i]);
        put(add(Id::scalar, {width, 1}, Codec::f32, 1024), 8, 1);
        for (auto id : {Id::gate, Id::up, Id::down}) {
            bool down = id == Id::down;
            Count pitch = down ? 176 : 144;
            auto w = add(id, {width, width, 4}, down ? Codec::q5_k : Codec::q4_k, pitch);
            for (Count i = 0; i < 4; ++i) {
                Count j = i * width * pitch;
                w[j + 1] = std::byte{0x3c};
                w[j + 4] = std::byte{1};
                w[j + 16] = static_cast<std::byte>(down ? 1 : id == Id::gate ? i + 1 : 2);
                if (down) {
                    w[j + 48] = static_cast<std::byte>(i + 1);
                    w[j + pitch + 1] = std::byte{0x3c};
                    w[j + pitch + 4] = w[j + pitch + 48] = std::byte{1};
                }
            }
        }
        for (auto id : {Id::r, Id::g, Id::s}) {
            Count n = id == Id::g ? 1 : width;
            add(id, {n, valid}, Codec::f32, n * 4, Access::read_write);
        }
    }
    add(Id::y, {width, valid}, Codec::f32, 1024, Access::write);
    return t;
}

inline Data bytes(const Opened& opened, Id id) {
    const auto& b = get(opened.views, id).bytes;
    auto m = opened.memory->lookup(b.root);
    CHECK(m.generation == b.generation && b.offset <= m.data.size() && b.size <= m.data.size() - b.offset);
    return m.data.subspan(b.offset, b.size);
}

inline void near(float actual, double expected, Count row, Count col) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-5 + 1e-4 * std::abs(expected))
        throw std::runtime_error("mismatch row " + std::to_string(row) + " channel " + std::to_string(col));
}
inline const std::vector<Count> expected_ids{0, 1, 2, 1};
inline void compare_weights(const std::vector<float>& weights) {
    const double prob = 1 / (1 + std::exp(-1 + 1. / 1024));
    near(weights.at(0), 0.5, 0, 0);
    near(weights.at(1), 0.5, 0, 1);
    near(weights.at(2), prob, 1, 0);
    near(weights.at(3), 1 - prob, 1, 1);
}

// Decompose the known sparse tensors algebraically, independent of packed readers,
// sorting, projection code and single-precision arithmetic in the stand-ins.
inline void compare(const Tensors& data, const Opened& b, const std::vector<float>& y, bool dense) {
    CHECK(y.size() == data.rows.valid * width);
    auto silu = [](double v) { return v / (1 + std::exp(-v)); };
    for (Count i = 0; i < data.rows.valid; ++i) {
        const double a = i % 2 ? -0.5 : 1;
        const double hidden = silu(a * (1 + 1. / 1024)) * (-2 * a);
        const double g = i % 3 == 0 ? 0.5 : i % 3 == 1 ? 1 : 0;
        if (!dense) near(read(bytes(b, Id::g), i * 4), g, i, 0);
        const int sign = i % 4 == 0 ? 0 : i % 4 == 3 ? -1 : 1;
        const int e0 = sign == 0 ? 0 : sign == 1 ? 2 : 3;
        const int e1 = sign == -1 ? 0 : 1;
        const double p = sign == 0 ? .5 : 1 / (1 + std::exp(sign == -1 ? -2. : -1 + 1. / 1024));
        for (Count j = 0; j < width; ++j) {
            auto expert = [&](int e) {
                double down = j == 0 ? 17 + e : j == 1 ? 1 : 0;
                return silu(a * (1 + e)) * (2 * a) * down;
            };
            const double r = p * expert(e0) + (1 - p) * expert(e1);
            const double s = hidden * (j == 0 ? 2 : j == 1 ? -1 : 0);
            auto index = i * width + j;
            if (!dense) {
                near(read(bytes(b, Id::r), index * 4), r, i, j);
                near(read(bytes(b, Id::s), index * 4), s, i, j);
            }
            near(y.at(index), dense ? s : r + g * s, i, j);
        }
    }
    for (const auto& v : b.views) {
        auto root = b.memory->lookup(v.bytes.root).data;
        CHECK(root[v.bytes.offset + v.bytes.size] == std::byte{0xcd});
        if (v.id == Id::x || v.access != Access::read) {
            auto tail = bytes(b, v.id).subspan(v.pitch * data.rows.valid);
            CHECK(std::ranges::all_of(tail, [](auto x) { return x == std::byte{0xff}; }));
        }
    }
}
} // namespace fixture

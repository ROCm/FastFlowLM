/// \file kernels.cpp
/// \brief FLM's HIP kernels, run on the CPU lane by lane through HipKernels. No GPU, driver or model.
///
/// Every thread of a group is a fiber. A shuffle or a barrier switches to the
/// next one, so that all lanes meet there, as on the device. Expected values
/// come from plain double-precision loops over GGML's block layouts.
#include "models/qwen4/adaptive/kernels.hpp"
#include "models/qwen4/adaptive/kernel_source.hpp"
#include "../phi4_core/test_support.hpp"

#include <windows.h>

#include <bit>
#include <cmath>
#include <functional>
#include <map>
#include <random>

namespace device {
struct Index { unsigned x; };
Index threadIdx, blockIdx, blockDim{256};
enum class At { Ready, Barrier, Done };
At at[256];
void *fibers[256], *home;
unsigned lanes[2][256];
int turn[256];
std::function<void()> body;

void wait(At where) {
    const auto thread = threadIdx.x;
    at[thread] = where;
    SwitchToFiber(home);
    threadIdx.x = thread;
}
template<class T> T partner(T value, int distance) {
    const auto thread = threadIdx.x;
    auto& row = lanes[turn[thread]++ & 1];
    row[thread] = std::bit_cast<unsigned>(value);
    wait(At::Ready);
    return std::bit_cast<T>(row[thread ^ static_cast<unsigned>(distance)]);
}
void run(size_t groups, std::function<void()> kernel) {
    if (!home) {
        home = ConvertThreadToFiber(nullptr);
        for (size_t i = 0; i < 256; ++i)
            fibers[i] = CreateFiber(1 << 18, [](void* thread) {
                for (;;) {
                    threadIdx.x = static_cast<unsigned>(reinterpret_cast<uintptr_t>(thread));
                    body();
                    wait(At::Done);
                }
            }, reinterpret_cast<void*>(i));
    }
    body = std::move(kernel);
    for (blockIdx.x = 0; blockIdx.x < groups; ++blockIdx.x) {
        std::ranges::fill(at, At::Ready);
        std::ranges::fill(turn, 0);
        for (int left = 256; left;) {
            bool moved = false;
            for (unsigned i = 0; i < 256; ++i) {
                if (at[i] != At::Ready) continue;
                threadIdx.x = i;
                SwitchToFiber(fibers[i]);
                moved = true;
                left -= at[i] == At::Done;
            }
            if (!moved) for (auto& s : at) if (s == At::Barrier) s = At::Ready;
        }
    }
}
int sudot4(int a, int b, int sum) {
    for (int i = 0; i < 32; i += 8) sum += static_cast<int8_t>(a >> i) * static_cast<int8_t>(b >> i);
    return sum;
}
struct Half { // IEEE half precision, as stored
    uint16_t bits;
    explicit operator float() const {
        const int exponent = bits >> 10 & 31, fraction = bits & 1023;
        const float v = exponent ? std::ldexp(1024.0f + fraction, exponent - 25) : std::ldexp(static_cast<float>(fraction), -24);
        return bits >> 15 ? -v : v;
    }
};
using std::min;

#undef __constant__
#undef __shared__
#define __device__
#define __global__
#define __forceinline__ inline
#define __constant__ static const
#define __shared__ static
#define __restrict__
#define __launch_bounds__(threads)
#define __shfl_xor(value, distance, width) partner(value, distance)
#define __syncthreads() ::device::wait(::device::At::Barrier)
#define __builtin_amdgcn_sudot4(sa, a, sb, b, sum, clamp) sudot4(a, b, sum)
#define __builtin_memcpy std::memcpy
#define __builtin_popcount std::popcount
#define __builtin_inff() std::numeric_limits<float>::infinity()
#define _Float16 Half
#ifdef _MSC_VER
#pragma warning(push, 0)
#pragma warning(disable : 4068 4244 4267 4305 4309 4838)
#endif
#include "adaptive_kernels.inc" // kernel_source(), written by the build
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#undef _Float16

// HIP copies argument bytes; a launch stores pointers as void*, not as A.
template<class A> A argument(const void* bytes) {
    static_assert(std::is_trivially_copyable_v<A>);
    A value;
    std::memcpy(&value, bytes, sizeof(A));
    return value;
}
template<class... A> std::function<void()> bind(void (*f)(A...), void** args) {
    return [&]<size_t... I>(std::index_sequence<I...>) {
        std::tuple<A...> values{argument<A>(args[I])...};
        return std::function<void()>([f, values] { std::apply(f, values); });
    }(std::index_sequence_for<A...>{});
}
std::function<void()> bind(flm::qwen4::adaptive::Kernel kernel, void** args) {
    using enum flm::qwen4::adaptive::Kernel;
    switch (kernel) {
    case Quantize: return bind(quantize, args);
    case SwigluEarly: return bind(swiglu_early, args);
    case SwigluLate: return bind(swiglu_late, args);
    case ProjectEarly: return bind(project_early, args);
    case ProjectLate: return bind(project_late, args);
    case AddRoutes: return bind(add_routes, args);
    case DenseQkv: return bind(dense_qkv, args);
    case DenseZ: return bind(dense_z, args);
    case DenseGdnOut: return bind(dense_gdn_out, args);
    case DenseSharedIn: return bind(dense_shared_in, args);
    case DenseSharedOut: return bind(dense_shared_out, args);
    case MixNormalize: return bind(mix_normalize, args);
    case MixDown: return bind(mix_down, args);
    case MixUp: return bind(mix_up, args);
    case CausalConv: return bind(causal_conv, args);
    case GdnGates: return bind(gdn_gates, args);
    case GdnUnits: return bind(gdn_units, args);
    case GdnRule: return bind(gdn_rule, args);
    case GdnJoin: return bind(gdn_join, args);
    case SharedSwiglu: return bind(shared_swiglu, args);
    case SharedJoin: return bind(shared_join, args);
    case Combine: return bind(combine, args);
    case RouterLogits: return bind(router_logits, args);
    case RouterTop: return bind(router_top, args);
    }
    throw std::logic_error("no such kernel");
}
} // namespace device

namespace {
using namespace flm::qwen4::adaptive;
using Floats = std::vector<float>;
using Values = std::vector<double>;

std::mt19937 rng(7);
Floats normal(size_t n, float scale = 1) {
    std::normal_distribution<float> next(0, scale);
    Floats v(n);
    for (auto& x : v) x = next(rng);
    return v;
}
double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }

// Weights [columns][width] of one GGUF type: random codes, small scales.
struct Packed {
    int type; // 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 18 IQ3_XXS, 21 IQ3_S, 22 IQ2_S
    size_t width, columns, block, row;
    std::vector<uint8_t> bytes;

    Packed(int t, size_t k, size_t n) : type(t), width(k), columns(n) {
        static const std::map<int, size_t> blocks{{8, 34}, {12, 144}, {13, 176}, {14, 210}, {18, 98}, {21, 110}, {22, 82}};
        block = blocks.at(t), row = k / (t == 8 ? 32 : 256) * block;
        bytes.resize(n * row);
        for (auto& b : bytes) b = static_cast<uint8_t>(rng());
        for (size_t at = 0; at < bytes.size(); at += block) {
            const uint16_t scale = static_cast<uint16_t>(0x1400 + rng() % 1024), minimum = 0x1800; // about 1e-3
            std::memcpy(&bytes[at + (t == 14 ? 208 : 0)], &scale, 2);
            if (t == 12 || t == 13) std::memcpy(&bytes[at + 2], &minimum, 2);
        }
    }
    double half(const uint8_t* p) const {
        device::Half h{};
        std::memcpy(&h.bits, p, 2);
        return static_cast<float>(h);
    }
    Values values(size_t column) const {
        Values w(width);
        for (size_t i = 0; i < width; ++i) {
            const auto k = i % 256;
            const auto g = k / 32;
            if (type == 8) {
                const auto* p = &bytes[column * row + i / 32 * 34];
                w[i] = half(p) * static_cast<int8_t>(p[2 + i % 32]);
                continue;
            }
            const auto* p = &bytes[column * row + i / 256 * block];
            if (type == 14) {
                const auto part = g % 4;
                const auto low = p[k / 128 * 64 + part % 2 * 32 + k % 32] >> (part / 2 * 4) & 15u;
                const auto high = p[128 + k / 128 * 32 + k % 32] >> (2 * part) & 3u;
                w[i] = half(p + 208) * static_cast<int8_t>(p[192 + k / 16]) * (static_cast<int>(low | high << 4) - 32);
            } else if (type == 12 || type == 13) {
                const auto* s = p + 4;
                const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | (s[g - 4] >> 6) << 4;
                const int minimum = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | (s[g] >> 6) << 4;
                int level = p[(type == 12 ? 16 : 48) + k / 64 * 32 + k % 32] >> (g % 2 * 4) & 15;
                if (type == 13) level |= (p[16 + k % 32] >> g & 1) << 4;
                w[i] = half(p) * scale * level - half(p + 2) * minimum;
            } else {
                w[i] = lattice(p, static_cast<int>(k));
            }
        }
        return w;
    }

private:
    // One weight of a lattice type: magnitude from the table, sign, scale.
    double lattice(const uint8_t* p, int k) const {
        const auto level = [](uint16_t point, int i, int bits) { return point >> (i * bits) & ((1 << bits) - 1); };
        const int g = k / 32, eight = k % 32 / 8, i = k % 8;
        if (type == 22) {
            constexpr double levels[]{8, 25, 43};
            const int point = p[2 + k / 8] | (p[66 + g] >> (2 * eight) & 3) << 8;
            const double sign = p[34 + k / 8] >> i & 1 ? -1 : 1;
            const int scale = p[74 + g] >> (k % 32 / 16 * 4) & 15;
            return half(p) * 0.125 * (2 * scale + 1) * sign * levels[level(detail::iq2s[point], i, 2)];
        }
        const int four = k % 32 / 4;
        if (type == 18) {
            constexpr double levels[]{4, 12, 20, 28, 36, 44, 52, 62};
            uint32_t packed;
            std::memcpy(&packed, p + 66 + 4 * g, 4);
            const auto signs = packed >> (7 * eight) & 127;
            const bool negative = i < 7 ? signs >> i & 1 : std::popcount(signs) & 1;
            return half(p) * 0.25 * (2 * (packed >> 28) + 1) * (negative ? -1 : 1) * levels[level(detail::iq3xxs[p[2 + 8 * g + four]], i % 4, 3)];
        }
        const int point = p[2 + 8 * g + four] | (p[66 + g] >> four & 1) << 8;
        const double sign = p[74 + k / 8] >> i & 1 ? -1 : 1;
        return half(p) * (2 * (p[106 + g / 2] >> (4 * (g % 2)) & 15) + 1) * sign * (2 * level(detail::iq3s[point], i % 4, 3) + 1);
    }
};

// What the kernels multiply: groups of 32 rounded to a 127-step scale.
Values rounded(std::span<const float> x) {
    Values v(x.size());
    for (size_t g = 0; g < x.size(); g += 32) {
        float most = 0;
        for (size_t i = g; i < g + 32; ++i) most = std::max(most, std::fabs(x[i]));
        const float scale = most / 127;
        for (size_t i = g; i < g + 32; ++i) v[i] = scale ? std::round(x[i] / scale) * static_cast<double>(scale) : 0;
    }
    return v;
}
Floats narrow(const Values& v) { return {v.begin(), v.end()}; }
Values product(const Packed& w, std::span<const float> x) {
    const auto v = rounded(x);
    const size_t rows = v.size() / w.width;
    Values out(rows * w.columns);
    for (size_t c = 0; c < w.columns; ++c) {
        const auto weights = w.values(c);
        for (size_t t = 0; t < rows; ++t)
            for (size_t i = 0; i < w.width; ++i) out[t * w.columns + c] += weights[i] * v[t * w.width + i];
    }
    return out;
}

void close(const char* what, const Values& want, std::span<const float> got) {
    double wrong = 0, size = 0;
    for (size_t i = 0; i < want.size(); ++i) wrong += std::pow(got[i] - want[i], 2), size += want[i] * want[i];
    const auto error = std::sqrt(wrong / size);
    if (!(error < 2e-5)) throw std::runtime_error(std::string(what) + " relative error " + std::to_string(error));
}

struct Gpu {
    std::vector<std::byte> staging = std::vector<std::byte>(kReadBytes);
    std::vector<std::byte> memory;
    std::optional<HipTransfers> io;
    std::optional<HipKernels> kernels;
    int launches = 0;
    static inline Gpu* active = nullptr;

    static hipError_t launch(hipFunction_t f, unsigned groups, unsigned, unsigned, unsigned threads, unsigned, unsigned,
                             unsigned, hipStream_t, void** args, void**) {
        TEST_REQUIRE(threads == 256);
        ++active->launches;
        device::run(groups, device::bind(static_cast<Kernel>(reinterpret_cast<uintptr_t>(f) - 1), args));
        return hipSuccess;
    }
    Gpu(size_t rows) : memory(HipKernels::scratch_bytes(rows) + 256, std::byte{0xff}) { // NaN where nothing is written
        active = this;
        const HipCopyApi copy{[](int) { return hipSuccess; }, [](void*, int, size_t) { return hipSuccess; },
                              [](void* dst, const void* src, size_t n, hipMemcpyKind, hipStream_t) {
                                  std::memcpy(dst, src, n);
                                  return hipSuccess;
                              }, [] { return hipSuccess; }};
        io.emplace(copy, 0, staging);
        const auto scratch = reinterpret_cast<uintptr_t>(memory.data() + 255) & ~uintptr_t{255};
        KernelBinding binding{launch, {}, DeviceRange(reinterpret_cast<void*>(scratch), HipKernels::scratch_bytes(rows))};
        for (size_t i = 0; i < binding.code.size(); ++i) binding.code[i] = reinterpret_cast<hipFunction_t>(i + 1);
        kernels.emplace(*io, binding, Layout::D1io, rows);
    }
    void run(Split kind, int layer, size_t rows, std::map<int, void*> slots) {
        std::array<void*, 39> a{};
        for (const auto& [i, p] : slots) a[i] = p;
        TEST_REQUIRE(kernels->run(kind, layer, rows, a) == Drain::Complete);
    }
};

void recurrent(size_t rows) {
    Gpu gpu(rows);
    auto x = normal(rows * 2048), past = normal(3 * 8192), taps = normal(8192 * 4, 0.5f);
    Packed qkv(12, 2048, 8192), z(12, 2048, 4096), rate(8, 2048, 64), out(14, 4096, 2048);
    Floats convolved((rows + 3) * 8192, NAN);
    gpu.run(Split::GdnConv, 0, rows, {{0, qkv.bytes.data()}, {1, x.data()}, {3, taps.data()}, {4, past.data()}, {5, convolved.data()}});
    const auto raw = product(qkv, x);
    Values want(convolved.size());
    for (size_t r = 0; r < rows + 3; ++r)
        for (size_t c = 0; c < 8192; ++c) {
            const auto at = [&](size_t i) { return i < 3 ? past[i * 8192 + c] : raw[(i - 3) * 8192 + c]; }; // three rows earlier
            double sum = 0;
            for (size_t k = 0; r < rows && k < 4; ++k) sum += taps[c * 4 + k] * at(r + k);
            want[r * 8192 + c] = r < rows ? sum * sigmoid(sum) : at(r);
        }
    close("convolution", want, convolved);

    auto before = normal(32 * 128 * 128, 0.1f), bias = normal(32), multiplier = normal(32, 0.1f), norm = normal(128);
    for (auto& m : multiplier) m = -std::fabs(m);
    Floats after(rows * 4096 + before.size(), NAN);
    gpu.run(Split::GdnUpdate, 0, rows, {{0, convolved.data()}, {15, rate.bytes.data()}, {16, x.data()}, {25, bias.data()},
                                        {28, multiplier.data()}, {31, before.data()}, {32, after.data()}});
    const auto gates = product(rate, x);
    Values updated(rows * 4096), state(before.begin(), before.end());
    const auto unit = [&](size_t t, size_t first) {
        Values v(128);
        double sum = 1e-6;
        for (size_t i = 0; i < 128; ++i) v[i] = convolved[t * 8192 + first + i], sum += v[i] * v[i];
        for (auto& a : v) a /= std::sqrt(sum);
        return v;
    };
    for (size_t t = 0; t < rows; ++t)
        for (size_t h = 0; h < 32; ++h) {
            const auto q = unit(t, h % 16 * 128), k = unit(t, 2048 + h % 16 * 128);
            const double write = sigmoid(gates[t * 64 + h]);
            const double decay = std::exp(multiplier[h] * std::log1p(std::exp(gates[t * 64 + 32 + h] + bias[h])));
            for (size_t v = 0; v < 128; ++v) {
                auto* s = &state[(h * 128 + v) * 128];
                double known = 0, sum = 0;
                for (size_t i = 0; i < 128; ++i) s[i] *= decay, known += s[i] * k[i];
                const double change = write * (convolved[t * 8192 + 4096 + h * 128 + v] - known);
                for (size_t i = 0; i < 128; ++i) s[i] += change * k[i], sum += s[i] * q[i];
                updated[t * 4096 + h * 128 + v] = sum / std::sqrt(128.0);
            }
        }
    close("delta rule", updated, after);
    close("delta state", state, std::span(after).subspan(rows * 4096));

    Floats result(rows * 2048, NAN);
    gpu.run(Split::GdnOutput, 0, rows, {{0, z.bytes.data()}, {1, x.data()}, {4, after.data()}, {6, norm.data()},
                                        {10, out.bytes.data()}, {11, result.data()}});
    const auto open = product(z, x);
    Values joined(rows * 4096);
    for (size_t h = 0; h < rows * 32; ++h) {
        double sum = 0;
        for (size_t i = 0; i < 128; ++i) sum += std::pow(after[h * 128 + i], 2);
        for (size_t i = 0; i < 128; ++i)
            joined[h * 128 + i] = after[h * 128 + i] / std::sqrt(sum / 128 + 1e-6) * norm[i] * sigmoid(open[h * 128 + i]);
    }
    // Rounding a value that sits between two steps can go either way.
    const auto expected = product(out, narrow(joined));
    double wrong = 0, size = 0;
    for (size_t i = 0; i < expected.size(); ++i) wrong += std::pow(result[i] - expected[i], 2), size += expected[i] * expected[i];
    TEST_REQUIRE(std::sqrt(wrong / size) < 1e-3);
}

void mixer(size_t rows) {
    Gpu gpu(rows);
    auto residual = normal(rows * 8192), gamma = normal(8192);
    Packed down(8, 8192, 260), up(14, 256, 8192);
    Floats mixed(rows * 2048, NAN), post(rows * 4, NAN);
    gpu.run(Split::FfnMix, 0, rows, {{0, residual.data()}, {2, gamma.data()}, {5, down.bytes.data()}, {11, up.bytes.data()},
                                     {14, mixed.data()}, {17, post.data()}});
    Values normalized(residual.size()), injected(rows * 4), sum(rows * 2048);
    for (size_t s = 0; s < rows * 4; ++s) {
        double squares = 0;
        for (size_t i = 0; i < 2048; ++i) squares += std::pow(residual[s * 2048 + i], 2);
        for (size_t i = 0; i < 2048; ++i)
            normalized[s * 2048 + i] = residual[s * 2048 + i] / std::sqrt(squares / 2048 + 1e-6) * gamma[s % 4 * 2048 + i];
    }
    const auto projected = product(down, narrow(normalized));
    Floats low(rows * 256);
    for (size_t t = 0; t < rows; ++t)
        for (size_t c = 0; c < 260; ++c) {
            const double v = projected[t * 260 + c] / 4;
            if (c < 256) low[t * 256 + c] = static_cast<float>(v * sigmoid(v));
            else injected[t * 4 + c - 256] = 2 * sigmoid(v);
        }
    const auto gates = product(up, low);
    for (size_t i = 0; i < normalized.size(); ++i) sum[i / 8192 * 2048 + i % 2048] += 0.25 * sigmoid(gates[i]) * normalized[i];
    close("injection", injected, post);
    double wrong = 0, size = 0;
    for (size_t i = 0; i < sum.size(); ++i) wrong += std::pow(mixed[i] - sum[i], 2), size += sum[i] * sum[i];
    TEST_REQUIRE(std::sqrt(wrong / size) < 1e-3); // roundings again

    auto block = normal(rows * 2048);
    Floats next(rows * 8192, NAN);
    gpu.run(Split::Combine, 0, rows, {{0, block.data()}, {1, residual.data()}, {2, post.data()}, {3, next.data()}});
    Values added(next.size());
    for (size_t i = 0; i < added.size(); ++i)
        added[i] = residual[i] + static_cast<double>(block[i / 8192 * 2048 + i % 2048]) * post[i / 2048];
    close("combine", added, next);
}

void feed_forward(size_t rows) {
    Gpu gpu(rows);
    auto x = normal(rows * 2048), router = normal(256 * 2048, 0.02f);
    std::vector<int32_t> ids(rows * 8, -1);
    Floats coefficients(rows * 8, NAN);
    gpu.run(Split::Router, 0, rows, {{0, router.data()}, {1, x.data()}, {4, ids.data()}, {9, coefficients.data()}});
    for (size_t t = 0; t < rows; ++t) {
        std::vector<std::pair<double, int>> order(256);
        for (int e = 0; e < 256; ++e) {
            order[e].second = e;
            for (size_t i = 0; i < 2048; ++i) order[e].first -= static_cast<double>(router[e * 2048 + i]) * x[t * 2048 + i];
        }
        std::ranges::sort(order);
        double sum = 0;
        for (int i = 0; i < 8; ++i) sum += std::exp(-order[i].first);
        for (int i = 0; i < 8; ++i) {
            TEST_REQUIRE(ids[t * 8 + i] == order[i].second);
            TEST_REQUIRE(std::fabs(coefficients[t * 8 + i] - std::exp(-order[i].first) / sum) < 1e-5);
        }
    }

    // Three experts in both weight classes, so that some take several entries.
    std::vector<int32_t> slots(rows * 8);
    for (auto& s : slots) s = static_cast<int32_t>(rng() % 3);
    Floats routed(rows * 2048, NAN);
    for (const int layer : {0, 8}) {
        Packed gate(layer ? 18 : 22, 2048, 3 * 512), up(gate.type, 2048, 3 * 512), down(layer ? 21 : 18, 512, 3 * 2048);
        gpu.kernels->routes(slots);
        gpu.run(Split::Routed, layer, rows, {{0, gate.bytes.data()}, {1, x.data()}, {4, up.bytes.data()}, {7, down.bytes.data()},
                                             {9, coefficients.data()}, {25, routed.data()}});
        const auto g = product(gate, x), u = product(up, x);
        Floats hidden(rows * 8 * 512);
        for (size_t r = 0; r < slots.size(); ++r)
            for (size_t c = 0; c < 512; ++c) {
                const auto i = r / 8 * 1536 + slots[r] * 512 + c;
                hidden[r * 512 + c] = static_cast<float>(g[i] * sigmoid(g[i]) * u[i]);
            }
        const auto parts = product(down, hidden);
        Values sum(rows * 2048);
        for (size_t r = 0; r < slots.size(); ++r)
            for (size_t c = 0; c < 2048; ++c) sum[r / 8 * 2048 + c] += coefficients[r] * parts[r * 6144 + slots[r] * 2048 + c];
        double wrong = 0, size = 0;
        for (size_t i = 0; i < sum.size(); ++i) wrong += std::pow(routed[i] - sum[i], 2), size += sum[i] * sum[i];
        TEST_REQUIRE(std::sqrt(wrong / size) < 1e-3);
    }
    RequireThrows<std::logic_error>([&] { gpu.run(Split::Routed, 0, rows, {}); }); // routes serve one split

    Packed gate(13, 2048, 512), up(13, 2048, 512), down(13, 512, 2048);
    auto open = normal(2048, 0.02f);
    Floats joined(rows * 2048, NAN), hidden(rows * 512);
    gpu.run(Split::Shared, 0, rows, {{0, gate.bytes.data()}, {1, x.data()}, {3, up.bytes.data()}, {6, down.bytes.data()},
                                     {8, open.data()}, {14, routed.data()}, {15, joined.data()}});
    const auto g = product(gate, x), u = product(up, x);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = static_cast<float>(g[i] * sigmoid(g[i]) * u[i]);
    auto want = product(down, hidden);
    double wrong = 0, size = 0;
    for (size_t t = 0; t < rows; ++t) {
        double logit = 0;
        for (size_t i = 0; i < 2048; ++i) logit += static_cast<double>(open[i]) * x[t * 2048 + i];
        for (size_t i = t * 2048; i < (t + 1) * 2048; ++i) {
            want[i] = routed[i] + sigmoid(logit) * want[i];
            wrong += std::pow(joined[i] - want[i], 2), size += want[i] * want[i];
        }
    }
    TEST_REQUIRE(std::sqrt(wrong / size) < 1e-3);
}

void refusals() {
    Gpu gpu(2);
    RequireThrows<std::invalid_argument>([&] { gpu.run(Split::Combine, 0, 3, {}); });
    RequireThrows<std::invalid_argument>([&] { gpu.run(Split::Combine, 0, 0, {}); });
    RequireThrows<std::invalid_argument>([&] { gpu.run(Split::Head, 0, 1, {}); });
    gpu.kernels->routes(std::vector<int32_t>(8));
    RequireThrows<std::logic_error>([&] { gpu.run(Split::Routed, 0, 2, {}); });
    TEST_REQUIRE(!gpu.launches);
}
} // namespace

int main() {
    // One row, and more than one group of eight with a partial last one.
    RunTest([] { for (size_t rows : {1, 11}) recurrent(rows); }, "recurrent block: convolution, delta rule, output");
    RunTest([] { for (size_t rows : {1, 65}) mixer(rows); }, "stream mixer and residual update across dense tile groups");
    RunTest([] { for (size_t rows : {1, 11}) feed_forward(rows); }, "router, routed experts and shared expert");
    RunTest(refusals, "too many rows, a foreign split or missing routes launch nothing");
}
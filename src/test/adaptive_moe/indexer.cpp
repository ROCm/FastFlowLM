/// \file indexer.cpp
/// \brief The long-context selection end to end on the host: the real serial
/// decoder and indexer descriptors, a small interpreter of their operations and
/// an independent reference of the model's sparse attention. No device, no
/// weights, and no claim about HIP EP or GPU numerics.
#include "models/qwen4/adaptive/decoder.hpp"
#include "models/qwen4/adaptive/hipep_indexer.hpp"
#include "models/qwen4/adaptive/hipep_ir.hpp"
#include "../phi4_core/test_support.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>

namespace {
using namespace flm::qwen4::adaptive;
using Bytes = std::span<std::byte>;
using View = std::span<const std::byte>;
constexpr TextPlans kPlans{99, 23, 24, 25, 33};
constexpr size_t kCapacity = 8192, kWidth = 128;
constexpr uint16_t kBlocked = 0xfc00;

// ---- Synthetic weights and activations, shared as inputs by both sides.

struct Weights32 {
    std::vector<float> data;
    size_t in = 0, out = 0;
};

/// Two non-zeros per output row, so a full product stays cheap on the host.
Weights32 projection(size_t out, size_t a, size_t b) {
    Weights32 w{std::vector<float>(2048 * out), 2048, out};
    for (size_t j = 0; j < out; ++j) {
        w.data[j * 2048 + (j * a + 5) % 2048] += 0.75f - static_cast<float>(j % 3) * 0.5f;
        w.data[j * 2048 + (j * b + 11) % 2048] += static_cast<float>(j % 5) * 0.25f - 0.5f;
    }
    return w;
}

Weights32 scale(float base, float step, size_t mod) {
    Weights32 w{std::vector<float>(kWidth), kWidth, 1};
    for (size_t i = 0; i < kWidth; ++i) w.data[i] = base + step * static_cast<float>(i % mod);
    return w;
}

const std::map<std::string_view, Weights32>& weights() {
    static const std::map<std::string_view, Weights32> all{
        {"indexer.k_proj", projection(kWidth, 13, 29)}, {"indexer.k_norm", scale(0.5f, 0.125f, 7)},
        {"indexer.q_proj", projection(4 * kWidth, 7, 31)}, {"indexer.q_norm", scale(1.0f, -0.0625f, 5)}};
    return all;
}

/// The attention input of one token. Token 0 gives a zero vector: a zero key
/// or query, so equal scores are common and the tie order matters.
float activation(int32_t token, size_t position, int layer, size_t feature) {
    if (!token) return 0.0f;
    uint32_t h = static_cast<uint32_t>(token) * 2654435761u ^ static_cast<uint32_t>(position) * 40503u ^
                 static_cast<uint32_t>(layer) * 9176u ^ static_cast<uint32_t>(feature) * 2246822519u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return static_cast<float>(h % 2001u) / 1000.0f - 1.0f;
}

// ---- The reference: qwen4_moe_forward.cpp attn_block, written from its text.

using Row = std::array<float, kWidth>;

Row product(const Weights32& w, size_t row0, int32_t token, size_t position, int layer) {
    Row y{};
    for (size_t j = 0; j < kWidth; ++j) {
        const auto* row = w.data.data() + (row0 + j) * 2048;
        for (size_t i = 0; i < 2048; ++i)
            if (row[i] != 0) y[j] += row[i] * activation(token, position, layer, i);
    }
    return y;
}

void rms(Row& v, const Weights32& g) {
    float sum = 0;
    for (float x : v) sum += x * x;
    const float inv = 1.0f / std::sqrt(sum / kWidth + 1e-6f);
    for (size_t i = 0; i < kWidth; ++i) v[i] = v[i] * inv * g.data[i];
}

void rope(Row& v, size_t position) {
    for (size_t i = 0; i < 32; ++i) {
        const double theta = static_cast<double>(position) * std::pow(1e7, -2.0 * static_cast<double>(i) / 64);
        const float c = static_cast<float>(std::cos(theta)), s = static_cast<float>(std::sin(theta));
        const float a = v[i], b = v[i + 32];
        v[i] = a * c - b * s;
        v[i + 32] = a * s + b * c;
    }
}

struct Reference {
    std::span<const int32_t> tokens;
    std::map<std::pair<int, size_t>, Row> pools;
    size_t selected = 0, ties = 0, own_dropped = 0;

    const Row& pool(int layer, size_t b) {
        const auto [it, fresh] = pools.try_emplace({layer, b});
        if (!fresh) return it->second;
        Row mean{};
        for (size_t m = 0; m < 4; ++m) {
            const auto k = product(weights().at("indexer.k_proj"), 0, tokens[4 * b + m], 4 * b + m, layer);
            for (size_t i = 0; i < kWidth; ++i) mean[i] += k[i];
        }
        for (auto& x : mean) x /= 4;
        rms(mean, weights().at("indexer.k_norm"));
        rope(mean, 4 * b);
        return it->second = mean;
    }

    /// The attention's key set for the query at `position`.
    std::vector<bool> visible(int layer, size_t position) {
        std::vector<bool> keys(kCapacity);
        const size_t complete = (position + 1) / 4;
        if (complete <= 512) {
            std::fill_n(keys.begin(), position + 1, true);
            return keys;
        }
        std::array<Row, 4> q;
        for (size_t h = 0; h < 4; ++h) {
            q[h] = product(weights().at("indexer.q_proj"), h * kWidth, tokens[position], position, layer);
            rms(q[h], weights().at("indexer.q_norm"));
            rope(q[h], position);
        }
        std::vector<float> score(complete);
        for (size_t b = 0; b < complete; ++b) {
            const auto& k = pool(layer, b);
            float sum = 0;
            for (size_t h = 0; h < 4; ++h) {
                float dot = 0;
                for (size_t i = 0; i < kWidth; ++i) dot += q[h][i] * k[i];
                sum += std::max(0.0f, dot);
            }
            score[b] = sum * (1.0f / std::sqrt(128.0f));
        }
        std::vector<size_t> order(complete);
        std::iota(order.begin(), order.end(), size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return score[a] > score[b]; });
        ++selected;
        ties += score[order[511]] == score[order[512]];
        for (size_t i = 0; i < 512; ++i)
            for (size_t m = 0; m < 4; ++m) keys[4 * order[i] + m] = true;
        for (size_t k = 4 * complete; k <= position; ++k) keys[k] = true;
        own_dropped += !keys[position];
        return keys;
    }
};

// ---- A descriptor interpreter for exactly the indexer's operations.

struct Value {
    std::byte* data = nullptr;
    std::array<size_t, 4> nb{};
    std::array<int64_t, 4> ne{};
    int type = 0;

    std::byte* at(int64_t a, int64_t b = 0, int64_t c = 0) const {
        return data + a * nb[0] + b * nb[1] + c * nb[2];
    }
    template<class T>
    T load(int64_t a, int64_t b = 0, int64_t c = 0) const {
        T x;
        std::memcpy(&x, at(a, b, c), sizeof(T));
        return x;
    }
    float f(int64_t a, int64_t b = 0, int64_t c = 0) const {
        if (type == 0) return load<float>(a, b, c);
        TEST_REQUIRE(type == 1);
        const auto bits = load<uint16_t>(a, b, c);
        TEST_REQUIRE(bits == 0 || bits == kBlocked); // masks only
        return bits ? -std::numeric_limits<float>::infinity() : 0.0f;
    }
    template<class T>
    void store(T x, int64_t a, int64_t b = 0, int64_t c = 0) const {
        std::memcpy(at(a, b, c), &x, sizeof(T));
    }
};

template<size_t N>
void interpret(const std::array<hipep_backend_tensor_desc, N>& g, std::span<void*> bound) {
    std::array<Value, N> v;
    std::array<std::vector<std::byte>, N> own;
    TEST_REQUIRE(bound.size() == N);
    for (size_t i = 0; i < N; ++i) {
        const auto& t = g[i];
        auto& out = v[i];
        out.type = t.type;
        for (int d = 0; d < 4; ++d) out.nb[d] = t.nb[d], out.ne[d] = t.ne[d];
        const std::string_view op = t.op;
        if (t.role == HIPEP_BACKEND_ROLE_WEIGHT) {
            const auto& w = weights().at(t.name);
            TEST_REQUIRE(!bound[i] && t.type == 0 && static_cast<size_t>(t.ne[0]) == w.in &&
                         static_cast<size_t>(t.ne[1]) == w.out);
            out.data = reinterpret_cast<std::byte*>(const_cast<float*>(w.data.data()));
            continue;
        }
        if (t.role == HIPEP_BACKEND_ROLE_INPUT || t.exported) {
            TEST_REQUIRE(bound[i]);
            out.data = static_cast<std::byte*>(bound[i]);
            if (t.role == HIPEP_BACKEND_ROLE_INPUT) continue;
        } else {
            TEST_REQUIRE(!bound[i]);
        }
        if (op == "VIEW" || op == "RESHAPE") {
            TEST_REQUIRE(t.view_src >= 0 && !t.exported);
            if (op == "VIEW") { // HIP EP lowers only order-preserving unit-step slices
                const auto& from = g[t.view_src];
                for (int d = 0, at = 0; d < 4; ++d) {
                    if (t.ne[d] == 1) continue;
                    while (at < 4 && from.nb[at] != t.nb[d]) ++at;
                    TEST_REQUIRE(at++ < 4);
                }
            }
            out.data = v[t.view_src].data + t.view_offs;
            continue;
        }
        if (!t.exported) {
            own[i].resize(t.nb[3]);
            out.data = own[i].data();
        }
        const auto& a = v[t.src[0]];
        const auto n0 = t.ne[0], n1 = t.ne[1], n2 = t.ne[2];
        if (op == "MUL_MAT") {
            const auto& b = v[t.src[1]];
            TEST_REQUIRE(a.ne[0] == b.ne[0] && n0 == a.ne[1] && n1 == b.ne[1] && n2 == 1);
            for (int64_t m = 0; m < n0; ++m) {
                std::vector<std::pair<int64_t, float>> nonzero;
                for (int64_t k = 0; k < a.ne[0]; ++k)
                    if (const float x = a.f(k, m); x != 0) nonzero.emplace_back(k, x);
                for (int64_t r = 0; r < n1; ++r) {
                    float y = 0;
                    for (const auto& [k, x] : nonzero) y += x * b.f(k, r);
                    out.store(y, m, r);
                }
            }
        } else if (op == "ADD" || op == "MUL") {
            const auto& b = v[t.src[1]];
            for (int64_t z = 0; z < n2; ++z)
                for (int64_t y = 0; y < n1; ++y)
                    for (int64_t x = 0; x < n0; ++x) {
                        const float l = a.f(x, y, z), r = b.f(x % b.ne[0], y % b.ne[1], z % b.ne[2]);
                        out.store(op == "ADD" ? l + r : l * r, x, y, z);
                    }
        } else if (op == "SCALE") {
            TEST_REQUIRE(!t.op_params[1]);
            const float s = std::bit_cast<float>(t.op_params[0]);
            for (int64_t y = 0; y < n1; ++y)
                for (int64_t x = 0; x < n0; ++x) out.store(a.f(x, y) * s, x, y);
        } else if (op == "RMS_NORM") {
            const float eps = std::bit_cast<float>(t.op_params[0]);
            for (int64_t z = 0; z < n2; ++z)
                for (int64_t y = 0; y < n1; ++y) {
                    float sum = 0;
                    for (int64_t x = 0; x < n0; ++x) sum += a.f(x, y, z) * a.f(x, y, z);
                    const float inv = 1.0f / std::sqrt(sum / static_cast<float>(n0) + eps);
                    for (int64_t x = 0; x < n0; ++x) out.store(a.f(x, y, z) * inv, x, y, z);
                }
        } else if (op == "ROPE") {
            const auto& position = v[t.src[1]];
            const int dims = t.op_params[1];
            TEST_REQUIRE(t.op_params[2] == 2 && dims == 64 && position.ne[0] == n2);
            const float base = std::bit_cast<float>(t.op_params[5]), factor = std::bit_cast<float>(t.op_params[6]);
            for (int64_t z = 0; z < n2; ++z)
                for (int64_t y = 0; y < n1; ++y) {
                    for (int64_t x = 0; x < n0; ++x) out.store(a.f(x, y, z), x, y, z);
                    for (int64_t x = 0; x < dims / 2; ++x) {
                        const double theta = factor * position.load<int32_t>(z) *
                                             std::pow(static_cast<double>(base), -2.0 * x / dims);
                        const float c = static_cast<float>(std::cos(theta)), s = static_cast<float>(std::sin(theta));
                        const float l = a.f(x, y, z), r = a.f(x + dims / 2, y, z);
                        out.store(l * c - r * s, x, y, z);
                        out.store(l * s + r * c, x + dims / 2, y, z);
                    }
                }
        } else if (op == "LIGHTNING_INDEXER") {
            const auto &k = v[t.src[1]], &w = v[t.src[2]], &mask = v[t.src[3]];
            TEST_REQUIRE(a.ne[0] == k.ne[0] && k.ne[1] == 1 && k.ne[2] == n0 && w.ne[0] == a.ne[1] &&
                         mask.ne[0] == n0 && mask.ne[1] == n1 && a.ne[2] == n1);
            for (int64_t r = 0; r < n1; ++r)
                for (int64_t n = 0; n < n0; ++n) {
                    float score = 0;
                    for (int64_t h = 0; h < a.ne[1]; ++h) {
                        float dot = 0;
                        const auto* q = reinterpret_cast<const float*>(a.at(0, h, r));
                        const auto* key = reinterpret_cast<const float*>(k.at(0, 0, n));
                        for (int64_t d = 0; d < a.ne[0]; ++d) dot += q[d] * key[d];
                        score += w.f(h, r) * std::max(0.0f, dot);
                    }
                    out.store(score + mask.f(n, r), n, r);
                }
        } else if (op == "TOP_K") { // largest first, the lower index on a tie
            std::vector<int32_t> order(static_cast<size_t>(a.ne[0]));
            for (int64_t r = 0; r < n1; ++r) {
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(),
                                 [&](int32_t x, int32_t y) { return a.f(x, r) > a.f(y, r); });
                for (int64_t k = 0; k < n0; ++k) out.store(order[k], k, r);
            }
        } else if (op == "TOP_K_MASK") { // HIP EP's lowering: dead picks drop, then blocks and extra cells
            const auto &picks = v[t.src[1]], &scores = v[t.src[2]], &blocks = v[t.src[3]], &extra = v[t.src[4]];
            TEST_REQUIRE(a.ne[0] == n0 && a.ne[1] == 1 && picks.ne[1] == n1 && blocks.ne[1] == scores.ne[0]);
            for (int64_t r = 0; r < n1; ++r) {
                std::vector<bool> keep(static_cast<size_t>(n0));
                const auto mark = [&](int32_t cell) {
                    if (cell >= 0 && cell < n0) keep[cell] = true;
                };
                for (int64_t p = 0; p < picks.ne[0]; ++p) {
                    const auto pick = picks.load<int32_t>(p, r);
                    if (pick < 0 || pick >= blocks.ne[1] || !(scores.f(pick, r) > -std::numeric_limits<float>::infinity()))
                        continue;
                    for (int64_t m = 0; m < blocks.ne[0]; ++m) mark(blocks.load<int32_t>(m, pick));
                }
                for (int64_t e = 0; e < extra.ne[0]; ++e) mark(extra.load<int32_t>(e, r));
                for (int64_t c = 0; c < n0; ++c)
                    out.store(keep[c] ? a.load<uint16_t>(c) : kBlocked, c, r);
            }
        } else {
            TEST_REQUIRE(!"an indexer operation the interpreter does not know");
        }
    }
}

// ---- The fake split work behind the real decoder.

struct Disk {
    std::vector<std::byte> page = std::vector<std::byte>(kReadBytes);
    size_t issued[kReadSlots]{};
    uint64_t size(size_t shard) const { return shard ? 11520258240ULL : 15092736096ULL; }
    void submit(size_t i, size_t, uint64_t, size_t n) { issued[i] = n; }
    View take(size_t i, std::stop_token) const { return {page.data(), issued[i]}; }
    bool cancel_and_drain() noexcept { return true; }
};

struct Probe {
    Bytes memory;
    Reference reference{};
    std::stop_source* stop_at_select = nullptr;
    bool fail_pool = false;
    size_t compared = 0, wide = 0;

    Weights weights(int layer) const { return routed_weights(layer); }
    Drain zero(Bytes dst) {
        std::memset(dst.data(), 0, dst.size());
        return Drain::Complete;
    }
    Drain copy(Bytes dst, View src) {
        TEST_REQUIRE(dst.size() == src.size() &&
                     (dst.data() + dst.size() <= src.data() || src.data() + src.size() <= dst.data()));
        std::memcpy(dst.data(), src.data(), src.size());
        return Drain::Complete;
    }
    Drain upload(Bytes dst, View src) {
        TEST_REQUIRE(dst.size() == src.size() && src.size() <= kReadBytes);
        std::memcpy(dst.data(), src.data(), src.size());
        return Drain::Complete;
    }
    Drain expert(uint64_t, View) { return Drain::Complete; }
    Drain read_router(View, View, std::span<Pick> picks, std::stop_token) {
        for (size_t i = 0; i < picks.size(); ++i)
            picks[i] = {255 - static_cast<int>(i % 8), (i % 8 + 1) / 36.0f};
        return Drain::Complete;
    }
    Drain read_logits(View) { return Drain::Complete; }

    void check_pools(int layer, const std::byte* pools, size_t first, size_t end) {
        for (size_t b = first; b < end; ++b) {
            const auto& want = reference.pool(layer, b);
            for (size_t i = 0; i < kWidth; ++i) {
                float got;
                std::memcpy(&got, pools + (b * kWidth + i) * sizeof(float), sizeof(float));
                TEST_REQUIRE(std::abs(got - want[i]) <= 1e-5f);
            }
        }
    }

    Drain run(Split kind, int layer, const TextStep& step, std::span<void*> a) {
        using enum Split;
        const size_t rows = step.input().size(), past = step.past;
        // One-row steps below 4096 bind the 4096-key prefix, others the whole window.
        const size_t window = rows == 1 && past < 4096 ? 4096 : kCapacity;
        if (layer != 3 && layer != 39) return Drain::Complete; // two indexers suffice
        if (kind == AttentionMix) {
            auto* x = static_cast<std::byte*>(a[14]);
            for (size_t r = 0; r < rows; ++r)
                for (size_t f = 0; f < 2048; ++f) {
                    const float value = activation(step.tokens[past + r], past + r, layer, f);
                    std::memcpy(x + (r * 2048 + f) * sizeof(float), &value, sizeof(value));
                }
        } else if (kind == IndexKeys) {
            const auto g = lower_index_keys(rows);
            interpret(g, a);
        } else if (kind == IndexPool) {
            if (fail_pool) return Drain::Uncertain;
            const auto g = lower_index_pools();
            interpret(g, a);
            const auto* formed = static_cast<const std::byte*>(a[14]) - past / 4 * kWidth * sizeof(float);
            check_pools(layer, formed, past / 4, (past + rows) / 4);
        } else if (kind == IndexSelect) {
            if (stop_at_select) stop_at_select->request_stop();
            // Each row may score exactly the pools complete at its position.
            const auto* visible = static_cast<const std::byte*>(a[11]);
            for (size_t r = 0; r < rows; ++r)
                for (size_t p = 0; p < window / 4; ++p) {
                    uint16_t bits;
                    std::memcpy(&bits, visible + (r * (window / 4) + p) * sizeof(bits), sizeof(bits));
                    TEST_REQUIRE(bits == (p < (past + r + 1) / 4 ? 0 : kBlocked));
                }
            const auto g = lower_index_select(rows, window);
            check_pools(layer, static_cast<const std::byte*>(a[9]), 0, (past + rows) / 4);
            interpret(g, a);
        } else if (kind == Attention || kind == LongAttention) {
            TEST_REQUIRE((kind == LongAttention) == (past + rows > 2048));
            const size_t stride = kind == LongAttention ? window : 2048;
            const auto* mask = static_cast<const std::byte*>(a[30]);
            for (size_t r = 0; r < rows; ++r) {
                const size_t position = past + r;
                const auto want = kind == LongAttention ? reference.visible(layer, position) : std::vector<bool>{};
                for (size_t k = 0; k < stride; ++k) {
                    uint16_t bits;
                    std::memcpy(&bits, mask + (r * stride + k) * sizeof(bits), sizeof(bits));
                    const bool keep = want.empty() ? k <= position : want[k];
                    TEST_REQUIRE(bits == (keep ? 0 : kBlocked));
                }
                ++compared;
            }
            wide += kind == LongAttention ? rows : 0;
        }
        return Drain::Complete;
    }
};

constexpr size_t kArena = SerialDecoder<Disk, Probe>::bytes(33, kCapacity);
struct alignas(256) Arena { std::array<std::byte, kArena> data; };

/// Zero activations on [400, 800) and [2100, 2104): many tied pools, and one
/// query that ties everywhere so its own closing pool loses.
std::vector<int32_t> history(size_t fork = kCapacity) {
    std::vector<int32_t> tokens(kCapacity);
    for (size_t p = 0; p < kCapacity; ++p) {
        tokens[p] = static_cast<int32_t>((p * 7919 + (p < fork ? 17 : 20)) % 5000 + 1);
        if ((p >= 400 && p < 800) || (p >= 2100 && p < 2104)) tokens[p] = 0;
    }
    return tokens;
}

struct Run {
    SerialDecoder<Disk, Probe>& decoder;
    std::span<const int32_t> tokens;
    size_t past = 0;

    Drain tile(size_t rows, bool replay = false, std::stop_token stop = {}) {
        const auto phase = rows == 1 && past ? Phase::Decode : Phase::Prefill;
        const bool logits = !replay;
        const TextStep step{phase, kPlans.select(phase, rows), tokens.first(past + rows), past, replay, logits};
        const auto rc = decoder.run(step, Condition::Normal, stop);
        if (rc == Drain::Complete) past += rows;
        return rc;
    }
    void prefill(size_t end, bool replay = false) {
        // Uneven chunks: every carry of an incomplete pool into a tile.
        constexpr std::array<size_t, 7> chunks{33, 33, 1, 2, 3, 33, 5};
        for (size_t i = 0; past < end; ++i)
            TEST_REQUIRE(tile(std::min(chunks[i % chunks.size()], end - past), replay) == Drain::Complete);
    }
};

void boundary() {
    auto arena = std::make_unique_for_overwrite<Arena>();
    Probe probe{arena->data};
    ReadQueue<Disk> reader;
    SerialDecoder decoder(kPlans, Layout::D1io, reader, probe, arena->data, Bytes{}, kCapacity);
    const auto tokens = history();
    probe.reference.tokens = tokens;
    for (size_t start = 2048; start <= 2051; ++start) {
        Run run{decoder, tokens};
        run.prefill(start);
        const auto wide = probe.wide;
        TEST_REQUIRE(run.tile(2052 - start) == Drain::Complete);
        TEST_REQUIRE(probe.wide - wide == 2 * (2052 - start));
        for (int i = 0; i < 5; ++i) TEST_REQUIRE(run.tile(1) == Drain::Complete);
    }
    TEST_REQUIRE(probe.reference.selected && probe.reference.ties);
}

void selection() {
    auto arena = std::make_unique_for_overwrite<Arena>();
    Probe probe{arena->data};
    ReadQueue<Disk> reader;
    SerialDecoder decoder(kPlans, Layout::D1io, reader, probe, arena->data, Bytes{}, kCapacity);
    const auto first = history(), fork = history(1000);
    probe.reference.tokens = first;
    Run run{decoder, first};
    run.prefill(2300);
    for (int i = 0; i < 9; ++i) TEST_REQUIRE(run.tile(1) == Drain::Complete);
    TEST_REQUIRE(probe.reference.selected > 100 && probe.reference.ties && probe.reference.own_dropped);
    std::cout << "rows compared " << probe.compared << ", wide " << probe.wide << ", selected "
              << probe.reference.selected << ", tied cutoffs " << probe.reference.ties << ", own pool dropped "
              << probe.reference.own_dropped << '\n';
    // A forked replay rebuilds every key and pool from position zero.
    probe.reference.tokens = fork;
    probe.reference.pools.clear();
    Run replay{decoder, fork};
    replay.prefill(2120, true);
    TEST_REQUIRE(replay.tile(1) == Drain::Complete);
}

void window_step() {
    auto arena = std::make_unique_for_overwrite<Arena>();
    Probe probe{arena->data};
    ReadQueue<Disk> reader;
    SerialDecoder decoder(kPlans, Layout::D1io, reader, probe, arena->data, Bytes{}, kCapacity);
    const auto tokens = history();
    probe.reference.tokens = tokens;
    Run run{decoder, tokens};
    run.prefill(4094);
    const auto wide = probe.wide;
    // Positions 4094 and 4095 bind the 4K prefix, 4096 on the whole window.
    // The first pool beyond the prefix (index 1024) completes at 4099.
    for (int i = 0; i < 8; ++i) TEST_REQUIRE(run.tile(1) == Drain::Complete);
    TEST_REQUIRE(probe.wide - wide == 2 * 8);
}

void interruption() {
    auto arena = std::make_unique_for_overwrite<Arena>();
    Probe probe{arena->data};
    ReadQueue<Disk> reader;
    SerialDecoder decoder(kPlans, Layout::D1io, reader, probe, arena->data, Bytes{}, kCapacity);
    const auto tokens = history();
    probe.reference.tokens = tokens;
    Run run{decoder, tokens};
    run.prefill(2070);
    std::stop_source stop;
    probe.stop_at_select = &stop;
    TEST_REQUIRE(run.tile(3, false, stop.get_token()) == Drain::Cancelled);
    probe.stop_at_select = nullptr;
    RequireThrows<std::invalid_argument>([&] { run.tile(3); }); // only a fresh prefix after a cancel
    Run again{decoder, tokens};
    again.prefill(2075);
    probe.fail_pool = true;
    TEST_REQUIRE(again.tile(8) == Drain::Uncertain);
    probe.fail_pool = false;
    RequireThrows<std::logic_error>([&] { again.tile(1); });
    // The window itself bounds the history.
    const auto create = [&](size_t capacity) {
        SerialDecoder d(kPlans, Layout::D1io, reader, probe, arena->data, Bytes{}, capacity);
    };
    // Outside the indexed range, not a multiple of 256, larger than the arena.
    for (size_t bad : {size_t{2051}, size_t{2052}, kCapacity + 256})
        RequireThrows<std::invalid_argument>([&] { create(bad); });
}
} // namespace

int main() {
    RunTest(boundary, "2048+4, 2049+3, 2050+2 and 2051+1 match the reference selection, then decode");
    RunTest(selection, "uneven prefill, decode and a forked replay: pools and masks match the reference");
    RunTest(window_step, "one-row masks move from the 4K prefix to the whole window at 4096 keys");
    RunTest(interruption, "cancel or uncertainty in the indexer, fresh state on retry, bounded window");
}

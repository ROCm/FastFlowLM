/// \file kernels.hpp
/// \brief Run the recurrent, mixer, router and expert splits on FLM's own HIP kernels.
#pragma once

#include "models/qwen4/adaptive/activation.hpp"
#include "models/qwen4/adaptive/hip_transfers.hpp"
#include "models/qwen4/adaptive/layout.hpp"

#include <vector>

namespace flm::qwen4::adaptive {

enum class Kernel : size_t {
    Quantize, SwigluEarly, SwigluLate, ProjectEarly, ProjectLate, AddRoutes,
    DenseQkv, DenseZ, DenseGdnOut, DenseSharedIn, DenseSharedOut,
    MixNormalize, MixDown, MixUp,
    CausalConv, GdnGates, GdnUnits, GdnRule, GdnJoin,
    SharedSwiglu, SharedJoin, Combine, RouterLogits, RouterTop
};
/// Their names in kernel_source(), in the same order.
inline constexpr std::array kKernelNames{
    "quantize", "swiglu_early", "swiglu_late", "project_early", "project_late", "add_routes",
    "dense_qkv", "dense_z", "dense_gdn_out", "dense_shared_in", "dense_shared_out",
    "mix_normalize", "mix_down", "mix_up",
    "causal_conv", "gdn_gates", "gdn_units", "gdn_rule", "gdn_join",
    "shared_swiglu", "shared_join", "combine", "router_logits", "router_top"};
static_assert(kKernelNames.size() == static_cast<size_t>(Kernel::RouterTop) + 1);

/// Borrowed from the owner of the module and the memory through final drain.
struct KernelBinding {
    decltype(&hipModuleLaunchKernel) launch;
    std::array<hipFunction_t, kKernelNames.size()> code;
    DeviceRange scratch;
};

/// The routes of one tile, by expert slot. An entry is up to eight of a slot's
/// routes; `members` are route indices.
struct RouteTable {
    struct Entry {
        int32_t slot, first, count, chunks, index;
    };
    static constexpr size_t tokens = 8; // G in kernel_source()
    std::vector<Entry> entries;
    std::vector<int32_t> members;

    explicit RouteTable(std::span<const int32_t> slots) : members(slots.size()) {
        std::array<int32_t, kLateSlots + 1> next{}; // first the counts, then each slot's place
        for (const auto slot : slots) {
            if (slot < 0 || slot >= kLateSlots) throw std::invalid_argument("invalid Qwen4 route slot");
            ++next[slot + 1];
        }
        for (int32_t slot = 0; slot < kLateSlots; ++slot) {
            const auto count = next[slot + 1], chunks = static_cast<int32_t>((count + tokens - 1) / tokens);
            for (int32_t i = 0; i < chunks; ++i) entries.push_back({slot, next[slot], count, chunks, i});
            next[slot + 1] += next[slot];
        }
        for (size_t route = 0; route < slots.size(); ++route) members[next[slots[route]]++] = static_cast<int32_t>(route);
    }
};

/// The same split boundaries, weights and buffers as the HIP EP graphs. Every
/// launch joins the one ordered stream of HipTransfers and may still run on
/// return. All splits share the scratch, which that order makes safe.
class HipKernels {
    static constexpr size_t kTokens = 8;                          // W in kernel_source()
    static constexpr size_t kSwigluGroups = 4, kProjectGroups = 8; // for one entry, as there

    struct Scratch {
        const DeviceRange& all;
        size_t used = 0;
        void* take(size_t bytes) {
            auto* p = all.at(used, bytes);
            used += (bytes + 255) & ~size_t{255};
            return p;
        }
    };
    struct Groups { void *q, *s; }; // 8-bit values and a scale for each 32

public:
    /// The routed split needs the most.
    static constexpr size_t scratch_bytes(size_t rows) {
        return rows * (2048 + 256 + 8 * (2048 + 512 + 64 + 8192 + sizeof(RouteTable::Entry) + sizeof(int32_t))) + 8 * 256;
    }
    static bool handles(Split kind) {
        switch (kind) {
        case Split::AttentionMix: case Split::FfnMix: case Split::Combine: case Split::Router: case Split::Routed:
        case Split::Shared: case Split::GdnConv: case Split::GdnUpdate: case Split::GdnOutput: return true;
        default: return false;
        }
    }

    HipKernels(HipTransfers& io, const KernelBinding& binding, Layout layout, size_t rows)
        : io_(io), binding_(binding), layout_(layout), rows_(rows) {
        if (!binding.launch || std::ranges::any_of(binding.code, [](auto f) { return !f; }) || !rows ||
            rows > TextPlans::max_rows || binding.scratch.size() < scratch_bytes(rows))
            throw std::invalid_argument("incomplete Qwen4 kernels");
    }

    /// The slots of the next Routed split, in token then router order.
    void routes(std::span<const int32_t> slots) { table_.emplace(slots); }

    Drain run(Split kind, int layer, size_t rows, std::span<void* const> a) {
        if (!handles(kind) || !rows || rows > rows_) throw std::invalid_argument("wrong Qwen4 kernel split");
        Scratch scratch{binding_.scratch};
        const int n = static_cast<int>(rows);
        const auto done = [](bool complete) { return complete ? Drain::Complete : Drain::Uncertain; };
        Groups x{}; // the 2048 mixed features of a token
        const auto input = [&](void* values) { return quantize(scratch, rows * 2048, values, x); };
        switch (kind) {
        case Split::AttentionMix: case Split::FfnMix: {
            void *residual = a[0], *gamma = a[2], *post = a[17], *inverse = scratch.take(rows * 16);
            Groups wide{scratch.take(rows * 8192), scratch.take(rows * 1024)}, narrow{};
            void* low = scratch.take(rows * 1024);
            return done(launch(Kernel::MixNormalize, rows * 4, residual, gamma, inverse, wide.q, wide.s) &&
                        dense<4, 8>(Kernel::MixDown, 8192, 260, rows, a[5], wide, low, post) &&
                        quantize(scratch, rows * 256, low, narrow) &&
                        launch(Kernel::MixUp, chunks(rows) * 64, a[11], narrow.q, narrow.s, residual,
                               gamma, inverse, a[14], n));
        }
        case Split::GdnConv: {
            void* raw = scratch.take(rows * 8192 * 4);
            return done(input(a[1]) && dense(Kernel::DenseQkv, 2048, 8192, rows, a[0], x, raw) &&
                        launch(Kernel::CausalConv, (rows + 3) * (8192 / 256), raw, a[3], a[4], a[5], n));
        }
        case Split::GdnUpdate: {
            void *gates = scratch.take(rows * 64 * 4), *units = scratch.take(rows * 4096 * 4);
            return done(input(a[16]) && dense<8, 4>(Kernel::GdnGates, 2048, 64, rows, a[15], x, a[25], a[28], gates) &&
                        launch(Kernel::GdnUnits, rows * 4, a[0], units) &&
                        launch(Kernel::GdnRule, 32 * 128 / 4 / 8, units, gates, a[0], a[31], a[32], n));
        }
        case Split::GdnOutput: {
            void* z = scratch.take(rows * 4096 * 4);
            const Groups joined{scratch.take(rows * 4096), scratch.take(rows * 512)};
            return done(input(a[1]) && dense(Kernel::DenseZ, 2048, 4096, rows, a[0], x, z) &&
                        launch(Kernel::GdnJoin, rows * 4, a[4], a[6], z, joined.q, joined.s) &&
                        dense(Kernel::DenseGdnOut, 4096, 2048, rows, a[10], joined, a[11]));
        }
        case Split::Combine: return done(launch(Kernel::Combine, rows * (8192 / 256), a[0], a[1], a[2], a[3]));
        case Split::Router: {
            void* logits = scratch.take(rows * 1024);
            return done(launch(Kernel::RouterLogits, chunks(rows) * 8, a[0], a[1], logits, n) &&
                        launch(Kernel::RouterTop, (rows + 7) / 8, logits, a[4], a[9], n));
        }
        case Split::Shared: {
            void *gate = scratch.take(rows * 2048), *up = scratch.take(rows * 2048), *out = scratch.take(rows * 8192);
            const Groups hidden{scratch.take(rows * 512), scratch.take(rows * 64)};
            return done(input(a[1]) && dense(Kernel::DenseSharedIn, 2048, 512, rows, a[0], x, gate) &&
                        dense(Kernel::DenseSharedIn, 2048, 512, rows, a[3], x, up) &&
                        launch(Kernel::SharedSwiglu, rows * 2, gate, up, hidden.q, hidden.s) &&
                        dense(Kernel::DenseSharedOut, 512, 2048, rows, a[6], hidden, out) &&
                        launch(Kernel::SharedJoin, rows, a[8], a[1], out, a[14], a[15]));
        }
        default: return routed(scratch, layer, rows, a);
        }
    }

private:
    static constexpr size_t chunks(size_t rows) { return (rows + kTokens - 1) / kTokens; }

    // Every kernel runs in groups of 256 threads. HIP copies the arguments.
    template<class... Args>
    bool launch(Kernel kernel, size_t groups, Args... args) {
        static_assert(((std::is_same_v<Args, void*> || std::is_same_v<Args, int> || std::is_same_v<Args, size_t>) && ...));
        void* list[]{&args...};
        return io_.submit([&] {
            return binding_.launch(binding_.code[static_cast<size_t>(kernel)], static_cast<unsigned>(groups), 1, 1, 256, 1,
                                   1, 0, nullptr, list, nullptr);
        }) == Drain::Complete;
    }
    bool quantize(Scratch& scratch, size_t values, void* from, Groups& to) {
        to = {scratch.take(values), scratch.take(values / 8)};
        return launch(Kernel::Quantize, values / 256, from, to.q, to.s);
    }
    // [columns][width] weights. A group takes Tokens tokens, and with each of
    // its waves (halves, when a row has only 16 blocks of 32) Columns columns.
    // Eight groups pass the same columns together: more would push their
    // activations out of the cache.
    template<size_t Tokens = kTokens, size_t Columns = 16, class... Out>
    bool dense(Kernel kernel, size_t width, size_t columns, size_t rows, void* weights, const Groups& x, Out... out) {
        const auto parts = (rows + Tokens - 1) / Tokens, run = std::min<size_t>(8, parts);
        const auto span = Columns * (256 / std::min<size_t>(32, width / 32));
        return launch(kernel, (parts + run - 1) / run * run * ((columns + span - 1) / span), weights, x.q, x.s, out...,
                      static_cast<int>(rows), static_cast<int>(run));
    }

    Drain routed(Scratch& scratch, int layer, size_t rows, std::span<void* const> a) {
        const auto table = std::exchange(table_, {});
        const size_t routes = rows * 8;
        if (!table || table->members.size() != routes) throw std::logic_error("missing Qwen4 routes");
        const bool early = layout_.group(layer) == RoutedGroup::Early;
        const size_t pair = (early ? kIq2PlaneBytes : kIq3xxsPlaneBytes) / kExpertsPerLayer;
        const size_t down = (early ? kIq3xxsPlaneBytes : kIq3sPlaneBytes) / kExpertsPerLayer;
        const auto n = table->entries.size();
        const auto entry_bytes = std::as_bytes(std::span(table->entries)), member_bytes = std::as_bytes(std::span(table->members));
        void *entries = scratch.take(routes * sizeof(RouteTable::Entry)), *members = scratch.take(routes * sizeof(int32_t));
        void *hidden = scratch.take(routes * 512 * 4), *part = scratch.take(routes * 2048 * 4);
        Groups x{}, h{};
        auto rc = io_.upload(entries, entry_bytes);
        if (rc == Drain::Complete) rc = io_.upload(members, member_bytes);
        if (rc != Drain::Complete) return rc;
        return quantize(scratch, rows * 2048, a[1], x) &&
                       launch(early ? Kernel::SwigluEarly : Kernel::SwigluLate, n * kSwigluGroups, entries, members,
                              a[0], a[4], pair, x.q, x.s, hidden) &&
                       quantize(scratch, routes * 512, hidden, h) &&
                       launch(early ? Kernel::ProjectEarly : Kernel::ProjectLate, n * kProjectGroups, entries,
                              members, a[7], down, h.q, h.s, a[9], part) &&
                       launch(Kernel::AddRoutes, rows * 8, part, a[25])
                   ? Drain::Complete : Drain::Uncertain;
    }

    HipTransfers& io_;
    const KernelBinding binding_;
    const RoutedLayout layout_;
    const size_t rows_;
    std::optional<RouteTable> table_;
};

} // namespace flm::qwen4::adaptive
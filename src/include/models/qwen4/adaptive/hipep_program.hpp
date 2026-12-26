/// \file hipep_program.hpp
/// \brief Exact HIP EP handles for a single admitted generation. Never compile on a text step.
#pragma once

#include "models/qwen4/adaptive/activation.hpp"
#include "models/qwen4/adaptive/hipep_indexer.hpp"
#include "models/qwen4/adaptive/hipep_ir.hpp"
#include "models/qwen4/adaptive/hipep_mixer.hpp"
#include "models/qwen4/adaptive/hipep_ple.hpp"
#include "models/qwen4/adaptive/hipep_recurrent.hpp"
#include "models/qwen4/adaptive/layout.hpp"

#include <map>
#include <stop_token>
#include <string>
#include <tuple>

namespace flm::qwen4::adaptive {

/// Borrow a qualified module and context through final drain. This interface
/// cannot open a context, enumerate devices or discover or load a library.
struct HipepApi {
    hipep_backend_ctx* context;
    decltype(&hipep_backend_abi_version) version;
    decltype(&hipep_backend_supports) supports;
    decltype(&hipep_backend_find) find;
    decltype(&hipep_backend_compile) compile;
    decltype(&hipep_backend_run) run;
    // Per preparation, supplied by the admitted owner. A validated warm
    // cache gets zero. find() can still JIT-load code, and one compile()
    // can try both dynamic and fixed shapes. Not a time or memory bound.
    size_t max_compile_calls = 0;
};

class HipepProgram {
    struct Code {
        hipep_backend_code* handle = nullptr;
        size_t count = 0;
        uint64_t external = 0;
    };
    using Key = std::tuple<Split, int, size_t>; // operation, routed plane class, concrete row count

    static void check_stop(std::stop_token stop) {
        if (stop.stop_requested()) throw std::runtime_error("Qwen4 program preparation cancelled");
    }

    static Code prepare(HipepApi& api, const auto& graph, std::stop_token stop) {
        check_stop(stop);
        auto desc = describe_split(graph);
        uint64_t external = 0;
        static_assert(std::tuple_size_v<std::remove_cvref_t<decltype(graph)>> <= 64);
        for (size_t i = 0; i < graph.size(); ++i) {
            const auto& t = graph[i];
            if (t.role != HIPEP_BACKEND_ROLE_NODE || t.exported)
                external |= uint64_t{1} << i;
            if (!t.in_split) continue;
            desc.n_tensors = i + 1; // supports() checks the last operation
            if (api.supports(api.context, &desc) != 1)
                throw std::runtime_error(std::string("unsupported Qwen4 split operation: ") + t.op);
            check_stop(stop);
        }
        desc.n_tensors = graph.size();
        int status = HIPEP_BACKEND_STATUS_INVALID;
        auto* code = api.find(api.context, &desc, &status);
        check_stop(stop);
        if (!code && status == HIPEP_BACKEND_STATUS_NOT_COMPILED) {
            if (!api.max_compile_calls)
                throw std::runtime_error("Qwen4 HIP EP cache miss outside compile allowance");
            --api.max_compile_calls;
            code = api.compile(api.context, &desc, 1, &status);
            check_stop(stop);
        }
        if (!code || status != HIPEP_BACKEND_STATUS_READY)
            throw std::runtime_error("Qwen4 HIP EP split not ready: " + std::to_string(status));
        return {code, graph.size(), external};
    }

    Drain invoke(const Code& code, std::span<void*> data) {
        if (locked_) throw std::logic_error("Qwen4 HIP EP unavailable");
        if (data.size() != code.count) throw std::invalid_argument("wrong Qwen4 split arity");
        for (size_t i = 0; i < data.size(); ++i)
            if (bool(data[i]) != bool(code.external & (uint64_t{1} << i)))
                throw std::invalid_argument("wrong Qwen4 external binding");
        // The EP owns its stream. Even a failed call may have submitted work.
        locked_ = true;
        if (run_(code.handle, data.data(), nullptr) != 0) return Drain::Uncertain;
        locked_ = false;
        return Drain::Complete;
    }

public:
    /// With `kernels`, HipKernels runs its splits and they get no graph here.
    HipepProgram(HipepApi api, Layout layout, TextPlans plans, std::stop_token stop,
                 size_t capacity = attention_capacity, bool kernels = false)
        : layout_(layout), plans_(plans), capacity_(capacity), run_(api.run) {
        if (!plans.valid() || !valid_context(capacity) || !api.context || !api.version || !api.supports ||
            !api.find || !api.compile || !api.run)
            throw std::invalid_argument("incomplete Qwen4 HIP EP preparation");
        check_stop(stop);
        if (api.version() != HIPEP_BACKEND_ABI_VERSION)
            throw std::runtime_error("incompatible Qwen4 HIP EP ABI");
        const bool indexed = needs_indexer(capacity);
        projection_ = prepare(api, lower_ple_prepare(PleTile::Projection), stop);
        taps_ = prepare(api, lower_ple_prepare(PleTile::Taps), stop);
        if (indexed) index_key_ = prepare(api, lower_ple_prepare(PleTile::IndexKey), stop);
        const auto add = [&](Split kind, size_t n, const auto& graph, int group = 0) {
            codes_.emplace(Key{kind, group, n}, prepare(api, graph, stop));
        };
        add(Split::Head, 1, lower_output_head());
        if (indexed) {
            add(Split::IndexPool, 1, lower_index_pools(), pool_group(1));
            for (size_t n = plans.rows; n > 33; n = plans.narrower(n))
                add(Split::IndexPool, 1, lower_index_pools(pool_group(n)), pool_group(n));
            // One-row steps bind a cache prefix; the group key is its size.
            for (size_t w = row_window(1, capacity); w < capacity; w *= 2) {
                add(Split::IndexSelect, 1, lower_index_select(1, w), static_cast<int>(w));
                add(Split::LongAttention, 1, lower_attention(1, w), static_cast<int>(w));
            }
        }
        // Ask for the largest shape first to allow dynamic code reuse. Even
        // when code is shared, a handle retains one concrete description.
        for (size_t n = plans.rows; n; n = plans.narrower(n)) {
            add(Split::Token, n, lower_iq4_tile(2048, plans.rows, 4 * n));
            add(Split::Ple, n, lower_iq4_tile(128, 16 * plans.rows, 16 * n));
            add(Split::PleGate, n, lower_ple_gate(n));
            add(Split::PleConv, n, lower_ple_conv(n));
            add(Split::PleJoin, n, lower_ple_join(n));
            add(Split::Attention, n, lower_attention(n));
            if (indexed) {
                add(Split::IndexKeys, n, lower_index_keys(n));
                add(Split::IndexSelect, n, lower_index_select(n, capacity));
                add(Split::LongAttention, n, lower_attention(n, capacity));
            }
            if (kernels) continue;
            add(Split::AttentionMix, n, lower_hc_mix(n));
            add(Split::Combine, n, lower_hc_combine(n));
            add(Split::GdnConv, n, lower_gdn_conv(n));
            add(Split::GdnUpdate, n, lower_gdn_update(n));
            add(Split::GdnOutput, n, lower_gdn_output(n));
            add(Split::Router, n, lower_router(n));
            add(Split::Shared, n, lower_shared_join(n));
            for (auto group : layout_.groups()) {
                const int layer = static_cast<int>(group);
                add(Split::Routed, n, lower_routed(layout, layer, n), layer);
            }
        }
    }
    /// The graphs prepared by the constructor, one compile call for each.
    static size_t compile_budget(Layout layout, const TextPlans& plans, size_t capacity = attention_capacity,
                                 bool kernels = false) {
        const auto widths = plans.widths();
        size_t n = RoutedLayout(layout).compile_budget(widths);
        if (kernels) n -= widths * (7 + RoutedLayout(layout).groups().size());
        if (!needs_indexer(capacity)) return n;
        n += 2 + 3 * widths; // one load tile and the pools; keys, selection and attention per width
        for (size_t w = plans.rows; w > 33; w = plans.narrower(w)) ++n; // wide pools
        for (size_t w = row_window(1, capacity); w < capacity; w *= 2) n += 2;
        return n;
    }
    HipepProgram(const HipepProgram&) = delete;
    HipepProgram& operator=(const HipepProgram&) = delete;

    Drain widen(PleTile tile, void* src, void* dst) {
        if (tile != PleTile::Projection && tile != PleTile::Taps && !(tile == PleTile::IndexKey && index_key_.handle))
            throw std::invalid_argument("unknown Qwen4 tile");
        std::array<void*, 2> data{src, dst};
        return invoke(tile == PleTile::Projection ? projection_ : tile == PleTile::Taps ? taps_ : index_key_, data);
    }

    Drain run(Split kind, int layer, const TextStep& step, std::span<void*> data) {
        if (step.past >= step.tokens.size() || step.input().size() > plans_.rows ||
            (step.phase != Phase::Decode && step.phase != Phase::Prefill) ||
            (step.phase == Phase::Decode && step.input().size() != 1) ||
            step.plan != plans_.select(step.phase, step.input().size()))
            throw std::invalid_argument("wrong Qwen4 split plan");
        if (kind == Split::FfnMix) kind = Split::AttentionMix;
        const bool single = kind == Split::Head || kind == Split::IndexPool; // fixed shape
        const auto rows = single ? 1 : step.input().size();
        int group = kind == Split::Routed ? static_cast<int>(layout_.group(layer)) :
                    kind == Split::IndexPool ? pool_group(step.input().size()) : 0;
        if (rows == 1 && (kind == Split::IndexSelect || kind == Split::LongAttention)) {
            const auto window = row_window(step.past + 1, capacity_);
            if (window < capacity_) group = static_cast<int>(window);
        }
        if ((kind == Split::Attention || kind == Split::LongAttention) && data.size() == 39 &&
            (data[19] != data[20] || data[23] != data[24]))
            throw std::invalid_argument("invalid Qwen4 KV donation");
        return invoke(codes_.at({kind, group, rows}), data);
    }

private:
    static int pool_group(size_t rows) { return static_cast<int>(index_pools_per_tile(rows)); }

    const RoutedLayout layout_;
    const TextPlans plans_;
    const size_t capacity_;
    const decltype(&hipep_backend_run) run_;
    std::map<Key, Code> codes_;
    Code projection_, taps_, index_key_;
    bool locked_ = false;
};

} // namespace flm::qwen4::adaptive

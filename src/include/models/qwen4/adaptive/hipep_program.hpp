/// \file hipep_program.hpp
/// \brief Exact HIP EP handles for a single admitted generation. Never compile on a text step.
#pragma once

#include "models/qwen4/adaptive/activation.hpp"
#include "models/qwen4/adaptive/hipep_ir.hpp"
#include "models/qwen4/adaptive/hipep_mixer.hpp"
#include "models/qwen4/adaptive/hipep_ple.hpp"
#include "models/qwen4/adaptive/hipep_recurrent.hpp"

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
    HipepProgram(HipepApi api, Layout layout, TextPlans plans, std::stop_token stop)
        : layout_(layout), plans_(plans), run_(api.run) {
        if (!plans.valid() || (layout != Layout::D1io && layout != Layout::Cio) || !api.context ||
            !api.version || !api.supports || !api.find || !api.compile || !api.run)
            throw std::invalid_argument("incomplete Qwen4 HIP EP preparation");
        check_stop(stop);
        if (api.version() != HIPEP_BACKEND_ABI_VERSION)
            throw std::runtime_error("incompatible Qwen4 HIP EP ABI");
        projection_ = prepare(api, lower_ple_prepare(PleTile::Projection), stop);
        taps_ = prepare(api, lower_ple_prepare(PleTile::Taps), stop);
        const auto add = [&](Split kind, size_t n, const auto& graph, int group = 0) {
            codes_.emplace(Key{kind, group, n}, prepare(api, graph, stop));
        };
        add(Split::Token, 1, lower_iq4_window(Iq4Window::token(0)));
        add(Split::Ple, 1, lower_iq4_window(Iq4Window::ple({})));
        add(Split::Head, 1, lower_output_head());
        // Ask for the largest shape first to allow dynamic code reuse. Even
        // when code is shared, a handle retains one concrete description.
        for (size_t n = plans.rows; n; --n) {
            add(Split::PleGate, n, lower_ple_gate(n));
            add(Split::PleConv, n, lower_ple_conv(n));
            add(Split::PleJoin, n, lower_ple_join(n));
            add(Split::AttentionMix, n, lower_hc_mix(n));
            add(Split::Combine, n, lower_hc_combine(n));
            add(Split::Attention, n, lower_attention(n));
            add(Split::GdnConv, n, lower_gdn_conv(n));
            add(Split::GdnUpdate, n, lower_gdn_update(n));
            add(Split::GdnOutput, n, lower_gdn_output(n));
            add(Split::Router, n, lower_router(n));
            add(Split::Shared, n, lower_shared_join(n));
            add(Split::Routed, n, lower_routed(layout, 0, n));
            add(Split::Routed, n, lower_routed(layout, 8, n), 8);
            if (layout == Layout::Cio) add(Split::Routed, n, lower_routed(layout, 39, n), 39);
        }
    }
    HipepProgram(const HipepProgram&) = delete;
    HipepProgram& operator=(const HipepProgram&) = delete;

    Drain widen(PleTile tile, void* src, void* dst) {
        if (tile != PleTile::Projection && tile != PleTile::Taps)
            throw std::invalid_argument("unknown Qwen4 tile");
        std::array<void*, 2> data{src, dst};
        return invoke(tile == PleTile::Projection ? projection_ : taps_, data);
    }

    Drain run(Split kind, int layer, const TextStep& step, std::span<void*> data) {
        if (step.past >= step.tokens.size() || step.input().size() > plans_.rows ||
            (step.phase != Phase::Decode && step.phase != Phase::Prefill) ||
            (step.phase == Phase::Decode && step.input().size() != 1) ||
            step.plan != plans_.select(step.phase, step.input().size()))
            throw std::invalid_argument("wrong Qwen4 split plan");
        if (kind == Split::FfnMix) kind = Split::AttentionMix;
        const bool single = kind == Split::Head || kind == Split::Token || kind == Split::Ple;
        const auto rows = single ? 1 : step.input().size();
        int group = 0;
        if (kind == Split::Routed) {
            if (layer < 0 || layer >= 40) throw std::invalid_argument("invalid routed layer");
            group = layer < 8 ? 0 : layout_ == Layout::Cio && layer >= 36 ? 39 : 8;
        }
        if (kind == Split::Attention && data.size() == 39 && (data[19] != data[20] || data[23] != data[24]))
            throw std::invalid_argument("invalid Qwen4 KV donation");
        return invoke(codes_.at({kind, group, rows}), data);
    }

private:
    const Layout layout_;
    const TextPlans plans_;
    const decltype(&hipep_backend_run) run_;
    std::map<Key, Code> codes_;
    Code projection_, taps_;
    bool locked_ = false;
};

} // namespace flm::qwen4::adaptive

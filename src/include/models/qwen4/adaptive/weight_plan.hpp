/// \file weight_plan.hpp
/// \brief Map the pinned GGUF directory to the external slots of the FLM split IR.
#pragma once

#include "models/qwen4/adaptive/activation.hpp"
#include "models/qwen4/adaptive/directory.hpp"
#include "models/qwen4/adaptive/hipep_indexer.hpp"
#include "models/qwen4/adaptive/hipep_ir.hpp"
#include "models/qwen4/adaptive/hipep_mixer.hpp"
#include "models/qwen4/adaptive/hipep_recurrent.hpp"
#include "models/qwen4/adaptive/layout.hpp"
#include "models/qwen4/adaptive/weight_load.hpp"

#include <map>

namespace flm::qwen4::adaptive {

/// Byte offsets, not device addresses. The hot bank is a separate allocation.
/// Bind the prepared generation once; do not look up file names per token.
class WeightPlan {
public:
    struct Operand {
        size_t index;
        bool bank;
        uint64_t offset, bytes;
    };
    using Key = std::pair<Split, int>;

    /// Ten indexers past the dense window: BF16 K [2048,128] and Q [2048,512]
    /// widened to F32, plus two F32 [128] norms.
    static constexpr uint64_t indexer_bytes = 10 * (2 * 524288ULL + 2 * 2097152ULL + 2 * 512);

    static constexpr uint64_t bytes(Layout layout, size_t capacity = attention_capacity) {
        // Includes 60 half-alignment gaps for 128-byte recurrent vectors.
        return 1859185152ULL + 60 * 128 + sizeof(gdn_l2_scale) + RoutedLayout(layout).resident_bytes() +
               (needs_indexer(capacity) ? indexer_bytes : 0);
    }

    WeightPlan(const GgufDirectory& directory, Layout layout, size_t capacity = attention_capacity)
        : layout_(layout), capacity_(capacity) {
        if (!valid_context(capacity)) throw std::invalid_argument("invalid Qwen4 context");
        const auto limit = bytes(layout, capacity);
        std::map<std::string_view, const Weight*> unused;
        for (const auto& w : directory.records())
            if (!unused.emplace(w.name, &w).second) throw std::invalid_argument("duplicate Qwen4 tensor");
        const auto take = [&](std::string_view name) -> const Weight& {
            auto node = unused.extract(name);
            if (!node) throw std::invalid_argument("missing Qwen4 tensor: " + std::string(name));
            return *node.mapped();
        };
        // Whole resident layers come last, each one block of kLateLayerBytes,
        // so that every block can be a separate device allocation.
        const auto backbone = limit - RoutedLayout(layout).resident_bytes();
        uint64_t next = sizeof(gdn_l2_scale), resident = backbone;
        const auto place = [&](const Weight& w, uint64_t& at, uint64_t end, std::optional<PleTile> tile = {}) {
            const auto n = w.bytes * (tile ? 2 : 1);
            const auto dst = at;
            if (n > end - at) throw std::invalid_argument("Qwen4 weight arena exceeded");
            loads_.push_back({w.offset, w.bytes, dst, tile});
            at += (n + 255) & ~uint64_t{255};
            return dst;
        };
        const auto allocate = [&](const Weight& w, std::optional<PleTile> tile = {}) {
            return place(w, next, backbone, tile);
        };

        // Only weights are fixed across all row counts. Use the real graph
        // names and indices, including the two different mixer sites.
        const auto bind = [&](Split kind, int layer, const auto& graph) {
            const auto prefix = layer < 0 ? std::string{} : "blk." + std::to_string(layer) + ".";
            auto& slots = operands_[{kind, layer}];
            for (size_t i = 0; i < graph.size(); ++i) {
                const auto& t = graph[i];
                if (t.role != HIPEP_BACKEND_ROLE_WEIGHT) continue;
                const std::string role(t.name);
                const uint64_t size = t.nb[3];
                const auto check = [&](bool valid) {
                    if (!valid) throw std::invalid_argument("wrong Qwen4 weight: " + prefix + role);
                };
                check(t.ne[3] == 1 && t.view_src == -1 && !t.view_offs);
                if (kind == Split::Routed) {
                    const auto& group = experts_[layer];
                    const RoutedPlanes planes(layout, layer, group);
                    const size_t p = role == "gate" ? 0 : role == "up" ? 1 : 2;
                    const auto& w = group[p];
                    check(w.name == prefix + "ffn_" + role + "_exps.weight" && w.type == t.type &&
                          t.ne[2] == planes.slots && size == w.bytes / kExpertsPerLayer * planes.slots);
                    const auto offset = planes.resident ? place(w, resident, limit) : planes.offsets[p];
                    slots.push_back({i, !planes.resident, offset, size});
                    continue;
                }
                if (role == "gdn_l2_scale") {
                    check(t.type == 0 && size == sizeof(gdn_l2_scale));
                    slots.push_back({i, false, 0, size});
                    continue;
                }
                if (role == "attn_z") {
                    const auto& qkv = operands_.at({Split::GdnConv, layer}).front();
                    check(qkv.index == 0 && qkv.bytes == gdn_z_offset && size == 4718592 && t.type == 12);
                    slots.push_back({i, false, qkv.offset + gdn_z_offset, size});
                    continue;
                }
                auto name = role + ".weight";
                if (kind == Split::AttentionMix || kind == Split::FfnMix)
                    name.insert(3, kind == Split::AttentionMix ? "attn_" : "ffn_");
                else if (kind == Split::Head && role != "output") name = "output_" + name;
                else if (kind == Split::Router) name = "ffn_gate_inp.weight";
                else if (kind == Split::Shared) name = "ffn_" + role.substr(7) + "_shexp.weight";
                else if (role == "ssm_dt_bias") name = "ssm_dt.bias";
                else if (role == "ssm_a") name = role;
                else if (role == "attn_qkv") name = "attn_qkv_gate.weight";
                const auto& w = take(prefix + name);
                std::optional<PleTile> tile;
                if (role == "ple_key" || role == "ple_value" || role == "indexer.q_proj")
                    tile = PleTile::Projection;
                if (role == "ple_conv1d") tile = PleTile::Taps;
                if (role == "indexer.k_proj") tile = PleTile::IndexKey;
                auto ne = w.ne;
                if (role == "hc_norm" || role.starts_with("ple_norm_")) {
                    check(ne[0] == 8192 && ne[1] == 1);
                    ne = {2048, 4, 1};
                }
                if (role == "attn_qkv") {
                    check(w.bytes == 14155776 && ne[1] == 12288 && size == gdn_z_offset);
                    ne[1] = 8192;
                } else {
                    check(size == w.bytes * (tile ? 2 : 1));
                }
                check(tile ? t.type == 0 && w.type == (*tile == PleTile::Taps ? 1 : 30) : t.type == w.type);
                for (int d = 0; d < 3; ++d) check(ne[d] == static_cast<uint64_t>(t.ne[d]));
                slots.push_back({i, false, allocate(w, tile), size});
            }
        };

        for (int layer = 0; layer < kRoutedLayers; ++layer) {
            const auto expected = routed_weights(layer);
            for (size_t p = 0; p < expected.size(); ++p) {
                const auto& w = take(expected[p].name);
                if (w != expected[p]) throw std::invalid_argument("wrong Qwen4 routed directory entry");
                experts_[layer][p] = w;
            }
            if (layer == 1) {
                bind(Split::PleGate, layer, lower_ple_gate(1));
                bind(Split::PleConv, layer, lower_ple_conv(1));
            }
            bind(Split::AttentionMix, layer, lower_hc_mix(1));
            if (layer % 4 == 3) {
                bind(Split::Attention, layer, lower_attention(1));
                if (needs_indexer(capacity)) {
                    bind(Split::IndexKeys, layer, lower_index_keys(1));
                    bind(Split::IndexPool, layer, lower_index_pools());
                    bind(Split::IndexSelect, layer, lower_index_select(1, capacity));
                } else { // the dense window never reads them
                    for (auto part : {"k_norm", "q_norm", "k_proj", "q_proj"})
                        take("blk." + std::to_string(layer) + ".indexer." + part + ".weight");
                }
            } else {
                bind(Split::GdnConv, layer, lower_gdn_conv(1));
                bind(Split::GdnUpdate, layer, lower_gdn_update(1));
                bind(Split::GdnOutput, layer, lower_gdn_output(1));
            }
            bind(Split::FfnMix, layer, lower_hc_mix(1));
            bind(Split::Router, layer, lower_router(1));
            bind(Split::Routed, layer, lower_routed(layout, layer, 1));
            bind(Split::Shared, layer, lower_shared_join(1));
        }
        bind(Split::Head, -1, lower_output_head());
        const auto& token = take("token_embd.weight");
        const auto& ple = take("per_layer_token_embd.weight");
        if (token.offset != Iq4Window::token(0).reads()[0].file_offset || token.bytes != 286064640 ||
            ple.offset != Iq4Window::ple({}).reads()[0].file_offset || ple.bytes != 11520258048ULL ||
            token.type != 20 || ple.type != 20 || next != backbone || resident != limit || unused.size() != 30 ||
            !std::ranges::all_of(unused, [](const auto& item) { return item.first.starts_with("blk.40."); }))
            throw std::invalid_argument("incomplete Qwen4 weight inventory");
    }

    Layout layout() const { return layout_; }
    size_t capacity() const { return capacity_; }
    const Weights& weights(int layer) const { return experts_.at(layer); }
    const auto& operands() const { return operands_; }
    std::span<const WeightLoad> loads() const { return loads_; }

    Drain prepare(auto& queue, Condition pressure, std::stop_token stop, auto& work) const {
        if (pressure != Condition::Normal && pressure != Condition::Pressure)
            throw std::invalid_argument("inadmissible Qwen4 preparation");
        if (stop.stop_requested()) return Drain::Cancelled;
        auto rc = work.prepared(0, std::as_bytes(std::span(gdn_l2_scale)));
        for (const auto& load : loads_) {
            if (rc != Drain::Complete) return rc;
            if (stop.stop_requested()) return Drain::Cancelled;
            rc = load_weight(queue, load, pressure, stop, work);
        }
        return rc;
    }

private:
    Layout layout_;
    size_t capacity_;
    std::array<Weights, kRoutedLayers> experts_;
    std::map<Key, std::vector<Operand>> operands_;
    std::vector<WeightLoad> loads_;
};

} // namespace flm::qwen4::adaptive

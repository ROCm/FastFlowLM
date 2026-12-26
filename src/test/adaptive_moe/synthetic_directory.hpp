/// \file synthetic_directory.hpp
/// \brief The pinned Qwen4 inventory, built in memory for host tests. No file is read.
#pragma once

#include "header_input.hpp"
#include "models/qwen4/adaptive/weight_plan.hpp"

#include <functional>

namespace synthetic_directory {
/// An optional edit of the built records, to check that a plan rejects it.
struct Inventory {
    std::function<void(std::vector<flm::qwen4::adaptive::Weight>&)> edit{};
};
}

namespace flm::qwen4::adaptive {

/// Test-only. The reader authenticates real header bytes, which a host test may
/// not read, and no invented bytes match its pinned digest. Specializing its
/// constructor for a tag fills the records without changing that path. WeightPlan
/// still checks names, shapes, codecs, lengths and routed ranges against the
/// product's own graphs, so a wrong entry fails construction.
template<>
inline GgufDirectory::GgufDirectory(std::array<uint64_t, 2>, synthetic_directory::Inventory&& inventory,
                                    std::stop_token) {
    // Only routed, token and PLE positions matter to a synthetic transport.
    constexpr uint64_t elsewhere = 12825330784ULL;
    const auto add = [&](int layer, Split kind, const auto& graph) {
        const auto prefix = layer < 0 ? std::string{} : "blk." + std::to_string(layer) + ".";
        for (const auto& t : graph) {
            if (t.role != HIPEP_BACKEND_ROLE_WEIGHT) continue;
            const std::string role(t.name);
            if (role == "gdn_l2_scale" || role == "attn_z") continue; // a constant, and part of attn_qkv
            auto name = role + ".weight";
            if (kind == Split::AttentionMix || kind == Split::FfnMix)
                name.insert(3, kind == Split::AttentionMix ? "attn_" : "ffn_");
            else if (kind == Split::Head && role != "output") name = "output_" + name;
            else if (kind == Split::Router) name = "ffn_gate_inp.weight";
            else if (kind == Split::Shared) name = "ffn_" + role.substr(7) + "_shexp.weight";
            else if (role == "ssm_dt_bias") name = "ssm_dt.bias";
            else if (role == "ssm_a") name = role;
            else if (role == "attn_qkv") name = "attn_qkv_gate.weight";
            Weight w{prefix + name, t.type, {}, elsewhere, t.nb[3]};
            for (size_t d = 0; d < w.ne.size(); ++d) w.ne[d] = static_cast<uint64_t>(t.ne[d]);
            if (role == "ple_key" || role == "ple_value") w.type = 30, w.bytes /= 2; // widened at load
            else if (role == "ple_conv1d") w.type = 1, w.bytes /= 2;
            else if (role == "hc_norm" || role.starts_with("ple_norm_")) w.ne = {8192, 1, 1};
            else if (role == "attn_qkv") w.ne[1] = 12288, w.bytes = 14155776;
            records_.push_back(std::move(w));
        }
    };
    for (int layer = 0; layer < kRoutedLayers; ++layer) {
        for (const auto& w : routed_weights(layer)) records_.push_back(w);
        if (layer == 1) {
            add(layer, Split::PleGate, lower_ple_gate(1));
            add(layer, Split::PleConv, lower_ple_conv(1));
        }
        add(layer, Split::AttentionMix, lower_hc_mix(1));
        if (layer % 4 == 3) {
            add(layer, Split::Attention, lower_attention(1));
            const auto indexer = "blk." + std::to_string(layer) + ".indexer.";
            records_.push_back({indexer + "k_norm.weight", 0, {128, 1, 1}, elsewhere, 512});
            records_.push_back({indexer + "q_norm.weight", 0, {128, 1, 1}, elsewhere, 512});
            records_.push_back({indexer + "k_proj.weight", 30, {2048, 128, 1}, elsewhere, 524288});
            records_.push_back({indexer + "q_proj.weight", 30, {2048, 512, 1}, elsewhere, 2097152});
        } else {
            add(layer, Split::GdnConv, lower_gdn_conv(1));
            add(layer, Split::GdnUpdate, lower_gdn_update(1));
            add(layer, Split::GdnOutput, lower_gdn_output(1));
        }
        add(layer, Split::FfnMix, lower_hc_mix(1));
        add(layer, Split::Router, lower_router(1));
        add(layer, Split::Shared, lower_shared_join(1));
    }
    add(-1, Split::Head, lower_output_head());
    records_.push_back({"token_embd.weight", 20, {1, 1, 1},
                        Iq4Window::token(0).reads()[0].file_offset, 286064640});
    records_.push_back({"per_layer_token_embd.weight", 20, {1, 1, 1},
                        Iq4Window::ple({}).reads()[0].file_offset, 11520258048ULL});
    for (int i = 0; i < 30; ++i) // the NextN head, which the plan leaves unused
        records_.push_back({"blk.40.unused_" + std::to_string(i), 0, {1, 1, 1}, elsewhere, 4});
    if (inventory.edit) inventory.edit(records_);
}

} // namespace flm::qwen4::adaptive

namespace synthetic_directory {
inline auto make(Inventory inventory = {}) {
    flm::qwen4::adaptive::GgufDirectory directory(header_input::lengths, std::move(inventory));
    TEST_REQUIRE(directory.records().size() == 912); // the pinned count header_input requires
    return directory;
}
} // namespace synthetic_directory

// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include "gemma4e_lora_adapter.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "nlohmann/json.hpp"

namespace {

constexpr size_t kAlignElems = 2048; // 4096 bytes in bf16 elements

size_t align_up(size_t v, size_t a) {
    return (v + a - 1) / a * a;
}

int proj_name_to_id(const std::string& name) {
    if (name == "q") return LORA_PROJ_Q;
    if (name == "k") return LORA_PROJ_K;
    if (name == "v") return LORA_PROJ_V;
    if (name == "o") return LORA_PROJ_O;
    if (name == "gate") return LORA_PROJ_GATE;
    if (name == "up") return LORA_PROJ_UP;
    if (name == "down") return LORA_PROJ_DOWN;
    return -1;
}

void expected_dims(
    const gemma4e_desc& desc,
    gemma4e_layer_type_t type,
    int proj,
    int& in_f,
    int& out_f
) {
    const int D = desc.D;
    const int DQ = desc.get_DQ(type);
    const int DK = desc.get_DK(type);
    const int DV = desc.get_DV(type);
    const int I = desc.get_intermediate_size(type);
    switch (proj) {
        case LORA_PROJ_Q:    in_f = D;  out_f = DQ; break;
        case LORA_PROJ_K:    in_f = D;  out_f = DK; break;
        case LORA_PROJ_V:    in_f = D;  out_f = DV; break;
        case LORA_PROJ_O:    in_f = DQ; out_f = D;  break;
        case LORA_PROJ_GATE: in_f = D;  out_f = I;  break;
        case LORA_PROJ_UP:   in_f = D;  out_f = I;  break;
        case LORA_PROJ_DOWN: in_f = I;  out_f = D;  break;
        default: throw std::invalid_argument("Invalid LoRA projection id");
    }
}

// Convert canonical [rb, K/256, 256, 8] BF16 to row-major [rank, K] BF16.
void unpack_a_row_major(const bf16* src, bf16* dst, int rank_blocks, int K) {
    const int k_blocks = K / gemma4e_lora_adapter::kKTile;
    for (int b = 0; b < rank_blocks; ++b) {
        for (int kb = 0; kb < k_blocks; ++kb) {
            const bf16* tile = src + ((size_t)b * k_blocks + kb) * (gemma4e_lora_adapter::kKTile * 8);
            for (int t = 0; t < gemma4e_lora_adapter::kKTile; ++t) {
                const int k_idx = kb * gemma4e_lora_adapter::kKTile + t;
                const bf16* row8 = tile + t * 8;
                for (int r = 0; r < 8; ++r) {
                    dst[(size_t)(b * 8 + r) * K + k_idx] = row8[r];
                }
            }
        }
    }
}

// Reorder canonical [rb, K/256, 256, 8] BF16 slice [rb_begin..rb_begin+rb_count) to [K/256, rb_count, 256, 8].
void pack_a_for_decode(const bf16* src, bf16* dst, int rb_begin, int rb_count, int K) {
    if (rb_count <= 0) return;
    const int k_blocks = K / gemma4e_lora_adapter::kKTile;
    constexpr size_t kTileElems = gemma4e_lora_adapter::kKTile * 8; // 2048 bf16
    for (int kb = 0; kb < k_blocks; ++kb) {
        for (int b = 0; b < rb_count; ++b) {
            const bf16* s = src + ((size_t)(rb_begin + b) * k_blocks + kb) * kTileElems;
            bf16* d = dst + ((size_t)kb * rb_count + b) * kTileElems;
            std::memcpy(d, s, kTileElems * sizeof(bf16));
        }
    }
}

} // namespace

std::array<gemma4e_lora_phase_layout, LORA_PHASE_COUNT> gemma4e_lora_adapter::compute_phase_layouts(
    const gemma4e_desc& desc,
    gemma4e_layer_type_t type,
    int rank_blocks,
    uint32_t enable_mask,
    size_t* total_elems_out
) {
    std::array<gemma4e_lora_phase_layout, LORA_PHASE_COUNT> layouts{};
    if (rank_blocks <= 0 || enable_mask == 0) {
        if (total_elems_out) *total_elems_out = kAlignElems;
        return layouts;
    }

    const int lo_rank = rb_lo(rank_blocks) * kRankBlock;
    const int hi_rank = rb_hi(rank_blocks) * kRankBlock;
    const int D = desc.D;
    const int DQ = desc.get_DQ(type);
    const int DK = desc.get_DK(type);
    const int DV = desc.get_DV(type);
    const int I = desc.get_intermediate_size(type);
    const bool skip = is_skip_layer(type);
    constexpr int kRowsPerRound = kCores * kNTile; // 512

    size_t cursor = 0;
    auto alloc_region = [&](size_t elems) -> uint32_t {
        if (elems == 0) return 0;
        cursor = align_up(cursor, kAlignElems);
        const uint32_t off = static_cast<uint32_t>(cursor);
        cursor += elems;
        return off;
    };

    auto enabled = [&](gemma4e_lora_proj_t p) { return (enable_mask & (1u << p)) != 0; };
    auto fill_phase = [&](gemma4e_lora_phase_t ph, size_t a_k_total, int active_rounds) {
        const size_t lo_elems = a_k_total * lo_rank;
        const size_t hi_elems = a_k_total * hi_rank;
        const uint32_t b_pkts = static_cast<uint32_t>(
            (active_rounds * rank_blocks + kBBlocksPerPkt - 1) / kBBlocksPerPkt
        );
        layouts[ph].a_lo_offset = alloc_region(lo_elems);
        layouts[ph].a_lo_elems = static_cast<uint32_t>(lo_elems);
        layouts[ph].a_hi_offset = alloc_region(hi_elems);
        layouts[ph].a_hi_elems = static_cast<uint32_t>(hi_elems);
        layouts[ph].b_offset = alloc_region((size_t)b_pkts * kCores * kWBlockElems);
    };

    // Phase 0: QKV (A order: q, k, v)
    {
        size_t a_k = 0;
        int active_rounds = 0;
        if (enabled(LORA_PROJ_Q)) { a_k += D; active_rounds += DQ / kRowsPerRound; }
        if (!skip && enabled(LORA_PROJ_K)) { a_k += D; active_rounds += DK / kRowsPerRound; }
        if (!skip && enabled(LORA_PROJ_V)) { a_k += D; active_rounds += DV / kRowsPerRound; }
        fill_phase(LORA_PHASE_QKV, a_k, active_rounds);
    }

    // Phase 1: O
    fill_phase(LORA_PHASE_O, enabled(LORA_PROJ_O) ? DQ : 0, enabled(LORA_PROJ_O) ? (D / kRowsPerRound) : 0);

    // Phase 2: UpGate (A order: up on round 0, gate on round 1)
    {
        size_t a_k = 0;
        int active_rounds = 0;
        if (enabled(LORA_PROJ_UP)) { a_k += D; active_rounds += I / kRowsPerRound; }
        if (enabled(LORA_PROJ_GATE)) { a_k += D; active_rounds += I / kRowsPerRound; }
        fill_phase(LORA_PHASE_UPGATE, a_k, active_rounds);
    }

    // Phase 3: Down
    fill_phase(LORA_PHASE_DOWN, enabled(LORA_PROJ_DOWN) ? I : 0, enabled(LORA_PROJ_DOWN) ? (D / kRowsPerRound) : 0);

    const size_t total = std::max(align_up(cursor, kAlignElems), kAlignElems);
    if (total_elems_out) *total_elems_out = total;
    return layouts;
}

void gemma4e_lora_adapter::load(
    const std::string& dir_path,
    const gemma4e_desc& desc,
    npu_app_manager* lora_app_manager
) {
    namespace fs = std::filesystem;

    const fs::path root(dir_path);
    const fs::path manifest_path = root / "adapter.json";
    const fs::path bin_path = root / "adapter.bin";
    if (!fs::is_regular_file(manifest_path) || !fs::is_regular_file(bin_path)) {
        throw std::invalid_argument("LoRA directory must contain adapter.json and adapter.bin: " + dir_path);
    }

    nlohmann::json manifest;
    {
        std::ifstream mf(manifest_path);
        if (!mf) throw std::invalid_argument("Failed to open " + manifest_path.string());
        mf >> manifest;
    }

    if (manifest.value("format", "") != "fastflowlm_lora" || manifest.value("version", 0) != 1) {
        throw std::invalid_argument("Unsupported LoRA manifest format/version in " + manifest_path.string());
    }
    if (manifest.value("base_model", "") != "gemma4-e4b") {
        throw std::invalid_argument("LoRA adapter base_model mismatch: expected 'gemma4-e4b', got '" +
                                    manifest.value("base_model", "") + "'");
    }
    const int num_layers = static_cast<int>(desc.num_hidden_layers);
    if (manifest.value("num_layers", 0) != num_layers) {
        throw std::invalid_argument("LoRA adapter num_layers mismatch");
    }

    const int rank = manifest.value("rank", 0);
    const int rb_size = manifest.value("rank_block_size", 0);
    if ((rank != 8 && rank != 16 && rank != 32 && rank != 64) || rb_size != kRankBlock) {
        throw std::invalid_argument("Unsupported LoRA rank/block size: rank=" + std::to_string(rank));
    }
    const int rank_blocks = rank / kRankBlock;

    const size_t expected_bytes = manifest.value("adapter_bytes", size_t{0});
    const size_t actual_bytes = fs::file_size(bin_path);
    if (actual_bytes == 0 || actual_bytes != expected_bytes) {
        throw std::invalid_argument("LoRA adapter.bin size mismatch");
    }

    std::vector<uint8_t> raw(actual_bytes);
    {
        std::ifstream bf(bin_path, std::ios::binary);
        if (!bf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(actual_bytes))) {
            throw std::runtime_error("Failed to read " + bin_path.string());
        }
    }

    lora_adapter_info next_info;
    next_info.id = manifest.value("adapter_id", root.filename().string());
    next_info.rank = rank;
    next_info.alpha = manifest.value("alpha", 0.0f);
    next_info.use_rslora = manifest.value("use_rslora", false);
    if (manifest.contains("components") && manifest["components"].is_array()) {
        for (const auto& c : manifest["components"]) {
            if (c.is_string()) next_info.components.push_back(c.get<std::string>());
        }
    }

    struct raw_tensor_ref {
        bool present = false;
        size_t a_off = 0;
        size_t a_bytes = 0;
        size_t b_off = 0;
        size_t b_bytes = 0;
    };
    std::vector<std::array<raw_tensor_ref, LORA_PROJ_COUNT>> refs(desc.num_hidden_layers);

    for (const auto& t : manifest.at("tensors")) {
        if (!t.value("active", true)) continue;
        const int layer = t.at("layer").get<int>();
        const int proj = proj_name_to_id(t.at("projection").get<std::string>());
        if (layer < 0 || layer >= num_layers || proj < 0) {
            throw std::invalid_argument("Invalid layer/projection entry in adapter.json");
        }
        const gemma4e_layer_type_t ltype = desc.layer_types[layer];
        if (is_skip_layer(ltype) && (proj == LORA_PROJ_K || proj == LORA_PROJ_V)) {
            continue;
        }
        int exp_in = 0, exp_out = 0;
        expected_dims(desc, ltype, proj, exp_in, exp_out);
        if (t.at("in_features").get<int>() != exp_in || t.at("out_features").get<int>() != exp_out) {
            throw std::invalid_argument("LoRA tensor dimension mismatch at layer " + std::to_string(layer));
        }

        const size_t a_off = t.at("a_offset").get<size_t>();
        const size_t a_bytes = t.at("a_bytes").get<size_t>();
        const size_t b_off = t.at("b_offset").get<size_t>();
        const size_t b_bytes = t.at("b_bytes").get<size_t>();
        if (a_bytes != (size_t)rank * exp_in * sizeof(bf16) ||
            b_bytes != (size_t)exp_out * rank * sizeof(bf16) ||
            a_off > actual_bytes || a_bytes > actual_bytes - a_off ||
            b_off > actual_bytes || b_bytes > actual_bytes - b_off) {
            throw std::invalid_argument("LoRA tensor byte range invalid at layer " + std::to_string(layer));
        }
        refs[layer][proj] = {true, a_off, a_bytes, b_off, b_bytes};
    }

    const int lo_rb = rb_lo(rank_blocks);
    const int hi_rb = rb_hi(rank_blocks);
    constexpr size_t kElemsPerBBlock = kRankBlock * kNTile; // 256 bf16
    constexpr int kRowsPerRound = kCores * kNTile; // 512

    std::vector<gemma4e_lora_layer> next_layers(desc.num_hidden_layers);
    size_t total_device_bytes = 0;

    for (int l = 0; l < num_layers; ++l) {
        gemma4e_lora_layer& dst_layer = next_layers[l];
        const gemma4e_layer_type_t ltype = desc.layer_types[l];
        uint32_t mask = 0;

        for (int p = 0; p < LORA_PROJ_COUNT; ++p) {
            if (!refs[l][p].present) continue;
            mask |= (1u << p);

            int in_f = 0, out_f = 0;
            expected_dims(desc, ltype, p, in_f, out_f);
            auto& ph = dst_layer.projs[p];
            ph.in_features = in_f;
            ph.out_features = out_f;

            const bf16* a_src = reinterpret_cast<const bf16*>(raw.data() + refs[l][p].a_off);
            const bf16* b_src = reinterpret_cast<const bf16*>(raw.data() + refs[l][p].b_off);
            ph.a_rm.resize((size_t)rank * in_f);
            unpack_a_row_major(a_src, ph.a_rm.data(), rank_blocks, in_f);
            ph.b_packed.resize((size_t)out_f * rank);
            std::memcpy(ph.b_packed.data(), b_src, refs[l][p].b_bytes);
        }

        dst_layer.enable_mask = mask;
        size_t bo_elems = 0;
        const auto phase_layouts = compute_phase_layouts(desc, ltype, rank_blocks, mask, &bo_elems);
        dst_layer.decode_bo = lora_app_manager->create_bo_buffer<bf16>(bo_elems);
        dst_layer.decode_bo.memset(bf16(0));
        total_device_bytes += bo_elems * sizeof(bf16);

        if (mask == 0) {
            dst_layer.decode_bo.sync_to_device();
            continue;
        }

        bf16* bo = dst_layer.decode_bo.data();
        auto pack_phase_a = [&](gemma4e_lora_phase_t phase, std::initializer_list<gemma4e_lora_proj_t> order) {
            bf16* dst_lo = bo + phase_layouts[phase].a_lo_offset;
            bf16* dst_hi = bo + phase_layouts[phase].a_hi_offset;
            for (gemma4e_lora_proj_t p : order) {
                if (!refs[l][p].present) continue;
                int in_f = 0, out_f = 0;
                expected_dims(desc, ltype, p, in_f, out_f);
                const bf16* a_src = reinterpret_cast<const bf16*>(raw.data() + refs[l][p].a_off);
                pack_a_for_decode(a_src, dst_lo, 0, lo_rb, in_f);
                dst_lo += (size_t)in_f * (lo_rb * kRankBlock);
                if (hi_rb > 0) {
                    pack_a_for_decode(a_src, dst_hi, lo_rb, hi_rb, in_f);
                    dst_hi += (size_t)in_f * (hi_rb * kRankBlock);
                }
            }
        };

        // Pack B as a continuous stream of 256-bf16 rank blocks across 10-block packets (0% padding).
        auto pack_b_round = [&](bf16* phase_b_base, int active_round, const bf16* b_src, int proj_round) {
            for (int c = 0; c < kCores; ++c) {
                const size_t row_blk = (size_t)proj_round * kCores + c;
                const bf16* src_row = b_src + row_blk * (size_t)rank_blocks * kElemsPerBBlock;
                for (int b = 0; b < rank_blocks; ++b) {
                    const int stream_blk = active_round * rank_blocks + b;
                    const int pkt_idx = stream_blk / kBBlocksPerPkt;
                    const int slot = stream_blk % kBBlocksPerPkt;
                    bf16* dst_blk = phase_b_base +
                        ((size_t)pkt_idx * kCores + c) * kWBlockElems +
                        (size_t)slot * kElemsPerBBlock;
                    std::memcpy(dst_blk, src_row + (size_t)b * kElemsPerBBlock, kElemsPerBBlock * sizeof(bf16));
                }
            }
        };

        const int D = desc.D;
        const int DQ = desc.get_DQ(ltype);
        const int DK = desc.get_DK(ltype);
        const int I = desc.get_intermediate_size(ltype);
        const bool skip = is_skip_layer(ltype);

        // Phase 0: QKV
        pack_phase_a(LORA_PHASE_QKV, {LORA_PROJ_Q, LORA_PROJ_K, LORA_PROJ_V});
        {
            bf16* b_base = bo + phase_layouts[LORA_PHASE_QKV].b_offset;
            int active_round = 0;
            const int q_rounds = DQ / kRowsPerRound;
            const int kv_rounds = skip ? 0 : (DK / kRowsPerRound);
            if (refs[l][LORA_PROJ_Q].present) {
                const bf16* b = reinterpret_cast<const bf16*>(raw.data() + refs[l][LORA_PROJ_Q].b_off);
                for (int r = 0; r < q_rounds; ++r) pack_b_round(b_base, active_round++, b, r);
            }
            if (!skip && refs[l][LORA_PROJ_K].present) {
                const bf16* b = reinterpret_cast<const bf16*>(raw.data() + refs[l][LORA_PROJ_K].b_off);
                for (int r = 0; r < kv_rounds; ++r) pack_b_round(b_base, active_round++, b, r);
            }
            if (!skip && refs[l][LORA_PROJ_V].present) {
                const bf16* b = reinterpret_cast<const bf16*>(raw.data() + refs[l][LORA_PROJ_V].b_off);
                for (int r = 0; r < kv_rounds; ++r) pack_b_round(b_base, active_round++, b, r);
            }
        }

        // Phase 1: O
        pack_phase_a(LORA_PHASE_O, {LORA_PROJ_O});
        if (refs[l][LORA_PROJ_O].present) {
            bf16* b_base = bo + phase_layouts[LORA_PHASE_O].b_offset;
            const bf16* b = reinterpret_cast<const bf16*>(raw.data() + refs[l][LORA_PROJ_O].b_off);
            const int o_rounds = D / kRowsPerRound;
            for (int r = 0; r < o_rounds; ++r) pack_b_round(b_base, r, b, r);
        }

        // Phase 2: UpGate (interleaved: even rounds = up, odd rounds = gate)
        pack_phase_a(LORA_PHASE_UPGATE, {LORA_PROJ_UP, LORA_PROJ_GATE});
        {
            bf16* b_base = bo + phase_layouts[LORA_PHASE_UPGATE].b_offset;
            const int ug_rounds = (2 * I) / kRowsPerRound;
            const bf16* b_up = refs[l][LORA_PROJ_UP].present
                ? reinterpret_cast<const bf16*>(raw.data() + refs[l][LORA_PROJ_UP].b_off) : nullptr;
            const bf16* b_gate = refs[l][LORA_PROJ_GATE].present
                ? reinterpret_cast<const bf16*>(raw.data() + refs[l][LORA_PROJ_GATE].b_off) : nullptr;
            int active_round = 0;
            for (int r = 0; r < ug_rounds; ++r) {
                if ((r & 1) == 0 && b_up != nullptr) {
                    pack_b_round(b_base, active_round++, b_up, r / 2);
                } else if ((r & 1) == 1 && b_gate != nullptr) {
                    pack_b_round(b_base, active_round++, b_gate, r / 2);
                }
            }
        }

        // Phase 3: Down
        pack_phase_a(LORA_PHASE_DOWN, {LORA_PROJ_DOWN});
        if (refs[l][LORA_PROJ_DOWN].present) {
            bf16* b_base = bo + phase_layouts[LORA_PHASE_DOWN].b_offset;
            const bf16* b = reinterpret_cast<const bf16*>(raw.data() + refs[l][LORA_PROJ_DOWN].b_off);
            const int d_rounds = D / kRowsPerRound;
            for (int r = 0; r < d_rounds; ++r) pack_b_round(b_base, r, b, r);
        }

        dst_layer.decode_bo.sync_to_device();
    }

    info_ = std::move(next_info);
    rank_blocks_ = rank_blocks;
    device_bytes_ = total_device_bytes;
    layers_ = std::move(next_layers);
}

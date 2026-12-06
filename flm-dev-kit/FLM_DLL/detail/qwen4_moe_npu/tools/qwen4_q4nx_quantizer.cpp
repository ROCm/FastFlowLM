// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
/// \file tools/qwen4_q4nx_quantizer.cpp
/// \brief Fast streaming AVX-512 offline pre-quantizer for official `qwen4exp` `.q4nx` checkpoints.
///
/// Pre-quantizes routed MoE Q4_K expert tensors into Q3_A32_256 (3.625 bpw) and/or Q2_A32_256 (2.625 bpw,
/// MSE-ALS group-32) with optional per-expert `imatrix.bin` activation importance, streaming all Q8_0 dense tensors
/// and metadata byte-for-byte with < 400 MiB peak RAM.

#include "qwen4_moe_vnni.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <regex>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct TensorEntry {
    std::string in_name, out_name, dtype;
    std::vector<int64_t> shape;
    uint64_t in_begin = 0, in_end = 0, out_begin = 0, out_end = 0;
    int quant_kind = 0;  // 0 = copy, 1 = Q3_A64, 2 = Q2_A32
    int lid = -1;
    int proj = -1;       // 0 = up, 1 = gate, 2 = down
};

struct ImatrixData {
    bool loaded = false;
    bool per_expert_down = false;
    uint32_t num_layers = 0, D = 0, inter = 0, num_experts = 0, tokens_seen = 0;
    std::vector<std::vector<float>> up_gate_imp, down_imp;
};

bool load_imatrix(const std::string& path, ImatrixData& im) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t hdr[6] = {};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || (hdr[0] != 0x58544D49u && hdr[0] != 0x32544D49u)) return false;
    im.per_expert_down = (hdr[0] == 0x32544D49u);
    im.num_layers = hdr[1]; im.D = hdr[2]; im.inter = hdr[3]; im.num_experts = hdr[4]; im.tokens_seen = hdr[5];
    im.up_gate_imp.resize(im.num_layers);
    im.down_imp.resize(im.num_layers);
    const size_t dn_elems = im.per_expert_down ? ((size_t)im.num_experts * im.inter) : (size_t)im.inter;
    for (uint32_t l = 0; l < im.num_layers; ++l) {
        im.up_gate_imp[l].resize(im.D);
        im.down_imp[l].resize(dn_elems);
        ifs.read(reinterpret_cast<char*>(im.up_gate_imp[l].data()), im.D * sizeof(float));
        ifs.read(reinterpret_cast<char*>(im.down_imp[l].data()), dn_elems * sizeof(float));
    }
    im.loaded = static_cast<bool>(ifs);
    return im.loaded;
}

int select_quant_kind(const std::string& profile, int lid, int proj, int num_layers) {
    if (lid < 0 || lid >= num_layers) return 0;
    if (profile == "q3" || profile == "q3_mid") return (lid >= 4 && lid < num_layers - 4) ? 1 : 0;
    if (profile == "q3_all") return 1;
    if (profile == "q2_hq" || profile == "q2_balanced") return (lid < 4 || lid >= num_layers - 4 || proj == 2) ? 1 : 2;
    if (profile == "q2" || profile == "q2_sweet") return (lid < 4 || lid >= num_layers - 4) ? 1 : 2;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string in_path, out_path, profile, imatrix_path;
    int num_layers = 40, num_experts = 256, D = 2048, inter = 512;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--in") in_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--profile") profile = next();
        else if (a == "--imatrix") imatrix_path = next();
        else if (a == "--num-layers") num_layers = std::stoi(next());
        else if (a == "--num-experts") num_experts = std::stoi(next());
        else if (a == "--d-model") D = std::stoi(next());
        else if (a == "--inter") inter = std::stoi(next());
    }
    if (in_path.empty() || out_path.empty() || profile.empty()) {
        std::cerr << "Usage: qwen4_q4nx_quantizer --in <in.q4nx> --out <out.q4nx> --profile <q3|q3_all|q2_hq|q2> [--imatrix <imatrix.bin>]\n";
        return 2;
    }

    ImatrixData im;
    if (!imatrix_path.empty()) {
        if (!load_imatrix(imatrix_path, im)) { std::cerr << "[ERROR] Failed to load imatrix: " << imatrix_path << "\n"; return 1; }
        std::cout << "[IMATRIX] Loaded " << imatrix_path << " (" << im.num_layers << " layers, tokens=" << im.tokens_seen << ")\n";
    }

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) { std::cerr << "[ERROR] Cannot open " << in_path << "\n"; return 1; }
    uint64_t in_hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&in_hdr_len), 8);
    std::string hdr_str(in_hdr_len, '\0');
    ifs.read(hdr_str.data(), static_cast<std::streamsize>(in_hdr_len));
    const uint64_t in_data_base = 8ull + in_hdr_len;
    nlohmann::json in_hdr = nlohmann::json::parse(hdr_str);

    std::vector<TensorEntry> entries;
    nlohmann::json metadata = nlohmann::json::object();
    std::regex re_layer(R"(^model\.layer\.(\d+)\.mlp\.(up|gate|down)_exps_proj\.weight$)");

    for (auto& [k, v] : in_hdr.items()) {
        if (k == "__metadata__") { metadata = v; continue; }
        if (!v.is_object() || !v.contains("data_offsets")) continue;
        TensorEntry te;
        te.in_name = te.out_name = k;
        te.dtype = v.value("dtype", "U8");
        te.shape = v["shape"].get<std::vector<int64_t>>();
        te.in_begin = v["data_offsets"][0].get<uint64_t>();
        te.in_end = v["data_offsets"][1].get<uint64_t>();
        std::smatch m;
        if (std::regex_match(k, m, re_layer)) {
            te.lid = std::stoi(m[1].str());
            te.proj = (m[2].str() == "up") ? 0 : (m[2].str() == "gate" ? 1 : 2);
        }
        te.quant_kind = select_quant_kind(profile, te.lid, te.proj, num_layers);
        if (te.quant_kind == 1) te.out_name = te.in_name.substr(0, te.in_name.size() - 7) + ".q3_a32";
        else if (te.quant_kind == 2) te.out_name = te.in_name.substr(0, te.in_name.size() - 7) + ".q2_a32";
        entries.push_back(std::move(te));
    }
    std::sort(entries.begin(), entries.end(), [](const TensorEntry& a, const TensorEntry& b) { return a.in_begin < b.in_begin; });

    nlohmann::json out_hdr = nlohmann::json::object();
    metadata["moe_quant_profile"] = profile;
    metadata["moe_quant_imatrix"] = im.loaded ? "true" : "false";
    out_hdr["__metadata__"] = metadata;

    uint64_t cur_off = 0;
    int n_q3 = 0, n_q2 = 0, n_copy = 0;
    for (auto& te : entries) {
        uint64_t out_bytes = te.in_end - te.in_begin;
        if (te.quant_kind == 1) {
            const int rows = (te.proj == 2) ? D : inter, cols = (te.proj == 2) ? inter : D;
            out_bytes = (uint64_t)num_experts * rows * (cols / 256) * sizeof(q4m::vnni::Q3A32SuperBlock);
            te.dtype = "U8"; te.shape = {(int64_t)out_bytes}; n_q3++;
        } else if (te.quant_kind == 2) {
            const int rows = (te.proj == 2) ? D : inter, cols = (te.proj == 2) ? inter : D;
            out_bytes = (uint64_t)num_experts * rows * (cols / 256) * sizeof(q4m::vnni::Q2A32SuperBlock);
            te.dtype = "U8"; te.shape = {(int64_t)out_bytes}; n_q2++;
        } else { n_copy++; }
        te.out_begin = cur_off; te.out_end = cur_off + out_bytes; cur_off = te.out_end;
        out_hdr[te.out_name] = {{"dtype", te.dtype}, {"shape", te.shape}, {"data_offsets", {te.out_begin, te.out_end}}};
    }

    std::string out_hdr_str = out_hdr.dump();
    out_hdr_str.append((64 - ((8 + out_hdr_str.size()) % 64)) % 64, ' ');
    const uint64_t out_hdr_len = out_hdr_str.size();
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) { std::cerr << "[ERROR] Cannot open " << out_path << "\n"; return 1; }
    ofs.write(reinterpret_cast<const char*>(&out_hdr_len), 8);
    ofs.write(out_hdr_str.data(), static_cast<std::streamsize>(out_hdr_len));

    std::cout << "[PLAN] profile=" << profile << " copy=" << n_copy << " q3_a32=" << n_q3 << " q2_a32=" << n_q2
              << " out_size=" << ((8.0 + out_hdr_len + cur_off) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n" << std::flush;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> copy_buf(64ull * 1024ull * 1024ull), raw_in;
    int done = 0, total = n_q3 + n_q2;
    for (const auto& te : entries) {
        const uint64_t in_bytes = te.in_end - te.in_begin;
        ifs.seekg(static_cast<std::streamoff>(in_data_base + te.in_begin), std::ios::beg);
        if (te.quant_kind == 0) {
            uint64_t rem = in_bytes;
            while (rem > 0) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
                ifs.read(reinterpret_cast<char*>(copy_buf.data()), static_cast<std::streamsize>(chunk));
                ofs.write(reinterpret_cast<const char*>(copy_buf.data()), static_cast<std::streamsize>(chunk));
                rem -= chunk;
            }
            continue;
        }
        raw_in.resize(in_bytes);
        ifs.read(reinterpret_cast<char*>(raw_in.data()), static_cast<std::streamsize>(in_bytes));
        const size_t sz_per_exp = in_bytes / static_cast<size_t>(num_experts);
        const int rows = (te.proj == 2) ? D : inter, cols = (te.proj == 2) ? inter : D;
        const bool has_im = (im.loaded && te.lid >= 0 && (uint32_t)te.lid < im.num_layers);
        const auto get_imp = [&](int e) -> const float* {
            if (!has_im) return nullptr;
            if (te.proj != 2) return im.up_gate_imp[te.lid].data();
            if (im.per_expert_down) return im.down_imp[te.lid].data() + (size_t)e * inter;
            return im.down_imp[te.lid].data();
        };
        if (te.quant_kind == 1) {
            const size_t stride = (size_t)rows * (cols / 256);
            std::vector<q4m::vnni::Q3A32SuperBlock> out_q3((size_t)num_experts * stride);
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < num_experts; ++e)
                q4m::vnni::convert_flm_q4k_to_q3_a32(out_q3.data() + (size_t)e * stride, raw_in.data() + (size_t)e * sz_per_exp, rows, cols, get_imp(e));
            ofs.write(reinterpret_cast<const char*>(out_q3.data()), static_cast<std::streamsize>(out_q3.size() * sizeof(q4m::vnni::Q3A32SuperBlock)));
        } else {
            const size_t stride = (size_t)rows * (cols / 256);
            std::vector<q4m::vnni::Q2A32SuperBlock> out_q2((size_t)num_experts * stride);
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < num_experts; ++e)
                q4m::vnni::convert_flm_q4k_to_q2_a32(out_q2.data() + (size_t)e * stride, raw_in.data() + (size_t)e * sz_per_exp, rows, cols, get_imp(e));
            ofs.write(reinterpret_cast<const char*>(out_q2.data()), static_cast<std::streamsize>(out_q2.size() * sizeof(q4m::vnni::Q2A32SuperBlock)));
        }
        if (++done % 15 == 0 || done == total) {
            std::cout << "  [" << done << "/" << total << "] " << te.out_name << " ("
                      << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s)\n" << std::flush;
        }
    }
    ofs.flush();
    std::cout << "[DONE] Wrote " << out_path << " in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s\n";
    return ofs ? 0 : 1;
}

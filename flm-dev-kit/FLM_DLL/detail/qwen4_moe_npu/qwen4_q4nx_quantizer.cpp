// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
/// \file qwen4_q4nx_quantizer.cpp
/// \brief Fast streaming AVX-512 offline pre-quantizer for Qwen4-35B-A3B `.q4nx` checkpoints.
///
/// Converts routed MoE expert tensors from FLM Q4_K into pre-packed Q3_A64 (3.50 bpw) and/or
/// Q2_A32_256 (2.625 bpw, MSE-ALS group-32) with optional activation importance (`imatrix.bin`),
/// streaming all other tensors (dense/attn/DeltaNet/shared/HC/PLE/embed/lm_head) byte-for-byte.
/// Peak RAM < 400 MiB; quantizes full 35B model in ~30-45s on 6-12 threads.

#include "qwen4_moe_vnni.hpp"

#include <nlohmann/json.hpp>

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
    std::string in_name;
    std::string out_name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t in_begin = 0;
    uint64_t in_end = 0;
    uint64_t out_begin = 0;
    uint64_t out_end = 0;
    int quant_kind = 0;  // 0 = copy, 1 = Q3_A64, 2 = Q2_A32
    int lid = -1;        // 0..39 or 40 for MTP
    int proj = -1;       // 0 = up, 1 = gate, 2 = down
};

struct ImatrixData {
    bool loaded = false;
    uint32_t num_layers = 0;
    uint32_t D = 0;
    uint32_t inter = 0;
    uint32_t num_experts = 0;
    uint32_t tokens_seen = 0;
    std::vector<std::vector<float>> up_gate_imp;  // [num_layers][D]
    std::vector<std::vector<float>> down_imp;     // [num_layers][inter]
};

bool load_imatrix(const std::string& path, ImatrixData& im) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t hdr[6] = {};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || hdr[0] != 0x58544D49u) return false;
    im.num_layers = hdr[1];
    im.D = hdr[2];
    im.inter = hdr[3];
    im.num_experts = hdr[4];
    im.tokens_seen = hdr[5];
    im.up_gate_imp.resize(im.num_layers);
    im.down_imp.resize(im.num_layers);
    for (uint32_t l = 0; l < im.num_layers; ++l) {
        im.up_gate_imp[l].resize(im.D);
        im.down_imp[l].resize(im.inter);
        ifs.read(reinterpret_cast<char*>(im.up_gate_imp[l].data()), im.D * sizeof(float));
        ifs.read(reinterpret_cast<char*>(im.down_imp[l].data()), im.inter * sizeof(float));
    }
    im.loaded = static_cast<bool>(ifs);
    return im.loaded;
}

int select_quant_kind(const std::string& profile, int lid, int proj, int num_layers) {
    if (profile == "mtp_q3") {
        return (lid == 40) ? 1 : 0;
    }
    if (lid < 0 || lid >= num_layers) return 0;
    if (profile == "q3" || profile == "q3_mid") {
        return (lid >= 4 && lid < num_layers - 4) ? 1 : 0;
    }
    if (profile == "q3_all") {
        return 1;
    }
    if (profile == "q2_hq" || profile == "q2_balanced") {
        if (lid < 4 || lid >= num_layers - 4) return 1;
        return (proj == 2) ? 1 : 2;  // protect down_proj in Q3_A64!
    }
    if (profile == "q2" || profile == "q2_sweet") {
        if (lid < 4 || lid >= num_layers - 4) return 1;
        return 2;
    }
    if (profile == "q2_ultra") {
        if (lid == 0 || lid == num_layers - 1) return 1;
        return 2;
    }
    return 0;
}

void usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " --in <input.q4nx> --out <output.q4nx> --profile <q3|q3_all|q2_hq|q2|q2_ultra|mtp_q3>"
                 " [--imatrix <imatrix.bin>] [--num-layers 40] [--num-experts 256] [--d-model 2048] [--inter 512]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string in_path, out_path, profile, imatrix_path;
    int num_layers = 40;
    int num_experts = 256;
    int D = 2048;
    int inter = 512;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(argv[0]); std::exit(2); }
            return argv[++i];
        };
        if (a == "--in") in_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--profile") profile = next();
        else if (a == "--imatrix") imatrix_path = next();
        else if (a == "--num-layers") num_layers = std::stoi(next());
        else if (a == "--num-experts") num_experts = std::stoi(next());
        else if (a == "--d-model") D = std::stoi(next());
        else if (a == "--inter") inter = std::stoi(next());
        else { usage(argv[0]); return 2; }
    }
    if (in_path.empty() || out_path.empty() || profile.empty()) {
        usage(argv[0]);
        return 2;
    }

    ImatrixData im;
    if (!imatrix_path.empty()) {
        if (!load_imatrix(imatrix_path, im)) {
            std::cerr << "[ERROR] Failed to load imatrix: " << imatrix_path << "\n";
            return 1;
        }
        std::cout << "[IMATRIX] Loaded " << imatrix_path << " (" << im.num_layers
                  << " layers, D=" << im.D << ", inter=" << im.inter
                  << ", tokens=" << im.tokens_seen << ")\n";
    }

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "[ERROR] Cannot open input: " << in_path << "\n";
        return 1;
    }

    uint64_t in_hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&in_hdr_len), sizeof(in_hdr_len));
    std::string hdr_str(in_hdr_len, '\0');
    ifs.read(hdr_str.data(), static_cast<std::streamsize>(in_hdr_len));
    if (!ifs) {
        std::cerr << "[ERROR] Failed reading SafeTensors header from " << in_path << "\n";
        return 1;
    }
    const uint64_t in_data_base = 8ull + in_hdr_len;
    nlohmann::json in_hdr = nlohmann::json::parse(hdr_str);

    // Collect entries sorted by original data offset for sequential streaming I/O
    std::vector<TensorEntry> entries;
    nlohmann::json metadata = nlohmann::json::object();
    std::regex re_layer(R"(^model\.layer\.(\d+)\.mlp\.(up|gate|down)_exps_proj\.weight$)");
    std::regex re_mtp(R"(^model\.mtp\.layer\.mlp\.(up|gate|down)_exps_proj\.weight$)");

    for (auto& [k, v] : in_hdr.items()) {
        if (k == "__metadata__") {
            metadata = v;
            continue;
        }
        if (!v.is_object() || !v.contains("data_offsets")) continue;
        TensorEntry te;
        te.in_name = k;
        te.out_name = k;
        te.dtype = v.value("dtype", "U8");
        te.shape = v["shape"].get<std::vector<int64_t>>();
        te.in_begin = v["data_offsets"][0].get<uint64_t>();
        te.in_end = v["data_offsets"][1].get<uint64_t>();

        std::smatch m;
        if (std::regex_match(k, m, re_layer)) {
            te.lid = std::stoi(m[1].str());
            const std::string p = m[2].str();
            te.proj = (p == "up") ? 0 : (p == "gate" ? 1 : 2);
        } else if (std::regex_match(k, m, re_mtp)) {
            te.lid = 40;
            const std::string p = m[1].str();
            te.proj = (p == "up") ? 0 : (p == "gate" ? 1 : 2);
        }
        te.quant_kind = select_quant_kind(profile, te.lid, te.proj, num_layers);
        if (te.quant_kind == 1) {
            te.out_name = te.in_name.substr(0, te.in_name.size() - 7) + ".q3_a64";
        } else if (te.quant_kind == 2) {
            te.out_name = te.in_name.substr(0, te.in_name.size() - 7) + ".q2_a32";
        }
        entries.push_back(std::move(te));
    }

    std::sort(entries.begin(), entries.end(), [](const TensorEntry& a, const TensorEntry& b) {
        return a.in_begin < b.in_begin;
    });

    // Compute exact output offsets & build output header
    nlohmann::json out_hdr = nlohmann::json::object();
    metadata["moe_quant_profile"] = profile;
    metadata["moe_quant_imatrix"] = im.loaded ? "true" : "false";
    out_hdr["__metadata__"] = metadata;

    uint64_t cur_off = 0;
    int n_q3 = 0, n_q2 = 0, n_copy = 0;
    for (auto& te : entries) {
        uint64_t out_bytes = te.in_end - te.in_begin;
        if (te.quant_kind == 1) {
            const int rows = (te.proj == 2) ? D : inter;
            const int cols = (te.proj == 2) ? inter : D;
            out_bytes = static_cast<uint64_t>(num_experts) * static_cast<uint64_t>(rows) *
                        static_cast<uint64_t>(cols / 64) * sizeof(qwen4_vnni::Q3A64Group);
            te.dtype = "U8";
            te.shape = {static_cast<int64_t>(out_bytes)};
            n_q3++;
        } else if (te.quant_kind == 2) {
            const int rows = (te.proj == 2) ? D : inter;
            const int cols = (te.proj == 2) ? inter : D;
            out_bytes = static_cast<uint64_t>(num_experts) * static_cast<uint64_t>(rows) *
                        static_cast<uint64_t>(cols / 256) * sizeof(qwen4_vnni::Q2A32SuperBlock);
            te.dtype = "U8";
            te.shape = {static_cast<int64_t>(out_bytes)};
            n_q2++;
        } else {
            n_copy++;
        }
        te.out_begin = cur_off;
        te.out_end = cur_off + out_bytes;
        cur_off = te.out_end;

        out_hdr[te.out_name] = {
            {"dtype", te.dtype},
            {"shape", te.shape},
            {"data_offsets", {te.out_begin, te.out_end}}
        };
    }

    std::string out_hdr_str = out_hdr.dump();
    // Pad JSON header with spaces so data starts 64-byte aligned
    const size_t pad = (64 - ((8 + out_hdr_str.size()) % 64)) % 64;
    out_hdr_str.append(pad, ' ');
    const uint64_t out_hdr_len = out_hdr_str.size();

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::cerr << "[ERROR] Cannot open output: " << out_path << "\n";
        return 1;
    }
    ofs.write(reinterpret_cast<const char*>(&out_hdr_len), sizeof(out_hdr_len));
    ofs.write(out_hdr_str.data(), static_cast<std::streamsize>(out_hdr_len));

    std::cout << "[PLAN] profile=" << profile << " tensors=" << entries.size()
              << " (copy=" << n_copy << ", q3_a64=" << n_q3 << ", q2_a32=" << n_q2 << ")"
              << " out_size=" << (static_cast<double>(8 + out_hdr_len + cur_off) / (1024.0 * 1024.0 * 1024.0))
              << " GiB\n" << std::flush;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> copy_buf(64ull * 1024ull * 1024ull);
    std::vector<uint8_t> raw_in;
    int done_quant = 0;
    const int total_quant = n_q3 + n_q2;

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
        const int rows = (te.proj == 2) ? D : inter;
        const int cols = (te.proj == 2) ? inter : D;

        const float* col_imp = nullptr;
        if (im.loaded && te.lid >= 0 && static_cast<uint32_t>(te.lid) < im.num_layers) {
            col_imp = (te.proj == 2) ? im.down_imp[te.lid].data() : im.up_gate_imp[te.lid].data();
        }

        if (te.quant_kind == 1) {
            const size_t stride = static_cast<size_t>(rows) * static_cast<size_t>(cols / 64);
            std::vector<qwen4_vnni::Q3A64Group> out_q3(static_cast<size_t>(num_experts) * stride);
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < num_experts; ++e) {
                qwen4_vnni::convert_flm_q4k_to_q3_a64(
                    out_q3.data() + static_cast<size_t>(e) * stride,
                    raw_in.data() + static_cast<size_t>(e) * sz_per_exp,
                    rows, cols, col_imp
                );
            }
            ofs.write(reinterpret_cast<const char*>(out_q3.data()),
                      static_cast<std::streamsize>(out_q3.size() * sizeof(qwen4_vnni::Q3A64Group)));
        } else {
            const size_t stride = static_cast<size_t>(rows) * static_cast<size_t>(cols / 256);
            std::vector<qwen4_vnni::Q2A32SuperBlock> out_q2(static_cast<size_t>(num_experts) * stride);
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < num_experts; ++e) {
                qwen4_vnni::convert_flm_q4k_to_q2_a32(
                    out_q2.data() + static_cast<size_t>(e) * stride,
                    raw_in.data() + static_cast<size_t>(e) * sz_per_exp,
                    rows, cols, col_imp
                );
            }
            ofs.write(reinterpret_cast<const char*>(out_q2.data()),
                      static_cast<std::streamsize>(out_q2.size() * sizeof(qwen4_vnni::Q2A32SuperBlock)));
        }

        done_quant++;
        if (done_quant % 15 == 0 || done_quant == total_quant) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  [" << done_quant << "/" << total_quant << "] " << te.out_name
                      << " (" << sec << "s)\n" << std::flush;
        }
    }

    ofs.flush();
    if (!ofs) {
        std::cerr << "[ERROR] Write failure on " << out_path << "\n";
        return 1;
    }
    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[DONE] Wrote " << out_path << " in " << total_s << "s\n";
    return 0;
}

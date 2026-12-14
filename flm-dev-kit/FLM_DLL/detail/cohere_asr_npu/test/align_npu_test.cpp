// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file align_npu_test.cpp
/// \brief The NPU word alignment (npu/cohere_asr_align_npu, FLM_Xclbin/cohere_asr/align) against the host aligner
///        (align/cohere_asr_aligner.cpp) on the same bf16 logits: the same words, frames and errors, and the Viterbi
///        pass's last row bit for bit. Cases are golden clips (align.json, ctc.npy, boundary.npy; the logits rounded to
///        bf16) or the engine's dumps (COHERE_ASR_ALIGN_DUMP: meta.txt, ctc.bf16, boundary.bf16).
///
///   align_npu_test ALIGN_XCLBIN DIR...      exit 1 when any case differs
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../align/cohere_asr_aligner.hpp"
#include "../npu/cohere_asr_align_npu.hpp"
#include "../npu/cohere_asr_launch.hpp"
#include "nlohmann/json.hpp"
#include "npy.hpp"

namespace {
namespace al = cohere_asr_align;
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

uint16_t f2bf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

struct case_t {
    std::string name;
    std::vector<al::word_labels> words;
    int valid = 0, frames = 0, classes = 0;
    std::vector<uint16_t> ctc, bnd;   // [frames][classes], [valid][2]
};

bool load(const std::string& dir, case_t& c) {
    namespace fs = std::filesystem;
    c.name = fs::path(dir).filename().string();
    auto round = [](const std::vector<float>& v) {
        std::vector<uint16_t> b(v.size());
        for (size_t i = 0; i < v.size(); i++) b[i] = f2bf(v[i]);
        return b;
    };
    if (fs::exists(dir + "/align.json")) {
        nlohmann::json J;
        std::ifstream(dir + "/align.json") >> J;
        c.valid = J["valid_frames"].get<int>();
        for (const auto& w : J["words"]) c.words.push_back({w["text"].get<std::string>(), w["labels"].get<std::vector<int>>()});
        const npy ctc = npy::load(dir + "/ctc.npy"), bnd = npy::load(dir + "/boundary.npy");
        c.frames = (int)ctc.shape[0];
        c.classes = (int)ctc.shape[1];
        c.ctc = round(ctc.data);
        c.bnd = round(bnd.data);
        c.bnd.resize((size_t)c.valid * 2);
        return true;
    }
    std::ifstream m(dir + "/meta.txt");
    if (!m) return false;
    m >> c.valid >> c.frames >> c.classes;
    std::string line;
    std::getline(m, line);
    while (std::getline(m, line)) {
        std::istringstream is(line);
        int n;
        is >> n;
        std::vector<int> lab(n);
        for (auto& l : lab) is >> l;
        std::string t;
        std::getline(is, t);
        if (!t.empty() && t[0] == ' ') t.erase(0, 1);
        c.words.push_back({t, lab});
    }
    auto rd = [](const std::string& p, size_t n) {
        std::vector<uint16_t> b(n);
        FILE* f = std::fopen(p.c_str(), "rb");
        const size_t k = f ? std::fread(b.data(), 2, n, f) : 0;
        if (f) std::fclose(f);
        if (k != n) b.clear();
        return b;
    };
    c.ctc = rd(dir + "/ctc.bf16", (size_t)c.frames * c.classes);
    c.bnd = rd(dir + "/boundary.bf16", (size_t)c.valid * 2);
    return !c.ctc.empty() && !c.bnd.empty();
}

/// the host's Viterbi pass (forced_align) up to its last row, as align_row feeds it
std::vector<float> host_last_row(const case_t& c, const std::vector<float>& ctc, const al::params& p) {
    std::vector<int> labels;
    for (const auto& w : c.words) labels.insert(labels.end(), w.labels.begin(), w.labels.end());
    int R = 0;
    for (size_t i = 1; i < labels.size(); i++) R += labels[i] == labels[i - 1];
    const int frames = std::min(c.frames, (c.valid + p.subsampling - 1) / p.subsampling);
    const int L = (int)labels.size(), S = 2 * L + 1, split = frames >= L + R ? 1 : 2, T = frames * split;
    std::map<int, int> column;
    for (int l : labels) column.emplace(l, 0);
    column.emplace(p.blank, 0);
    int nc = 0;
    for (auto& [cls, col] : column) col = nc++;
    std::vector<int> tg;
    for (int l : labels) tg.push_back(column[l]);
    const int blank = column[p.blank];
    std::vector<float> lp((size_t)T * nc);
    for (int t = 0; t < frames; t++) {
        const float* x = ctc.data() + (size_t)t * c.classes;
        float mx = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < c.classes; k++) mx = std::max(mx, x[k]);
        for (int s = 0; s < split; s++)
            for (const auto& [cls, col] : column) lp[((size_t)t * split + s) * nc + col] = x[cls] - mx;
    }
    const float ninf = -std::numeric_limits<float>::infinity();
    auto label = [&](int i) { return i % 2 == 0 ? blank : tg[i / 2]; };
    std::vector<float> alpha[2] = {std::vector<float>(S, ninf), std::vector<float>(S, ninf)};
    int start = T - (L + R) > 0 ? 0 : 1, end = S == 1 ? 1 : 2;
    for (int i = start; i < end; i++) alpha[0][i] = lp[label(i)];
    for (int t = 1; t < T; t++) {
        if (T - t <= L + R) {
            if (start % 2 == 1 && (start / 2 + 1 >= L || tg[start / 2] != tg[start / 2 + 1])) start++;
            start++;
        }
        if (t <= L + R) {
            if (end % 2 == 0 && end < 2 * L && tg[end / 2 - 1] != tg[end / 2]) end++;
            end++;
        }
        std::vector<float>& cur = alpha[t % 2];
        const std::vector<float>& prev = alpha[(t - 1) % 2];
        std::fill(cur.begin(), cur.end(), ninf);
        const float* row = lp.data() + (size_t)t * nc;
        int loop = start;
        if (start == 0) {
            cur[0] = prev[0] + row[blank];
            loop++;
        }
        for (int i = loop; i < std::min(end, S); i++) {
            const float x0 = prev[i], x1 = prev[i - 1];
            float x2 = ninf;
            if (i % 2 != 0 && i != 1 && tg[i / 2] != tg[i / 2 - 1]) x2 = prev[i - 2];
            const float r = x2 > x1 && x2 > x0 ? x2 : x1 > x0 && x1 > x2 ? x1 : x0;
            cur[i] = r + row[label(i)];
        }
    }
    return alpha[(T - 1) % 2];
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s ALIGN_XCLBIN|PACKAGE_DIR DIR...\n", argv[0]);
        return 2;
    }
    // align.xclbin alone, or a package folder (cohere_enc.xclbin + cohere_enc.switches with the align app): each call is
    // then the window [cold_align, call]
    namespace fs = std::filesystem;
    const bool package = fs::is_directory(argv[1]);
    xrt::device device(0);
    npu_xclbin_manager npu(npu_device::device_npu2, &device, false);
    const std::string base = std::string(argv[1]) + "/cohere_enc.xclbin";
    npu_app_manager* mgr = npu.register_xclbin(package ? base : std::string(argv[1]));
    cohere_asr_align_npu aligner(mgr);
    cohere_asr_launch::switches sw;
    if (package) {
        sw.load_file(std::string(argv[1]) + "/cohere_enc.switches", mgr->get_device(), mgr->get_context(), mgr->get_kernel_name());
        if (!sw.has("cold_align")) {
            std::fprintf(stderr, "%s: no cold_align\n", argv[1]);
            return 2;
        }
        aligner.set_window([&sw] { return sw.make_run("cold_align"); });
        std::printf("package %s: the align app's calls as [cold_align, call]\n", argv[1]);
    }
    const al::params p;
    constexpr uint32_t PITCH = 14976;
    int fails = 0, cases = 0, words = 0, words_same = 0, rows_same = 0, fallbacks = 0;
    double t_host = 0, t_npu = 0, t_dev = 0;
    for (int a = 2; a < argc; a++) {
        case_t c;
        if (!load(argv[a], c)) {
            std::printf("%s: not a case\n", argv[a]);
            continue;
        }
        cases++;
        std::vector<float> ctc((size_t)c.frames * c.classes), bnd(c.bnd.size());
        for (size_t i = 0; i < ctc.size(); i++) ctc[i] = bf2f(c.ctc[i]);
        for (size_t i = 0; i < bnd.size(); i++) bnd[i] = bf2f(c.bnd[i]);
        auto t0 = clk::now();
        const al::result host = al::align_row(c.words, ctc.data(), c.frames, c.classes, c.classes, bnd.data(), c.valid, p);
        t_host += since(t0);

        // ALIGN_LAYOUT=pass: the encoder pass's layouts (CTC in groups of 128 classes [R 256 rows][128], boundary rows of
        // 128), the rows and columns past the data garbage; else dense rows of PITCH, [valid][2]
        const bool pass_layout = std::getenv("ALIGN_LAYOUT") && std::string(std::getenv("ALIGN_LAYOUT")) == "pass";
        const uint32_t R = (uint32_t)(c.frames + 255) / 256, G = (uint32_t)(c.classes + 127) / 128, GS = R * 256 * 128;
        const size_t n_ctc = pass_layout ? (size_t)G * GS : (size_t)c.frames * PITCH, n_bnd = pass_layout ? (size_t)c.valid * 128 : c.bnd.size();
        buffer<u16> bctc = mgr->create_bo_buffer<u16>(n_ctc), bb = mgr->create_bo_buffer<u16>(n_bnd);
        std::memset(bctc.data(), 0x7F, n_ctc * 2);   // garbage: never in the max
        std::memset(bb.data(), 0x5A, n_bnd * 2);
        for (int t = 0; t < c.frames; t++)
            for (int k = 0; k < c.classes; k++) {
                const size_t at = pass_layout ? ((size_t)(k / 128) * R * 256 + t) * 128 + k % 128 : (size_t)t * PITCH + k;
                bctc.data()[at] = c.ctc[(size_t)t * c.classes + k];
            }
        for (int t = 0; t < c.valid; t++)
            for (int k = 0; k < 2; k++) bb.data()[(size_t)t * (pass_layout ? 128 : 2) + k] = c.bnd[2 * t + k];
        bctc.sync_to_device();
        bb.sync_to_device();
        cohere_asr_align_npu::logits in;
        in.ctc = &bctc;
        in.pitch = pass_layout ? 128 : PITCH;
        in.ctc_group_stride = pass_layout ? GS : 0;
        in.boundary_pitch = pass_layout ? 128 : 2;
        in.frames = c.frames;
        in.classes = c.classes;
        in.boundary = &bb;
        in.valid = c.valid;
        al::result npu_r, npu_r2;
        std::vector<float> row;
        t0 = clk::now();
        const bool ok = aligner.align(c.words, in, npu_r, p, &row);
        const std::vector<uint32_t> cyc = aligner.last_cycles();   // the debug call's phases
        t_npu += since(t0);
        t_dev += aligner.last_device_seconds();
        double best = 1e9;   // again without the debug row, the fastest of 5
        for (int k = 0; k < 5; k++) {
            aligner.align(c.words, in, npu_r2, p);
            best = std::min(best, aligner.last_device_seconds());
        }
        if (!ok) {
            std::printf("%s: past the kernel's limits\n", c.name.c_str());
            continue;
        }
        const std::vector<float> ref_row = host_last_row(c, ctc, p);
        for (float& v : row)
            if (v <= -1e29f) v = -std::numeric_limits<float>::infinity();   // the kernel's -inf
        const bool row_same = ref_row.size() == row.size() && std::memcmp(ref_row.data(), row.data(), row.size() * 4) == 0;
        rows_same += row_same;
        int same = 0;
        const bool n_same = host.words.size() == npu_r.words.size() && npu_r.words.size() == npu_r2.words.size();
        if (n_same)
            for (size_t i = 0; i < host.words.size(); i++) {
                const bool s = host.words[i].start == npu_r.words[i].start && host.words[i].end == npu_r.words[i].end &&
                               host.words[i].text == npu_r.words[i].text && npu_r2.words[i].start == npu_r.words[i].start &&
                               npu_r2.words[i].end == npu_r.words[i].end;
                same += s;
                if (!s)
                    std::printf("    %-16s host %.2f-%.2f  npu %.2f-%.2f\n", host.words[i].text.c_str(), host.words[i].start, host.words[i].end,
                                npu_r.words[i].start, npu_r.words[i].end);
            }
        words += (int)host.words.size();
        words_same += same;
        fallbacks += !npu_r.error.empty();
        const bool pass = n_same && same == (int)host.words.size() && host.error == npu_r.error && row_same;
        fails += !pass;
        std::printf("%-12s %4d frames %4zu words: %s  (words %d/%zu, last row %s, device %.2f ms; Mcycles %.2f %.2f %.2f %.2f)%s%s\n",
                    c.name.c_str(), c.valid, host.words.size(), pass ? "same" : "DIFFERENT", same, host.words.size(),
                    row_same ? "bit-exact" : "differs", best * 1e3, cyc[0] / 1e6, (cyc[1] - cyc[0]) / 1e6,
                    (cyc[2] - cyc[1]) / 1e6, (cyc[3] - cyc[2]) / 1e6, host.error.empty() ? "" : "  host: ", host.error.c_str());
        if (!row_same && ref_row.size() == row.size()) {
            int shown = 0;
            for (size_t i = 0; i < row.size() && shown < 5; i++)
                if (std::memcmp(&ref_row[i], &row[i], 4)) {
                    std::printf("    state %zu: host %.9g npu %.9g\n", i, ref_row[i], row[i]);
                    shown++;
                }
        }
    }
    std::printf("\n%d cases, %d words: %d the same; last Viterbi row bit-exact in %d; %d placement fallbacks\n", cases, words, words_same,
                rows_same, fallbacks);
    std::printf("host aligner %.1f ms per case; NPU %.1f ms per call (device %.1f ms, debug row included)\n", 1e3 * t_host / std::max(cases, 1),
                1e3 * t_npu / std::max(cases, 1), 1e3 * t_dev / std::max(cases, 1));
    std::printf("%s\n", fails ? "FAIL" : "PASSED");
    return fails ? 1 : 0;
}

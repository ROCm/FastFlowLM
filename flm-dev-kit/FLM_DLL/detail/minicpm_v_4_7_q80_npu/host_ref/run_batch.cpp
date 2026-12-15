// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file run_batch.cpp
/// \brief The engine's batch table (flm_batch_api.h) against its serial path: every prompt's logits, step by step, must be the same bits.
///
///   run_batch <model_dir> <xclbin_dir> --prompts a.txt,b.txt,... [--count P] [--steps S] [--slots B] [--foreign F] [--every K]
///             [--max-l N] [--hash-log out.txt] [--tail-forward T] [--max-active A]
///
/// Prompts are files of whitespace-separated token ids; prompt i is file i mod (number of files), cut 7 * (i / files) tokens shorter,
/// so lengths differ. Prompt i decodes S + (13 * i) % 29 greedy steps (argmax), so prompts end at different steps.
///   without --slots: serial: for each prompt clear_context(), prefill(), then forward() per step (FLM_MINICPM_V_BATCH as the caller set it).
///   --slots B:       FLM_MINICPM_V_BATCH=B; up to B prompts at once: a free slot takes the next prompt (select_slot + prefill, one per
///                    iteration, as the server's batch loop admits), otherwise one decode_step for every active slot; a finished slot is
///                    cleared with slot_clear and reused. --foreign F dispatches an empty sequence of another xclbin of the folder (file F)
///                    every K steps between two steps. --tail-forward T: once one prompt decodes alone and has at most T steps left, it
///                    finishes through forward() on its slot (selected), after decode_step moved that slot on. --max-active A: at most A
///                    prompts at once (A = 1: only one-row steps); the slot a prompt takes rotates over all B.
/// The hash log has one line per prompt and step: "p<i> s<step> <token> <fnv64 of the vocab_size logits>" (step 0 = the prefill's
/// logits), sorted, so two runs compare with cmp.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "models/minicpm_v_4_7_q80/minicpm_v_4_7_q80_npu.hpp"

using steady = std::chrono::steady_clock;

static double ms_since(steady::time_point t) {
    return std::chrono::duration<double, std::milli>(steady::now() - t).count();
}

static uint64_t fnv(const uint16_t* v, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h = (h ^ (v[i] & 0xff)) * 1099511628211ull;
        h = (h ^ (v[i] >> 8)) * 1099511628211ull;
    }
    return h;
}

static int argmax(const uint16_t* v, size_t n) {
    auto as_float = [](uint16_t b) {
        uint32_t u = (uint32_t)b << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    int best = 0;
    float best_v = as_float(v[0]);
    for (size_t i = 1; i < n; i++) {
        const float f = as_float(v[i]);
        if (f > best_v) {
            best_v = f;
            best = (int)i;
        }
    }
    return best;
}

static std::vector<int> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<int> ids;
    int v;
    while (f >> v) ids.push_back(v);
    return ids;
}

static std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

struct record_t {
    int token;
    uint64_t hash;
};

struct prompt_t {
    std::vector<int> ids;
    int steps = 0;
    std::vector<record_t> rec;
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <model_dir> <xclbin_dir> --prompts a,b [--count P] [--steps S] [--slots B] [--foreign F]"
                  << " [--every K] [--max-l N] [--hash-log out] [--tail-forward T]\n";
        return 2;
    }
    const std::string model_dir = argv[1], xclbin_dir = argv[2];
    std::string prompts_arg, foreign, hash_log;
    int count = 0, steps = 64, slots = 0, every = 1, max_l = 32768, tail_forward = 0, max_active = 0;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--prompts") prompts_arg = argv[i + 1];
        else if (a == "--count") count = std::atoi(argv[i + 1]);
        else if (a == "--steps") steps = std::atoi(argv[i + 1]);
        else if (a == "--slots") slots = std::atoi(argv[i + 1]);
        else if (a == "--foreign") foreign = argv[i + 1];
        else if (a == "--every") every = std::max(1, std::atoi(argv[i + 1]));
        else if (a == "--max-l") max_l = std::atoi(argv[i + 1]);
        else if (a == "--hash-log") hash_log = argv[i + 1];
        else if (a == "--tail-forward") tail_forward = std::atoi(argv[i + 1]);
        else if (a == "--max-active") max_active = std::atoi(argv[i + 1]);
        else { std::cerr << "unknown option " << a << "\n"; return 2; }
    }
    const std::vector<std::string> files = split_commas(prompts_arg);
    if (files.empty()) { std::cerr << "--prompts is required\n"; return 2; }
    if (count <= 0) count = (int)files.size();
    if (slots > 0) {
        const std::string b = std::to_string(slots);
#if defined(_WIN32)
        _putenv_s("FLM_MINICPM_V_BATCH", b.c_str());
#else
        setenv("FLM_MINICPM_V_BATCH", b.c_str(), 1);
#endif
    }

    std::vector<prompt_t> prompts((size_t)count);
    for (int i = 0; i < count; i++) {
        std::vector<int> ids = read_ids(files[(size_t)i % files.size()]);
        const int cut = 7 * (i / (int)files.size());
        if ((int)ids.size() - cut < 8) throw std::runtime_error("prompt " + std::to_string(i) + " is too short after the cut");
        ids.resize(ids.size() - (size_t)cut);
        prompts[(size_t)i].ids = ids;
        prompts[(size_t)i].steps = steps + (13 * i) % 29;
    }

    LM_Config config;
    config.model_path = model_dir;
    {
        std::filesystem::path dir = std::filesystem::absolute(xclbin_dir).lexically_normal();
        if (dir.filename().empty()) dir = dir.parent_path();
        config.model_name = dir.filename().string();
        config.exec_path = dir.parent_path().parent_path().string();
    }
    {
        std::ifstream cf(model_dir + "/config.json");
        config._json_config = nlohmann::json::parse(cf);
    }
    flm_rt::device device(0u);
    npu_xclbin_manager npu(npu_device::device_npu2, &device, false);

    auto t0 = steady::now();
    minicpm_v_4_7_q80_npu engine(config, &npu, max_l);
    {
        Q4NX q4nx(model_dir);
        engine.load_weights(q4nx);
    }
    std::cout << "load: " << ms_since(t0) << " ms" << std::endl;

    const flm_batch_api* api = minicpm_v_4_7_q80_batch_api(static_cast<causal_lm*>(&engine));
    void* handle = static_cast<causal_lm*>(&engine);
    std::cout << "batch table: " << (api ? "yes" : "no") << ", slots " << (api ? api->max_slots(handle) : 1) << std::endl;

    std::unique_ptr<npu_app> foreign_app;
    if (!foreign.empty()) {
        npu_app_manager* fm = npu.register_xclbin((std::filesystem::path(xclbin_dir) / foreign).string());
        foreign_app = std::make_unique<npu_app>(fm->create_app());
        foreign_app->seq()->clear_cmds();
        foreign_app->seq()->cmds2seq();
    }
    int foreign_runs = 0;

    double decode_ms = 0;
    long long decode_tokens = 0;
    std::map<int, std::pair<double, int>> step_ms;   // n -> (sum ms, steps)

    if (slots == 0) {
        for (int i = 0; i < count; i++) {
            prompt_t& p = prompts[(size_t)i];
            engine.clear_context();
            std::vector<int> ids = p.ids;
            buffer<bf16> l = engine.prefill(ids);
            const uint16_t* row = reinterpret_cast<const uint16_t*>(l.data());
            int tok = argmax(row, l.size());
            p.rec.push_back({tok, fnv(row, l.size())});
            auto td = steady::now();
            for (int s = 1; s <= p.steps; s++) {
                buffer<bf16> y = engine.forward(tok);
                const uint16_t* r = reinterpret_cast<const uint16_t*>(y.data());
                tok = argmax(r, y.size());
                p.rec.push_back({tok, fnv(r, y.size())});
            }
            decode_ms += ms_since(td);
            decode_tokens += p.steps;
        }
    } else {
        if (!api) { std::cerr << "FAIL: the engine has no batch table (layer_batch.xclbin missing?)\n"; return 1; }
        const int B = api->max_slots(handle);
        const int A = (max_active > 0 && max_active < B) ? max_active : B;
        int rotate = 0;
        const int vocab = api->vocab_size(handle);
        struct active_t { int prompt = -1; int done = 0; int next = 0; };
        std::vector<active_t> slot((size_t)B);
        std::deque<int> queue;
        for (int i = 0; i < count; i++) queue.push_back(i);
        for (int s = 0; s < B; s++) api->slot_clear(handle, s);
        int step_no = 0;
        auto tdec = steady::now();
        while (true) {
            int free_slot = -1;
            int active = 0;
            for (int k = 0; k < B; k++) {
                const int s = (k + rotate) % B;
                if (slot[(size_t)s].prompt < 0) { if (free_slot < 0) free_slot = s; }
                else active++;
            }
            if (active >= A) free_slot = -1;
            if (free_slot >= 0 && !queue.empty()) {
                const int i = queue.front();
                queue.pop_front();
                prompt_t& p = prompts[(size_t)i];
                if (api->select_slot(handle, free_slot) != 0) { std::cerr << "FAIL: select_slot: " << api->last_error(handle) << "\n"; return 1; }
                std::vector<int> ids = p.ids;
                buffer<bf16> l = engine.prefill(ids);
                const uint16_t* row = reinterpret_cast<const uint16_t*>(l.data());
                const int tok = argmax(row, l.size());
                p.rec.push_back({tok, fnv(row, l.size())});
                slot[(size_t)free_slot] = {i, 0, tok};
                rotate++;
                continue;
            }
            if (active == 0) break;
            // the last prompt's tail through forward(): only when it decodes alone, on the selected slot
            if (tail_forward > 0 && active == 1 && queue.empty()) {
                int s = 0;
                while (slot[(size_t)s].prompt < 0) s++;
                active_t& a = slot[(size_t)s];
                prompt_t& p = prompts[(size_t)a.prompt];
                if (p.steps - a.done <= tail_forward) {
                    if (api->select_slot(handle, s) != 0) { std::cerr << "FAIL: select_slot\n"; return 1; }
                    std::cout << "tail-forward: prompt " << a.prompt << ", last " << (p.steps - a.done) << " steps through forward() on slot " << s << std::endl;
                    while (a.done < p.steps) {
                        buffer<bf16> y = engine.forward(a.next);
                        const uint16_t* r = reinterpret_cast<const uint16_t*>(y.data());
                        a.next = argmax(r, y.size());
                        p.rec.push_back({a.next, fnv(r, y.size())});
                        a.done++;
                    }
                    if (api->slot_length(handle, s) != (int)p.ids.size() + p.steps) {
                        std::cerr << "FAIL: slot " << s << " length " << api->slot_length(handle, s) << "\n";
                        return 1;
                    }
                    api->slot_clear(handle, s);
                    a = active_t{};
                    continue;
                }
            }
            std::vector<int> ss, ids;
            for (int s = 0; s < B; s++) {
                if (slot[(size_t)s].prompt >= 0) { ss.push_back(s); ids.push_back(slot[(size_t)s].next); }
            }
            const uint16_t* rows = nullptr;
            auto ts = steady::now();
            if (api->decode_step(handle, (int)ss.size(), ss.data(), ids.data(), &rows) != 0) {
                std::cerr << "FAIL: decode_step: " << api->last_error(handle) << "\n";
                return 1;
            }
            const double ms = ms_since(ts);
            step_ms[(int)ss.size()].first += ms;
            step_ms[(int)ss.size()].second++;
            decode_tokens += (long long)ss.size();
            step_no++;
            for (size_t r = 0; r < ss.size(); r++) {
                active_t& a = slot[(size_t)ss[r]];
                prompt_t& p = prompts[(size_t)a.prompt];
                const uint16_t* row = rows + r * (size_t)vocab;
                a.next = argmax(row, (size_t)vocab);
                p.rec.push_back({a.next, fnv(row, (size_t)vocab)});
                a.done++;
                if (a.done == p.steps) {
                    if (api->slot_length(handle, ss[r]) != (int)p.ids.size() + p.steps) {
                        std::cerr << "FAIL: slot " << ss[r] << " length " << api->slot_length(handle, ss[r]) << "\n";
                        return 1;
                    }
                    if (api->slot_clear(handle, ss[r]) != 0) { std::cerr << "FAIL: slot_clear\n"; return 1; }
                    a = active_t{};
                }
            }
            if (foreign_app && step_no % every == 0) {
                (*foreign_app)();
                foreign_runs++;
            }
        }
        decode_ms = ms_since(tdec);
    }

    std::vector<std::string> lines;
    for (int i = 0; i < count; i++) {
        const prompt_t& p = prompts[(size_t)i];
        for (size_t s = 0; s < p.rec.size(); s++) {
            char b[96];
            std::snprintf(b, sizeof b, "p%03d s%03zu %d %016llx", i, s, p.rec[s].token, (unsigned long long)p.rec[s].hash);
            lines.push_back(b);
        }
        if ((int)p.rec.size() != p.steps + 1) {
            std::cerr << "FAIL: prompt " << i << " has " << p.rec.size() << " records, expected " << p.steps + 1 << "\n";
            return 1;
        }
    }
    std::sort(lines.begin(), lines.end());
    if (!hash_log.empty()) {
        std::ofstream f(hash_log);
        for (auto& l : lines) f << l << "\n";
    }
    std::cout << "prompts " << count << ", lengths";
    for (auto& p : prompts) std::cout << " " << p.ids.size();
    std::cout << "\nrecords " << lines.size() << ", decode tokens " << decode_tokens << ", decode wall " << decode_ms << " ms ("
              << (decode_ms / std::max<long long>(1, decode_tokens)) << " ms/token)";
    if (foreign_app) std::cout << ", foreign runs " << foreign_runs;
    std::cout << "\n";
    for (auto& kv : step_ms) {
        std::cout << "  n=" << kv.first << ": " << kv.second.second << " steps, " << kv.second.first / kv.second.second << " ms/step, "
                  << kv.second.first / kv.second.second / kv.first << " ms/token\n";
    }
    std::cout << "DONE" << std::endl;
    return 0;
}

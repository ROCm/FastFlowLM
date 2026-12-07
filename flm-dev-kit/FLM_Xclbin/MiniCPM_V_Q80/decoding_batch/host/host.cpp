// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file host.cpp
/// \brief Qwen3.5-2B decode speed test: all 24 layers at a random 10K context, timed the way the engine runs them
/// \note See README.md in this folder.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <thread>
#include <boost/program_options.hpp>
#include "npu_utils/npu_utils.hpp"
#include "lm_config.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "qwen3_5vl_model_def.hpp"
#include "qwen3_5vl_npu_sequence.hpp"
#include "cpu_ref.hpp"
#include "q80_rows_model.hpp"
#include <functional>

namespace po = boost::program_options;
using steady = std::chrono::steady_clock;

struct bench_args_t {
    std::string model_path;
    std::string xclbin_path;
    int context_len;
    int iterations;
    int warmup;
    bool per_layer;
    bool check;
    float kv_scale;
    std::string prompt_ids;
    std::string kv_quant;
    std::vector<cpu_ref::kv_quant_t> kv_quants;
    int repeat;
    int gap_ms;
    std::string lm_head_xclbin;
    bool lm_head_in_layer;
    bool no_proj_mode;
    bool stateless;
    uint32_t seed;
    bool model_check;
    int raw_check;
    int batch;
    int steps;
    std::string prompts;
    bool solo_only;
    std::string hash_log;
    int rows;
    std::string ref_xclbin;
    std::string layer_check;
    int switch_check;
};

struct layer_buffers_t {
    buffer<u8> proj;
    buffer<bf16> rms;
    buffer<bf16> rope_rms;
    buffer<bf16> cache;
};

struct stats_t {
    double mean = 0, std = 0, min = 0, max = 0;
};

static bool parse_args(int argc, char* argv[], bench_args_t& args) {
    po::options_description desc("Allowed options");
    desc.add_options()
        ("help,h", "Show help")
        ("model-path,p", po::value<std::string>(&args.model_path)->default_value("/path/to/models/Qwen3.5-2B-NPU2"), "Model folder (model.q4nx, config.json)")
        ("xclbin,x", po::value<std::string>(&args.xclbin_path)->default_value("build/QWEN3_5_2B/xclbins/layer.xclbin"), "Decode layer xclbin")
        ("len,l", po::value<int>(&args.context_len)->default_value(10240), "Tokens already in the cache; the test decodes token len + 1")
        ("iters,i", po::value<int>(&args.iterations)->default_value(20), "Measured decode steps")
        ("warmup,w", po::value<int>(&args.warmup)->default_value(3), "Unmeasured decode steps first")
        ("per-layer", po::bool_switch(&args.per_layer), "Also time every layer as its own run")
        ("check", po::bool_switch(&args.check), "Check every layer against the fp32 CPU reference instead of timing")
        ("kv-scale", po::value<float>(&args.kv_scale)->default_value(1.0f), "Range of the random K cache (larger = peakier attention)")
        ("prompt-ids", po::value<std::string>(&args.prompt_ids)->default_value(""), "Token-id file: build a real context by decoding the first len tokens")
        ("kv-quant", po::value<std::string>(&args.kv_quant)->default_value("none"), "With --check: also simulate an 8-bit KV cache on the CPU: none, int8, fp8, all")
        ("repeat", po::value<int>(&args.repeat)->default_value(0), "Determinism test: run the same decode step N times from one saved state, both run styles")
        ("lm-head", po::value<std::string>(&args.lm_head_xclbin)->default_value(""), "Also time lm_head.xclbin: alone, and alternating with the layers like the engine")
        ("lm-head-in-layer", po::bool_switch(&args.lm_head_in_layer), "lm_head as a 25th run in layer.xclbin: check logits vs CPU, then time it")
        ("no-proj-mode", po::bool_switch(&args.no_proj_mode), "Do not write the projection mode RTP (for xclbins built before it existed)")
        ("stateless", po::bool_switch(&args.stateless), "Drive an _SL xclbin (STATELESS_X): x in and out of every layer run, gate mode RTP")
        ("model-check", po::bool_switch(&args.model_check), "CPU only: the x86 Q8_0 model, every layer projection, rows 1..8 at once vs one at a time")
        ("raw-check", po::value<int>(&args.raw_check)->default_value(0), "lm_head without the final norm for 1..N rows: NPU vs the x86 model, batched vs one row, and timing")
        ("batch", po::value<int>(&args.batch)->default_value(0), "Decode B prompts at once (layers per slot, one lm_head run for all), then each alone; compare")
        ("steps", po::value<int>(&args.steps)->default_value(64), "Decode steps per prompt for --batch")
        ("prompts", po::value<std::string>(&args.prompts)->default_value(""), "Comma-separated token-id files for --batch (slot b uses file b mod n, cut shorter for b >= n)")
        ("solo-only", po::bool_switch(&args.solo_only), "With --batch: only the one-row decode (to compare two xclbins)")
        ("hash-log", po::value<std::string>(&args.hash_log)->default_value(""), "With --batch: write one line per slot and step (token, logits hash)")
        ("gap-ms", po::value<int>(&args.gap_ms)->default_value(0), "Determinism test: pause between per-layer runs")
        ("rows", po::value<int>(&args.rows)->default_value(1), "Sequences every layer run of --xclbin carries (its BATCH_B)")
        ("ref-xclbin", po::value<std::string>(&args.ref_xclbin)->default_value(""), "One-row _SL layer xclbin to compare a --rows > 1 xclbin with")
        ("layer-check", po::value<std::string>(&args.layer_check)->default_value(""), "attn or linear: one layer run with --rows sequences vs each sequence alone on --ref-xclbin")
        ("switch-check", po::value<int>(&args.switch_check)->default_value(0), "With --batch and --rows: also time N steps that alternate a --ref-xclbin one-row step and a --rows step")
        ("seed,s", po::value<uint32_t>(&args.seed)->default_value(1234), "Random seed for cache, state and input");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (vm.count("help")) {
        std::cout << desc << std::endl;
        return false;
    }
    if (args.kv_quant == "int8" || args.kv_quant == "all") {
        args.kv_quants.push_back(cpu_ref::kv_quant_t::int8);
    }
    if (args.kv_quant == "fp8" || args.kv_quant == "all") {
        args.kv_quants.push_back(cpu_ref::kv_quant_t::fp8);
    }
    return true;
}

static LM_Config make_config(const std::string& model_path) {
    LM_Config config;
    config.model_path = model_path;
    config.model_name = std::filesystem::path(model_path).filename().string();
    std::ifstream file(std::filesystem::path(model_path) / "config.json");
    config._json_config = nlohmann::json::parse(file);
    config._json_config["is_vlm"] = false;
    config.flm_version = config._json_config.value("flm_version", std::string("0.0.0"));
    return config;
}

static int round_up_pow2(int value) {
    int result = 4096;
    while (result < value) {
        result *= 2;
    }
    return result;
}

static void fill_random_bf16(bf16* dst, size_t count, float range, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-range, range);
    for (size_t i = 0; i < count; i++) {
        dst[i] = (bf16)dist(rng);
    }
}

static void fill_random_f32(float* dst, size_t count, float range, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-range, range);
    for (size_t i = 0; i < count; i++) {
        dst[i] = dist(rng);
    }
}

static void fill_attention_cache(layer_buffers_t& layer, const qwen3_5vl_desc& desc, size_t V_offset, int context_len, float k_range, std::mt19937& rng) {
    bf16* k_rows = layer.cache.data();
    bf16* v_rows = layer.cache.data() + V_offset;
    fill_random_bf16(k_rows, (size_t)context_len * desc.DK, k_range, rng);
    fill_random_bf16(v_rows, (size_t)context_len * desc.DV, 1.0f, rng);
    layer.cache.sync_to_device();
}

static void fill_linear_state(layer_buffers_t& layer, qwen3_5vl_desc& desc, std::mt19937& rng) {
    size_t conv_count = desc.get_s_offset();
    size_t state_count = (size_t)desc.linear_num_v_heads * desc.linear_v_head_dim * desc.linear_qk_head_dim;
    fill_random_bf16(layer.cache.data(), conv_count, 0.5f, rng);
    float* state = reinterpret_cast<float*>(layer.cache.data() + conv_count);
    fill_random_f32(state, state_count, 0.05f, rng);
    layer.cache.sync_to_device();
}

static bool is_first_linear_layer(const qwen3_5vl_desc& desc, int layer_idx) {
    return layer_idx % desc.full_attention_interval == 0;
}

static void set_rope_position(std::vector<layer_buffers_t>& layers, qwen3_5vl_desc& desc, int position) {
    int half = desc.RoPE_DIM / 2;
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        if (!desc.is_attn_layer(i)) {
            continue;
        }
        bf16* rope = layers[i].rope_rms.data();
        for (int j = 0; j < half; j++) {
            rope[j] = (bf16)std::cos(desc.inv_freq[j] * position);
            rope[half + j] = (bf16)std::sin(desc.inv_freq[j] * position);
        }
        layers[i].rope_rms.sync_to_device();
    }
}

struct compare_t {
    double cos = 0, rel = 0, max_abs = 0;
    double mean_err = 0;      // mean(npu - ref): a rounding bias shows here
    double mean_abs_err = 0;  // mean |npu - ref|
};

static std::vector<float> to_float(const bf16* src, size_t count) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; i++) {
        out[i] = (float)src[i];
    }
    return out;
}

static compare_t compare(const std::vector<float>& npu, const std::vector<float>& ref) {
    double dot = 0, nn = 0, rr = 0, dd = 0;
    compare_t c;
    for (size_t i = 0; i < ref.size(); i++) {
        double diff = (double)npu[i] - ref[i];
        dot += (double)npu[i] * ref[i];
        nn += (double)npu[i] * npu[i];
        rr += (double)ref[i] * ref[i];
        dd += diff * diff;
        c.max_abs = std::max(c.max_abs, std::fabs(diff));
        c.mean_err += diff;
        c.mean_abs_err += std::fabs(diff);
    }
    c.mean_err /= std::max<size_t>(ref.size(), 1);
    c.mean_abs_err /= std::max<size_t>(ref.size(), 1);
    c.cos = dot / (std::sqrt(nn * rr) + 1e-30);
    c.rel = std::sqrt(dd / (rr + 1e-30));
    return c;
}

static void print_compare(int layer, const char* kind, const char* what, const compare_t& c, double& worst_cos) {
    worst_cos = std::min(worst_cos, c.cos);
    std::cout << std::setw(5) << layer << "  " << std::left << std::setw(8) << kind << std::setw(10) << what << std::right
              << std::scientific << std::setprecision(3)
              << "  cos " << std::fixed << std::setprecision(6) << c.cos
              << "  rel " << std::scientific << std::setprecision(3) << c.rel
              << "  max_abs " << c.max_abs << "  mean_err " << std::showpos << c.mean_err << std::noshowpos
              << "  mean_abs " << c.mean_abs_err << (c.cos < 0.999 ? "   <-- low" : "") << std::defaultfloat << std::endl;
}

struct npu_apps_t {
    npu_app& attn_layer;
    npu_app& linear_layer;
    npu_app& first_linear_layer;
    npu_app& set_layer_rtp;
};

static npu_app& app_for_layer(qwen3_5vl_desc& desc, npu_apps_t& apps, int layer) {
    if (desc.is_attn_layer(layer)) {
        return apps.attn_layer;
    }
    return is_first_linear_layer(desc, layer) ? apps.first_linear_layer : apps.linear_layer;
}

static void run_layer_alone(qwen3_5vl_desc& desc, npu_apps_t& apps, std::vector<layer_buffers_t>& layers,
                            buffer<bf16>& x, int layer) {
    xrt::run run = app_for_layer(desc, apps, layer).create_run(x, layers[layer].proj, layers[layer].rms,
                                                               layers[layer].rope_rms, layers[layer].cache);
    run.start();
    run.wait();
}

static std::vector<int> read_ids(const std::string& path) {
    std::ifstream file(path);
    std::vector<int> ids;
    int id;
    while (file >> id) {
        ids.push_back(id);
    }
    return ids;
}

static void set_x_to_token(buffer<bf16>& x, const buffer<u8>& lm_head, int token, int D, bool lm_head_bf16) {
    std::vector<float> row = cpu_ref::embed_token(lm_head, token, D, lm_head_bf16);
    for (int i = 0; i < D; i++) {
        x[i] = (bf16)row[i];
    }
    x.sync_to_device();
}

static void prefill_with_decode(qwen3_5vl_desc& desc, qwen3_5vl_npu_sequence& sequence, npu_app_manager* manager,
                                npu_apps_t& apps, std::vector<layer_buffers_t>& layers, buffer<bf16>& x,
                                const buffer<u8>& lm_head, const std::vector<int>& ids, int count) {
    for (auto& layer : layers) {
        layer.cache.memset((bf16)0);
        layer.cache.sync_to_device();
    }
    auto t0 = steady::now();
    for (int t = 0; t < count; t++) {
        set_x_to_token(x, lm_head, ids[t], desc.D, desc.bf16_weights);
        sequence.gen_set_context(apps.set_layer_rtp.seq(), t + 1);
        sequence.gen_layer_seq(apps.attn_layer.seq(), t + 1, true);
        set_rope_position(layers, desc, t);
        xrt::runlist run = manager->create_runlist();
        run.add(apps.set_layer_rtp.create_run());
        for (int i = 0; i < desc.num_hidden_layers; i++) {
            run.add(app_for_layer(desc, apps, i).create_run(x, layers[i].proj, layers[i].rms, layers[i].rope_rms, layers[i].cache));
        }
        run.execute();
        run.wait();
        if ((t + 1) % 2048 == 0 || t + 1 == count) {
            header_print("info", "prefill by decode: " << t + 1 << " / " << count << " tokens, "
                         << std::fixed << std::setprecision(1) << std::chrono::duration<double>(steady::now() - t0).count() << " s");
        }
    }
    for (auto& layer : layers) {
        layer.cache.sync_from_device();
    }
}

struct saved_state_t {
    std::vector<std::vector<bf16>> caches;
    std::vector<bf16> x;
};

static saved_state_t save_state(std::vector<layer_buffers_t>& layers, buffer<bf16>& x) {
    saved_state_t s;
    for (auto& layer : layers) {
        layer.cache.sync_from_device();
        s.caches.emplace_back(layer.cache.data(), layer.cache.data() + layer.cache.size());
    }
    x.sync_from_device();
    s.x.assign(x.data(), x.data() + x.size());
    return s;
}

static void restore_state(const saved_state_t& s, std::vector<layer_buffers_t>& layers, buffer<bf16>& x) {
    for (size_t i = 0; i < layers.size(); i++) {
        memcpy(layers[i].cache.data(), s.caches[i].data(), s.caches[i].size() * sizeof(bf16));
        layers[i].cache.sync_to_device();
    }
    memcpy(x.data(), s.x.data(), s.x.size() * sizeof(bf16));
    x.sync_to_device();
}

static uint64_t state_checksum(const saved_state_t& s, int D) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const bf16* p, size_t n) {
        const unsigned char* b = reinterpret_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n * sizeof(bf16); i++) {
            h = (h ^ b[i]) * 1099511628211ull;
        }
    };
    for (auto& c : s.caches) {
        mix(c.data(), c.size());
    }
    mix(s.x.data(), D);
    return h;
}

static size_t count_diff(const bf16* a, const bf16* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; i++) {
        d += memcmp(&a[i], &b[i], sizeof(bf16)) != 0;
    }
    return d;
}

static void run_step(qwen3_5vl_desc& desc, npu_app_manager* manager, npu_apps_t& apps,
                     std::vector<layer_buffers_t>& layers, buffer<bf16>& x, bool per_layer, int gap_ms) {
    if (per_layer) {
        xrt::run rtp = apps.set_layer_rtp.create_run();
        rtp.start();
        rtp.wait();
        for (int i = 0; i < desc.num_hidden_layers; i++) {
            run_layer_alone(desc, apps, layers, x, i);
            std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
        }
        return;
    }
    xrt::runlist run = manager->create_runlist();
    run.add(apps.set_layer_rtp.create_run());
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        run.add(app_for_layer(desc, apps, i).create_run(x, layers[i].proj, layers[i].rms, layers[i].rope_rms, layers[i].cache));
    }
    run.execute();
    run.wait();
}

static int run_determinism(const bench_args_t& args, qwen3_5vl_desc& desc, npu_app_manager* manager, npu_apps_t& apps,
                           std::vector<layer_buffers_t>& layers, buffer<bf16>& x) {
    saved_state_t start = save_state(layers, x);
    int bad_runs = 0;
    for (bool per_layer : {false, true}) {
        std::cout << "\n" << (per_layer ? "one run per layer" : "one run list per token (engine style)")
                  << ": " << args.repeat << " repeats of the same step\n";
        saved_state_t first;
        for (int r = 0; r < args.repeat; r++) {
            restore_state(start, layers, x);
            run_step(desc, manager, apps, layers, x, per_layer, args.gap_ms);
            saved_state_t now = save_state(layers, x);
            if (r == 0) {
                first = now;
                std::cout << "  repeat 0 checksum of all caches + x: " << std::hex << state_checksum(now, desc.D) << std::dec << std::endl;
                continue;
            }
            std::string report;
            for (size_t i = 0; i < layers.size(); i++) {
                size_t d = count_diff(now.caches[i].data(), first.caches[i].data(), now.caches[i].size());
                if (d) {
                    report += " L" + std::to_string(i) + ":" + std::to_string(d);
                }
            }
            size_t dx = count_diff(now.x.data(), first.x.data(), desc.D);
            if (dx) {
                report += " x:" + std::to_string(dx);
            }
            bad_runs += !report.empty();
            std::cout << "  repeat " << r << (report.empty() ? ": identical to repeat 0" : ": DIFFERS (values per layer)" + report) << std::endl;
        }
    }
    std::cout << "\n" << bad_runs << " repeats differed" << std::endl;
    return bad_runs;
}

static stats_t compute_stats(const std::vector<double>& values);

static double time_run_us(xrt::run& run) {
    auto t0 = steady::now();
    run.start();
    run.wait();
    return std::chrono::duration<double, std::micro>(steady::now() - t0).count();
}

static double time_runlist_us(xrt::runlist& run) {
    auto t0 = steady::now();
    run.execute();
    run.wait();
    return std::chrono::duration<double, std::micro>(steady::now() - t0).count();
}

static void bench_lm_head(const bench_args_t& args, qwen3_5vl_desc& desc, qwen3_5vl_npu_sequence& sequence,
                          npu_xclbin_manager& npu, npu_app& owner, xrt::runlist& layers_run, buffer<bf16>& x, Q4NX& q4nx) {
    npu_app_manager* lm_manager = npu.register_xclbin(args.lm_head_xclbin);
    npu_app lm_head = lm_manager->create_app();
    buffer<u8> lm_weights = owner.create_bo_buffer<u8>(desc.get_lm_head_w_size());
    buffer<bf16> logits = owner.create_bo_buffer<bf16>(desc.vocab_size_padded);
    buffer<u8> raw;
    q4nx.load_weights(raw, "lm_head.weight");
    desc.reorder_cpy_lm_head(lm_weights.data(), raw, desc.D, flm_q80, 4);
    lm_weights.sync_to_device();
    sequence.gen_lm_head_seq(lm_head.seq(), desc.vocab_size_padded, desc.D);
    xrt::run lm_run = lm_head.create_run(logits, lm_weights, x);

    std::vector<double> lm_alone, layers_alone, layers_alt, lm_alt;
    for (int i = 0; i < args.warmup + args.iterations; i++) {
        double us = time_run_us(lm_run);
        if (i >= args.warmup) lm_alone.push_back(us);
    }
    for (int i = 0; i < args.warmup + args.iterations; i++) {
        double us = time_runlist_us(layers_run);
        if (i >= args.warmup) layers_alone.push_back(us);
    }
    for (int i = 0; i < args.warmup + args.iterations; i++) {
        double a = time_runlist_us(layers_run);
        double b = time_run_us(lm_run);
        if (i >= args.warmup) {
            layers_alt.push_back(a);
            lm_alt.push_back(b);
        }
    }
    stats_t la = compute_stats(lm_alone), ya = compute_stats(layers_alone);
    stats_t yb = compute_stats(layers_alt), lb = compute_stats(lm_alt);
    std::cout << std::fixed << std::setprecision(3)
              << "\nlm_head (" << args.lm_head_xclbin << "), ms per call, mean +- std:\n"
              << "  lm_head alone, back to back      " << la.mean / 1000 << " +- " << la.std / 1000 << "\n"
              << "  24 layers alone, back to back    " << ya.mean / 1000 << " +- " << ya.std / 1000 << "\n"
              << "  alternating like the engine:\n"
              << "    24 layers (after lm_head)      " << yb.mean / 1000 << " +- " << yb.std / 1000
              << "   -> switch into layer.xclbin ~" << (yb.mean - ya.mean) / 1000 << "\n"
              << "    lm_head (after layers)         " << lb.mean / 1000 << " +- " << lb.std / 1000
              << "   -> switch into lm_head.xclbin ~" << (lb.mean - la.mean) / 1000 << "\n"
              << "    token total                    " << (yb.mean + lb.mean) / 1000 << std::endl;
}

static void add_layer_runs(xrt::runlist& run, qwen3_5vl_desc& desc, npu_apps_t& apps,
                           std::vector<layer_buffers_t>& layers, buffer<bf16>& x) {
    run.add(apps.set_layer_rtp.create_run());
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        run.add(app_for_layer(desc, apps, i).create_run(x, layers[i].proj, layers[i].rms, layers[i].rope_rms, layers[i].cache));
    }
}

static std::vector<int> top_k(const std::vector<float>& v, int k) {
    std::vector<int> idx(v.size());
    for (size_t i = 0; i < v.size(); i++) {
        idx[i] = (int)i;
    }
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&v](int a, int b) { return v[a] > v[b]; });
    idx.resize(k);
    return idx;
}

static int run_lm_head_in_layer(const bench_args_t& args, qwen3_5vl_desc& desc, qwen3_5vl_npu_sequence& sequence,
                                npu_app_manager* manager, npu_apps_t& apps, npu_app& lm_app,
                                std::vector<layer_buffers_t>& layers, buffer<bf16>& x, const buffer<bf16>& x_input,
                                Q4NX& q4nx, const std::vector<int>& ids) {
    const int D = desc.D;
    const int rows = desc.get_lm_head_in_layer_rows();
    buffer<u8> weights = lm_app.create_bo_buffer<u8>(desc.get_lm_head_in_layer_w_size());
    buffer<bf16> norm = lm_app.create_bo_buffer<bf16>(D);
    buffer<bf16> logits = lm_app.create_bo_buffer<bf16>(rows);

    auto t0 = steady::now();
    buffer<u8> raw;
    q4nx.load_weights(raw, "lm_head.weight");
    desc.reorder_cpy_lm_head_in_layer(weights.data(), raw);
    weights.sync_to_device();
    buffer<bf16> norm_raw;
    q4nx.load_weights(norm_raw, "model.norm.weight");
    memcpy(norm.data(), norm_raw.data(), D * sizeof(bf16));
    norm.sync_to_device();
    header_print("info", "lm_head re-laid out for layer.xclbin: " << weights.size() / 1e6 << " MB, " << rows << " rows, "
                 << std::fixed << std::setprecision(2) << std::chrono::duration<double>(steady::now() - t0).count() << " s");
    sequence.gen_lm_head_in_layer_seq(lm_app.seq());

    auto reset_x = [&]() {
        memcpy(x.data(), x_input.data(), D * sizeof(bf16));
        x.sync_to_device();
    };

    // correctness: one token, layers then lm_head, logits vs the CPU on the NPU's own final x
    reset_x();
    xrt::runlist layers_run = manager->create_runlist();
    add_layer_runs(layers_run, desc, apps, layers, x);
    layers_run.execute();
    layers_run.wait();
    x.sync_from_device();
    std::vector<float> x_final = to_float(x.data(), D);
    xrt::run lm_run = lm_app.create_run(x, weights, norm, norm, logits);
    lm_run.start();
    lm_run.wait();
    logits.sync_from_device();

    const int vocab = desc.vocab_size;
    std::vector<float> npu = to_float(logits.data(), vocab);
    std::vector<float> ref = cpu_ref::lm_head_logits(raw, x_final, to_float(norm.data(), D), vocab, desc.bf16_weights);
    compare_t c = compare(npu, ref);
    std::vector<int> npu_top = top_k(npu, 5);
    std::vector<int> ref_top = top_k(ref, 5);
    int overlap = 0;
    for (int a : npu_top) {
        overlap += std::count(ref_top.begin(), ref_top.end(), a);
    }
    bool finite = std::all_of(npu.begin(), npu.end(), [](float v) { return std::isfinite(v); });
    std::cout << "\nlm_head in layer.xclbin vs fp32 CPU (" << (desc.bf16_weights ? "bf16" : "Q8_0") << " lm_head on the NPU's final x):\n"
              << "  cos " << std::fixed << std::setprecision(6) << c.cos
              << "  rel " << std::scientific << std::setprecision(3) << c.rel << "  max_abs " << c.max_abs << std::defaultfloat
              << (finite ? "" : "   NOT FINITE") << "\n"
              << "  top-1 NPU " << npu_top[0] << " (" << npu[npu_top[0]] << ")  CPU " << ref_top[0] << " (" << ref[ref_top[0]] << ")"
              << (npu_top[0] == ref_top[0] ? "  same" : "  DIFFERENT") << "\n"
              << "  top-5 overlap " << overlap << " / 5";
    if ((int)ids.size() > args.context_len + 1) {
        std::cout << "\n  next token in the text: " << ids[args.context_len + 1];
    }
    std::cout << std::endl;

    // the next token's layers must not see anything left behind by the lm_head run
    saved_state_t start = save_state(layers, x);
    run_step(desc, manager, apps, layers, x, false, 0);
    uint64_t plain = state_checksum(save_state(layers, x), D);
    restore_state(start, layers, x);
    lm_run.start();
    lm_run.wait();
    run_step(desc, manager, apps, layers, x, false, 0);
    uint64_t after_lm = state_checksum(save_state(layers, x), D);
    restore_state(start, layers, x);
    std::cout << "  next step's layers: checksum " << std::hex << plain << " alone, " << after_lm << " right after lm_head"
              << std::dec << (plain == after_lm ? "  same" : "  DIFFERENT") << std::endl;

    // speed: the same run list with and without the lm_head run, and lm_head alone
    xrt::runlist with_lm = manager->create_runlist();
    add_layer_runs(with_lm, desc, apps, layers, x);
    with_lm.add(lm_app.create_run(x, weights, norm, norm, logits));
    xrt::runlist layers_only = manager->create_runlist();
    add_layer_runs(layers_only, desc, apps, layers, x);
    xrt::run lm_alone = lm_app.create_run(x, weights, norm, norm, logits);

    std::vector<double> layers_us, with_lm_us, lm_us;
    for (int i = 0; i < args.warmup + args.iterations; i++) {
        reset_x();
        double a = time_runlist_us(layers_only);
        reset_x();
        double b = time_runlist_us(with_lm);
        double l = time_run_us(lm_alone);
        if (i >= args.warmup) {
            layers_us.push_back(a);
            with_lm_us.push_back(b);
            lm_us.push_back(l);
        }
    }
    stats_t sl = compute_stats(layers_us), sw = compute_stats(with_lm_us), sa = compute_stats(lm_us);
    std::cout << std::fixed << std::setprecision(3)
              << "\nms per call, mean +- std (" << args.iterations << " iters):\n"
              << "  24 layers, one run list                " << sl.mean / 1000 << " +- " << sl.std / 1000 << "\n"
              << "  24 layers + lm_head, one run list      " << sw.mean / 1000 << " +- " << sw.std / 1000
              << "  ->  " << std::setprecision(2) << 1e6 / sw.mean << " tok/s (no host work)\n" << std::setprecision(3)
              << "  lm_head alone, back to back            " << sa.mean / 1000 << " +- " << sa.std / 1000
              << "  (" << std::setprecision(1) << weights.size() / sa.mean / 1e3 << " GB/s)" << std::endl;
    return (finite && c.cos > 0.99 && plain == after_lm) ? 0 : 1;
}

static double run_check(const bench_args_t& args, qwen3_5vl_desc& desc, size_t V_offset, npu_apps_t& apps,
                        std::vector<layer_buffers_t>& layers, buffer<bf16>& x, Q4NX& q4nx) {
    int L = args.context_len;
    int D = desc.D;
    size_t conv_count = desc.get_s_offset();
    size_t state_count = (size_t)desc.linear_num_v_heads * desc.linear_v_head_dim * desc.linear_qk_head_dim;

    std::vector<cpu_ref::gdn_state_t> states(desc.num_hidden_layers);
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        if (!desc.is_attn_layer(i)) {
            const float* S = reinterpret_cast<const float*>(layers[i].cache.data() + conv_count);
            states[i].conv = to_float(layers[i].cache.data(), conv_count);
            states[i].S.assign(S, S + state_count);
        }
    }
    x.sync_to_device();
    std::vector<float> x_cpu = to_float(x.data(), D);
    std::vector<float> x_block = x_cpu;

    xrt::run rtp_run = apps.set_layer_rtp.create_run();
    rtp_run.start();
    rtp_run.wait();

    std::vector<std::vector<float>> x_after(desc.num_hidden_layers);
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        run_layer_alone(desc, apps, layers, x, i);
        if (desc.is_attn_layer(i)) {
            x.sync_from_device();
            x_after[i] = to_float(x.data(), D);
        }
    }
    for (auto& layer : layers) {
        layer.cache.sync_from_device();
    }

    std::cout << "\nlayer  kind  checked    (NPU vs fp32 CPU reference; CPU restarts from the NPU's x at each block start)\n";
    double worst_cos = 1.0;
    double worst_quant_cos = 1.0;
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        if (is_first_linear_layer(desc, i)) {
            x_cpu = x_block;
        }
        if (desc.is_attn_layer(i)) {
            cpu_ref::attn_weights_t w = cpu_ref::load_attn_weights(q4nx, desc, i);
            cpu_ref::attn_step_t step;
            const bf16* k_cache = layers[i].cache.data();
            const bf16* v_cache = layers[i].cache.data() + V_offset;
            std::vector<float> k_rows = to_float(k_cache, (size_t)L * desc.DK);
            std::vector<float> v_rows = to_float(v_cache, (size_t)L * desc.DV);
            std::vector<float> x_in = x_cpu;
            x_cpu = cpu_ref::attn_layer(desc, w, k_rows.data(), v_rows.data(), L, L, x_in, step);
            x_block = x_after[i];
            print_compare(i, "attn", "new K", compare(to_float(k_cache + (size_t)L * desc.DK, desc.DK), step.k_new), worst_cos);
            print_compare(i, "attn", "new V", compare(to_float(v_cache + (size_t)L * desc.DV, desc.DV), step.v_new), worst_cos);
            print_compare(i, "attn", "x out", compare(x_block, x_cpu), worst_cos);
            for (cpu_ref::kv_quant_t q : args.kv_quants) {
                std::vector<float> k_q = k_rows;
                std::vector<float> v_q = v_rows;
                cpu_ref::quantize_rows(k_q.data(), L, desc.num_kv_heads, desc.DH, q);
                cpu_ref::quantize_rows(v_q.data(), L, desc.num_kv_heads, desc.DH, q);
                cpu_ref::attn_step_t q_step;
                std::vector<float> x_q = cpu_ref::attn_layer(desc, w, k_q.data(), v_q.data(), L, L, x_in, q_step, q);
                std::string label = std::string(cpu_ref::kv_quant_name(q)) + " KV";
                print_compare(i, label.c_str(), "attn core", compare(q_step.core_out, step.core_out), worst_quant_cos);
                print_compare(i, label.c_str(), "x out", compare(x_q, x_cpu), worst_quant_cos);
            }
        } else {
            cpu_ref::gdn_weights_t w = cpu_ref::load_gdn_weights(q4nx, desc, i);
            x_cpu = cpu_ref::gdn_layer(desc, w, states[i], x_cpu);
            const float* S = reinterpret_cast<const float*>(layers[i].cache.data() + conv_count);
            print_compare(i, "gdn", "state S", compare(std::vector<float>(S, S + state_count), states[i].S), worst_cos);
            print_compare(i, "gdn", "conv", compare(to_float(layers[i].cache.data(), conv_count), states[i].conv), worst_cos);
        }
    }
    std::cout << "\nworst cosine NPU vs CPU " << std::fixed << std::setprecision(6) << worst_cos << std::endl;
    if (!args.kv_quants.empty()) {
        std::cout << "worst cosine 8-bit KV vs bf16 KV (CPU) " << worst_quant_cos << std::endl;
    }
    return worst_cos;
}

static stats_t compute_stats(const std::vector<double>& values) {
    stats_t s;
    if (values.empty()) {
        return s;
    }
    s.min = *std::min_element(values.begin(), values.end());
    s.max = *std::max_element(values.begin(), values.end());
    for (double v : values) {
        s.mean += v;
    }
    s.mean /= values.size();
    for (double v : values) {
        s.std += (v - s.mean) * (v - s.mean);
    }
    s.std = std::sqrt(s.std / values.size());
    return s;
}

static bool output_is_sane(buffer<bf16>& x, int D) {
    x.sync_from_device();
    double sum_abs = 0;
    for (int i = 0; i < D; i++) {
        float v = (float)x[i];
        if (!std::isfinite(v)) {
            return false;
        }
        sum_abs += std::fabs(v);
    }
    return sum_abs > 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// decoding_batch tests: the x86 Q8_0 model (--model-check), the raw lm_head against it (--raw-check), batched decode (--batch)
// ---------------------------------------------------------------------------------------------------------------------

static uint16_t bf16_bits(const bf16& value) {
    uint16_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static std::vector<uint16_t> random_bf16_bits(size_t count, float range, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-range, range);
    std::vector<uint16_t> out(count);
    for (auto& v : out) {
        v = q80_model::float_to_bf16_rne(dist(rng));
    }
    return out;
}

static uint64_t fnv_hash(const void* data, size_t bytes) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; i++) {
        h = (h ^ b[i]) * 1099511628211ull;
    }
    return h;
}

struct model_matrix_t {
    std::string name;
    int rows;
    int cols;
};

static int run_model_check(qwen3_5vl_desc& desc, Q4NX& q4nx, uint32_t seed) {
    const int D = desc.D;
    std::vector<model_matrix_t> mats = {
        {"model.layers.0.linear_attn.qkv_proj.weight", desc.Linear_DQ + desc.Linear_DK + desc.Linear_DV, D},
        {"model.layers.0.self_attn.gate_proj.weight", desc.Linear_DV, D},
        {"model.layers.0.linear_attn.ssm_out_proj.weight", D, desc.Linear_DV},
        {"model.layers.0.mlp.up_proj.weight", desc.intermediate_size, D},
        {"model.layers.0.mlp.gate_proj.weight", desc.intermediate_size, D},
        {"model.layers.0.mlp.down_proj.weight", D, desc.intermediate_size},
        {"model.layers.3.self_attn.q_proj.weight", 2 * desc.DQ, D},
        {"model.layers.3.self_attn.k_proj.weight", desc.DK, D},
        {"model.layers.3.self_attn.v_proj.weight", desc.DV, D},
        {"model.layers.3.self_attn.o_proj.weight", D, desc.DQ},
    };
    std::mt19937 rng(seed);
    int bad = 0;
    std::cout << "\nx86 Q8_0 model: rows 1..8 at once (kernel's batched order) vs each row alone (kernel's one-row order)\n";
    for (const auto& m : mats) {
        buffer<u8> raw;
        q4nx.load_weights(raw, m.name);
        const int col_blocks = m.cols / q80_model::COL_BLOCK;
        const int row_blocks = (int)(raw.size() / q80_model::CHUNK_BYTES / col_blocks);
        const int out_rows = row_blocks * q80_model::ROW_BLOCK;
        size_t diffs_all = 0;
        uint64_t sample_hash = 0;
        for (int rows = 1; rows <= 8; rows++) {
            std::vector<std::vector<uint16_t>> x(rows), y_multi(rows, std::vector<uint16_t>(out_rows)), y_one(rows, std::vector<uint16_t>(out_rows));
            std::vector<const uint16_t*> xs(rows);
            std::vector<uint16_t*> ys(rows);
            for (int r = 0; r < rows; r++) {
                x[r] = random_bf16_bits(m.cols, 1.0f, rng);
                xs[r] = x[r].data();
                ys[r] = y_multi[r].data();
            }
            q80_model::matvec_rows(raw.data(), row_blocks, m.cols, xs.data(), ys.data(), rows);
            for (int r = 0; r < rows; r++) {
                q80_model::matvec_one_row(raw.data(), row_blocks, m.cols, x[r].data(), y_one[r].data());
                for (int i = 0; i < out_rows; i++) {
                    diffs_all += y_one[r][i] != y_multi[r][i];
                }
            }
            if (rows == 8) {
                sample_hash = fnv_hash(y_multi[7].data(), out_rows * sizeof(uint16_t));
            }
        }
        bad += diffs_all != 0;
        std::cout << "  " << std::left << std::setw(48) << m.name << std::right << std::setw(6) << out_rows << " x " << std::setw(4) << m.cols
                  << "  differing values over rows 1..8: " << diffs_all << "  (row 7 hash " << std::hex << sample_hash << std::dec << ")\n";
    }
    std::cout << (bad ? "MODEL CHECK FAILED\n" : "model check: every row of every batched call equals its one-row call, bit for bit\n");
    return bad;
}

static void deinterleave_logits(const bf16* npu, int rows, int lm_rows, std::vector<std::vector<uint16_t>>& out) {
    constexpr int per_round = 512;
    const int rounds = lm_rows / per_round;
    out.assign(rows, std::vector<uint16_t>(lm_rows));
    for (int round = 0; round < rounds; round++) {
        for (int b = 0; b < rows; b++) {
            const bf16* src = npu + ((size_t)round * rows + b) * per_round;
            for (int k = 0; k < per_round; k++) {
                out[b][(size_t)round * per_round + k] = bf16_bits(src[k]);
            }
        }
    }
}

struct lm_head_rig_t {
    buffer<u8> weights;
    buffer<bf16> norm;
    buffer<bf16> x_rows;
    buffer<bf16> logits;
    buffer<u8> raw;
    int lm_rows = 0;
};

static lm_head_rig_t make_lm_head_rig(qwen3_5vl_desc& desc, npu_app& lm_app, Q4NX& q4nx, int max_rows) {
    lm_head_rig_t rig;
    rig.lm_rows = desc.get_lm_head_in_layer_rows();
    rig.weights = lm_app.create_bo_buffer<u8>(desc.get_lm_head_in_layer_w_size());
    rig.norm = lm_app.create_bo_buffer<bf16>(desc.D);
    rig.x_rows = lm_app.create_bo_buffer<bf16>((size_t)desc.D * max_rows);
    rig.logits = lm_app.create_bo_buffer<bf16>((size_t)rig.lm_rows * max_rows);
    q4nx.load_weights(rig.raw, "lm_head.weight");
    desc.reorder_cpy_lm_head_in_layer(rig.weights.data(), rig.raw);
    rig.weights.sync_to_device();
    buffer<bf16> norm_raw;
    q4nx.load_weights(norm_raw, "model.norm.weight");
    memcpy(rig.norm.data(), norm_raw.data(), desc.D * sizeof(bf16));
    rig.norm.sync_to_device();
    return rig;
}

static std::function<void()> g_before_lm_head;

static double run_lm_head(qwen3_5vl_npu_sequence& sequence, npu_app& lm_app, lm_head_rig_t& rig, int rows, bool raw, int repeats = 1) {
    if (g_before_lm_head) {
        g_before_lm_head();
    }
    sequence.gen_lm_head_in_layer_seq(lm_app.seq(), rows, raw);
    xrt::run run = lm_app.create_run(rig.x_rows, rig.weights, rig.norm, rig.norm, rig.logits);
    double best = 1e30, sum = 0;
    for (int i = 0; i < repeats; i++) {
        auto t0 = steady::now();
        run.start();
        run.wait();
        double ms = std::chrono::duration<double, std::milli>(steady::now() - t0).count();
        best = std::min(best, ms);
        sum += ms;
    }
    rig.logits.sync_from_device();
    return sum / repeats;
}

static int run_raw_check(qwen3_5vl_desc& desc, qwen3_5vl_npu_sequence& sequence, npu_app& lm_app, Q4NX& q4nx, int max_rows, uint32_t seed) {
    const int D = desc.D;
    lm_head_rig_t rig = make_lm_head_rig(desc, lm_app, q4nx, max_rows);
    const int stored_row_blocks = (int)(rig.raw.size() / q80_model::CHUNK_BYTES / (D / q80_model::COL_BLOCK));
    const int stored_rows = stored_row_blocks * q80_model::ROW_BLOCK;
    std::mt19937 rng(seed);
    std::vector<std::vector<uint16_t>> x(max_rows);
    for (int r = 0; r < max_rows; r++) {
        x[r] = random_bf16_bits(D, 1.0f, rng);
    }
    auto load_x = [&](int first, int rows) {
        for (int r = 0; r < rows; r++) {
            memcpy(rig.x_rows.data() + (size_t)r * D, x[first + r].data(), D * sizeof(uint16_t));
        }
        rig.x_rows.sync_to_device();
    };

    // the x86 model of every row (the same for any batch size, as the model check shows)
    std::vector<std::vector<uint16_t>> model(max_rows, std::vector<uint16_t>(stored_rows));
    {
        std::vector<const uint16_t*> xs(max_rows);
        std::vector<uint16_t*> ys(max_rows);
        for (int r = 0; r < max_rows; r++) {
            xs[r] = x[r].data();
            ys[r] = model[r].data();
        }
        auto t0 = steady::now();
        q80_model::matvec_rows(rig.raw.data(), stored_row_blocks, D, xs.data(), ys.data(), max_rows);
        header_print("info", "x86 model of the lm_head for " << max_rows << " rows: "
                     << std::fixed << std::setprecision(1) << std::chrono::duration<double>(steady::now() - t0).count() << " s");
    }

    // each row alone (rows = 1, raw)
    std::vector<std::vector<uint16_t>> alone(max_rows);
    for (int r = 0; r < max_rows; r++) {
        load_x(r, 1);
        run_lm_head(sequence, lm_app, rig, 1, true);
        std::vector<std::vector<uint16_t>> one;
        deinterleave_logits(rig.logits.data(), 1, rig.lm_rows, one);
        alone[r] = one[0];
    }

    int bad = 0;
    size_t model_total = 0;
    std::cout << "\nlm_head without the final norm (raw x), NPU vs x86 model and batched vs alone, " << stored_rows << " rows each:\n"
              << " rows | values != model (all rows) | values != alone | rows past the table != 0 | ms raw | ms normed | GB/s normed\n";
    for (int rows = 1; rows <= max_rows; rows++) {
        load_x(0, rows);
        double ms_raw = run_lm_head(sequence, lm_app, rig, rows, true, 1);
        std::vector<std::vector<uint16_t>> got;
        deinterleave_logits(rig.logits.data(), rows, rig.lm_rows, got);
        size_t vs_model = 0, vs_alone = 0, tail = 0;
        for (int b = 0; b < rows; b++) {
            for (int i = 0; i < stored_rows; i++) {
                vs_model += got[b][i] != model[b][i];
                vs_alone += got[b][i] != alone[b][i];
            }
            for (int i = stored_rows; i < rig.lm_rows; i++) {
                tail += got[b][i] != 0;
            }
        }
        if (vs_alone != 0 || vs_model != 0) {
            for (int b = 0; b < rows; b++) {
                size_t n_model = 0, n_alone = 0;
                std::vector<int> per_block(16, 0);
                std::vector<int> first;
                for (int i = 0; i < stored_rows; i++) {
                    n_model += got[b][i] != model[b][i];
                    if (got[b][i] != alone[b][i]) {
                        n_alone++;
                        per_block[(i % 512) / 32]++;
                        if (first.size() < 6) first.push_back(i);
                    }
                }
                std::cout << "      row " << b << ": != model " << n_model << ", != alone " << n_alone << ", per 32-row block of a round:";
                for (int v : per_block) std::cout << " " << v;
                std::cout << ", first at";
                for (int v : first) std::cout << " " << v;
                std::cout << "\n";
                if (n_alone == 0 && n_model != 0) {
                    int shown = 0;
                    for (int i = 0; i < stored_rows && shown < 3; i++) {
                        if (got[b][i] != model[b][i]) {
                            std::cout << "        at " << i << ": npu " << std::hex << got[b][i] << " model " << model[b][i] << std::dec
                                      << " (" << q80_model::bf16_bits_to_float(got[b][i]) << " vs " << q80_model::bf16_bits_to_float(model[b][i]) << ")\n";
                            shown++;
                        }
                    }
                }
            }
        }
        ms_raw = run_lm_head(sequence, lm_app, rig, rows, true, 20);
        double ms_norm = run_lm_head(sequence, lm_app, rig, rows, false, 20);
        bad += (vs_alone + tail) != 0;
        model_total += vs_model;
        std::cout << std::setw(5) << rows << " | " << std::setw(26) << vs_model << " | " << std::setw(15) << vs_alone << " | "
                  << std::setw(24) << tail << " | " << std::fixed << std::setprecision(3) << std::setw(6) << ms_raw << " | "
                  << std::setw(9) << ms_norm << " | " << std::setprecision(1) << std::setw(11) << rig.weights.size() / ms_norm / 1e6
                  << std::defaultfloat << "\n";
    }
    std::cout << (bad ? "RAW CHECK FAILED\n" : "raw check: batched == alone for every row, bit for bit\n");
    std::cout << "x86 model vs NPU: " << model_total << " values differ in total (the model keeps the kernel's operation order, "
              << "not every detail of the NPU's fp32 accumulate)\n";
    return bad;
}

struct slot_t {
    std::vector<layer_buffers_t> layers;
    buffer<bf16> x;
    std::vector<int> prompt;
    int L = 0;
    int token = 0;
    std::vector<std::vector<bf16>> saved;
};

static std::vector<std::string> split_commas(const std::string& text) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find(',', start);
        if (end == std::string::npos) end = text.size();
        if (end > start) out.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    return out;
}

static void run_slot_layers(qwen3_5vl_desc& desc, qwen3_5vl_npu_sequence& sequence, npu_app_manager* manager, npu_apps_t& apps,
                            slot_t& slot, int position) {
    sequence.gen_set_context(apps.set_layer_rtp.seq(), position + 1);
    sequence.gen_layer_seq(apps.attn_layer.seq(), position + 1, true);
    set_rope_position(slot.layers, desc, position);
    xrt::runlist run = manager->create_runlist();
    add_layer_runs(run, desc, apps, slot.layers, slot.x);
    run.execute();
    run.wait();
}

static int argmax_bits(const uint16_t* logits, int n) {
    int best = 0;
    float best_v = q80_model::bf16_bits_to_float(logits[0]);
    for (int i = 1; i < n; i++) {
        float v = q80_model::bf16_bits_to_float(logits[i]);
        if (v > best_v) {
            best_v = v;
            best = i;
        }
    }
    return best;
}

struct decode_trace_t {
    std::vector<std::vector<int>> tokens;
    std::vector<std::vector<uint64_t>> hashes;
    double lm_ms = 0;
    double layers_ms = 0;
};

static decode_trace_t decode_slots(qwen3_5vl_desc& desc, qwen3_5vl_npu_sequence& sequence, npu_app_manager* manager, npu_apps_t& apps,
                                   npu_app& lm_app, lm_head_rig_t& rig, std::vector<slot_t>& slots, int steps, bool batched) {
    const int D = desc.D;
    const int B = (int)slots.size();
    const int vocab = desc.vocab_size;
    buffer<u8> lm_table;
    decode_trace_t trace;
    trace.tokens.assign(B, {});
    trace.hashes.assign(B, {});
    for (auto& slot : slots) {
        for (size_t i = 0; i < slot.layers.size(); i++) {
            memcpy(slot.layers[i].cache.data(), slot.saved[i].data(), slot.saved[i].size() * sizeof(bf16));
            slot.layers[i].cache.sync_to_device();
        }
        slot.L = (int)slot.prompt.size() - 1;
        slot.token = slot.prompt.back();
    }
    for (int step = 0; step < steps; step++) {
        auto t0 = steady::now();
        for (int b = 0; b < B; b++) {
            set_x_to_token(slots[b].x, rig.raw, slots[b].token, D, desc.bf16_weights);
            run_slot_layers(desc, sequence, manager, apps, slots[b], slots[b].L);
            slots[b].x.sync_from_device();
        }
        trace.layers_ms += std::chrono::duration<double, std::milli>(steady::now() - t0).count();
        std::vector<std::vector<uint16_t>> logits(B);
        if (batched) {
            for (int b = 0; b < B; b++) {
                memcpy(rig.x_rows.data() + (size_t)b * D, slots[b].x.data(), D * sizeof(bf16));
            }
            rig.x_rows.sync_to_device();
            trace.lm_ms += run_lm_head(sequence, lm_app, rig, B, false);
            deinterleave_logits(rig.logits.data(), B, rig.lm_rows, logits);
        } else {
            for (int b = 0; b < B; b++) {
                memcpy(rig.x_rows.data(), slots[b].x.data(), D * sizeof(bf16));
                rig.x_rows.sync_to_device();
                trace.lm_ms += run_lm_head(sequence, lm_app, rig, 1, false);
                std::vector<std::vector<uint16_t>> one;
                deinterleave_logits(rig.logits.data(), 1, rig.lm_rows, one);
                logits[b] = std::move(one[0]);
            }
        }
        for (int b = 0; b < B; b++) {
            trace.hashes[b].push_back(fnv_hash(logits[b].data(), (size_t)vocab * sizeof(uint16_t)));
            int next = argmax_bits(logits[b].data(), vocab);
            trace.tokens[b].push_back(next);
            slots[b].token = next;
            slots[b].L++;
        }
    }
    trace.lm_ms /= steps;
    trace.layers_ms /= steps;
    return trace;
}

static int run_batch_test(const bench_args_t& args, qwen3_5vl_desc& desc, qwen3_5vl_npu_sequence& sequence, npu_app_manager* manager,
                          npu_app& attn_layer, npu_app& linear_layer, npu_app& first_linear_layer, npu_app& set_layer_rtp,
                          npu_app& lm_app, std::vector<layer_buffers_t>& base, Q4NX& q4nx, int MAX_L) {
    const int B = args.batch;
    const int D = desc.D;
    std::vector<std::string> files = split_commas(args.prompts);
    if (files.empty()) {
        header_print("ERROR", "--batch needs --prompts");
        return 1;
    }
    lm_head_rig_t rig = make_lm_head_rig(desc, lm_app, q4nx, B);
    npu_apps_t apps{attn_layer, linear_layer, first_linear_layer, set_layer_rtp};

    std::vector<slot_t> slots(B);
    for (int b = 0; b < B; b++) {
        slot_t& slot = slots[b];
        std::vector<int> ids = read_ids(files[b % files.size()]);
        const int cut = (int)ids.size() - 17 * (b / (int)files.size());
        slot.prompt.assign(ids.begin(), ids.begin() + std::max(cut, 8));
        slot.x = attn_layer.create_bo_buffer<bf16>(D * 2);
        std::fill(slot.x.data() + D, slot.x.data() + 2 * D, (bf16)1.0f);
        slot.layers.resize(desc.num_hidden_layers);
        for (int i = 0; i < desc.num_hidden_layers; i++) {
            npu_app& owner = desc.is_attn_layer(i) ? attn_layer : linear_layer;
            slot.layers[i].proj = base[i].proj;
            slot.layers[i].rms = base[i].rms;
            slot.layers[i].rope_rms = owner.create_bo_buffer<bf16>(base[i].rope_rms.size());
            memcpy(slot.layers[i].rope_rms.data(), base[i].rope_rms.data(), base[i].rope_rms.size() * sizeof(bf16));
            slot.layers[i].rope_rms.sync_to_device();
            slot.layers[i].cache = owner.create_bo_buffer<bf16>(base[i].cache.size());
            slot.layers[i].cache.memset((bf16)0);
            slot.layers[i].cache.sync_to_device();
        }
        // prefill by decode: every prompt token but the last; the last one is the first decode input
        auto t0 = steady::now();
        for (int t = 0; t + 1 < (int)slot.prompt.size(); t++) {
            set_x_to_token(slot.x, rig.raw, slot.prompt[t], D, desc.bf16_weights);
            run_slot_layers(desc, sequence, manager, apps, slot, t);
        }
        for (auto& layer : slot.layers) {
            layer.cache.sync_from_device();
            slot.saved.emplace_back(layer.cache.data(), layer.cache.data() + layer.cache.size());
        }
        header_print("info", "slot " << b << ": " << files[b % files.size()] << ", " << slot.prompt.size() << " prompt tokens, prefill "
                     << std::fixed << std::setprecision(2) << std::chrono::duration<double>(steady::now() - t0).count() << " s");
    }
    (void)MAX_L;

    decode_trace_t solo = decode_slots(desc, sequence, manager, apps, lm_app, rig, slots, args.steps, false);
    decode_trace_t batch;
    if (!args.solo_only) {
        batch = decode_slots(desc, sequence, manager, apps, lm_app, rig, slots, args.steps, true);
    }

    if (!args.hash_log.empty()) {
        std::ofstream log(args.hash_log);
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < args.steps; t++) {
                log << "slot " << b << " step " << t << " token " << solo.tokens[b][t] << " hash " << std::hex << solo.hashes[b][t] << std::dec << "\n";
            }
        }
    }
    int bad = 0;
    std::cout << "\n" << B << " prompts, " << args.steps << " greedy decode steps each\n";
    for (int b = 0; b < B; b++) {
        int same = 0;
        if (!args.solo_only) {
            for (int t = 0; t < args.steps; t++) {
                same += batch.hashes[b][t] == solo.hashes[b][t] && batch.tokens[b][t] == solo.tokens[b][t];
            }
            bad += same != args.steps;
        }
        std::cout << "  slot " << b << ": L " << slots[b].prompt.size() - 1 << " -> " << slots[b].prompt.size() - 1 + args.steps
                  << ", tokens";
        for (int t = 0; t < std::min(args.steps, 12); t++) std::cout << " " << solo.tokens[b][t];
        std::cout << " ...";
        if (!args.solo_only) std::cout << "  batched == alone (logits bits + token): " << same << " / " << args.steps;
        std::cout << "\n";
    }
    std::cout << std::fixed << std::setprecision(3)
              << "  per step: layers of all slots " << solo.layers_ms << " ms (alone run) / " << batch.layers_ms << " ms (batched run)\n"
              << "  per step: lm_head " << solo.lm_ms << " ms as " << B << " one-row runs, " << batch.lm_ms << " ms as one " << B << "-row run\n"
              << std::defaultfloat;
    if (!args.solo_only) {
        std::cout << (bad ? "BATCH CHECK FAILED\n" : "batch check: every slot's logits identical batched and alone at every step\n");
    }
    return bad;
}

// b2: one layer run of a --rows B xclbin (B sequences, each with its own context and state) against each sequence run
// alone on a one-row xclbin; x out and the whole cache region of every sequence must match bit for bit.
struct one_layer_t {
    buffer<u8> proj;
    buffer<bf16> rms;
    buffer<bf16> rope_rms;
    buffer<bf16> cache;
    buffer<bf16> x;
};

static one_layer_t make_one_layer(npu_app& owner, qwen3_5vl_desc& desc, bool attn, int rows, size_t slot_elems, int rope_block) {
    one_layer_t l;
    if (attn) {
        l.proj = owner.create_bo_buffer<u8>(desc.attn_total_proj_weights_byte_size);
        l.rms = owner.create_bo_buffer<bf16>(desc.attn_rms_weights_byte_size / sizeof(bf16));
        l.rope_rms = owner.create_bo_buffer<bf16>((size_t)rope_block * rows);
    } else {
        l.proj = owner.create_bo_buffer<u8>(desc.linear_total_proj_weights_byte_size);
        l.rms = owner.create_bo_buffer<bf16>(desc.linear_rms_weights_byte_size / sizeof(bf16));
        l.rope_rms = owner.create_bo_buffer<bf16>(desc.linear_ssm_weights_byte_size / sizeof(bf16));
    }
    l.cache = owner.create_bo_buffer<bf16>(slot_elems * rows);
    l.x = owner.create_bo_buffer<bf16>((size_t)desc.D * rows);
    return l;
}

static void write_rope(bf16* block, qwen3_5vl_desc& desc, int position) {
    int half = desc.RoPE_DIM / 2;
    for (int j = 0; j < half; j++) {
        block[j] = (bf16)std::cos(desc.inv_freq[j] * position);
        block[half + j] = (bf16)std::sin(desc.inv_freq[j] * position);
    }
}

static int run_layer_check(const bench_args_t& args, qwen3_5vl_desc& desc, qwen3_5vl_npu_sequence& sequence,
                           npu_xclbin_manager& npu, npu_app_manager* rows_manager, Q4NX& q4nx, int MAX_L) {
    const bool attn = args.layer_check == "attn";
    const int B = args.rows;
    const int li = attn ? 3 : 1;
    const int rope_block = desc.RoPE_DIM + desc.DH * 2;
    const size_t slot_elems = attn ? desc.get_kv_cache_size(MAX_L) : desc.get_linear_cache_size() / sizeof(bf16);
    npu_app_manager* ref_manager = npu.register_xclbin(args.ref_xclbin);
    npu_app rows_app = rows_manager->create_app();
    npu_app ref_app = ref_manager->create_app();
    one_layer_t big = make_one_layer(rows_app, desc, attn, B, slot_elems, rope_block);
    one_layer_t one = make_one_layer(ref_app, desc, attn, 1, slot_elems, rope_block);
    if (attn) {
        desc.load_attn_weights(li, q4nx, one.proj, one.rms, one.rope_rms);
    } else {
        buffer<bf16> alpha_cpu((size_t)desc.D * desc.linear_num_v_heads);
        buffer<bf16> beta_cpu((size_t)desc.D * desc.linear_num_v_heads);
        desc.load_linear_weights(li, q4nx, one.proj, one.rms, one.rope_rms, alpha_cpu, beta_cpu);
    }
    memcpy(big.proj.data(), one.proj.data(), one.proj.size() * sizeof(u8));
    memcpy(big.rms.data(), one.rms.data(), one.rms.size() * sizeof(bf16));
    if (attn) {
        for (int b = 0; b < B; b++) {
            memcpy(big.rope_rms.data() + (size_t)b * rope_block, one.rope_rms.data(), rope_block * sizeof(bf16));
        }
    } else {
        memcpy(big.rope_rms.data(), one.rope_rms.data(), one.rope_rms.size() * sizeof(bf16));
    }
    big.proj.sync_to_device();
    big.rms.sync_to_device();

    const int lens[8] = {37, 100, 513, 16, 260, 1, 77, 999};
    std::mt19937 rng(args.seed);
    std::vector<uint32_t> L(B);
    big.cache.memset((bf16)0);
    for (int b = 0; b < B; b++) {
        L[b] = (uint32_t)std::min(lens[b % 8] + b / 8, MAX_L - 1);
        bf16* region = big.cache.data() + (size_t)b * slot_elems;
        if (attn) {
            fill_random_bf16(region, (size_t)(L[b] - 1) * desc.DK, args.kv_scale, rng);
            fill_random_bf16(region + slot_elems / 2, (size_t)(L[b] - 1) * desc.DV, 1.0f, rng);
            write_rope(big.rope_rms.data() + (size_t)b * rope_block, desc, (int)L[b] - 1);
        } else {
            size_t conv_count = desc.get_s_offset();
            size_t state_count = (size_t)desc.linear_num_v_heads * desc.linear_v_head_dim * desc.linear_qk_head_dim;
            fill_random_bf16(region, conv_count, 0.5f, rng);
            fill_random_f32(reinterpret_cast<float*>(region + conv_count), state_count, 0.05f, rng);
        }
        fill_random_bf16(big.x.data() + (size_t)b * desc.D, desc.D, 1.0f, rng);
    }
    if (std::getenv("B2_SAME")) {
        // diagnosis: every sequence a copy of sequence 0
        for (int b = 1; b < B; b++) {
            L[b] = L[0];
            memcpy(big.cache.data() + (size_t)b * slot_elems, big.cache.data(), slot_elems * sizeof(bf16));
            memcpy(big.x.data() + (size_t)b * desc.D, big.x.data(), desc.D * sizeof(bf16));
            if (attn) {
                memcpy(big.rope_rms.data() + (size_t)b * rope_block, big.rope_rms.data(), rope_block * sizeof(bf16));
            }
        }
    }
    std::vector<bf16> cache_in(big.cache.data(), big.cache.data() + slot_elems * B);
    std::vector<bf16> x_in(big.x.data(), big.x.data() + (size_t)desc.D * B);
    big.rope_rms.sync_to_device();
    big.cache.sync_to_device();
    big.x.sync_to_device();

    sequence.layer_rows = B;
    sequence.slot_L = L;
    sequence.slot_stride_attn = desc.get_kv_cache_size(MAX_L);
    sequence.slot_stride_linear = desc.get_linear_cache_size() / sizeof(bf16);
    sequence.gen_layer_rows_seq(rows_app.seq(), attn, false);
    auto t0 = steady::now();
    xrt::run run = rows_app.create_run(big.x, big.proj, big.rms, big.rope_rms, big.cache);
    run.start();
    run.wait();
    double rows_us = std::chrono::duration<double, std::micro>(steady::now() - t0).count();
    big.x.sync_from_device();
    big.cache.sync_from_device();
    sequence.layer_rows = 1;

    one.proj.sync_to_device();
    one.rms.sync_to_device();
    int bad = 0;
    double one_us = 0;
    for (int b = 0; b < B; b++) {
        memcpy(one.cache.data(), cache_in.data() + (size_t)b * slot_elems, slot_elems * sizeof(bf16));
        memcpy(one.x.data(), x_in.data() + (size_t)b * desc.D, desc.D * sizeof(bf16));
        if (attn) {
            memcpy(one.rope_rms.data(), big.rope_rms.data() + (size_t)b * rope_block, rope_block * sizeof(bf16));
        }
        one.rope_rms.sync_to_device();
        one.cache.sync_to_device();
        one.x.sync_to_device();
        sequence.gen_layer_seq(ref_app.seq(), L[b], attn, false);
        auto t1 = steady::now();
        xrt::run r = ref_app.create_run(one.x, one.proj, one.rms, one.rope_rms, one.cache);
        r.start();
        r.wait();
        one_us += std::chrono::duration<double, std::micro>(steady::now() - t1).count();
        one.x.sync_from_device();
        one.cache.sync_from_device();
        if (const char* dump = std::getenv("B2_DUMP")) {
            auto put = [&](const std::string& name, const bf16* p, size_t n) {
                std::ofstream f(std::string(dump) + "/" + name + "_s" + std::to_string(b) + ".bin", std::ios::binary);
                f.write(reinterpret_cast<const char*>(p), n * sizeof(bf16));
            };
            put("ref_x", one.x.data(), desc.D);
            put("big_x", big.x.data() + (size_t)b * desc.D, desc.D);
            put("ref_cache", one.cache.data(), slot_elems);
            put("big_cache", big.cache.data() + (size_t)b * slot_elems, slot_elems);
            put("in_x", x_in.data() + (size_t)b * desc.D, desc.D);
        }
        size_t dx = count_diff(one.x.data(), big.x.data() + (size_t)b * desc.D, desc.D);
        size_t dc = count_diff(one.cache.data(), big.cache.data() + (size_t)b * slot_elems, slot_elems);
        size_t moved = count_diff(one.cache.data(), cache_in.data() + (size_t)b * slot_elems, slot_elems);
        std::cout << "slot " << b << " L " << L[b] << ": x diff " << dx << " / " << desc.D << ", cache diff " << dc
                  << " (the one-row run changed " << moved << " cache values)" << std::endl;
        bad += (dx != 0 || dc != 0 || moved == 0);
    }
    std::cout << std::fixed << std::setprecision(1) << (attn ? "attention" : "linear") << " layer " << li << ": one " << B
              << "-row run " << rows_us << " us, " << B << " one-row runs " << one_us << " us\n"
              << (bad ? "LAYER CHECK FAILED" : "layer check: every sequence bit-identical") << std::endl;
    return bad;
}

// b2 decode: --batch A prompts (A <= --rows B). Each prompt is prefilled and decoded alone on the one-row --ref-xclbin
// (the reference), then all are decoded in lockstep on the B-row xclbin: one run per layer for all B sequences and one
// B-row lm_head run per step. Sequences A..B-1 are dummies (token 0 at position 0, their own cache region); they must not
// change any real sequence's bits. Every step's logits bits and token must equal the reference's.
struct b2_layer_t {
    buffer<u8> proj;
    buffer<bf16> rms;
    buffer<bf16> rope_rms;
    buffer<bf16> cache;
};

static int run_b2_decode(const bench_args_t& args, qwen3_5vl_desc& desc, qwen3_5vl_npu_sequence& sequence, npu_xclbin_manager& npu,
                         npu_app_manager* rows_manager, Q4NX& q4nx, int MAX_L) {
    const int B = args.rows;
    const int A = args.batch;
    const int D = desc.D;
    const int NL = desc.num_hidden_layers;
    const int rope_block = desc.RoPE_DIM + desc.DH * 2;
    if (A < 1 || A > B || args.ref_xclbin.empty()) {
        header_print("ERROR", "b2 decode needs 1 <= --batch <= --rows and --ref-xclbin");
        return 1;
    }
    std::vector<std::string> files = split_commas(args.prompts);
    if (files.empty()) {
        header_print("ERROR", "--batch needs --prompts");
        return 1;
    }

    // reference: the one-row xclbin, as --batch --solo-only
    npu_app_manager* ref_manager = npu.register_xclbin(args.ref_xclbin);
    npu_app ref_attn = ref_manager->create_app();
    npu_app ref_linear = ref_manager->create_app();
    npu_app ref_first_linear = ref_manager->create_app();
    npu_app ref_set_rtp = ref_manager->create_app();
    npu_app ref_lm = ref_manager->create_app();
    std::vector<layer_buffers_t> base(NL);
    for (int i = 0; i < NL; i++) {
        npu_app& owner = desc.is_attn_layer(i) ? ref_attn : ref_linear;
        if (desc.is_attn_layer(i)) {
            base[i].proj = owner.create_bo_buffer<u8>(desc.attn_total_proj_weights_byte_size);
            base[i].rms = owner.create_bo_buffer<bf16>(desc.attn_rms_weights_byte_size / sizeof(bf16));
            base[i].rope_rms = owner.create_bo_buffer<bf16>(rope_block);
            base[i].cache = owner.create_bo_buffer<bf16>(desc.get_kv_cache_size(MAX_L));
            desc.load_attn_weights(i, q4nx, base[i].proj, base[i].rms, base[i].rope_rms);
        } else {
            base[i].proj = owner.create_bo_buffer<u8>(desc.linear_total_proj_weights_byte_size);
            base[i].rms = owner.create_bo_buffer<bf16>(desc.linear_rms_weights_byte_size / sizeof(bf16));
            base[i].rope_rms = owner.create_bo_buffer<bf16>(desc.linear_ssm_weights_byte_size / sizeof(bf16));
            base[i].cache = owner.create_bo_buffer<bf16>(desc.get_linear_cache_size() / sizeof(bf16));
            buffer<bf16> alpha_cpu((size_t)D * desc.linear_num_v_heads);
            buffer<bf16> beta_cpu((size_t)D * desc.linear_num_v_heads);
            desc.load_linear_weights(i, q4nx, base[i].proj, base[i].rms, base[i].rope_rms, alpha_cpu, beta_cpu);
        }
    }
    sequence.gen_layer_seq(ref_linear.seq(), 0, false, false);
    sequence.gen_layer_seq(ref_first_linear.seq(), 0, false, true);
    lm_head_rig_t ref_rig = make_lm_head_rig(desc, ref_lm, q4nx, 1);
    npu_apps_t ref_apps{ref_attn, ref_linear, ref_first_linear, ref_set_rtp};

    std::vector<slot_t> slots(A);
    for (int b = 0; b < A; b++) {
        slot_t& slot = slots[b];
        std::vector<int> ids = read_ids(files[b % files.size()]);
        const int cut = (int)ids.size() - 17 * (b / (int)files.size());
        slot.prompt.assign(ids.begin(), ids.begin() + std::max(cut, 8));
        slot.x = ref_attn.create_bo_buffer<bf16>(D * 2);
        std::fill(slot.x.data() + D, slot.x.data() + 2 * D, (bf16)1.0f);
        slot.layers.resize(NL);
        for (int i = 0; i < NL; i++) {
            npu_app& owner = desc.is_attn_layer(i) ? ref_attn : ref_linear;
            slot.layers[i].proj = base[i].proj;
            slot.layers[i].rms = base[i].rms;
            slot.layers[i].rope_rms = owner.create_bo_buffer<bf16>(base[i].rope_rms.size());
            memcpy(slot.layers[i].rope_rms.data(), base[i].rope_rms.data(), base[i].rope_rms.size() * sizeof(bf16));
            slot.layers[i].rope_rms.sync_to_device();
            slot.layers[i].cache = owner.create_bo_buffer<bf16>(base[i].cache.size());
            slot.layers[i].cache.memset((bf16)0);
            slot.layers[i].cache.sync_to_device();
        }
        auto t0 = steady::now();
        for (int t = 0; t + 1 < (int)slot.prompt.size(); t++) {
            set_x_to_token(slot.x, ref_rig.raw, slot.prompt[t], D, desc.bf16_weights);
            run_slot_layers(desc, sequence, ref_manager, ref_apps, slot, t);
        }
        for (auto& layer : slot.layers) {
            layer.cache.sync_from_device();
            slot.saved.emplace_back(layer.cache.data(), layer.cache.data() + layer.cache.size());
        }
        header_print("info", "slot " << b << ": " << files[b % files.size()] << ", " << slot.prompt.size() << " prompt tokens, prefill "
                     << std::fixed << std::setprecision(2) << std::chrono::duration<double>(steady::now() - t0).count() << " s");
    }
    decode_trace_t solo = decode_slots(desc, sequence, ref_manager, ref_apps, ref_lm, ref_rig, slots, args.steps, false);

    // B-row xclbin: one buffer set per layer, sequence b's cache region at b * slot size
    npu_app rows_attn = rows_manager->create_app();
    npu_app rows_linear = rows_manager->create_app();
    npu_app rows_first_linear = rows_manager->create_app();
    npu_app rows_lm = rows_manager->create_app();
    lm_head_rig_t rig = make_lm_head_rig(desc, rows_lm, q4nx, B);
    const size_t attn_slot = desc.get_kv_cache_size(MAX_L);
    const size_t linear_slot = desc.get_linear_cache_size() / sizeof(bf16);
    std::vector<b2_layer_t> big(NL);
    for (int i = 0; i < NL; i++) {
        const bool attn = desc.is_attn_layer(i);
        npu_app& owner = attn ? rows_attn : rows_linear;
        const size_t slot_elems = attn ? attn_slot : linear_slot;
        big[i].proj = owner.create_bo_buffer<u8>(base[i].proj.size());
        memcpy(big[i].proj.data(), base[i].proj.data(), base[i].proj.size());
        big[i].proj.sync_to_device();
        big[i].rms = owner.create_bo_buffer<bf16>(base[i].rms.size());
        memcpy(big[i].rms.data(), base[i].rms.data(), base[i].rms.size() * sizeof(bf16));
        big[i].rms.sync_to_device();
        const size_t rope_count = attn ? (size_t)rope_block * B : base[i].rope_rms.size();
        big[i].rope_rms = owner.create_bo_buffer<bf16>(rope_count);
        const int copies = attn ? B : 1;    // attention: one rope block per sequence; linear: the conv / norm weights once
        for (int b = 0; b < copies; b++) {
            memcpy(big[i].rope_rms.data() + (size_t)b * base[i].rope_rms.size(), base[i].rope_rms.data(),
                   base[i].rope_rms.size() * sizeof(bf16));
        }
        big[i].rope_rms.sync_to_device();
        big[i].cache = owner.create_bo_buffer<bf16>(slot_elems * B);
        big[i].cache.memset((bf16)0);
        for (int b = 0; b < A; b++) {
            memcpy(big[i].cache.data() + (size_t)b * slot_elems, slots[b].saved[i].data(), slot_elems * sizeof(bf16));
        }
        big[i].cache.sync_to_device();
    }
    buffer<bf16> x = rows_attn.create_bo_buffer<bf16>((size_t)D * B);
    buffer<bf16> one_x(D);
    sequence.slot_stride_attn = attn_slot;
    sequence.slot_stride_linear = linear_slot;
    sequence.slot_L.assign(B, 1);
    std::vector<int> L(B, 0), token(B, 0);
    for (int b = 0; b < A; b++) {
        L[b] = (int)slots[b].prompt.size() - 1;
        token[b] = slots[b].prompt.back();
    }
    auto embed = [&](int b, int tok) {
        std::vector<float> row = cpu_ref::embed_token(rig.raw, tok, D, desc.bf16_weights);
        for (int i = 0; i < D; i++) x[(size_t)b * D + i] = (bf16)row[i];
    };
    auto rows_step = [&]() {
        for (int b = 0; b < B; b++) {
            embed(b, token[b]);
            sequence.slot_L[b] = (uint32_t)(L[b] + 1);
        }
        x.sync_to_device();
        for (int i = 0; i < NL; i++) {
            if (!desc.is_attn_layer(i)) continue;
            for (int b = 0; b < B; b++) write_rope(big[i].rope_rms.data() + (size_t)b * rope_block, desc, L[b]);
            big[i].rope_rms.sync_to_device();
        }
        sequence.layer_rows = B;
        sequence.gen_layer_rows_seq(rows_attn.seq(), true, false);
        sequence.gen_layer_rows_seq(rows_linear.seq(), false, false);
        sequence.gen_layer_rows_seq(rows_first_linear.seq(), false, true);
        sequence.layer_rows = 1;
        xrt::runlist run = rows_manager->create_runlist();
        for (int i = 0; i < NL; i++) {
            npu_app& app = desc.is_attn_layer(i) ? rows_attn : (is_first_linear_layer(desc, i) ? rows_first_linear : rows_linear);
            run.add(app.create_run(x, big[i].proj, big[i].rms, big[i].rope_rms, big[i].cache));
        }
        run.execute();
        run.wait();
        x.sync_from_device();
    };

    decode_trace_t rows;
    rows.tokens.assign(A, {});
    rows.hashes.assign(A, {});
    for (int step = 0; step < args.steps; step++) {
        auto t0 = steady::now();
        rows_step();
        rows.layers_ms += std::chrono::duration<double, std::milli>(steady::now() - t0).count();
        memcpy(rig.x_rows.data(), x.data(), (size_t)D * B * sizeof(bf16));
        rig.x_rows.sync_to_device();
        rows.lm_ms += run_lm_head(sequence, rows_lm, rig, B, false);
        std::vector<std::vector<uint16_t>> logits(B);
        deinterleave_logits(rig.logits.data(), B, rig.lm_rows, logits);
        for (int b = 0; b < A; b++) {
            rows.hashes[b].push_back(fnv_hash(logits[b].data(), (size_t)desc.vocab_size * sizeof(uint16_t)));
            int next = argmax_bits(logits[b].data(), desc.vocab_size);
            rows.tokens[b].push_back(next);
            token[b] = next;
            L[b]++;
        }
    }
    rows.layers_ms /= args.steps;
    rows.lm_ms /= args.steps;

    double switch_ms = 0, rows_only_ms = 0;
    if (args.switch_check > 0) {
        // the cost of changing xclbins between steps: N steps alternating a one-row step (ref) and a B-row step,
        // against N B-row steps (positions keep moving; the bits are not checked here)
        auto one_row_step = [&]() {
            set_x_to_token(slots[0].x, ref_rig.raw, token[0], D, desc.bf16_weights);
            run_slot_layers(desc, sequence, ref_manager, ref_apps, slots[0], slots[0].L);
        };
        auto t0 = steady::now();
        for (int n = 0; n < args.switch_check; n++) rows_step();
        rows_only_ms = std::chrono::duration<double, std::milli>(steady::now() - t0).count() / args.switch_check;
        auto t1 = steady::now();
        for (int n = 0; n < args.switch_check; n++) one_row_step();
        const double one_ms = std::chrono::duration<double, std::milli>(steady::now() - t1).count() / args.switch_check;
        auto t2 = steady::now();
        for (int n = 0; n < args.switch_check; n++) {
            one_row_step();
            rows_step();
        }
        switch_ms = (std::chrono::duration<double, std::milli>(steady::now() - t2).count() / args.switch_check - one_ms - rows_only_ms) / 2;
        std::cout << std::fixed << std::setprecision(3) << "switch check: B-row step " << rows_only_ms << " ms, one-row step " << one_ms
                  << " ms, alternating adds " << switch_ms << " ms per xclbin change\n" << std::defaultfloat;
    }

    if (!args.hash_log.empty()) {
        std::ofstream log(args.hash_log);
        for (int b = 0; b < A; b++) {
            for (int t = 0; t < args.steps; t++) {
                log << "slot " << b << " step " << t << " token " << rows.tokens[b][t] << " hash " << std::hex << rows.hashes[b][t] << std::dec << "\n";
            }
        }
    }
    int bad = 0;
    std::cout << "\n" << A << " prompts (+" << B - A << " dummies) on a " << B << "-row xclbin, " << args.steps << " greedy decode steps each\n";
    for (int b = 0; b < A; b++) {
        int same = 0;
        for (int t = 0; t < args.steps; t++) {
            same += rows.hashes[b][t] == solo.hashes[b][t] && rows.tokens[b][t] == solo.tokens[b][t];
        }
        bad += same != args.steps;
        std::cout << "  slot " << b << ": L " << slots[b].prompt.size() - 1 << " -> " << slots[b].prompt.size() - 1 + args.steps << ", tokens";
        for (int t = 0; t < std::min(args.steps, 12); t++) std::cout << " " << rows.tokens[b][t];
        std::cout << " ...  B-row == alone (logits bits + token): " << same << " / " << args.steps << "\n";
    }
    std::cout << std::fixed << std::setprecision(3)
              << "  per step: layers " << solo.layers_ms << " ms as " << A << " one-row passes, " << rows.layers_ms << " ms as one " << B
              << "-row pass\n"
              << "  per step: lm_head " << solo.lm_ms << " ms as " << A << " one-row runs, " << rows.lm_ms << " ms as one " << B << "-row run\n"
              << std::defaultfloat
              << (bad ? "B2 DECODE CHECK FAILED\n" : "b2 decode check: every sequence's logits bits and tokens equal the one-row run at every step\n");
    return bad;
}

int main(int argc, char* argv[]) {
    bench_args_t args;
    if (!parse_args(argc, argv, args)) {
        return 0;
    }

    LM_Config config = make_config(args.model_path);
    Q4NX q4nx(args.model_path);
    qwen3_5vl_desc desc;
    desc.bf16_weights = q4nx.get_tensor_metadata("lm_head.weight").dtype == "BF16";
    const size_t q80_chunk_bytes = get_quantization_byte_size(QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, flm_q80);
    desc.q80_weights = !desc.bf16_weights
                       && q4nx.get_tensor_metadata("model.layers.0.linear_attn.qkv_proj.weight").shape.back() == q80_chunk_bytes;
    desc.build(config);
    int MAX_L = round_up_pow2(args.context_len + 1);
    qwen3_5vl_npu_sequence sequence(desc, config, MAX_L);
    sequence.write_proj_mode = !args.no_proj_mode;
    sequence.stateless = args.stateless;
    size_t V_offset = sequence.get_V_offset();
    if (args.model_check) {
        return run_model_check(desc, q4nx, args.seed) == 0 ? 0 : 1;
    }

    header_print("info", "Model:   " << args.model_path);
    header_print("info", "Xclbin:  " << std::filesystem::absolute(args.xclbin_path).string());
    header_print("info", "Context: " << args.context_len << " cached tokens, decoding token " << args.context_len + 1
                 << " | MAX_L " << MAX_L << " | iters " << args.iterations << " | warmup " << args.warmup
                 << (args.stateless ? " | stateless (_SL xclbin)" : ""));
    header_print("info", "Weights: " << (desc.bf16_weights ? "bf16 (projections, alpha/beta, lm_head)"
                                       : desc.q80_weights ? "Q8_0 projections and lm_head, bf16 alpha/beta"
                                                          : "Q4_K body, Q8_0 alpha/beta and lm_head"));

    xrt::device device(0);
    npu_xclbin_manager npu(npu_device::device_npu2, &device, false);
    npu_app_manager* layer_app_manager = npu.register_xclbin(args.xclbin_path);
    npu_app attn_layer = layer_app_manager->create_app();
    npu_app linear_layer = layer_app_manager->create_app();
    npu_app first_linear_layer = layer_app_manager->create_app();
    npu_app set_layer_rtp = layer_app_manager->create_app();

    if (!args.layer_check.empty()) {
        return run_layer_check(args, desc, sequence, npu, layer_app_manager, q4nx, MAX_L) == 0 ? 0 : 1;
    }
    if (args.rows > 1 && args.batch > 0) {
        return run_b2_decode(args, desc, sequence, npu, layer_app_manager, q4nx, MAX_L) == 0 ? 0 : 1;
    }

    std::vector<layer_buffers_t> layers(desc.num_hidden_layers);
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        npu_app& owner = desc.is_attn_layer(i) ? attn_layer : linear_layer;
        if (desc.is_attn_layer(i)) {
            layers[i].proj = owner.create_bo_buffer<u8>(desc.attn_total_proj_weights_byte_size);
            layers[i].rms = owner.create_bo_buffer<bf16>(desc.attn_rms_weights_byte_size / sizeof(bf16));
            layers[i].rope_rms = owner.create_bo_buffer<bf16>(desc.RoPE_DIM + desc.DH * 2);
            layers[i].cache = owner.create_bo_buffer<bf16>(desc.get_kv_cache_size(MAX_L));
        } else {
            layers[i].proj = owner.create_bo_buffer<u8>(desc.linear_total_proj_weights_byte_size);
            layers[i].rms = owner.create_bo_buffer<bf16>(desc.linear_rms_weights_byte_size / sizeof(bf16));
            layers[i].rope_rms = owner.create_bo_buffer<bf16>(desc.linear_ssm_weights_byte_size / sizeof(bf16));
            layers[i].cache = owner.create_bo_buffer<bf16>(desc.get_linear_cache_size() / sizeof(bf16));
        }
        layers[i].cache.memset((bf16)0);
    }
    buffer<bf16> x = attn_layer.create_bo_buffer<bf16>(desc.D * 2);

    auto load_start = steady::now();
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        if (desc.is_attn_layer(i)) {
            desc.load_attn_weights(i, q4nx, layers[i].proj, layers[i].rms, layers[i].rope_rms);
        } else {
            buffer<bf16> alpha_cpu((size_t)desc.D * desc.linear_num_v_heads);
            buffer<bf16> beta_cpu((size_t)desc.D * desc.linear_num_v_heads);
            desc.load_linear_weights(i, q4nx, layers[i].proj, layers[i].rms, layers[i].rope_rms, alpha_cpu, beta_cpu);
        }
    }
    header_print("info", "Weights loaded in " << std::fixed << std::setprecision(2)
                 << std::chrono::duration<double>(steady::now() - load_start).count() << " s");

    std::mt19937 rng(args.seed);
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        if (desc.is_attn_layer(i)) {
            fill_attention_cache(layers[i], desc, V_offset, args.context_len, args.kv_scale, rng);
        } else {
            fill_linear_state(layers[i], desc, rng);
        }
    }
    fill_random_bf16(x.data(), desc.D, 0.05f, rng);
    std::fill(x.data() + desc.D, x.data() + 2 * desc.D, (bf16)1.0f);
    sequence.gen_layer_seq(linear_layer.seq(), 0, false, false);
    sequence.gen_layer_seq(first_linear_layer.seq(), 0, false, true);
    if (!args.prompt_ids.empty()) {
        std::vector<int> ids = read_ids(args.prompt_ids);
        if ((int)ids.size() <= args.context_len) {
            header_print("ERROR", "--prompt-ids has " << ids.size() << " tokens, need more than --len " << args.context_len);
            return 1;
        }
        buffer<u8> lm_head;
        q4nx.load_weights(lm_head, "lm_head.weight");
        npu_apps_t apps{attn_layer, linear_layer, first_linear_layer, set_layer_rtp};
        prefill_with_decode(desc, sequence, layer_app_manager, apps, layers, x, lm_head, ids, args.context_len);
        set_x_to_token(x, lm_head, ids[args.context_len], desc.D, desc.bf16_weights);
    }
    buffer<bf16> x_input(desc.D);
    memcpy(x_input.data(), x.data(), desc.D * sizeof(bf16));

    sequence.gen_set_context(set_layer_rtp.seq(), args.context_len + 1);
    sequence.gen_layer_seq(attn_layer.seq(), args.context_len + 1, true);
    set_rope_position(layers, desc, args.context_len);

    if (args.repeat > 0) {
        npu_apps_t apps{attn_layer, linear_layer, first_linear_layer, set_layer_rtp};
        x.sync_to_device();
        return run_determinism(args, desc, layer_app_manager, apps, layers, x) == 0 ? 0 : 1;
    }
    if (args.check) {
        npu_apps_t apps{attn_layer, linear_layer, first_linear_layer, set_layer_rtp};
        double worst = run_check(args, desc, V_offset, apps, layers, x, q4nx);
        return std::isfinite(worst) ? 0 : 1;
    }

    xrt::runlist layers_run = layer_app_manager->create_runlist();
    layers_run.add(set_layer_rtp.create_run());
    for (int i = 0; i < desc.num_hidden_layers; i++) {
        npu_app& app = desc.is_attn_layer(i) ? attn_layer : (is_first_linear_layer(desc, i) ? first_linear_layer : linear_layer);
        layers_run.add(app.create_run(x, layers[i].proj, layers[i].rms, layers[i].rope_rms, layers[i].cache));
    }

    if (args.raw_check > 0 || args.batch > 0) {
        npu_app lm_app = layer_app_manager->create_app();
        if (args.raw_check > 0) {
            // every lm_head run follows a layer run, as in decode (a layer run leaves other packet ids in the buffers)
            {
                g_before_lm_head = [&]() {
                    npu_apps_t apps{attn_layer, linear_layer, first_linear_layer, set_layer_rtp};
                    sequence.gen_set_context(set_layer_rtp.seq(), args.context_len + 1);
                    sequence.gen_layer_seq(attn_layer.seq(), args.context_len + 1, true);
                    xrt::runlist run = layer_app_manager->create_runlist();
                    add_layer_runs(run, desc, apps, layers, x);
                    run.execute();
                    run.wait();
                };
            }
            return run_raw_check(desc, sequence, lm_app, q4nx, args.raw_check, args.seed) == 0 ? 0 : 1;
        }
        return run_batch_test(args, desc, sequence, layer_app_manager, attn_layer, linear_layer, first_linear_layer, set_layer_rtp,
                              lm_app, layers, q4nx, MAX_L) == 0 ? 0 : 1;
    }
    if (args.lm_head_in_layer) {
        npu_app lm_app = layer_app_manager->create_app();
        npu_apps_t apps{attn_layer, linear_layer, first_linear_layer, set_layer_rtp};
        std::vector<int> ids = args.prompt_ids.empty() ? std::vector<int>() : read_ids(args.prompt_ids);
        return run_lm_head_in_layer(args, desc, sequence, layer_app_manager, apps, lm_app, layers, x, x_input, q4nx, ids);
    }
    if (!args.lm_head_xclbin.empty()) {
        if (desc.bf16_weights || desc.q80_weights) {
            header_print("ERROR", "--lm-head times the separate Q8_0 lm_head.xclbin; a bf16 or Q8_0 package uses --lm-head-in-layer");
            return 1;
        }
        bench_lm_head(args, desc, sequence, npu, attn_layer, layers_run, x, q4nx);
        return 0;
    }

    std::vector<double> step_ms;
    for (int step = 0; step < args.warmup + args.iterations; step++) {
        memcpy(x.data(), x_input.data(), desc.D * sizeof(bf16));
        x.sync_to_device();
        auto t0 = steady::now();
        layers_run.execute();
        layers_run.wait();
        double ms = std::chrono::duration<double, std::milli>(steady::now() - t0).count();
        if (step >= args.warmup) {
            step_ms.push_back(ms);
        }
    }
    bool sane = output_is_sane(x, desc.D);

    stats_t s = compute_stats(step_ms);
    std::cout << std::fixed << std::setprecision(3)
              << "\n24 layers, one run list per token (as the engine runs them):\n"
              << "  ms/token " << s.mean << " +- " << s.std << " [" << s.min << ", " << s.max << "]"
              << "  ->  " << std::setprecision(2) << 1000.0 / s.mean << " tok/s (layers only, no lm_head)\n"
              << "  output " << (sane ? "finite and non-zero" : "NOT SANE (NaN/Inf or all zero)") << std::endl;

    if (args.per_layer) {
        std::vector<double> attn_us, linear_us;
        xrt::run rtp_run = set_layer_rtp.create_run();
        for (int step = 0; step < args.iterations; step++) {
            rtp_run.start();
            rtp_run.wait();
            for (int i = 0; i < desc.num_hidden_layers; i++) {
                npu_app& app = desc.is_attn_layer(i) ? attn_layer : (is_first_linear_layer(desc, i) ? first_linear_layer : linear_layer);
                xrt::run run = app.create_run(x, layers[i].proj, layers[i].rms, layers[i].rope_rms, layers[i].cache);
                auto t0 = steady::now();
                run.start();
                run.wait();
                double us = std::chrono::duration<double, std::micro>(steady::now() - t0).count();
                if (desc.is_attn_layer(i)) {
                    attn_us.push_back(us);
                } else if (!is_first_linear_layer(desc, i)) {
                    linear_us.push_back(us);
                }
            }
        }
        stats_t a = compute_stats(attn_us);
        stats_t l = compute_stats(linear_us);
        std::cout << std::fixed << std::setprecision(1)
                  << "\nEach layer as its own run (includes one host wait per layer):\n"
                  << "  attention layer  " << a.mean << " +- " << a.std << " us  (x6 = " << a.mean * 6 / 1000 << " ms)\n"
                  << "  GDN layer        " << l.mean << " +- " << l.std << " us  (x18 = " << l.mean * 18 / 1000 << " ms)\n";
    }
    return sane ? 0 : 1;
}

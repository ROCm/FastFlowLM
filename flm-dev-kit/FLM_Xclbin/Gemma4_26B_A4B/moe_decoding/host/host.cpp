// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "typedef.hpp"
#include "buffer.hpp"
#include "decoding_layer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "utils/debug_utils.hpp"
#include "utils/vm_args.hpp"
#include "utils/utils.hpp"
#include "models.h"
#include "metrices.hpp"
#include "tensor_2d.hpp"
#include "lm_config.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

// One decoded token compared with one reference row.
struct check_t {
    std::string name;           // what is compared, e.g. "residual"
    std::string ref_key;        // tensor in the reference file
    int width;                  // elements per token
    buffer<bf16> ref_bf16;      // reference with the original bf16 weights
    buffer<bf16> ref_q4k;       // reference with the q4nx Q4_K weights (may be empty)
    std::vector<error_metrics> vs_bf16;
    std::vector<error_metrics> vs_q4k;
};

// The model folder has the HF config.json (the text model in "text_config");
// the RTP addresses come from the build's rtp_addresses.txt, so fill in only the
// fields this test and decoding_layer use.
static LM_Config load_hf_config(const std::string& dir) {
    std::ifstream file(dir + "/config.json");
    if (!file.is_open()) {
        header_print("error", "Cannot open " << dir << "/config.json");
        exit(1);
    }
    LM_Config cfg;
    cfg.model_path = dir;
    cfg.model_name = dir;
    nlohmann::json full = nlohmann::json::parse(file);
    cfg._json_config = full.contains("text_config") ? full["text_config"] : full;
    JSON_GET(cfg.model_type, cfg._json_config, "model_type", "", std::string);
    JSON_GET(cfg.head_dim, cfg._json_config, "head_dim", 0, u32);
    JSON_GET(cfg.hidden_size, cfg._json_config, "hidden_size", 0, u32);
    JSON_GET(cfg.num_attention_heads, cfg._json_config, "num_attention_heads", 0, u32);
    JSON_GET(cfg.num_key_value_heads, cfg._json_config, "num_key_value_heads", 0, u32);
    JSON_GET(cfg.num_hidden_layers, cfg._json_config, "num_hidden_layers", 0, u32);
    JSON_GET(cfg.global_head_dim, cfg._json_config, "global_head_dim", 0, u32);
    JSON_GET(cfg.num_global_key_value_heads, cfg._json_config, "num_global_key_value_heads", 0, u32);
    JSON_GET(cfg.sliding_window, cfg._json_config, "sliding_window", 0, u32);
    assert(cfg.global_head_dim > 0 && cfg.num_global_key_value_heads > 0);
    assert(cfg.head_dim > 0 && cfg.hidden_size > 0 && cfg.num_attention_heads > 0);
    assert(cfg.num_key_value_heads > 0 && cfg.num_hidden_layers > 0);
    return cfg;
}

// One comparison (e.g. output vs the Q4_K reference) over all tokens.
struct summary_t {
    float mean_cos = 0.0f, min_cos = 1.0f, max_l2 = 0.0f;
    int min_token = 0;      // the token with the lowest cos
    int below = 0;          // tokens with cos < LOW_COS
};
constexpr float LOW_COS = 0.999f;

static summary_t summarize(const std::vector<error_metrics>& m) {
    summary_t r;
    for (size_t i = 0; i < m.size(); i++) {
        r.mean_cos += m[i].CosineSimilarity / m.size();
        r.max_l2 = std::max(r.max_l2, m[i].RelativeL2);
        if (m[i].CosineSimilarity < r.min_cos) {
            r.min_cos = m[i].CosineSimilarity;
            r.min_token = (int)i;
        }
        r.below += m[i].CosineSimilarity < LOW_COS;
    }
    return r;
}

// "  output vs Q4_K ref: mean cos 0.999803  min 0.999147 (token 69)  max rel L2 0.0413  [0 tokens < 0.999]"
static void print_summary_line(const std::string& name, const char* against, const std::vector<error_metrics>& m) {
    if (m.empty()) return;
    const summary_t r = summarize(m);
    std::cout << "  " << std::left << std::setw(16) << name << " vs " << std::setw(4) << against << " ref: "
              << std::right << std::fixed << std::setprecision(6) << "mean cos " << r.mean_cos
              << "  min " << r.min_cos << " (token " << r.min_token << ")"
              << "  max rel L2 " << std::setprecision(4) << r.max_l2
              << "  [" << r.below << " tokens < " << std::setprecision(3) << LOW_COS << "]" << std::endl;
}

int main(int argc, char** argv) {
    arg_utils::po::options_description desc("Allowed options");
    arg_utils::po::variables_map vm;
    arg_utils::add_default_options(desc);
    desc.add_options()("model,m", arg_utils::po::value<std::string>()->default_value("GEMMA4_26B_A4B"), "Model type");
    desc.add_options()("len,l", arg_utils::po::value<int>()->default_value(100), "Number of tokens to decode");
    desc.add_options()("layer,L", arg_utils::po::value<int>()->default_value(0), "Layer to test (0..29; 5, 11, .. are global)");
    desc.add_options()("ctx", arg_utils::po::value<int>()->default_value(4096), "KV cache length (a multiple of 16)");
    desc.add_options()("model_dir", arg_utils::po::value<std::string>()->default_value(""), "Folder with config.json and model.q4nx (default: the flm model folder)");
    desc.add_options()("xclbin", arg_utils::po::value<std::string>()->default_value(""), "Use this layer.xclbin instead of the default build");
    desc.add_options()("bench", arg_utils::po::value<int>()->default_value(0), "After the check, time the NPU only: this many rounds of 480 back-to-back calls");
    desc.add_options()("bench_ctx", arg_utils::po::value<int>()->default_value(8), "Context length for --bench (must be below --ctx)");
    desc.add_options()("per_step", arg_utils::po::bool_switch()->default_value(false), "Also print every token's cos / rel L2");
    desc.add_options()("alt_layer", arg_utils::po::value<int>()->default_value(-1), "Also run this layer, taking turns with -L on the same NPU context (each has its own weight buffer)");
    desc.add_options()("dump", arg_utils::po::value<std::string>()->default_value(""), "Write the layer outputs and the new K/V rows to <prefix>.out.bin / .k.bin / .v.bin (raw bf16)");

    const char* env_ref = std::getenv("FLM_REFERENCE_DIR");
    desc.add_options()("ref_dir", arg_utils::po::value<std::string>()->default_value(env_ref ? env_ref : ""), "Directory with gemma4_26b_a4b_reference.safetensors and gemma4_26b_a4b_layer_q4k_layer_<N>.safetensors (default: $FLM_REFERENCE_DIR; not shipped)");

    arg_utils::parse_options(argc, argv, desc, vm);

    const std::string ref_dir = vm["ref_dir"].as<std::string>();
    if (ref_dir.empty()) {
        header_print("error", "No reference directory: pass --ref_dir or set FLM_REFERENCE_DIR (references are not shipped with the dev kit)");
        return 1;
    }

    std::string model_type = vm["model"].as<std::string>();
    int max_len = vm["len"].as<int>();
    int layer_idx = vm["layer"].as<int>();
    int context_length = vm["ctx"].as<int>();

    model_list::model_t model = model_list::get_model_type(model_type);
    if (model == model_list::UNKNOWN_MODEL) {
        header_print("error", "Unknown model " << model_type);
        return 1;
    }
    const std::string model_dir = vm["model_dir"].as<std::string>().empty()
        ? model_list::get_model_dir(model) : vm["model_dir"].as<std::string>();
    LM_Config lm_config = load_hf_config(model_dir);
    int D = lm_config.hidden_size;

    lm_config.layer_xclbin_name = vm["xclbin"].as<std::string>().empty()
        ? model_list::get_layer_xclbin_path(model) : vm["xclbin"].as<std::string>();

    std::unique_ptr<Q4NX> q4nx_model = std::make_unique<Q4NX>(model_dir);

    // ---- references ----
    std::string reference_path = model_list::get_reference_path(model, ref_dir);
    std::unique_ptr<SafeTensors> references = std::make_unique<SafeTensors>(reference_path);

    // sanity check: embedding lookup from model.q4nx vs the reference embeddings
    buffer<int32_t> ids;
    references->load_weights(ids, "input.input_ids");
    buffer<bf16> ref_embed;
    references->load_weights(ref_embed, "embeddings");
    float embed_cos = 0.0f;   // model.q4nx embeddings * sqrt(D) vs the reference's: should be 1
    {
        buffer<bf16> embed;
        q4nx_model->load_weights(embed, "model.embed_tokens.weight");
        buffer<bf16> embeddings(ref_embed.size());
        for (size_t i = 0; i < ids.size(); i++) {
            for (int d = 0; d < D; d++) {
                embeddings[i * D + d] = bf16((float)embed[(size_t)ids[i] * D + d] * std::sqrt((float)D));
            }
        }
        embed_cos = get_error_metrics(embeddings, ref_embed).CosineSimilarity;
    }

    // ---- NPU ----
    xrt::device npu_inst = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_inst, false);
    npu_app_manager* layer_app_mgr = xclbin_mgr.register_xclbin(lm_config.layer_xclbin_name);

    // One tested layer: its decoding_layer (own weight buffer and KV cache, same
    // NPU context as the others), its reference input / outputs, and its results.
    struct layer_run {
        int idx;
        std::unique_ptr<decoding_layer> layer;
        buffer<bf16> input_ref;
        std::vector<check_t> checks;
        int completed = 0;   // calls that ended in COMPLETED (a timeout leaves the last output in place)
        float total_ms = 0.0f;
    };
    const uint32_t steps = std::min<uint32_t>(max_len, ids.size());
    const std::string dump_prefix = vm["dump"].as<std::string>();
    if (!dump_prefix.empty() && vm["alt_layer"].as<int>() >= 0) {
        header_print("error", "--dump tests one layer: drop --alt_layer");
        return 1;
    }
    if ((int)steps > context_length) {
        header_print("error", steps << " tokens is more than --ctx " << context_length);
        return 1;
    }
    std::vector<int> layer_ids = {layer_idx};
    if (vm["alt_layer"].as<int>() >= 0) {
        layer_ids.push_back(vm["alt_layer"].as<int>());
    }
    std::vector<layer_run> runs(layer_ids.size());
    for (size_t r = 0; r < runs.size(); r++) {
        layer_run& run = runs[r];
        run.idx = layer_ids[r];
        const std::string layer_prefix = "layer_" + std::to_string(run.idx) + ".";
        references->load_weights(run.input_ref, layer_prefix + "input");

        std::string q4k_reference_path = model_list::get_q4k_reference_path(model, run.idx, ref_dir);
        std::unique_ptr<SafeTensors> q4k_references;
        if (std::filesystem::exists(q4k_reference_path)) {
            q4k_references = std::make_unique<SafeTensors>(q4k_reference_path);
        }
        else {
            header_print("warning", "No Q4_K reference at " << q4k_reference_path
                << " (generate it with the Q4_K layer reference script); comparing with the bf16 one only");
        }
        run.layer = std::make_unique<decoding_layer>(model, lm_config, layer_app_mgr, run.idx, context_length);
        // layer output; the new K row (k_norm + RoPE) and V row (v_norm) of the
        // KV cache against the Q4_K reference only
        run.checks.push_back({"output (layer output)", "output", D});
        if (q4k_references) {
            run.checks.push_back({"K row", "k_rope", run.layer->DK});
            run.checks.push_back({"V row", "v_proj", run.layer->DK});
        }
        for (auto& c : run.checks) {
            if (c.ref_key == "output") {
                references->load_weights(c.ref_bf16, layer_prefix + c.ref_key);
            }
            if (q4k_references) {
                q4k_references->load_weights(c.ref_q4k, c.ref_key);
            }
        }

        run.layer->load_weights(*q4nx_model);
        run.layer->set_context_length(0);

    }

    // ---- decode ----
    // Decode token i of a layer equals row i of the prefill reference (causal
    // attention), so feed the reference layer input row by row and compare.
    // With --alt_layer the layers take turns, token by token.
    // --dump: the outputs and the new K/V rows, for an offline long-context check
    std::ofstream dump_out, dump_k, dump_v;
    if (!dump_prefix.empty()) {
        dump_out.open(dump_prefix + ".out.bin", std::ios::binary | std::ios::trunc);
        dump_k.open(dump_prefix + ".k.bin", std::ios::binary | std::ios::trunc);
        dump_v.open(dump_prefix + ".v.bin", std::ios::binary | std::ios::trunc);
    }
    std::string which = std::to_string(layer_ids[0]);
    if (layer_ids.size() > 1) which += " and " + std::to_string(layer_ids[1]) + " (taking turns)";
    header_print("info", "Running layer " << which << " for " << steps << " tokens ("
                 << lm_config.layer_xclbin_name << ", KV cache " << context_length << ")");
    buffer<bf16> token_in(D);
    for (uint32_t i = 0; i < steps; i++) {
        for (layer_run& run : runs) {
            decoding_layer& layer = *run.layer;
            memcpy(token_in.data(), run.input_ref.data() + (size_t)i * D, D * sizeof(bf16));
            time_utils::time_point start = time_utils::now();
            buffer<bf16> out = layer(token_in);
            run.completed += layer.last_call_completed;
            time_utils::time_point end = time_utils::now();
            // in microseconds: duration_ms counts whole milliseconds, too coarse for ~1-2 ms calls
            run.total_ms += std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0f;
            if (dump_out.is_open()) {
                buffer<bf16> k_row = layer.get_k_cache(i);
                buffer<bf16> v_row = layer.get_v_cache(i);
                dump_out.write(reinterpret_cast<const char*>(out.data()), D * sizeof(bf16));
                dump_k.write(reinterpret_cast<const char*>(k_row.data()), k_row.size() * sizeof(bf16));
                dump_v.write(reinterpret_cast<const char*>(v_row.data()), v_row.size() * sizeof(bf16));
            }

            for (auto& c : run.checks) {
                buffer<bf16> got(c.width);
                if (c.ref_key == "k_rope") {
                    got = layer.get_k_cache(i);
                }
                else if (c.ref_key == "v_proj") {
                    got = layer.get_v_cache(i);
                }
                else {
                    memcpy(got.data(), out.data(), D * sizeof(bf16));
                }
                if (c.ref_bf16.size() > 0) {
                    buffer<bf16> ref_row(c.ref_bf16.data() + (size_t)i * c.width, c.width);
                    c.vs_bf16.push_back(get_error_metrics(got, ref_row));
                }
                if (c.ref_q4k.size() > 0) {
                    buffer<bf16> q4k_row(c.ref_q4k.data() + (size_t)i * c.width, c.width);
                    c.vs_q4k.push_back(get_error_metrics(got, q4k_row));
                }
            }
        }
    }

    // ---- result, one block per layer ----
    bool all_completed = true;
    for (const layer_run& run : runs) {
        // per-token table, only on request (--per_step)
        if (vm["per_step"].as<bool>() && !run.checks.empty()) {
            for (uint32_t i = 0; i < steps; i++) {
                std::cout << "\tLayer " << run.idx << " step " << i;
                for (const auto& c : run.checks) {
                    if (c.vs_q4k.empty() && c.vs_bf16.empty()) continue;
                    const error_metrics& e = c.vs_q4k.empty() ? c.vs_bf16[i] : c.vs_q4k[i];
                    std::cout << "  " << c.ref_key << " cos " << std::fixed << std::setprecision(5) << e.CosineSimilarity
                              << " L2 " << e.RelativeL2;
                }
                std::cout << (run.checks[0].vs_q4k.empty() ? "  (vs bf16 ref)" : "  (vs Q4_K ref)") << std::endl;
            }
        }
        const bool ok = run.completed == (int)steps;
        all_completed = all_completed && ok;
        std::cout << std::endl << "==== RESULT: layer " << run.idx << ", " << steps << " tokens ====" << std::endl;
        std::cout << "  calls completed  : " << run.completed << " / " << steps
                  << (ok ? "" : "   <-- NOT ALL CALLS COMPLETED: outputs below are not valid") << std::endl;
        std::cout << "  time per token   : " << std::fixed << std::setprecision(2) << run.total_ms / steps
                  << " ms (host + NPU; the NPU alone: --bench)" << std::endl;
        std::cout << "  embedding check  : cos " << std::setprecision(6) << embed_cos << std::endl;
        for (const auto& c : run.checks) {
            print_summary_line(c.ref_key, "Q4_K", c.vs_q4k);
            print_summary_line(c.ref_key, "bf16", c.vs_bf16);
        }
    }

    // NPU-only timing (first layer). The per-token latency above includes the host
    // syncing the input / output each call; bench() runs
    // `calls` calls in one runlist with no syncs, at context length 8. 480 calls per
    // round, as the timer counts whole ms (0.002 ms per call resolution). Best round reported.
    const int bench_rounds = vm["bench"].as<int>();
    if (bench_rounds > 0) {
        const int calls = 480;
        float best_ms = 1e9f;
        for (int r = 0; r < bench_rounds; r++) {
            const float ms_per_call = runs[0].layer->bench(token_in, calls, vm["bench_ctx"].as<int>());
            best_ms = std::min(best_ms, ms_per_call);
        }
        std::cout << "  NPU time per call: " << std::fixed << std::setprecision(3) << best_ms << " ms (context "
                  << vm["bench_ctx"].as<int>() << ", best of " << bench_rounds << " x " << calls << " calls)" << std::endl;
    }
    std::cout << "=================================================" << std::endl;
    return all_completed ? 0 : 1;
}

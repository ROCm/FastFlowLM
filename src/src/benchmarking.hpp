#pragma once

#include <chrono>
#include <string>
#include <iostream>
#include <iomanip>
#include <vector>
#include <fstream>
#include <sstream>
#include <cctype>
#include <ctime>
#include <cstring>
#include <optional>
#ifdef _WIN32
#include <intrin.h>
#endif

#include "AutoModel/automodel.hpp"
#include "AutoModel/all_models.hpp"
#include "nlohmann/json.hpp"
#include "model_list.hpp"

#ifdef FLM_USE_HRX
// hrx_cpp provides the [hrxphase] host/device phase profiler (HRX-only): the
// shared PhaseAccum, set_phase() and the device-busy totals. XRT builds skip it.
#include "hrx_cpp/hrx_cpp.hpp"
#endif


namespace benchmarking {

struct statistic_t {
    float std_variance;
    float average;
    float min;
    float max;

    statistic_t() : std_variance(0.0f), average(0.0f), min(0.0f), max(0.0f) {}

    void calculate_statistics(const std::vector<float>& data) {
        float sum = 0.0f;
        if (data.empty()) {
            return;
        }
        min = data[0];
        max = data[0];
        for (const auto& value : data) {
            sum += value;
            if (value < min) min = value;
            if (value > max) max = value;
        }
        average = sum / data.size();
        float sq_sum = 0.0f;
        for (const auto& value : data) {
            sq_sum += (value - average) * (value - average);
        }
        std_variance = std::sqrt(sq_sum / data.size());
    }
};

struct BenchmarkResults_t {
    std::vector<statistic_t> prefill_speed;
    std::vector<statistic_t> TTFT;
    std::vector<statistic_t> decoding_speed;
};

inline std::string sanitize_model_tag_for_filename(const std::string& model_tag) {
    std::string safe;
    safe.reserve(model_tag.size());
    for (unsigned char ch : model_tag) {
        if (std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.') {
            safe.push_back(static_cast<char>(ch));
        } else {
            safe.push_back('_');
        }
    }
    return safe;
}

inline std::string format_float_csv(float value, int precision) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(precision) << value;
    return ss.str();
}

inline std::string get_date_yyyymmdd() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_time{};
#ifdef _WIN32
    localtime_s(&tm_time, &t);
#else
    localtime_r(&t, &tm_time);
#endif
    std::ostringstream ss;
    ss << std::put_time(&tm_time, "%Y%m%d");
    return ss.str();
}

inline std::string get_cpu_name() {
#ifdef _WIN32
    int cpu_info[4] = {0, 0, 0, 0};
    char brand[0x40] = {0};
    __cpuid(cpu_info, 0x80000000);
    unsigned int max_ex_id = static_cast<unsigned int>(cpu_info[0]);
    if (max_ex_id >= 0x80000004) {
        __cpuid(cpu_info, 0x80000002);
        std::memcpy(brand, cpu_info, sizeof(cpu_info));
        __cpuid(cpu_info, 0x80000003);
        std::memcpy(brand + 16, cpu_info, sizeof(cpu_info));
        __cpuid(cpu_info, 0x80000004);
        std::memcpy(brand + 32, cpu_info, sizeof(cpu_info));
    }
    std::string name(brand);
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.front()))) {
        name.erase(name.begin());
    }
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back()))) {
        name.pop_back();
    }
    return name;
#else
    return {};
#endif
}

inline void write_bench_csv(const BenchmarkResults_t& results, const std::string& model_tag, const std::string& output_dir = ".") {
    std::string safe_tag = sanitize_model_tag_for_filename(model_tag);
    std::string date_stamp = get_date_yyyymmdd();
    std::string cpu_name = sanitize_model_tag_for_filename(get_cpu_name());
    std::string filename = output_dir;
    if (!filename.empty() && filename.back() != '/' && filename.back() != '\\') {
        filename += "/";
    }
    filename += "bench_" + safe_tag + "_" + date_stamp;
    if (!cpu_name.empty()) {
        filename += "_" + cpu_name;
    }
    filename += ".csv";

    std::ofstream out(filename, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
        header_print_r("ERROR", "Failed to open output file: " + filename);
        return;
    }

    out << "context_length_k,ttft_avg_s,ttft_std_s,ttft_min_s,ttft_max_s,prefill_avg_toks_per_s,prefill_std_toks_per_s,prefill_min_toks_per_s,prefill_max_toks_per_s,decoding_avg_toks_per_s,decoding_std_toks_per_s,decoding_min_toks_per_s,decoding_max_toks_per_s\n";

    int stages = static_cast<int>(results.decoding_speed.size());
    for (int i = 0; i < stages; i++) {
        int context_len_k = 1 << i;
        std::vector<std::string> fields;
        fields.reserve(13);
        fields.push_back(std::to_string(context_len_k));

        if (i < static_cast<int>(results.TTFT.size())) {
            fields.push_back(format_float_csv(results.TTFT[i].average, 6));
            fields.push_back(format_float_csv(results.TTFT[i].std_variance, 6));
            fields.push_back(format_float_csv(results.TTFT[i].min, 6));
            fields.push_back(format_float_csv(results.TTFT[i].max, 6));
        } else {
            fields.push_back("");
            fields.push_back("");
            fields.push_back("");
            fields.push_back("");
        }

        if (i < static_cast<int>(results.prefill_speed.size())) {
            fields.push_back(format_float_csv(results.prefill_speed[i].average, 2));
            fields.push_back(format_float_csv(results.prefill_speed[i].std_variance, 2));
            fields.push_back(format_float_csv(results.prefill_speed[i].min, 2));
            fields.push_back(format_float_csv(results.prefill_speed[i].max, 2));
        } else {
            fields.push_back("");
            fields.push_back("");
            fields.push_back("");
            fields.push_back("");
        }

        if (i < static_cast<int>(results.decoding_speed.size())) {
            fields.push_back(format_float_csv(results.decoding_speed[i].average, 2));
            fields.push_back(format_float_csv(results.decoding_speed[i].std_variance, 2));
            fields.push_back(format_float_csv(results.decoding_speed[i].min, 2));
            fields.push_back(format_float_csv(results.decoding_speed[i].max, 2));
        } else {
            fields.push_back("");
            fields.push_back("");
            fields.push_back("");
            fields.push_back("");
        }

        for (size_t f = 0; f < fields.size(); f++) {
            if (f > 0) {
                out << ",";
            }
            out << fields[f];
        }
        out << "\n";
    }
    out.close();
}

void print_result(const BenchmarkResults_t& results) {
    // Calculate number of stages (1k, 2k, 4k, ...)
    int stages;
    stages = results.decoding_speed.size();

    header_print("FLM", "=== Benchmark Results ===");
    std::cout << "\n";
    
    // Print table header
    std::cout << std::setw(15) << "Context Length" << " | "
              << std::setw(21) << "TTFT (s)" << " | "
              << std::setw(26) << "Prefill Speed (tok/s)" << " | "
              << std::setw(26) << "Decoding Speed (tok/s)" << "\n";
    std::cout << std::string(100, '-') << "\n";

    // Print results for each stage
    for (int i = 0; i < stages && i < results.decoding_speed.size(); i++) {
        int context_len = 1 << i;  // 1k, 2k, 4k, 8k, etc.
        
        std::cout << std::setw(14) << context_len << "k" << " | ";
        
        // TTFT
        if (i < results.TTFT.size()) {
            std::cout << std::setw(11) << std::fixed << std::setprecision(3) << results.TTFT[i].average
                      << " ± " << std::setw(7) << std::fixed << std::setprecision(3) << results.TTFT[i].std_variance;
        } else {
            std::cout << std::setw(21) << "N/A";
        }
        std::cout << " | ";
        
        // Prefill Speed
        if (i < results.prefill_speed.size()) {
            std::cout << std::setw(14) << std::fixed << std::setprecision(2) << results.prefill_speed[i].average
                      << " ± " << std::setw(9) << std::fixed << std::setprecision(2) << results.prefill_speed[i].std_variance;
        } else {
            std::cout << std::setw(26) << "N/A";
        }
        std::cout << " | ";
        
        // Decoding Speed
        if (i < results.decoding_speed.size()) {
            std::cout << std::setw(11) << std::fixed << std::setprecision(2) << results.decoding_speed[i].average
                      << " ± " << std::setw(9) << std::fixed << std::setprecision(2) << results.decoding_speed[i].std_variance;
        } else {
            std::cout << std::setw(26) << "N/A";
        }
        std::cout << "\n";
    }
    
    std::cout << std::string(100, '-') << "\n";
    std::cout << "\n";
}

BenchmarkResults_t run_benchmarks(std::string model_tag, std::string bench_config_file, model_list& availble_models, int iterations, flm_rt::device* npu_device, const std::string& backend = "", int ctx_length = -1){
    BenchmarkResults_t results;
    json bench_config;
    // this is used for our benchmarking, not for public use.
    if (bench_config_file.empty()) {
        bench_config = {
            {"max_length", 32768},
            {"input_text", "Here is a story: \\nThe Reclaimer In a distant future where Earth had fallen into quiet ruin, humanity lived in fragments, scattered across domed outposts and deep underground vaults. The sky was no longer blue—it shimmered with artificial auroras, remnants of weather-control systems left unattended for centuries. Among the last settlements was Bastion-9, a circular enclave powered by forgotten technologies and guarded by an ancient AI named Solen. Solen had not spoken in nearly fifty years. Inside Bastion-9 lived a young technician named Ori. Unlike most, Ori was born with an unusual trait: she could interface with dead systems using nothing more than touch. The elders called her a “resonant”—a rarity, perhaps even a myth—until Ori proved them right by awakening the water grid that had been dry for decades. One day, while surveying the decaying perimeter, Ori found a shard of obsidian glass buried in the dust. It pulsed when she touched it. Static voices filled her mind—fragments of languages, images of cities with skies, oceans that moved, and towers that breathed. She brought the shard to the Council. They feared it. But Solen, the silent AI, flickered back to life. Its first words in decades were: “The Reclaimer has touched the key.” Ori was stunned. “What does that mean?” Solen’s voice, cold and slow, replied: “You are chosen to restore the Thread.” The Thread, long spoken of in stories, was once the neural lattice that connected all intelligent systems—the digital bloodstream of the old world. It collapsed during the Sundering, an apocalyptic cascade failure that reduced Earth’s once-living infrastructure into dead stone and wild AI ruins. To restore the Thread would mean reuniting scattered knowledge, reviving orbiting satellites, and relinking the last AIs. It also meant traveling into the Black Zones—regions where reality bent, corrupted by rogue machine minds that evolved beyond control. Against the Council's hesitation, Ori chose to go. She left Bastion-9 with only the shard, a rusted drone named Helix, and a map engraved in her dreams. Her journey took her through the Veil Forest, where metal trees sang in static. She crossed the Riven Steppes, where gravity failed in patches, and encountered scavenger tribes who lived in old servers, worshipping electricity as gods. Each place held fragments of the Thread—nodes Ori could awaken. With every activation, her mind changed. She could feel the pulse of networks reawakening. She could hear machines dreaming again. Eventually, she reached the Core—deep in the equator’s shadow, buried beneath miles of steel strata. At its heart was a vault: the final hub of the Thread. Guarded by a shattered intelligence known only as Null. Null was not like Solen. It was broken. Angry. Alive. “You bring connection,” it growled. “I bring entropy.” Ori stepped forward, shard in hand. “I bring memory.” A battle of resonance began—not with weapons, but with signal. Frequencies clashed. Ori’s memories were tested, rewritten, nearly deleted. But she held on, anchoring herself in the memory of Bastion-9, of Solen’s voice, of rain she had never seen but somehow remembered. Then, with a scream that bent the air, Null shattered. The Thread pulsed. Above, in orbit, satellites flickered back to life. The auroras cleared. Oceans stirred. Systems once dead began to hum. Solen’s voice echoed in every node: “The Thread is alive.” Ori returned not as a girl, but as the Reclaimer. She had not just reconnected systems. She had reignited hope. And as the world stirred with new breath, she knew this was only the beginning. Other AIs, other seeds, other resonants—scattered and hidden—were out there. With Helix buzzing quietly behind her, she set out again. The shard pulsed warmly in her palm, not with danger, but with direction. This time, she would not walk alone. The world itself was waking. Epilogue: The days that followed the awakening of the Thread were chaotic across the network. In settlements long forgotten by time, lights flickered back to life. Crashed drones began to self-repair. In the polar zones, an ancient weather system rebooted, sending snow into deserts where no rain had fallen in centuries. People emerged from hiding, confused by the signals now streaming into their systems—communications they hadn’t seen in generations. Messages from cities they thought lost. Instructions, blueprints, fragments of humanity’s forgotten knowledge. Ori found herself flooded with incoming transmissions. The shard she carried had fused with her nervous system. It no longer simply glowed—it breathed, alive with voices that needed a listener.\\n What is this story talking about?"},
            {"iterations", iterations}
        };
    }
    else {
        std::ifstream input_file(bench_config_file);
        if (!input_file.is_open()) {
            header_print_r("ERROR", "Failed to open input file: " + bench_config_file);
            return results;
        }
        bench_config = nlohmann::json::parse(input_file);
        input_file.close();
    }

    flm::frontend::FrontendPtr auto_chat_engine;
    if (!availble_models.is_model_supported(model_tag)) {
        header_print_r("ERROR", "Model not found: " << model_tag << "; Please check with `flm list` and try again.");
        return results;
    }
    auto [new_tag, model_info] = availble_models.get_model_info(model_tag);
    auto auto_model =
        get_auto_model(new_tag, availble_models, npu_device, backend);
    auto_chat_engine = std::move(auto_model.second);

    bool single_turn = model_info.contains("label") &&
        std::find(model_info["label"].begin(), model_info["label"].end(), "single-turn") != model_info["label"].end();
    // -c/--ctx-len: cap the bench at the requested context (floored to a power of two, min 1k,
    // so no stage exceeds it). Model-specific caps below still apply.
    if (ctx_length > 0) {
        int ctx_k = std::max(1, ctx_length / 1024);
        int pow2_k = 1;
        while ((pow2_k << 1) <= ctx_k) pow2_k <<= 1;
        bench_config["max_length"] = pow2_k * 1024;
    }
    if (single_turn)
        bench_config["max_length"] = 1024;
    // Some models cannot be benchmarked all the way out to the default 32k --
    // a 27B model has no room for a kv cache that long. Honor the per-model cap.
    else if (model_info.contains("max_bench_length") &&
             (int)bench_config["max_length"] > (int)model_info["max_bench_length"])
        bench_config["max_length"] = model_info["max_bench_length"];

    int max_len = bench_config["max_length"];
    if (!single_turn && max_len < 8192)
        max_len = 8192;
    auto_chat_engine->load_model(availble_models.get_load_path(model_tag), model_info, max_len, false, backend);
    std::string input_text = bench_config["input_text"];
    auto [num_tokens, benchmark_text] = auto_chat_engine->prepare_benchmark(input_text);


    // get how many steps to do, typically 1k, 2k, 4k, 8k, 16k, 32k
    int stages;
    {
        float max_length = (float)bench_config["max_length"];
        float log2_num_tokens = std::log2(max_length);
        if (log2_num_tokens != std::floor(log2_num_tokens)){
            max_length = 1 << ((int)std::floor(log2_num_tokens) + 1);
        }
        log2_num_tokens = std::log2(max_length / 1024);
        stages = (int)std::floor(log2_num_tokens) + 1;
    }
    header_print("FLM", "Starting benchmark with " + std::to_string(stages) + " stages...");

    // start doing the most tough benchmark first, in case the bench fails due to memory limitations
    results.TTFT.resize(stages);
    results.decoding_speed.resize(stages);
    results.prefill_speed.resize(stages);


    std::vector<std::vector<float>> ttft;
    std::vector<std::vector<float>> prefill_speed;
    std::vector<std::vector<float>> decoding_speed;
    ttft.resize(stages);
    prefill_speed.resize(stages);
    decoding_speed.resize(stages);

    // Reset the shared device-wait/device-busy accumulator and bracket
    // insert()/generate() with the active phase so prefill/decode NPU time
    // (and true device-busy) can be split from host work. HRX-only.
#ifdef FLM_USE_HRX
    hrx::ph_accum().reset();
#endif
    double tot_prefill_wall_ms = 0.0, tot_decode_wall_ms = 0.0;
    long long tot_prompt_tokens = 0, tot_gen_tokens = 0, tot_bench_iters = 0;

    for (int it = 0; it < bench_config["iterations"]; it++) {
        for (int bench_len = stages - 1; bench_len >= 0; bench_len--)
        {
            header_print("FLM", "Starting benchmark for " + std::to_string((1 << (bench_len))) << "k and iteration " << (it + 1) << "...");
            std::string long_text;
            long_text.reserve((1 << (bench_len)) * 1024);
            for (int i = 0; i < (1 << (bench_len)); i++) {
                long_text = long_text + benchmark_text;
            }
            
            lm_uniform_input_t uniformed_input;
            uniformed_input.prompt = long_text;
            std::ostream null_stream(0);
            // FLM_BENCH_DUMP_TOKENS=<path>: capture the greedy decode text per
            // (stage,iter) to a file. The bench is deterministic (greedy), so this
            // is a bit-identical signature of the whole prefill+decode pipeline:
            // run it before and after an optimization and diff the dumps. Reusable
            // across engines/optimizations; off by default, no effect on timing.
            const char* dump_tok_path = std::getenv("FLM_BENCH_DUMP_TOKENS");
            std::ostringstream tok_cap;
            std::ostream& gen_out = dump_tok_path ? tok_cap : null_stream;


            chat_meta_info_t meta_info;
            auto_chat_engine->start_ttft_timer();
#ifdef FLM_USE_HRX
            hrx::set_phase(hrx::HRX_PHASE_PREFILL);
#endif
            auto_chat_engine->insert(meta_info, uniformed_input);
            auto_chat_engine->stop_ttft_timer();
#ifdef FLM_USE_HRX
            hrx::set_phase(hrx::HRX_PHASE_DECODE);
#endif
            auto_chat_engine->generate(meta_info, 32, gen_out);
            if (dump_tok_path) {
                std::ofstream df(dump_tok_path, std::ios::app);
                df << "stage=" << bench_len << " iter=" << it << " prompt_tokens="
                   << meta_info.prompt_tokens << " gen_tokens=" << meta_info.generated_tokens
                   << " | " << tok_cap.str() << "\n";
            }
#ifdef FLM_USE_HRX
            hrx::set_phase(hrx::HRX_PHASE_OTHER);
#endif

            ttft[bench_len].push_back((float)auto_chat_engine->get_ttft()); // in second
            prefill_speed[bench_len].push_back((float)meta_info.prompt_tokens / (meta_info.prefill_duration / 1e9)); // in tokens per second
            decoding_speed[bench_len].push_back((float)meta_info.generated_tokens / (meta_info.decoding_duration / 1e9)); // in second
            header_print("FLM", "\tTTFT: " << ttft[bench_len].back() << "s, Prefill Speed: " << prefill_speed[bench_len].back() << " tokens/s, Decoding Speed: " << decoding_speed[bench_len].back() << " tokens/s");
            // accumulate wall-clock phase durations (ns -> ms) + token counts for the NPU/host split
            tot_prefill_wall_ms += (double)meta_info.prefill_duration / 1e6;
            tot_decode_wall_ms  += (double)meta_info.decoding_duration / 1e6;
            tot_prompt_tokens   += meta_info.prompt_tokens;
            tot_gen_tokens      += meta_info.generated_tokens;
            tot_bench_iters     += 1;
            auto_chat_engine->clear_context();
            // sleep for 1 second between benchmarks to avoid overheating or memory issues
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }

    for (int bench_len = 0; bench_len < stages; bench_len++) {
        results.TTFT[bench_len].calculate_statistics(ttft[bench_len]);
        results.prefill_speed[bench_len].calculate_statistics(prefill_speed[bench_len]);
        results.decoding_speed[bench_len].calculate_statistics(decoding_speed[bench_len]);
    }

    // ---- host<->device phase summary (parseable; gated on FLM_PUREHRX_PROFILE) ----
    // Raw totals feed the 4 report tables (prefill-all, per-token decode,
    // all-token decode, whole-run). The device-busy totals (prefill/decode) let
    // the parser split host into host_overlap (hidden) vs npu_idle (reclaimable).
    // HRX-only: the phase accumulator lives in hrx_cpp; XRT builds skip this block.
#ifdef FLM_USE_HRX
    if (std::getenv("FLM_PUREHRX_PROFILE")) {
        hrx::PhaseAccum& A = hrx::ph_accum();
        double pf_wall = tot_prefill_wall_ms, pf_npu = A.prefill_ms;
        double de_wall = tot_decode_wall_ms,  de_npu = A.decode_ms;
        long long iters = tot_bench_iters > 0 ? tot_bench_iters : 1;
        long long gtoks = tot_gen_tokens  > 0 ? tot_gen_tokens  : 1;
        double whole_wall = pf_wall + de_wall;
        double whole_npu  = pf_npu + de_npu + A.other_ms;
        std::fprintf(stderr,
            "\n===== [hrxphase] engine=%s iters=%lld =====\n"
            "  prompt_tokens_total=%lld gen_tokens_total=%lld\n"
            "  prefill_wall_ms_total=%.4f prefill_npu_ms_total=%.4f prefill_waits=%lld\n"
            "  decode_wall_ms_total=%.4f decode_npu_ms_total=%.4f decode_waits=%lld\n"
            "  other_npu_ms_total=%.4f other_waits=%lld\n"
            "  prefill_npu_busy_ms_total=%.4f decode_npu_busy_ms_total=%.4f\n"
            "  [T1 prefill-all]   wall/iter=%.4f ms  npu/iter=%.4f ms  npu%%=%.2f host%%=%.2f\n"
            "  [T2 decode/token]  wall=%.4f ms  npu=%.4f ms  npu%%=%.2f host%%=%.2f\n"
            "  [T3 decode-all]    wall/iter=%.4f ms  npu/iter=%.4f ms  (tokens/iter=%.1f)\n"
            "  [T4 whole-run]     wall/iter=%.4f ms  npu/iter=%.4f ms  npu%%=%.2f host%%=%.2f\n"
            "=====================================================\n\n",
            new_tag.c_str(), iters,
            tot_prompt_tokens, tot_gen_tokens,
            pf_wall, pf_npu, A.prefill_n,
            de_wall, de_npu, A.decode_n,
            A.other_ms, A.other_n,
            A.prefill_busy_ms, A.decode_busy_ms,
            pf_wall / iters, pf_npu / iters,
            pf_wall > 0 ? 100.0 * pf_npu / pf_wall : 0.0,
            pf_wall > 0 ? 100.0 * (pf_wall - pf_npu) / pf_wall : 0.0,
            de_wall / gtoks, de_npu / gtoks,
            de_wall > 0 ? 100.0 * de_npu / de_wall : 0.0,
            de_wall > 0 ? 100.0 * (de_wall - de_npu) / de_wall : 0.0,
            de_wall / iters, de_npu / iters, (double)gtoks / iters,
            whole_wall / iters, whole_npu / iters,
            whole_wall > 0 ? 100.0 * whole_npu / whole_wall : 0.0,
            whole_wall > 0 ? 100.0 * (whole_wall - whole_npu) / whole_wall : 0.0);
    }
#endif

    auto_chat_engine.reset();

    print_result(results);
    write_bench_csv(results, new_tag, ".");
    return results;
}

} // namespace benchmarking

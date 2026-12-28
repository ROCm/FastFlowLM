/// \file vm_args.hpp
/// \brief vm_args class
/// \author FastFlowLM Team
/// \date 2025-06-24
/// \version 0.9.24
/// \note This class is used to parse the command line arguments.
#pragma once

#include <boost/program_options.hpp>
#include <iostream>
#include <string>
#include <string_view>
#include <algorithm>
#include <vector>
#include "program_args.hpp"
#include "build_features.hpp"
#include "route/auto_route.hpp"

namespace arg_utils {

namespace po = boost::program_options;

inline void print_help(po::options_description& general) {
    std::cout << "Usage: flm <command> [options] [model_tag]" << std::endl;
    std::cout << std::endl;
    std::cout << "Commands:" << std::endl;
    std::cout << "  run <model_tag>     - Run the model interactively" << std::endl;
    std::cout << "  tts <model_tag> \"<text>\" - Speak a text into a WAV file (a text-to-speech model)" << std::endl;
    std::cout << "  serve <model_tag>   - Start the  server" << std::endl;
    std::cout << "  serve <npu_model_tag> <gpu_model_tag> - Start the server with both models loaded" << std::endl;
    std::cout << "  pull <model_tag>    - Download model files if not present" << std::endl;
    std::cout << "  remove <model_tag>  - Remove a model" << std::endl;
#if defined(FLM_ENABLE_OGA_HIPEP)
    std::cout << "  uninstall hipep     - Remove the hip-ep runtime flm installed for oga-hipep models" << std::endl;
#endif
    std::cout << "  check <model_tag>   - Check a model" << std::endl;
    std::cout << "  list                - List all available models" << std::endl;
    std::cout << "  version             - Show version information" << std::endl;
    std::cout << "  help                - Show this help message" << std::endl;
    std::cout << "  port                - Show the default server port" << std::endl;
    std::cout << "  validate            - Validate the NPU stack" << std::endl;
    std::cout << std::endl;
    std::cout << general << std::endl;
    std::cout << "Examples:" << std::endl;
    std::cout << "\tflm run llama3.2:1b" << std::endl;
    std::cout << "\tflm run llama3.2:1b --asr whisper-v3:turbo" << std::endl;
    std::cout << "\tflm run llama3.2:1b --asr whisper:medium --timestamps" << std::endl;
    std::cout << "\tflm run llama3.2:1b --modelscope 1" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --pmode balanced" << std::endl;
    std::cout << "\tflm serve qwen3.5:4b qwen3.5-oga-hipep:9b" << std::endl;
    std::cout << "\tflm pull llama3.2:1b --force" << std::endl;
    std::cout << "\tflm pull llama3.2:1b --modelscope 1" << std::endl;
    std::cout << "\tflm check llama3.2:1b" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --ctx-len 8192" << std::endl;
    std::cout << "\tflm run phi4-mini-it:4b --backend flm_npu" << std::endl;
    std::cout << "\tflm serve qwen3.6-moe-core:35b-a3b --kv-cache-bits 8" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --prefill-chunk-len 8192" << std::endl;
    std::cout << "\tflm serve qwen3.5:2b --prefix-slots 16 --prefix-cache-mb 4096" << std::endl;
    std::cout << "\tflm serve qwen3.5:2b --prefix-min-gain 256" << std::endl;
    std::cout << "\tflm serve qwen3.5:9b --prefix-min-boundary 256" << std::endl;
    std::cout << "\tflm serve qwen3.5:9b --kv-spill-dir /tmp/flm-kv --kv-spill-max-gb 8" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --socket 10" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --q-len 10" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --port 8000" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --cors 0" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --cors-origins \"http://nas:3000\"" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --asr whisper-v3:turbo" << std::endl;
    std::cout << "\tflm serve --model-dir C:\\models\\Qwen3.8-27B --family qwen3.5 --ctx-len 32768" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --embed embed-gemma:300m" << std::endl;
    std::cout << "\tflm serve --model-dir C:\\models\\Qwen3-VL-4B-NPU2 --family qwen3vl" << std::endl;
    std::cout << "\tflm serve -a whisper-v3:turbo" << std::endl;
    std::cout << "\tflm serve -a whisper:medium" << std::endl;
    std::cout << "\tflm serve -e embed-gemma:300m" << std::endl;
    std::cout << "\tflm tts qwen3-tts:1.7b-customvoice \"Hello there.\" --voice ryan -o hello.wav" << std::endl;
    std::cout << "\tflm serve qwen3-tts:1.7b-customvoice" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --tts qwen3-tts:1.7b-customvoice" << std::endl;
    std::cout << "\tflm serve llama3.2:1b --modelscope 1" << std::endl;
    std::cout << "\tflm serve qwen3vl-it:4b --img-pre-resize 1" << std::endl;
    std::cout << "\tflm bench llama3.2:1b --modelscope 1" << std::endl;
    std::cout << "\tflm list" << std::endl;
    std::cout << "\tflm list --quiet" << std::endl;
    std::cout << "\tflm list --filter installed" << std::endl;
    std::cout << "\tflm list --check-updates" << std::endl;
    std::cout << "\tflm list --check-updates qwen3.5-oga-hipep:9b" << std::endl;
    std::cout << "\tflm pull qwen3.5-oga-hipep:9b --update" << std::endl;
    std::cout << std::endl;
}


/// \brief parse the options using Boost Program Options with positional arguments
/// \param argc the number of arguments
/// \param argv the arguments
/// \param parsed_args reference to store parsed arguments
/// \return true if parsing was successful, false otherwise
bool parse_options(int argc, char *argv[], program_args_t& parsed_args) {
    std::string asr_arg, embed_arg;
    std::string think_arg, tools_arg; // --think / --tools raw values, parsed below
    try {
        // Define the command line options
        po::options_description general("Allowed options");
        general.add_options()
            ("help,h", "Show help message")
            ("version,v", "Show version information")
            ("pmode", po::value<std::string>(&parsed_args.power_mode)->default_value("performance"),
             "Set power mode: powersaver, balanced, performance, turbo")
            ("asr,a", po::value<std::string>(&asr_arg)->default_value("0"),
             "ASR model to load: a model tag (e.g. whisper-v3:turbo, whisper:medium), 1 = the default ASR model (whisper-v3:turbo), 0 = none")
            ("timestamps", po::bool_switch(&parsed_args.timestamps),
             "Run with a Whisper --asr model: print the transcript of an /input audio file as timed segments, "
             "\"[00:00.000 --> 00:03.420]  text\"; the chat model still gets the plain text")
            ("tts", po::value<std::string>(&parsed_args.tts_tag)->default_value(""),
             "Serve a text-to-speech model next to the chat model, e.g. qwen3-tts:1.7b-customvoice (POST /v1/audio/speech)")
            ("voice", po::value<std::string>(&parsed_args.tts_voice)->default_value(""),
             "For tts: the voice (CustomVoice: vivian, serena, uncle_fu, dylan, eric, ryan, aiden, ono_anna, sohee; default vivian)")
            ("instructions", po::value<std::string>(&parsed_args.tts_instructions)->default_value(""),
             "For tts: how to speak, e.g. \"Speak slowly and calmly\" (CustomVoice)")
            ("language", po::value<std::string>(&parsed_args.tts_language)->default_value("auto"),
             "For tts: auto, or the language of the text (english, chinese, german, ...)")
            ("seed", po::value<unsigned long long>(&parsed_args.tts_seed)->default_value(0),
             "For tts: the sampling seed (the same seed gives the same audio on the same build)")
            ("ref-audio", po::value<std::string>(&parsed_args.tts_ref_audio)->default_value(""),
             "For tts with qwen3-tts:1.7b-base: the voice to clone, a WAV, FLAC or MP3 clip of 0.5 to 30 s")
            ("ref-text", po::value<std::string>(&parsed_args.tts_ref_text)->default_value(""),
             "For tts with --ref-audio: what the clip says (closest copy of the voice); without it only the voice timbre is used")
            ("x-vector-only", po::bool_switch(&parsed_args.tts_x_vector_only),
             "For tts with --ref-audio: use only the voice timbre, even with --ref-text")
            ("output,o", po::value<std::string>(&parsed_args.tts_output)->default_value("speech.wav"),
             "For tts: the WAV file to write (24 kHz, 16-bit, mono)")
            ("embed,e", po::value<std::string>(&embed_arg)->default_value("0"),
            "Embedding model to load: a model tag (e.g. embed-gemma:300m), 1 = the default embedding model, 0 = none")
            ("decision,d", po::value<std::string>(&parsed_args.decision)->default_value(""),
             "Serve a decision model next to the chat model, d3:edge, d3:lite, d3:nano, d3:mini, d3:flash, d3:turbo or d3:ultra (POST /v1/systemone)")
            ("auto-model", po::bool_switch(&parsed_args.auto_model),
             "Serve (experimental): enable automatic model selection for model \"auto\" and POST /v1/route")
            ("auto-models", po::value<std::string>(&parsed_args.auto_models)->default_value(""),
             "Serve with --auto-model: comma-separated catalog chat model tags allowed for automatic routing")
            ("host", po::value<std::string>(&parsed_args.host)->default_value("127.0.0.1"), 
             "Set the server address (for serve command)")
            ("port,p", po::value<int>(&parsed_args.port)->default_value(-1), 
             "Set the server port number (for serve command)")
            ("dry-run", po::bool_switch(&parsed_args.dry_run),
             "Preview pull offline; bytes exclude retries, protocol overhead and peak disk usage")
            ("force", po::bool_switch(&parsed_args.force_redownload),
             "Force re-download even if model exists (for pull command)")
            ("update", po::bool_switch(&parsed_args.update),
             "For pull, -oga-hipep models: move to the newest files of the model's Hugging Face repo that this "
             "FastFlowLM's hip-ep can run. Only the files that differ are downloaded (all of them with --force)")
            ("check-updates", po::bool_switch(&parsed_args.check_updates),
             "For list: compare each installed -oga-hipep model with its Hugging Face repo "
             "(a model tag after list checks only that model). Downloads nothing")
            ("modelscope", po::value<bool>(&parsed_args.modelscope)->default_value(false)->implicit_value(true),
             "Download models hosted on ModelScope")
            ("filter", po::value<std::string>(&parsed_args.list_filter)->default_value("all"),
             "Show models: all | installed | not-installed")
            ("quiet", po::bool_switch(&parsed_args.sub_process_mode),
             "Quiet mode, for sub-process usages")
            ("json,j", po::bool_switch(&parsed_args.json_output),
             "Output in JSON format (for list, validate, version commands)")
            ("ctx-len,c", po::value<int>(&parsed_args.ctx_length)->default_value(-1),
             "Set context length")
            ("backend", po::value<std::string>(&parsed_args.backend)->default_value(""),
             "Execution backend to run the model on (default: the model's own). Overrides FLM_BACKEND")
            ("kv-cache-bits", po::value<int>(&parsed_args.kv_cache_bits)->default_value(0),
             "Core backend KV cache: 8 (8-bit, AIE4 with NPU direct) or 16 (BF16); 0: FLM_KV_CACHE_BITS, else 16")
            ("model-extension",
             po::value<std::vector<std::string>>(
                 &parsed_args.model_extensions)->composing(),
             "Load a model-extension manifest (repeatable)")
            ("model-dir", po::value<std::string>(&parsed_args.model_dir)->default_value(""),
             "Run the model package in this folder instead of a catalog model; needs --family and no model tag "
             "(for run and serve). The folder is read in place: nothing is downloaded, verified or deleted")
            ("family", po::value<std::string>(&parsed_args.family)->default_value(""),
             "With --model-dir: the model family that runs the package, e.g. qwen3.5")
            ("think", po::value<std::string>(&think_arg)->default_value(""),
             "With --model-dir: on or off (also true/false, 1/0) for the model's thinking flag; default reads the chat template")
            ("tools", po::value<std::string>(&tools_arg)->default_value(""),
             "With --model-dir: on or off (also true/false, 1/0) for the model's tools flag; default reads the chat template")
            ("prefill-chunk-len,pcl", po::value<int>(&parsed_args.prefill_chunk_len)->default_value(-1),
             "Set prefill chunk length")
            ("xclbin-folder", po::value<std::string>(&parsed_args.xclbin_folder)->default_value(""),
             "With an NPU --model-dir: the folder under xclbins (a shipped model's name, e.g. Qwen3-VL-4B-Instruct-NPU2) "
             "whose kernels the package runs on; needed when the folder is not named like that model")
            ("prefix-cache-mb", po::value<int>(&parsed_args.prefix_cache_mb)->default_value(-1),
             "Host memory in MiB for saved prompt snapshots (prefix cache), -1: default 4096 (Qwen3.5 and Qwen3.6-MoE). "
             "-oga-hipep models: memory for the conversations kept beyond the first, -1: default 4096")
            ("prefix-slots", po::value<int>(&parsed_args.prefix_slots)->default_value(-1),
             "How many prompt snapshots to keep (prefix cache), -1: default 8, at most 32, 0: off (Qwen3.5 and Qwen3.6-MoE). "
             "-oga-hipep models: how many conversations to keep on the GPU, -1: default 4, at most 32, 0: one")
            ("max-raw-frames", po::value<int>(&parsed_args.max_raw_frames)->default_value(128),
             "Most raw RGB8 frames (image_raw, MiniCPM-V only) one request may carry (for serve command)")
            ("allow-raw-path", po::value<std::string>(&parsed_args.raw_path_dir)->default_value(""),
             "Directory raw RGB8 frame files may be read from (image_raw 'path'); empty: file input is off (for serve command)")
            ("max-raw-mb", po::value<int>(&parsed_args.max_raw_mb)->default_value(128),
             "Most MiB of raw RGB8 pixels one request may carry (for serve command)")
            ("prefix-min-gain", po::value<int>(&parsed_args.prefix_min_gain)->default_value(-1),
             "Prefix cache: a new end-of-prompt snapshot is only saved if it adds at least this many tokens over a saved one that already covers the prompt, "
             "-1: default 128, 0: save every one. Larger = fewer saves and evictions but up to N more tokens re-read on a resume; smaller = the opposite")
            ("prefix-min-boundary", po::value<int>(&parsed_args.prefix_min_boundary)->default_value(-1),
             "Prefix cache: the system prompt + tools (and the history before the last user turn) get a snapshot of their own, shared by every request "
             "that starts with them, only when at least this many tokens long; -1: default 512, 0: any length. Requests that share a long text should "
             "carry it in the system message: text shared at the start of a single user message is read again by every request")
            ("kv-spill-dir", po::value<std::string>(&parsed_args.kv_spill_dir)->default_value(""),
             "Serve: when a model is unloaded for another one, write its saved prompt snapshots (prefix cache) to this folder and read them back "
             "when it is loaded again, so a long system prompt + tools is not read again; empty: off. Kept only while the server runs")
            ("kv-spill-max-gb", po::value<double>(&parsed_args.kv_spill_max_gb)->default_value(8),
             "Serve: most GB the snapshots in --kv-spill-dir may take on disk; the least recently unloaded model's go first")
            ("hot-context-protect-tokens", po::value<int>(&parsed_args.hot_context_protect_tokens)->default_value(32768),
             "Serve: protect a resident model with at least N cached tokens from eviction when KV spill recovery is unavailable (0 disables). Requests for model \"auto\" use 8192, with or without recovery, unless this is set")
            ("hot-context-idle-ttl", po::value<int>(&parsed_args.hot_context_idle_ttl)->default_value(3600),
             "Serve: seconds of inactivity after which hot-context eviction protection expires (0 expires immediately). Requests for model \"auto\" use 900 unless this is set")
            ("img-pre-resize,r", po::value<int>(&parsed_args.img_pre_resize)->default_value(2),
             "Pre-resize the image, 0: original size, 1: height = 480, 2: height = 720, 3: height = 1080, 4: height = 1440, 5: height = 2160, 6: height = 2880, 7: height = 3240, 8: height = 4320")
            ("socket,s", po::value<size_t>(&parsed_args.max_socket_connections)->default_value(10),
            "Set the maximum number of socket connections allowed (for serve command)")
            ("max-loaded-models", po::value<int>(&parsed_args.max_loaded_models)->default_value(1),
             "Serve: keep one chat model (1), or one per NPU/GPU when memory permits (2); two model tags imply 2")
            ("allow-request-half-close", po::bool_switch(&parsed_args.allow_request_half_close),
             "Serve: let a client finish reading a reply after closing its sending half (default: cancel on EOF)")
            ("idle-timeout", po::value<int>(&parsed_args.idle_timeout)->default_value(5),
             "Seconds to receive a complete request header (serve)")
            ("read-timeout", po::value<int>(&parsed_args.read_timeout)->default_value(30),
             "Seconds without progress while reading a request body (serve)")
            ("write-timeout", po::value<int>(&parsed_args.write_timeout)->default_value(30),
             "Seconds to complete one response write (serve)")
            ("max-requests-per-connection", po::value<int>(&parsed_args.max_requests_per_connection)->default_value(100),
             "Requests one HTTP/1.1 connection may carry before the server closes it; 1: close after every reply (serve)")
            ("q-len,q", po::value<size_t>(&parsed_args.max_npu_queue)->default_value(10),
            "Set number of max npu queue length (for serve command)")
            ("cors", po::value<bool>(&parsed_args.cors)->default_value(1),
             "Enable or disable Cross-Origin Resource Sharing (CORS) headers (for serve command). "
             "0: no Access-Control-* header on any response")
            ("cors-origins", po::value<std::string>(&parsed_args.cors_origins)->default_value(""),
             "Web page origins allowed to call the server besides this machine's own "
             "(http(s)://localhost, 127.0.0.1, [::1] on any port), comma-separated, e.g. "
             "\"http://nas:3000,https://webui.example.com\"; \"*\" allows every origin (for serve command). "
             "Requests from other origins get 403. The host names listed here are also accepted as "
             "Host on a loopback bind (reverse proxies); \"*\" turns that check off too")
            ("preemption", po::value<bool>(&parsed_args.preemption)->default_value(false),
             "Enable preemption")
            ("prompt,i", po::value<std::string>(&parsed_args.input_file_name)->default_value(""),
             "Direct file input")
            ("bench-iterations", po::value<int>(&parsed_args.iterations)->default_value(2),
             "Iterations for bench");

        // Define positional arguments
        po::positional_options_description pos_desc;
        pos_desc.add("command", 1);
        pos_desc.add("model_tag", 1);
        pos_desc.add("argument", 1);

        // Define hidden options for positional arguments
        po::options_description hidden("Hidden options");
        hidden.add_options()
            ("command", po::value<std::string>(&parsed_args.command), "Command to execute")
            ("model_tag", po::value<std::string>(&parsed_args.model_tag), "Model tag")
            ("argument", po::value<std::string>(), "Text to speak (tts), or a second model tag (serve)");

        // Combine all options
        po::options_description all_options;
        all_options.add(general).add(hidden);

        // Parse command line
        po::variables_map vm;
        po::store(po::command_line_parser(argc, argv)
                  .options(all_options)
                  .positional(pos_desc)
                  .run(), vm);
        po::notify(vm);
        parsed_args.socket_given = !vm["socket"].defaulted();

        // -a / -e take a model tag, or the legacy 0 / 1 (off / the default model)
        auto resolve_model_arg = [](const std::string& arg, bool& enabled, std::string& tag) {
            if (arg.empty() || arg == "0" || arg == "false") {
                enabled = false;
            } else {
                enabled = true;
                if (arg != "1" && arg != "true") {
                    tag = arg;
                }
            }
        };
        resolve_model_arg(asr_arg, parsed_args.asr, parsed_args.asr_tag);
        resolve_model_arg(embed_arg, parsed_args.embed, parsed_args.embed_tag);

        if (parsed_args.kv_cache_bits != 0 && parsed_args.kv_cache_bits != 8 &&
            parsed_args.kv_cache_bits != 16) {
            std::cerr << "Error: --kv-cache-bits is " << parsed_args.kv_cache_bits
                      << "; the KV cache bits are 8 or 16" << std::endl;
            return false;
        }

        // Help has highest priority
        if (vm.count("help")) {
            print_help(general);
            parsed_args.command = "help";
            return true;
        }

        if (!vm["max-loaded-models"].defaulted() &&
            (parsed_args.command != "serve" || vm.count("version") ||
             (parsed_args.max_loaded_models != 1 && parsed_args.max_loaded_models != 2))) {
            std::cerr << "Error: --max-loaded-models requires serve and a value of 1 or 2\n";
            return false;
        }

        if (parsed_args.allow_request_half_close && (parsed_args.command != "serve" || vm.count("version"))) {
            std::cerr << "Error: --allow-request-half-close is only supported with serve\n";
            return false;
        }
        if (!vm["hot-context-protect-tokens"].defaulted() &&
            (parsed_args.command != "serve" || vm.count("version"))) {
            std::cerr << "Error: --hot-context-protect-tokens is only supported with serve\n";
            return false;
        }
        if (parsed_args.hot_context_protect_tokens < 0) {
            std::cerr << "Error: --hot-context-protect-tokens must be >= 0\n";
            return false;
        }
        if (!vm["hot-context-idle-ttl"].defaulted() &&
            (parsed_args.command != "serve" || vm.count("version"))) {
            std::cerr << "Error: --hot-context-idle-ttl is only supported with serve\n";
            return false;
        }
        if (parsed_args.hot_context_idle_ttl < 0) {
            std::cerr << "Error: --hot-context-idle-ttl must be >= 0\n";
            return false;
        }
        // "auto" requests start from lower numbers; a value the operator sets holds for them too.
        if (!vm["hot-context-protect-tokens"].defaulted()) {
            parsed_args.auto_hot_context_protect_tokens = parsed_args.hot_context_protect_tokens;
        }
        if (!vm["hot-context-idle-ttl"].defaulted()) {
            parsed_args.auto_hot_context_idle_ttl = parsed_args.hot_context_idle_ttl;
        }

        // WP-75: 'flm serve auto' is shorthand for 'flm serve --auto-model' (normalized before
        // --auto-models and --model-dir validation so it behaves identically to --auto-model).
        const bool positional_auto =
            parsed_args.command == "serve" && !vm.count("version") && parsed_args.model_tag == "auto";
        if (positional_auto) {
            parsed_args.auto_model = true;
            parsed_args.model_tag = "model-faker";
        }

        if (parsed_args.auto_model && (parsed_args.command != "serve" || vm.count("version"))) {
            std::cerr << "Error: --auto-model is only supported with serve\n";
            return false;
        }
        if (!vm["auto-models"].defaulted()) {
            if (parsed_args.command != "serve" || vm.count("version") || !parsed_args.auto_model) {
                std::cerr << "Error: --auto-models requires serve with --auto-model\n";
                return false;
            }
            std::vector<std::string> parsed_list;
            std::string list_error;
            if (!flm::route::parse_auto_models_list(parsed_args.auto_models, parsed_list, list_error)) {
                std::cerr << "Error: " << list_error << "\n";
                return false;
            }
        }

        if (vm.count("argument")) {
            const auto& argument = vm["argument"].as<std::string>();
            if (parsed_args.command == "tts") {
                parsed_args.tts_text = argument;
            } else if (parsed_args.command == "serve") {
                for (const auto& tag : {parsed_args.model_tag, argument}) {
                    if (tag.empty() || tag == "auto" || tag == "model-faker") {
                        const bool is_auto_combo = positional_auto || argument == "auto";
                        const std::string shown = (tag == "model-faker" && positional_auto) ? "auto" : tag;
                        std::cerr << "Error: serve takes two model tags, one for the NPU and one for the GPU; '" << shown
                                  << "' is not one" << std::endl;
                        if (is_auto_combo) {
                            std::cerr << "Hint: 'flm serve auto' cannot be combined with a positional model tag; "
                                         "use 'flm serve --auto-model <tag>' instead." << std::endl;
                        }
                        return false;
                    }
                }
                if (vm["max-loaded-models"].defaulted()) parsed_args.max_loaded_models = 2;
                if (parsed_args.max_loaded_models != 2) {
                    std::cerr << "Error: serve with two model tags keeps both loaded; leave out --max-loaded-models 1" << std::endl;
                    return false;
                }
                parsed_args.second_model_tag = argument;
            } else {
                std::cerr << "Error: unexpected argument '" << argument << "' after the model tag" << std::endl;
                return false;
            }
        }
        if (!parsed_args.tts_tag.empty() && (parsed_args.command != "serve" || vm.count("version"))) {
            std::cerr << "Error: --tts is only supported with serve; use `flm tts <tag> \"<text>\"` to speak a text" << std::endl;
            return false;
        }
        for (const char* name : {"voice", "instructions", "language", "seed", "output", "ref-audio", "ref-text", "x-vector-only"}) {
            if (!vm[name].defaulted() && parsed_args.command != "tts") {
                std::cerr << "Error: --" << name << " is only supported with tts" << std::endl;
                return false;
            }
        }
        if (parsed_args.command == "tts" && (parsed_args.model_tag.empty() || parsed_args.model_tag == "model-faker" ||
                                             parsed_args.tts_text.empty())) {
            std::cerr << "Error: usage: flm tts <model_tag> \"<text>\" [--voice v] [--instructions s] [--language l] "
                         "[--ref-audio clip.wav [--ref-text \"...\"] [--x-vector-only]] [--seed n] [-o out.wav]" << std::endl;
            return false;
        }
        if (parsed_args.timestamps && (parsed_args.command != "run" || vm.count("version"))) {
            std::cerr << "Error: --timestamps is only supported with run" << std::endl;
            return false;
        }
        if (parsed_args.timestamps && !flm::kBuildHasAudio) {
            std::cerr << "Error: --timestamps: " << flm::kNoAudioMessage << std::endl;
            return false;
        }

        if (parsed_args.dry_run && (parsed_args.command != "pull" || vm.count("version"))) {
            std::cerr << "Error: --dry-run is only supported with pull" << std::endl;
            return false;
        }
        if (parsed_args.update && (parsed_args.command != "pull" || vm.count("version"))) {
            std::cerr << "Error: --update is only supported with pull" << std::endl;
            return false;
        }
        if (parsed_args.update && (parsed_args.dry_run || parsed_args.modelscope)) {
            std::cerr << "Error: --update asks Hugging Face, so it combines with neither --dry-run nor --modelscope; "
                         "`flm list --check-updates <model_tag>` shows what it would fetch" << std::endl;
            return false;
        }
        if (parsed_args.check_updates && (parsed_args.command != "list" || vm.count("version"))) {
            std::cerr << "Error: --check-updates is only supported with list" << std::endl;
            return false;
        }

        for (const auto& [name, unit] : std::initializer_list<std::pair<const char*, const char*>>{
                 {"idle-timeout", "seconds"}, {"read-timeout", "seconds"}, {"write-timeout", "seconds"},
                 {"max-requests-per-connection", "requests"}}) {
            if (vm[name].defaulted()) continue;
            if (parsed_args.command != "serve" || vm.count("version") || vm[name].as<int>() <= 0) {
                std::cerr << "Error: --" << name << " requires serve and a positive number of " << unit << "\n";
                return false;
            }
        }

        if (vm.count("version")) {
            parsed_args.command = "version";
            return true;
        }

        // Extract command
        if (vm.count("command")) {
            parsed_args.command = vm["command"].as<std::string>();
            
            // Handle help and version commands directly
            if (parsed_args.command == "help") {
                print_help(general);
                return true;
            }
            
            if (parsed_args.command == "version") {
                return true;
            }
            if (parsed_args.command == "port") {
                return true;
            }
            if (parsed_args.command == "list") {
                return true;
            }
            if (parsed_args.command == "bench") {
                return true;
            }
            if (parsed_args.command == "validate") {
                return true;
            }
        } else {
            std::cerr << "Error: Command is required" << std::endl;
            return false;
        }

        if (parsed_args.command != "serve")
        {
            if (!vm["socket"].defaulted())
            {
                std::cerr << "Error: Max socket connections is only required for serve command! " << std::endl;
                return false;
            }
            if (!vm["q-len"].defaulted())
            {
                std::cerr << "Error: Max npu queue length is only required for serve command! " << std::endl;
                return false;
            }
            if (!vm["port"].defaulted())
            {
                std::cerr << "Error: The port number option is only supported with the serve command! " << std::endl;
                return false;
            }
            if (!vm["cors"].defaulted())
            {
                std::cerr << "Error: The cors option is only supported with the serve command! " << std::endl;
                return false;
            }
            if (!vm["cors-origins"].defaulted())
            {
                std::cerr << "Error: The cors-origins option is only supported with the serve command! " << std::endl;
                return false;
            }
        }

        // Handle all options
        if (vm.count("model_tag") && !positional_auto) {
            parsed_args.model_tag = vm["model_tag"].as<std::string>();
        }

        // --model-dir names the model, so it replaces the tag instead of adding to it
        if (!parsed_args.model_dir.empty() || !parsed_args.family.empty()) {
            if (parsed_args.command != "serve" && parsed_args.command != "run") {
                std::cerr << "Error: --model-dir and --family are only supported with the run and serve commands!" << std::endl;
                return false;
            }
            if (parsed_args.model_dir.empty() || parsed_args.family.empty()) {
                std::cerr << "Error: --model-dir and --family go together: "
                             "flm " << parsed_args.command << " --model-dir <folder> --family <family>" << std::endl;
                return false;
            }
            if (vm.count("model_tag") && !positional_auto) {
                std::cerr << "Error: --model-dir replaces the model tag; give one or the other, not both" << std::endl;
                return false;
            }
        }

        // --think and --tools override what the chat template says, for a --model-dir folder only
        const auto parse_switch = [&](const char* name, const std::string& value, std::optional<bool>& out) {
            if (value.empty()) return true;
            if (parsed_args.model_dir.empty()) {
                std::cerr << "Error: --" << name << " is only supported with --model-dir" << std::endl;
                return false;
            }
            if (!parse_on_off(value, out)) {
                std::cerr << "Error: --" << name << " takes on or off (also true/false, 1/0), not '" << value << "'" << std::endl;
                return false;
            }
            return true;
        };
        if (!parse_switch("think", think_arg, parsed_args.think_override) ||
            !parse_switch("tools", tools_arg, parsed_args.tools_override)) {
            return false;
        }


        // if (vm.count("modelscope")) {
        //     parsed_args.modelscope = vm["modelscope"].as<bool>();
        // }

        if (!parsed_args.xclbin_folder.empty() && parsed_args.model_dir.empty()) {
            std::cerr << "Error: --xclbin-folder is for an NPU model folder: flm " << parsed_args.command
                      << " --model-dir <folder> --family <family> --xclbin-folder <name>" << std::endl;
            return false;
        }

        // Note: serve command allows empty model_tag (will use default)

        // Validate power mode for run/serve commands
        if ((parsed_args.command == "run" || parsed_args.command == "serve") && 
            !parsed_args.power_mode.empty()) {
            const std::vector<std::string> valid_modes = {"default", "powersaver", "balanced", "performance", "turbo"};
            if (std::find(valid_modes.begin(), valid_modes.end(), parsed_args.power_mode) == valid_modes.end()) {
                std::cerr << "Error: Invalid power mode '" << parsed_args.power_mode << "'" << std::endl;
                std::cerr << "Valid power modes: default, powersaver, balanced, performance, turbo" << std::endl;
                return false;
            }
            //if(parsed_args.model_tag == "")
        }

        // Validate command-specific requirements
        if (parsed_args.command == "run" || parsed_args.command == "pull" || parsed_args.command == "remove" || parsed_args.command == "check") {
            if (parsed_args.model_tag.empty() || (parsed_args.dry_run && !vm.count("model_tag"))) {
                std::cerr << "Error: Model tag is required for command '" << parsed_args.command << "'" << std::endl;
                return false;
            }
        }
        if (parsed_args.command == "uninstall" && parsed_args.model_tag != "hipep" &&
            parsed_args.model_tag != "hip-ep") {
            std::cerr << "Error: flm uninstall removes only the hip-ep runtime: run 'flm uninstall hipep'" << std::endl;
            return false;
        }

        return true;

    } catch (const po::too_many_positional_options_error &ex) {
        std::cerr << "Error parsing arguments: " << ex.what() << std::endl;
        bool has_serve = false;
        bool has_auto = false;
        for (int i = 1; i < argc; ++i) {
            if (!argv[i]) continue;
            const std::string_view arg(argv[i]);
            if (arg == "serve") has_serve = true;
            else if (arg == "auto") has_auto = true;
        }
        if (has_serve && has_auto) {
            std::cerr << "Hint: 'flm serve auto' cannot be combined with a positional model tag; "
                         "use 'flm serve --auto-model <tag>' instead." << std::endl;
        }
        return false;
    } catch (const std::exception &ex) {
        std::cerr << "Error parsing arguments: " << ex.what() << std::endl;
        return false;
    }
}


}

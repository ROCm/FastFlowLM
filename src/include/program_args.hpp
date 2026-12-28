/// \file options.hpp
/// \brief options file for the FastFlowLM project
/// \author FastFlowLM Team
/// \date 2026-02-24
/// \version 0.9.26
/// \note This file contains a struct for passing all user arguments from command line
/// \note This is to avoid keep add arguments to runner and serve
#pragma once

#include <algorithm>
#include <cctype>
#include <optional>
#include <string>
#include <vector>

struct program_args_t {
    // common commands
    std::string command = "version";
    std::string model_tag = "model-faker";
    std::string second_model_tag; // serve <model_tag> <second_model_tag>: keep both loaded, one on the NPU and one on the GPU
    std::string power_mode = "performance";
    bool preemption = false;
    bool asr = false;
    bool embed = false;
    std::string asr_tag = "whisper-v3:turbo";   // ASR model to load when asr is set (-a <tag>)
    std::string embed_tag = "embed-gemma:300m"; // embedding model to load when embed is set (-e <tag>)
    bool timestamps = false; // run: print an audio transcript as timed segments (--timestamps, Whisper -a models)
    std::string tts_tag; // serve: --tts <tag>, a text-to-speech model beside the chat model (POST /v1/audio/speech)
    std::string tts_text; // tts: the text to speak (the argument after the model tag)
    std::string tts_voice; // tts: --voice (CustomVoice; empty: the default voice)
    std::string tts_instructions; // tts: --instructions (CustomVoice style instruction)
    std::string tts_language = "auto"; // tts: --language
    unsigned long long tts_seed = 0; // tts: --seed
    std::string tts_ref_audio; // tts: --ref-audio, the clip whose voice the Base model clones (WAV / FLAC / MP3)
    std::string tts_ref_text; // tts: --ref-text, the clip's transcript (ICL clone; empty: x-vector only)
    bool tts_x_vector_only = false; // tts: --x-vector-only
    std::string tts_output = "speech.wav"; // tts: -o / --output, the WAV file to write
    std::string decision = ""; // --decision <tag>: serve a decision model (POST /v1/systemone)
    bool auto_model = false; // --auto-model: enable experimental automatic model routing (serve)
    std::string auto_models; // --auto-models <tag,tag>: allowlist for --auto-model (serve)
    bool json_output = false;
    int ctx_length = -1; // let model decide
     std::string backend = ""; // let the catalog decide; see AutoModel/model_backend.hpp
     int kv_cache_bits = 0; // core backend: 8 or 16; 0 leaves it to FLM_KV_CACHE_BITS, else 16
    std::vector<std::string> model_extensions; // explicit manifests, in load order
    std::string model_dir; // --model-dir: run the model package in this folder instead of a catalog model
    std::string family;    // --family: details.family of that package (which frontend runs it)
    std::optional<bool> think_override; // --think on|off (or true/false, 1/0) with --model-dir; unset reads the chat template
    std::optional<bool> tools_override; // --tools on|off (or true/false, 1/0) with --model-dir; unset reads the chat template
    int prefill_chunk_len = -1; // let model decide
    std::string xclbin_folder; // --xclbin-folder: with an NPU --model-dir, the shipped model whose kernels it runs on
    int prefix_cache_mb = -1;   // host memory (MiB) for saved prompt snapshots; -1 = the model's default
    int prefix_slots = -1;      // how many prompt snapshots to keep; -1 = the model's default, 0 = off
    int max_raw_frames = 128;   // serve: most raw RGB8 frames (image_raw) one request may carry
    std::string raw_path_dir;   // serve: directory image_raw may read frame files from; empty = off
    int max_raw_mb = 128;       // serve: most MiB of raw RGB8 pixels one request may carry
    int prefix_min_gain = -1;   // tokens a new end snapshot must add over a saved one covering its prompt; -1 = default (128), 0 = no minimum
    int prefix_min_boundary = -1; // shortest shared head (system + tools) saved as a snapshot of its own; -1 = default (512), 0 = any
    std::string kv_spill_dir;     // serve: folder where an unloaded model's prompt snapshots wait for its reload; empty = off
    double kv_spill_max_gb = 8;   // serve: disk budget of those snapshots, in GB
    int hot_context_protect_tokens = 32768; // serve: cached-token threshold protecting a non-spillable resident from eviction; 0 = off
    int hot_context_idle_ttl = 3600;        // serve: idle seconds after which a protected resident may be evicted; 0 = immediate
    // The same two numbers for a request with model "auto"; vm_args copies an option the operator set into them.
    int auto_hot_context_protect_tokens = 8192;
    int auto_hot_context_idle_ttl = 900;

    // handling input file
    std::string input_file_name = "";
    int iterations = 2;

    // specific commands
    int img_pre_resize = 3;

    // for list command
    std::string list_filter = "all";
    bool check_updates = false; // --check-updates: compare installed oga-hipep models with their Hugging Face repos

    // for pull command
    bool force_redownload = false;
    bool dry_run = false;
    bool update = false; // --update: move an oga-hipep model to the newest files of its Hugging Face repo
    
    // for download related command
    bool modelscope = false;

    // for serve command
    std::string host = "127.0.0.1";
    size_t max_socket_connections = 10;
    bool socket_given = false;  // --socket / -s on the command line
    size_t max_npu_queue = 10;
    int max_loaded_models = 1;  // serve: at most one chat engine per device
    bool allow_request_half_close = false;
    int idle_timeout = 5;
    int read_timeout = 30;
    int write_timeout = 30;
    int max_requests_per_connection = 100;
    int port = -1; // default port
    bool cors = true;  // same default as the --cors option
    // --cors-origins: origins allowed besides the local ones (comma-separated; "*" = any)
    std::string cors_origins;
    bool sub_process_mode = false;
    
    program_args_t() {}
};

// Parse the value of an on/off switch such as --think or --tools (case-insensitive).
// Accepts on/off, true/false and 1/0. Anything else, including an empty string, is refused.
// An omitted flag never reaches here: the caller treats that empty string as unset.
inline bool parse_on_off(std::string value, std::optional<bool>& out) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (value == "on" || value == "true" || value == "1") { out = true; return true; }
    if (value == "off" || value == "false" || value == "0") { out = false; return true; }
    return false;
}

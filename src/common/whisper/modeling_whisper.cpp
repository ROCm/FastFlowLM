/// \file whisper_npu.hpp
/// \brief whisper_npu class
/// \author FastFlowLM Team
/// \date 2025-10-17
/// \version 0.9.24
/// \note This is a source file for the modeling_whisper class
#include "whisper/modeling_whisper.hpp"
#include <cstdlib>
#include <iterator>
#include <limits>


Whisper::Whisper(flm_rt::device* npu_device_inst){
    this->device = npu_device_inst;
    
    time_stamp = 0;
    audio_buffer.clear();
    fft_400 = std::make_unique<FFT400>();
    this->profiler_list.resize(PROFILER_TYPE_NUM);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i] = profiler();
        this->profiler_list[i].reset();
    }
    this->last_prefill_time = { 0, "us" };
}

bool Whisper::release_npu_contexts() {
#ifdef FLM_USE_HRX
    return false;  // HRX contexts are virtual: the NPU does not run out of them
#else
    this->whisper_engine->release_contexts();
    return true;
#endif
}

void Whisper::acquire_npu_contexts() {
    this->whisper_engine->acquire_contexts();
}

void Whisper::load_model(std::string model_path, nlohmann::ordered_json model_info, bool enable_preemption) {
    header_print("FLM", "Loading model: " << model_path);
    this->npu = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, this->device, enable_preemption);
    this->enable_preemption = enable_preemption;
    this->model_path = model_path;
    this->enable_preemption = enable_preemption;

    this->lm_config = std::make_unique<Whisper_Config>();
    this->lm_config->from_pretrained(this->model_path);
    if (const std::string xclbin_folder = model_info.value("xclbin_folder", std::string()); !xclbin_folder.empty()) {
        this->lm_config->model_name = xclbin_folder;
    }
    const int n_mels = this->lm_config->get("num_mel_bins", 128);
    this->mel_filters = whisper_mel_filters(n_mels, FS, FFT400::N);
    this->mel_feature = buffer<bf16>(n_mels * 3000);
    
    this->whisper_engine = std::make_unique<whisper_npu>(*this->lm_config, this->npu.get(), 448);
    std::unique_ptr<Q4NX> q4nx = std::make_unique<Q4NX>(this->model_path);

    this->whisper_engine->load_weights(*q4nx);

    // //free the q4nx
    q4nx.reset();
    this->whisper_engine->clear_context();
    this->setup_tokenizer(model_path);
    this->vocab_size = this->lm_config->get("vocab_size_unpadded", this->lm_config->get("vocab_size"));
    
    this->sampler.reset();

    sampler_config s_config;
    s_config.top_k = 1;
    s_config.top_p = 0.95;
    s_config.min_p = 0.1;
    s_config.temperature = 0.4;

    this->sampler = std::make_unique<Sampler>(this->lm_config->get("vocab_size"), s_config);
    this->greedy_config = s_config;
}

void Whisper::setup_tokenizer(std::string model_path) {
    // load tokenizer configurations
    #ifdef _WIN32
    std::string tokenizer_config_path = model_path + "\\tokenizer_config.json";
    #else
    std::string tokenizer_config_path = model_path + "/tokenizer_config.json";
    #endif
    std::ifstream fs_config(tokenizer_config_path, std::ios::in | std::ios::binary);
    if (fs_config.fail()) {
        std::cerr << "Cannot open " << tokenizer_config_path << std::endl;
        exit(1);
    }
    std::string data_config;
    fs_config.seekg(0, std::ios::end);
    size_t size_config = static_cast<size_t>(fs_config.tellg());
    fs_config.seekg(0, std::ios::beg);
    data_config.resize(size_config);
    fs_config.read(data_config.data(), size_config);
    fs_config.close();
    auto tokenizer_config = nlohmann::json::parse(data_config);
    // check if bos_token is null
    if (tokenizer_config["bos_token"].is_null()) {
        this->has_bos_token = false;
    }
    else {
        this->has_bos_token = true;
    }

    if (this->has_bos_token) {
        this->bos_token_id = tokenizer_config["bos_token_id"].get<int>();
    }
    else {
        this->bos_token_id = -1;
    }
    this->eos_token = tokenizer_config["eos_token"].get<std::string>();
    for (auto& token : tokenizer_config["eos_token_id"]) {
        this->eos_token_ids.push_back(token.get<int>());
    }
 
    this->tokenizer = std::make_unique<Tokenizer>(this->model_path);
    this->_read_special_tokens();
    this->_build_time_map();
}

int Whisper::_special_token(const std::string& token) {
    const int id = this->tokenizer->token_to_id(token);
    if (id < 0) {
        throw std::runtime_error("Whisper tokenizer has no " + token);
    }
    return id;
}

void Whisper::_read_special_tokens() {
    this->eot_token = this->_special_token("<|endoftext|>");
    this->start_of_transcript = this->_special_token("<|startoftranscript|>");
    this->first_language_token = this->_special_token("<|en|>");
    this->translate_token = this->_special_token("<|translate|>");
    this->transcribe_token = this->_special_token("<|transcribe|>");
    this->last_language_token = this->translate_token - 1;
    this->start_of_prev_token = this->_special_token("<|startofprev|>");
    this->no_time_stamp_token = this->_special_token("<|notimestamps|>");
    const int no_speech = this->tokenizer->token_to_id("<|nospeech|>");
    this->no_speech_token = no_speech >= 0 ? no_speech : this->_special_token("<|nocaptions|>");
}

bool Whisper::load_audio(std::string& audio_path) {    
    this->audio_buffer = this->_load_audio(audio_path);
    header_print("info", "Length of audio: " + std::to_string(_S2T_(this->audio_buffer.size())) + " seconds");
    return true;
}

bool Whisper::load_audio(std::vector<uint8_t>& audio_data) {
    this->audio_buffer = this->_load_audio(audio_data);
    header_print("info", "Length of audio: " + std::to_string(_S2T_(this->audio_buffer.size())) + " seconds");
    return true;
}

std::pair<std::string, std::string> Whisper::generate(whisper_task_type_t task, bool enable_time_stamp, bool return_time_stamp, std::ostream& os,
                                                      const std::string& language, const std::string& prompt) {
    int length = this->audio_buffer.size();
    int current_idx = 0;
    int l_this_round = std::min(WINDOW_SAMPLES, length);
    int last_time_stamp = this->token_time_map_offset;
    std::string result;
    std::string language_detected;
    this->windows.clear();
    if ((!enable_time_stamp) && (return_time_stamp)){
        header_print("Error", "Return_time_stamp is true but timestamp is not enabled!");
        return std::make_pair("", "");
    }
    int task_token = -1;
    if (task == e_translate) {
        task_token = translate_token;
    }
    else if (task == e_transcribe) {
        task_token = transcribe_token;
    }
    else {
        header_print("Error", "Non-recongnized task!");
        return std::make_pair("", "");
    }
    const int requested_language = language.empty() ? -1 : this->_language_token(language);
    std::vector<int> prompt_tokens;
    if (!prompt.empty()) {
        // As openai-whisper: leading space, and at most half the context.
        prompt_tokens = this->tokenizer->encode(" " + prompt);
        std::erase_if(prompt_tokens, [this](int token) { return token >= this->eot_token; });  // text only
        const size_t max_prompt_tokens = MAX_L / 2 - 1;
        if (prompt_tokens.size() > max_prompt_tokens) {
            prompt_tokens.erase(prompt_tokens.begin(), prompt_tokens.end() - max_prompt_tokens);
        }
    }
    auto emit = [&](const std::string& text) {
        os << text << std::flush;
        result += text;
    };
    while (current_idx < length){
        float time_offset = _S2T_(current_idx);
        
        if (l_this_round == 0){
            break;
        }

        std::vector<float> audio_chunk(l_this_round);

        audio_chunk.insert(audio_chunk.begin(), this->audio_buffer.data() + current_idx, this->audio_buffer.data() + current_idx + l_this_round);
        
        _preprocess_audio(mel_feature, audio_chunk);
      
        // run whisper encoder
        this->whisper_engine->encode_audio(mel_feature); // encoded and pass kv-cache to decoder

        // Greedy first; a window that fails openai-whisper's checks is decoded
        // again from the same encoder output at rising temperatures.
        WindowDecode decode = this->_decode_window(prompt_tokens, requested_language, task_token, enable_time_stamp, 0.0f, 0);
        whisper_window::Record record;
        record.start = time_offset;
        record.length = _S2T_(l_this_round);
        record.first_attempt_steps = decode.steps;
        record.decoder_steps = decode.steps;
        record.attempts = 1;
        const int language_token = decode.language;
        const bool silent_at_greedy = whisper_window::is_silent(decode.avg_logprob(), decode.no_speech_prob);
        for (size_t k = 0; k < std::size(whisper_window::kTemperatures) &&
                           ((k == 0 && silent_at_greedy) || this->_needs_fallback(decode)); k++) {
            const uint64_t seed = uint64_t(current_idx) * 8 + k + 1;
            decode = this->_decode_window(prompt_tokens, language_token, task_token, enable_time_stamp, whisper_window::kTemperatures[k], seed);
            record.decoder_steps += decode.steps;
            record.attempts++;
        }
        language_detected = this->tokenizer->run_time_decoder(language_token);
        record.temperature = decode.temperature;
        record.avg_logprob = decode.avg_logprob();
        record.compression_ratio = decode.compression_ratio;
        record.no_speech_prob = decode.no_speech_prob;
        record.tokens = decode.tokens;

        bool silent = whisper_window::is_silent(record.avg_logprob, record.no_speech_prob);
        if (silent_at_greedy && !silent) {
            silent = whisper_window::is_annotation_only(decode.text);
        }
        if (silent) {
            record.skipped = true;
            this->windows.push_back(std::move(record));
            if (l_this_round < WINDOW_SAMPLES){
                break;
            }
            current_idx += l_this_round;
            l_this_round = std::max(std::min(WINDOW_SAMPLES, length - current_idx), 0);
            continue;
        }

        int last_idx = decode.tokens[0];
        if (enable_time_stamp){
            if (return_time_stamp){
                std::string time_stamp = decode.pieces[0];
                std::string offset_time_stamp = this->_offset_time_stamp(time_stamp, time_offset);
                result += offset_time_stamp;
                os << offset_time_stamp << std::flush;
            }
        }
        else{
            result += decode.pieces[0];
            os << decode.pieces[0] << std::flush;
        }
        
        // A full window is followed by one that starts at its last timestamp,
        // or at the first of its last two timestamps in a row (openai-whisper),
        // so text after that timestamp would be decoded twice. Hold it, with
        // the timestamp that opens it, until a timestamp closes it, and drop
        // both if none does.
        const bool full_window = enable_time_stamp && l_this_round == WINDOW_SAMPLES;
        std::string pending;
        last_time_stamp = this->token_time_map_offset;
        whisper_window::Segment segment;
        segment.start = enable_time_stamp ? this->_offset_seconds(last_idx, time_offset) : time_offset;
        segment.tokens.push_back(last_idx);
        bool segment_has_text = false;
        auto keep_open_segment = [&]() {
            if (enable_time_stamp && segment_has_text) {
                segment.end = _S2T_(length);
                record.segments.push_back(segment);
            }
        };
        for (size_t i = 1; i < decode.tokens.size(); i++){
            int prev_idx = last_idx;
            last_idx = decode.tokens[i];
            std::string token_str = decode.pieces[i];
            
            if (_is_normal_token(last_idx)){
                if (full_window){
                    pending += token_str;
                }
                else{
                    emit(token_str);
                }
                segment.tokens.push_back(last_idx);
                segment_has_text = true;
            }

            if (enable_time_stamp && _is_time_stemp(last_idx)){
                std::string ts = return_time_stamp ? this->_offset_time_stamp(token_str, time_offset) : "";
                if (full_window && _is_time_stemp(prev_idx)){
                    pending = ts;
                }
                else{
                    emit(pending);
                    pending.clear();
                    emit(ts);
                }
                last_time_stamp = _is_time_stemp(prev_idx) ? prev_idx : last_idx;
                const double seconds = this->_offset_seconds(last_idx, time_offset);
                if (segment_has_text) {
                    segment.tokens.push_back(last_idx);
                    segment.end = seconds;
                    record.segments.push_back(segment);
                }
                segment.start = seconds;
                segment.tokens.assign(1, last_idx);
                segment_has_text = false;
            }
        }

        
        if (l_this_round < WINDOW_SAMPLES){
            keep_open_segment();
            this->windows.push_back(std::move(record));
            break;
        }
     
        if (enable_time_stamp){
            float end_time = _get_time(last_time_stamp);
            if (end_time == 0){
                // No timestamp to resume from: keep the text, skip the window.
                emit(pending);
                keep_open_segment();
                end_time = 30;
            }
            l_this_round = end_time * FS;
            if (l_this_round < WINDOW_SAMPLES) {
                const float* rest = this->audio_buffer.data() + current_idx + l_this_round;
                if (whisper_window::skip_rest_of_window(rest, WINDOW_SAMPLES - l_this_round, FS)) {
                    l_this_round = WINDOW_SAMPLES;
                }
            }
        }
        this->windows.push_back(std::move(record));

        
        current_idx += l_this_round;
 
        l_this_round = std::min(WINDOW_SAMPLES, length - current_idx);
        l_this_round = std::max(l_this_round, 0);
        
    }
    return std::make_pair(result, langmap::to_language_name(language_detected));
}

Whisper::WindowDecode Whisper::_decode_window(const std::vector<int>& prompt_tokens, int language_token, int task_token,
                                              bool enable_time_stamp, float temperature, uint64_t seed) {
    WindowDecode decode;
    decode.temperature = temperature;
    const int prefix_length = prompt_tokens.empty() ? 0 : 1 + (int)prompt_tokens.size();
    this->_use_temperature(0.0f, 0);
    this->whisper_engine->clear_context();
    this->sampler->reset_penalties();

    if (!prompt_tokens.empty()) {
        this->whisper_engine->decode_audio(start_of_prev_token);
        for (int token : prompt_tokens) {
            this->whisper_engine->decode_audio(token);
        }
        decode.steps += prefix_length;
    }
    buffer<bf16> logits = this->whisper_engine->decode_audio(start_of_transcript);
    decode.no_speech_prob = this->_no_speech_prob(logits);
    decode.language = language_token >= 0 ? language_token : this->_sample_in_language(logits);
    // The prompt is <|startoftranscript|><|lang|><|task|>.
    this->whisper_engine->decode_audio(decode.language);
    logits = this->whisper_engine->decode_audio(task_token);
    decode.steps += 3;

    this->_use_temperature(temperature, seed);
    int last_idx = this->_sample_in_time_stamp(logits, decode);
    if (!enable_time_stamp){
        logits = this->whisper_engine->decode_audio(no_time_stamp_token);
        decode.steps++;
        decode.sum_logprob = 0.0;
        decode.scored_tokens = 0;
        last_idx = this->_sample_scored(logits, decode);
    }
    decode.tokens.push_back(last_idx);
    decode.pieces.push_back(this->tokenizer->run_time_decoder(last_idx));

    int prev_idx = -1;
    int window_time_stamp = enable_time_stamp ? last_idx : -1;
    for (int i = 0; i < MAX_L - 4 - prefix_length; i++){
        logits = this->whisper_engine->decode_audio(last_idx);
        decode.steps++;
        if (enable_time_stamp){
            this->_apply_time_stamp_rules(logits, prev_idx, last_idx, window_time_stamp);
        }
        prev_idx = last_idx;
        last_idx = this->_sample_scored(logits, decode);
        decode.tokens.push_back(last_idx);
        decode.pieces.push_back(this->tokenizer->run_time_decoder(last_idx));
        if (enable_time_stamp && _is_time_stemp(last_idx)){
            window_time_stamp = last_idx;
        }
        if (last_idx == eot_token){
            decode.reached_eot = true;
            break;
        }
    }
    this->_use_temperature(0.0f, 0);

    std::string text;
    for (size_t i = 0; i < decode.tokens.size(); i++) {
        if (_is_normal_token(decode.tokens[i])) {
            text += decode.pieces[i];
        }
    }
    decode.compression_ratio = whisper_window::compression_ratio(text);
    decode.text = text;
    return decode;
}

bool Whisper::_needs_fallback(const WindowDecode& decode) {
    std::vector<double> seconds(decode.tokens.size(), -1.0);
    std::vector<std::string> pieces(decode.tokens.size());
    for (size_t i = 0; i < decode.tokens.size(); i++) {
        int token = decode.tokens[i];
        if (_is_time_stemp(token)) {
            seconds[i] = _get_time(token);
        }
        else if (_is_normal_token(token)) {
            pieces[i] = decode.pieces[i];
        }
    }
    const bool sparse = whisper_window::has_sparse_segment(seconds, pieces);
    return whisper_window::needs_fallback(decode.compression_ratio, decode.avg_logprob(), decode.no_speech_prob, sparse);
}

void Whisper::_use_temperature(float temperature, uint64_t seed) {
    if (temperature <= 0.0f) {
        this->sampler->top_k = this->greedy_config.top_k;
        this->sampler->top_p = this->greedy_config.top_p;
        this->sampler->min_p = this->greedy_config.min_p;
        this->sampler->temperature = this->greedy_config.temperature;
        return;
    }
    this->sampler->top_k = 0;
    this->sampler->top_p = 1.0f;
    this->sampler->min_p = 0.0f;
    this->sampler->temperature = temperature;
    this->sampler->set_seed(seed);
}

int Whisper::_sample_scored(buffer<bf16>& logits, WindowDecode& decode) {
    sample_logprobs_t logprobs;
    const int token = this->_sample(logits, &logprobs);
    decode.sum_logprob += double(float(logits[token]) - logprobs.log_norm);
    decode.scored_tokens++;
    return token;
}

float Whisper::_no_speech_prob(buffer<bf16>& logits) {
    float peak = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < this->vocab_size; i++) {
        peak = std::max(peak, float(logits[i]));
    }
    double sum = 0.0;
    for (int i = 0; i < this->vocab_size; i++) {
        sum += std::exp(double(float(logits[i])) - peak);
    }
    return float(std::exp(double(float(logits[this->no_speech_token])) - peak) / sum);
}

double Whisper::_offset_seconds(int token, float offset) {
    std::string time_stamp = this->tokenizer->run_time_decoder(token);
    const std::string text = this->_offset_time_stamp(time_stamp, offset);
    return text.size() > 2 ? std::strtod(text.c_str() + 2, nullptr) : double(offset);
}


void Whisper::_build_time_map(){
    this->token_time_map.clear();
    auto ids = this->tokenizer->encode("<|0.00|>");
    this->token_time_map_offset = ids[0];
    // <|0.00|> to <|30.00|>: 1501 tokens. Summing 0.02f drifts and stops at 29.98.
    for (int i = 0; i <= WINDOW_LENGTH * 50; i++){
        this->token_time_map.push_back(i / 50.0f);
    }

    this->total_time_stamps = this->token_time_map.size();
}

int Whisper::_sample(buffer<bf16>& logits, sample_logprobs_t* logprobs){
    this->_mask(logits, this->vocab_size, logits.size());
    return this->sampler->sample(logits, nullptr, logprobs);
}

int Whisper::_sample_in_language(buffer<bf16>& logits){
    this->_mask(logits, 0, this->first_language_token);
    this->_mask(logits, this->last_language_token + 1, logits.size());
    return this->_sample(logits);
}

int Whisper::_language_token(const std::string& language){
    std::vector<int> ids = this->tokenizer->encode("<|" + language + "|>");
    if (ids.size() != 1 || ids[0] < first_language_token || ids[0] > last_language_token){
        throw std::invalid_argument("unsupported language: " + language);
    }
    return ids[0];
}

int Whisper::_sample_in_time_stamp(buffer<bf16>& logits, WindowDecode& decode){
    // The first timestamp of a window, no later than <|1.00|>.
    this->_mask(logits, 0, this->token_time_map_offset);
    this->_mask(logits, this->token_time_map_offset + max_initial_time_stamp + 1, logits.size());
    return this->_sample_scored(logits, decode);
}

// openai-whisper's ApplyTimestampRules: timestamps come in pairs around
// text, a segment is not empty, time never goes back, and a timestamp is
// forced when all timestamps together beat the best text token.
void Whisper::_apply_time_stamp_rules(buffer<bf16>& logits, int prev_idx, int last_idx, int last_time_stamp_idx){
    const int begin = this->token_time_map_offset;
    const int end = begin + this->total_time_stamps;
    const bool last_was_time_stamp = _is_time_stemp(last_idx);
    const bool penultimate_was_time_stamp = prev_idx < 0 || _is_time_stemp(prev_idx);
    if (last_was_time_stamp){
        if (penultimate_was_time_stamp){
            this->_mask(logits, begin, end);  // a segment needs text
        }
        else{
            this->_mask(logits, 0, eot_token);  // a closed segment: timestamp or EOT
        }
    }
    if (last_time_stamp_idx >= 0){
        int lowest = (last_was_time_stamp && !penultimate_was_time_stamp) ? last_time_stamp_idx : last_time_stamp_idx + 1;
        this->_mask(logits, begin, std::min(lowest, end));
    }
    this->_apply_time_stamp_mass_rule(logits);
}

void Whisper::_apply_time_stamp_mass_rule(buffer<bf16>& logits){
    const int begin = this->token_time_map_offset;
    const int end = begin + this->total_time_stamps;
    float peak = -std::numeric_limits<float>::infinity();
    for (int i = begin; i < end; i++){
        peak = std::max(peak, float(logits[i]));
    }
    double sum = 0.0;
    for (int i = begin; i < end; i++){
        sum += std::exp(double(float(logits[i])) - peak);
    }
    const double time_stamp_mass = peak + std::log(sum);
    float best_text = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < begin; i++){
        best_text = std::max(best_text, float(logits[i]));
    }
    if (time_stamp_mass > best_text){
        this->_mask(logits, 0, begin);
    }
}
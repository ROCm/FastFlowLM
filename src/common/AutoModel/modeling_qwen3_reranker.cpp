/// \file modeling_qwen3_reranker.cpp
/// \brief Qwen3_Reranker class
/// \note Prompt and score as in the Qwen3-Reranker model card

#include "AutoModel/modeling_qwen3_reranker.hpp"
#include "models/qwen3_rerank/flm/aie2p/qwen3_rerank_npu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>

namespace {

constexpr const char* kPrefix =
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
    "provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
constexpr const char* kSuffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

bool env_set(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && std::string(value) != "0";
}

}  // namespace

Qwen3_Reranker::Qwen3_Reranker(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "Qwen3_Reranker") {}

void Qwen3_Reranker::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->prefix_ids = this->tokenizer->encode(kPrefix);
    this->suffix_ids = this->tokenizer->encode(kSuffix);
    this->yes_id = this->single_token("yes");
    this->no_id = this->single_token("no");
    this->set_prefill_chunk_len(model_info.value("max_prefill_len", 0));
    this->prefix_reuse = !env_set("FLM_RERANK_NO_PREFIX_REUSE");
    this->batching = !env_set("FLM_RERANK_NO_K2");
    const bool batch_engine = this->batch_engine() != nullptr;
    header_print("FLM", std::string("qwen3-reranker: ") +
                            (batch_engine ? "documents batched in one weight pass (K2)"
                                          : (this->batching ? "one document per pass (the engine cannot batch)"
                                                            : "one document per pass (FLM_RERANK_NO_K2=1)")));
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
}

int Qwen3_Reranker::single_token(const std::string& text) {
    const auto ids = this->tokenizer->encode(text);
    if (ids.size() != 1) {
        throw std::runtime_error("The reranker tokenizer has no single token for '" + text + "'");
    }
    return ids[0];
}

void Qwen3_Reranker::set_prefill_chunk_len(int length) {
    if (length < 512) {
        this->prefill_chunk = 0;
        return;
    }
    // a chunk (and a K2 pass) never needs more rows than the context holds; clamp before rounding so the shift cannot overflow
    const int limit = this->MAX_L > 0 ? static_cast<int>(this->MAX_L) : (1 << 30);
    if (length >= limit) {
        this->prefill_chunk = limit;
        return;
    }
    this->prefill_chunk = std::min(1 << static_cast<int>(std::ceil(std::log2(length))), limit);
}

std::vector<int> Qwen3_Reranker::encode_shared(const std::string& instruction, const std::string& query) {
    std::vector<int> ids = this->prefix_ids;
    const auto head = this->tokenizer->encode("<Instruct>: " + instruction + "\n<Query>: " + query + "\n<Document>:");
    ids.insert(ids.end(), head.begin(), head.end());
    return ids;
}

std::vector<int> Qwen3_Reranker::encode_document(const std::string& document) {
    return this->tokenizer->encode(" " + document);
}

RerankResult Qwen3_Reranker::score(const std::string& instruction, const std::string& query,
                                   const std::vector<std::string>& documents,
                                   std::function<bool()> cancelled) {
    if (!this->is_model_loaded || this->lm_engine == nullptr) {
        throw std::runtime_error("The reranking model is not loaded");
    }
    const std::vector<int> shared = this->encode_shared(instruction, query);
    const size_t limit = this->MAX_L;
    const size_t fixed = shared.size() + this->suffix_ids.size();
    if (fixed >= limit) {
        throw std::invalid_argument("The instruction and query take " + std::to_string(fixed) +
                                    " tokens with the prompt template, which leaves no room for a document in the " +
                                    std::to_string(limit) + "-token context");
    }
    const size_t room = limit - fixed;

    // The attention kernel rounds keys in blocks of 8 rows, so the checkpoint sits at a multiple of 8.
    const bool reuse = this->prefix_reuse && documents.size() > 1;
    const size_t keep = reuse ? shared.size() / 8 * 8 : 0;
    const std::vector<int> head(shared.begin(), shared.begin() + keep);
    const std::vector<int> lead(shared.begin() + keep, shared.end());

    RerankResult result;
    result.scores.resize(documents.size());
    std::vector<std::vector<int>> prompts(documents.size());
    for (size_t i = 0; i < documents.size(); ++i) {
        if (cancelled()) throw RerankCancelled();
        std::vector<int> document = this->encode_document(documents[i]);
        RerankScore& entry = result.scores[i];
        if (document.size() > room) {
            document.resize(room);
            entry.truncated = true;
            ++result.truncated;
        }
        entry.tokens = fixed + document.size();
        result.prompt_tokens += entry.tokens;

        std::vector<int>& prompt = prompts[i];
        prompt = lead;
        prompt.insert(prompt.end(), document.begin(), document.end());
        prompt.insert(prompt.end(), this->suffix_ids.begin(), this->suffix_ids.end());
    }

    // Shortest first: a document never finds a longer one's keys in the rows right after its end.
    std::vector<size_t> order(documents.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return prompts[a].size() < prompts[b].size(); });

    if (reuse && this->batch_engine() != nullptr) {
        this->score_in_passes(head, prompts, order, result, cancelled);
        return result;
    }
    if (reuse) {
        this->engine_clear();
        this->engine_prefill(head, cancelled);
        this->engine_mark();
    }
    for (size_t i : order) {
        if (cancelled()) throw RerankCancelled();
        if (reuse) {
            this->engine_rewind();
        } else {
            this->engine_clear();
        }
        const auto [yes, no] = this->engine_prefill(prompts[i], cancelled);
        set_score(result.scores[i], yes, no);
    }
    return result;
}

void Qwen3_Reranker::set_score(RerankScore& entry, float yes, float no) {
    entry.logit_yes = yes;
    entry.logit_no = no;
    entry.relevance = 1.0f / (1.0f + std::exp(no - yes));
}

void Qwen3_Reranker::score_in_passes(const std::vector<int>& head, const std::vector<std::vector<int>>& prompts,
                                     const std::vector<size_t>& order, RerankResult& result,
                                     const std::function<bool()>& cancelled) {
    // A pass holds whole prompts, in the shortest-first order, up to one prefill chunk of rows; the head rides in the first.
    const size_t budget = this->prefill_chunk > 0 ? static_cast<size_t>(this->prefill_chunk) : this->MAX_L;
    const std::vector<int> none;
    bool head_done = false;
    size_t next = 0;
    this->engine_clear();
    while (next < order.size()) {
        if (cancelled()) throw RerankCancelled();
        size_t rows = head_done ? 0 : head.size();
        size_t end = next;
        while (end < order.size() && rows + prompts[order[end]].size() <= budget) {
            rows += prompts[order[end]].size();
            ++end;
        }
        if (end == next) break;
        std::vector<std::vector<int>> pass;
        for (size_t k = next; k < end; ++k) pass.push_back(prompts[order[k]]);
        const auto logits = this->engine_prefill_batch(head_done ? none : head, pass);
        if (!head_done) {
            this->engine_mark();
            head_done = true;
        }
        for (size_t k = next; k < end; ++k) {
            set_score(result.scores[order[k]], logits[k - next].first, logits[k - next].second);
        }
        next = end;
    }

    // what is left does not fit a pass: one prompt at a time, as without K2
    if (next < order.size() && !head_done) {
        this->engine_prefill(head, cancelled);
        this->engine_mark();
    }
    for (; next < order.size(); ++next) {
        if (cancelled()) throw RerankCancelled();
        this->engine_rewind();
        const auto [yes, no] = this->engine_prefill(prompts[order[next]], cancelled);
        set_score(result.scores[order[next]], yes, no);
    }
}

qwen3_rerank_npu* Qwen3_Reranker::batch_engine() {
    if (!this->batching) return nullptr;
    auto* engine = dynamic_cast<qwen3_rerank_npu*>(this->lm_engine);
    return engine != nullptr && engine->batch_ready() ? engine : nullptr;
}

void Qwen3_Reranker::engine_clear() {
    this->lm_engine->clear_context();
}

void Qwen3_Reranker::engine_mark() {
    this->lm_engine->checkpoint();
}

void Qwen3_Reranker::engine_rewind() {
    if (this->lm_engine->restore() < 0) {
        throw std::runtime_error("The reranker engine has no checkpoint to restore");
    }
}

std::pair<float, float> Qwen3_Reranker::engine_prefill(const std::vector<int>& tokens, const std::function<bool()>& cancelled) {
    const size_t chunk = this->prefill_chunk > 0 ? static_cast<size_t>(this->prefill_chunk) : tokens.size();
    std::pair<float, float> logits{0.0f, 0.0f};
    for (size_t start = 0; start < tokens.size(); start += chunk) {
        if (cancelled()) throw RerankCancelled();
        const size_t end = std::min(tokens.size(), start + chunk);
        std::vector<int> piece(tokens.begin() + start, tokens.begin() + end);
        buffer<bf16> y = this->lm_engine->prefill(piece);
        if (end == tokens.size()) {
            logits = {static_cast<float>(y[this->yes_id]), static_cast<float>(y[this->no_id])};
        }
    }
    return logits;
}

std::vector<std::pair<float, float>> Qwen3_Reranker::engine_prefill_batch(const std::vector<int>& shared,
                                                                          const std::vector<std::vector<int>>& prompts) {
    const auto picked = this->batch_engine()->prefill_batch(shared, prompts, {this->yes_id, this->no_id});
    std::vector<std::pair<float, float>> logits;
    for (const auto& values : picked) {
        logits.emplace_back(values[0], values[1]);
    }
    return logits;
}

bool Qwen3_Reranker::insert(chat_meta_info_t&, lm_uniform_input_t&, std::function<bool()>) {
    throw std::logic_error("Qwen3_Reranker is a reranking model: use POST /v1/rerank");
}

std::string Qwen3_Reranker::generate(chat_meta_info_t&, int, std::ostream&, std::function<bool()>) {
    throw std::logic_error("Qwen3_Reranker is a reranking model: use POST /v1/rerank");
}

std::string Qwen3_Reranker::generate_with_prompt(chat_meta_info_t&, lm_uniform_input_t&, int, std::ostream&) {
    throw std::logic_error("Qwen3_Reranker is a reranking model: use POST /v1/rerank");
}

std::string Qwen3_Reranker::apply_chat_template(nlohmann::ordered_json&, nlohmann::ordered_json, bool) {
    throw std::logic_error("Qwen3_Reranker is a reranking model: use POST /v1/rerank");
}

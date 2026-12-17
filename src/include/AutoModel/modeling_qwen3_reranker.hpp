/// \file modeling_qwen3_reranker.hpp
/// \brief Qwen3_Reranker class
/// \note Scores (query, document) pairs for POST /v1/rerank; it never generates text

#pragma once
#include "AutoModel/automodel.hpp"

#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class qwen3_rerank_npu;

class RerankCancelled : public std::runtime_error {
public:
    RerankCancelled() : std::runtime_error("Rerank request cancelled") {}
};

struct RerankScore {
    float relevance = 0.0f;
    float logit_yes = 0.0f;
    float logit_no = 0.0f;
    uint64_t tokens = 0;
    bool truncated = false;
};

struct RerankResult {
    std::vector<RerankScore> scores;   ///< in the order of the documents given
    uint64_t prompt_tokens = 0;
    size_t truncated = 0;
};

/************              Qwen3 reranker            **************/
class Qwen3_Reranker : public AutoModel {
public:
    static constexpr const char* kDefaultInstruction =
        "Given a web search query, retrieve relevant passages that answer the query";

    explicit Qwen3_Reranker(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_info, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;

    /// \brief P(yes) of every (query, document) pair
    /// \throws std::invalid_argument when the instruction and query leave no room for a document
    /// \throws RerankCancelled when cancelled() turns true between two documents
    RerankResult score(const std::string& instruction, const std::string& query,
                       const std::vector<std::string>& documents,
                       std::function<bool()> cancelled = [] { return false; });

    /// \brief the part every document of a request shares, ending at "<Document>:"
    std::vector<int> encode_shared(const std::string& instruction, const std::string& query);
    /// \brief " " + document; the space goes with the document, as in the whole prompt
    std::vector<int> encode_document(const std::string& document);
    const std::vector<int>& suffix_tokens() const { return suffix_ids; }

    void set_prefix_reuse(bool on) { prefix_reuse = on; }
    bool prefix_reuse_enabled() const { return prefix_reuse; }
    void set_prefill_chunk_len(int length);

    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;

private:
    std::vector<int> prefix_ids;
    std::vector<int> suffix_ids;
    int yes_id = -1;
    int no_id = -1;
    bool prefix_reuse = true;
    bool batching = true;   ///< K2: the documents of a request in shared weight passes; FLM_RERANK_NO_K2=1 turns it off
    int prefill_chunk = 0;

    int single_token(const std::string& text);
    static void set_score(RerankScore& entry, float yes, float no);
    /// \brief the engine when it can batch documents (K2), else nullptr
    qwen3_rerank_npu* batch_engine();
    /// \brief scores the documents in `order` in as few weight passes as fit, each pass up to one prefill chunk of rows
    void score_in_passes(const std::vector<int>& head, const std::vector<std::vector<int>>& prompts,
                         const std::vector<size_t>& order, RerankResult& result, const std::function<bool()>& cancelled);

    // Every engine call of the scorer, so another engine can take their place.
    void engine_clear();
    void engine_mark();
    void engine_rewind();
    std::pair<float, float> engine_prefill(const std::vector<int>& tokens, const std::function<bool()>& cancelled);
    std::vector<std::pair<float, float>> engine_prefill_batch(const std::vector<int>& shared,
                                                              const std::vector<std::vector<int>>& prompts);
};

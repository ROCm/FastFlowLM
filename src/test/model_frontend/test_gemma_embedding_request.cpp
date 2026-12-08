/// \file test_gemma_embedding_request.cpp
/// \brief Exercise the built-in request formatting with stand-in tokenization and inference.
#include "AutoEmbeddingModel/all_embedding_model.hpp"
#ifdef FASTFLOWLM_LINUX_LIMITED_MODELS
#include "AutoEmbeddingModel/modeling_gemma_embedding.hpp"
#endif
#include "../phi4_core/test_support.hpp"

namespace {
std::string encoded_text;
std::vector<int> encoded_ids{3};
std::vector<int> inferred_ids;
class FakeEmbedding : public embedding_model {
public:
    void load_weights(Q4NX&) override {}
    buffer<bf16> embed(std::vector<int>& ids) override {
        inferred_ids = ids;
        buffer<bf16> values(768);
        std::fill_n(values.data(), values.size(), bf16(0.0f));
        values[0] = bf16(3.0f);
        values[1] = bf16(4.0f);
        values[767] = bf16(12.0f);
        return values;
    }
};
class TestGemma : public Gemma_Embedding {
public:
    TestGemma() : Gemma_Embedding(nullptr) {
        tokenizer = std::make_unique<Tokenizer>("");
        embedding_model_impl = std::make_unique<FakeEmbedding>();
    }
};
}
Tokenizer::Tokenizer(const std::string&) {}
std::vector<int> Tokenizer::encode(const std::string& text) {
    encoded_text = text;
    return encoded_ids;
}
void AutoEmbeddingModel::_shared_load_model(std::string, json, bool) {
    throw std::logic_error("The request test must not load weights");
}

void test_gemma_embedding_request() {
    const json info = {{"model_kind", "embedding"}, {"details", {{"family", "embed-gemma"}}}};
#ifdef FASTFLOWLM_LINUX_LIMITED_MODELS
    RequireContains(RequireThrows([&] { get_auto_embedding_model(info, nullptr); }), "no frontend");
#else
    auto builtin = get_auto_embedding_model(info, nullptr);
    TEST_REQUIRE(dynamic_cast<Gemma_Embedding*>(builtin.get()));
#endif
    TestGemma model;
    const std::pair<const char*, const char*> tasks[] = {
        {"query", "task: search result | query: "},
        {"document", "title: none | text: "},
        {"clustering", "task: clustering | query: "},
        {"classification", "task: classification | query: "},
        {"code_retrieval", "task: code retrieval | query: "},
        {"sentence_similarity", "task: sentence similarity | query: "},
        {"summarization", "task: summarization | query: "},
    };
    for (const auto& [task, prefix] : tasks) {
        const auto result = model.embed({{"input", {{"text", "hello"}, {"task", task}}}, {"dimensions", 768}});
        TEST_REQUIRE(encoded_text == std::string(prefix) + "hello");
        TEST_REQUIRE(inferred_ids == std::vector<int>({2, 3, 1}));
        TEST_REQUIRE(result.values.size() == 768 && result.prompt_tokens == 3);
    }
    for (const json& request : {json{{"input", "hello"}}, json{{"input", {{"text", "hello"}, {"task", ""}}}},
                                json{{"input", {{"text", "hello"}, {"task", nullptr}}}}}) {
        model.embed(request);
        TEST_REQUIRE(encoded_text == "task: search result | query: hello");
    }
    model.embed({{"input", {{"text", "hello"}, {"title", "Example"}, {"task", "document"}}}});
    TEST_REQUIRE(encoded_text == "title: Example | text: hello");
    for (const char* task : {"BitextMining", "Retrieval", "Clustering", "Classification",
                            "MultilabelClassification", "CodeRetrieval", "SentenceSimilarity",
                            "Summarization", "STS", "unknown"}) {
        RequireThrows<std::invalid_argument>([&] { model.embed({{"input", {{"text", "hello"}, {"task", task}}}}); });
    }
    RequireThrows<std::invalid_argument>([&] { model.embed({{"input", {{"text", "hello"}, {"title", "Example"}}}}); });
    RequireThrows<nlohmann::json::exception>([&] { model.embed({{"input", {{"text", "hello"}, {"task", 42}}}}); });
    RequireThrows<std::invalid_argument>([&] { model.embed({{"input", "hello"}, {"dimensions", 128}}); });
    const auto openai = [&](json req) { return model.embed(req, [] { return false; }, EmbeddingPolicy::OpenAI); };
    for (int dim : {128, 256, 512}) {
        const auto r = openai({{"input", "hello"}, {"dimensions", dim}});
        TEST_REQUIRE(r.values.size() == static_cast<size_t>(dim));
        TEST_REQUIRE(r.values[0] == 0.6f && r.values[1] == 0.8f);
    }
    TEST_REQUIRE(openai({{"input", "hello"}, {"dimensions", 768}}).values[767] == 12.0f);
    RequireThrows<std::invalid_argument>([&] { openai({{"input", "hello"}, {"dimensions", 100}}); });
    encoded_ids.assign(2046, 7);
    TEST_REQUIRE(openai({{"input", "limit"}}).prompt_tokens == 2048);
    encoded_ids.push_back(8);
    inferred_ids.clear();
    RequireThrows<std::invalid_argument>([&] { openai({{"input", "one token over"}}); });
    TEST_REQUIRE(inferred_ids.empty());  // Rejected before inference.
    TEST_REQUIRE(model.embed({{"input", "legacy"}}).prompt_tokens == 2048);
    TEST_REQUIRE(inferred_ids.front() == 2 && inferred_ids[2046] == 7 && inferred_ids.back() == 1);
}

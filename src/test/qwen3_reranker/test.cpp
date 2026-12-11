/// \file test.cpp
/// \brief standalone harness for Qwen3_Reranker
/// \note Scores (query, document) pairs, then checks: the split prompt tokenizes like the whole one,
///       prefix reuse on == off, one document per request == all of a query's documents in one
///       request (bit for bit), and a document longer than the context is truncated.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include "utils/utils.hpp"
#include "utils/vm_args.hpp"
#include "AutoModel/modeling_qwen3_reranker.hpp"
#include "AutoModel/flm_backend.hpp"
#include "models/qwen3_rerank/flm/aie2p/qwen3_rerank_npu.hpp"
#include "model_list.hpp"

flm_rt::device npu_device_global;

/// \note builtin_backends.cpp names every engine and so links every prebuilt
///       library; this harness registers just the one it drives.
namespace flm::backend {
void register_builtin_backends(BackendRegistry& registry) {
    registry.register_backend("qwen3-reranker", kFlmBackendId, flm_factory<qwen3_rerank_npu>());
}
}  // namespace flm::backend

struct Pair {
    std::string id;
    std::string instruction;
    std::string query;
    std::string document;
    std::vector<int> reference_ids;
};

static std::vector<Pair> card_pairs() {
    const std::string instruction = Qwen3_Reranker::kDefaultInstruction;
    const std::string beijing = "The capital of China is Beijing.";
    const std::string gravity = "Gravity is a force that attracts two bodies towards each other. It gives weight to "
                                "physical objects and is responsible for the movement of planets around the sun.";
    return {
        {"card-capital-beijing", instruction, "What is the capital of China?", beijing, {}},
        {"card-capital-gravity", instruction, "What is the capital of China?", gravity, {}},
        {"card-gravity-beijing", instruction, "Explain gravity", beijing, {}},
        {"card-gravity-gravity", instruction, "Explain gravity", gravity, {}},
    };
}

static std::vector<Pair> read_pairs(const std::string& path, const std::string& reference) {
    std::map<std::string, std::vector<int>> ids;
    if (!reference.empty()) {
        std::ifstream ref(reference);
        for (std::string line; std::getline(ref, line);) {
            if (line.empty()) continue;
            const auto record = nlohmann::json::parse(line);
            ids[record.at("id")] = record.at("token_ids").get<std::vector<int>>();
        }
    }
    std::vector<Pair> pairs;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open " + path);
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        const auto record = nlohmann::json::parse(line);
        Pair pair{record.at("id"), record.at("instruction"), record.at("query"), record.at("document"), {}};
        if (const auto it = ids.find(pair.id); it != ids.end()) pair.reference_ids = it->second;
        pairs.push_back(std::move(pair));
    }
    return pairs;
}

static bool selected(const std::string& id, const std::vector<std::string>& prefixes) {
    if (prefixes.empty()) return true;
    return std::any_of(prefixes.begin(), prefixes.end(),
                       [&](const std::string& p) { return id.rfind(p, 0) == 0; });
}

static bool same_bits(const RerankScore& a, const RerankScore& b) {
    return a.logit_yes == b.logit_yes && a.logit_no == b.logit_no && a.relevance == b.relevance;
}

int main(int argc, char* argv[]) {
    arg_utils::po::options_description desc("Allowed options");
    arg_utils::po::variables_map vm;
    desc.add_options()("model,m", arg_utils::po::value<std::string>()->default_value("qwen3-reranker:8b"), "Model tag");
    desc.add_options()("pairs", arg_utils::po::value<std::string>()->default_value(""),
                       "JSONL of {id, instruction, query, document}; empty = the model card's 4 pairs");
    desc.add_options()("reference", arg_utils::po::value<std::string>()->default_value(""),
                       "JSONL of {id, token_ids} to compare the prompt tokens with");
    desc.add_options()("ids", arg_utils::po::value<std::string>()->default_value(""),
                       "Comma-separated id prefixes to keep");
    desc.add_options()("out", arg_utils::po::value<std::string>()->default_value(""),
                       "Write the one-document scores as JSONL");
    desc.add_options()("ctx", arg_utils::po::value<int>()->default_value(-1), "Context length; -1 = the catalog's");
    desc.add_options()("truncate", arg_utils::po::value<bool>()->default_value(true), "Run the truncation check");
    desc.add_options()("Preemption,p", arg_utils::po::value<bool>()->default_value(false), "Preemption");
    arg_utils::po::store(arg_utils::po::parse_command_line(argc, argv, desc), vm);

    const std::string tag = vm["model"].as<std::string>();
    std::vector<std::string> prefixes;
    {
        std::stringstream list(vm["ids"].as<std::string>());
        for (std::string item; std::getline(list, item, ',');)
            if (!item.empty()) prefixes.push_back(item);
    }
    std::vector<Pair> pairs;
    for (auto& pair : vm["pairs"].as<std::string>().empty()
                          ? card_pairs()
                          : read_pairs(vm["pairs"].as<std::string>(), vm["reference"].as<std::string>()))
        if (selected(pair.id, prefixes)) pairs.push_back(std::move(pair));
    std::cout << "Model: " << tag << ", pairs: " << pairs.size() << std::endl;

    std::string exe_dir = utils::get_executable_directory();
    std::string model_dir = utils::get_models_directory();
    std::string model_list_path = exe_dir + "/model_list.json";
    model_list model_list(model_list_path, model_dir);
    std::string model_path = model_list.get_model_path(tag);
    nlohmann::json model_info = model_list.get_model_info(tag).second;
    std::cout << "Model path: " << model_path << std::endl;

    auto reranker = std::make_unique<Qwen3_Reranker>(&npu_device_global);
    npu_device_global = flm_rt::device(0);
    reranker->load_model(model_path, model_info, vm["ctx"].as<int>(), vm["Preemption"].as<bool>());
    header_print("info", "Model loaded, context " << reranker->get_max_length());

    int failures = 0;
    auto fail = [&](const std::string& what) {
        ++failures;
        header_print("FAIL", what);
    };

    // 1. The split prompt (shared part + " " + document + suffix) tokenizes like the whole prompt.
    const std::string prefix =
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
        "provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
    const std::string suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    for (const auto& pair : pairs) {
        std::vector<int> split = reranker->encode_shared(pair.instruction, pair.query);
        const auto document = reranker->encode_document(pair.document);
        split.insert(split.end(), document.begin(), document.end());
        split.insert(split.end(), reranker->suffix_tokens().begin(), reranker->suffix_tokens().end());
        std::string prompt = prefix + "<Instruct>: " + pair.instruction + "\n<Query>: " + pair.query +
                             "\n<Document>: " + pair.document + suffix;
        const auto whole = reranker->encode_text(prompt);
        if (split != whole) fail(pair.id + ": split prompt tokens differ from the whole prompt's");
        if (split.size() <= reranker->get_max_length() && !pair.reference_ids.empty() && split != pair.reference_ids)
            fail(pair.id + ": prompt tokens differ from the reference");
    }

    // 2. Every pair as a one-document request.
    std::vector<RerankScore> single(pairs.size());
    std::unique_ptr<std::ofstream> out;
    if (!vm["out"].as<std::string>().empty()) out = std::make_unique<std::ofstream>(vm["out"].as<std::string>());
    std::cout << std::left << std::setw(28) << "id" << std::right << std::setw(7) << "tokens" << std::setw(10)
              << "yes" << std::setw(10) << "no" << std::setw(12) << "P(yes)" << std::setw(9) << "seconds" << std::endl;
    for (size_t i = 0; i < pairs.size(); ++i) {
        const auto start = std::chrono::steady_clock::now();
        single[i] = reranker->score(pairs[i].instruction, pairs[i].query, {pairs[i].document}).scores[0];
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const auto& s = single[i];
        std::cout << std::left << std::setw(28) << pairs[i].id << std::right << std::setw(7) << s.tokens
                  << std::setw(10) << s.logit_yes << std::setw(10) << s.logit_no << std::setw(12) << s.relevance
                  << std::setw(9) << std::fixed << std::setprecision(2) << seconds << std::defaultfloat
                  << std::setprecision(6) << (s.truncated ? "  truncated" : "") << std::endl;
        if (out) {
            *out << nlohmann::json{{"id", pairs[i].id}, {"n_tokens", s.tokens}, {"logit_yes", s.logit_yes},
                                   {"logit_no", s.logit_no}, {"logit_diff", s.logit_yes - s.logit_no},
                                   {"p_yes", s.relevance}, {"seconds", seconds}, {"truncated", s.truncated},
                                   {"dtype", "npu"}, {"mode", "harness"}}.dump()
                 << "\n";
        }
    }

    // 3. All documents of a query in one request, prefix reuse on and off: the same bits as one by one.
    std::map<std::pair<std::string, std::string>, std::vector<size_t>> groups;
    for (size_t i = 0; i < pairs.size(); ++i) groups[{pairs[i].instruction, pairs[i].query}].push_back(i);
    for (bool reuse : {true, false}) {
        reranker->set_prefix_reuse(reuse);
        size_t same = 0, total = 0;
        for (const auto& [key, members] : groups) {
            if (members.size() < 2) continue;
            std::vector<std::string> documents;
            for (size_t i : members) documents.push_back(pairs[i].document);
            const auto result = reranker->score(key.first, key.second, documents);
            for (size_t k = 0; k < members.size(); ++k) {
                ++total;
                if (same_bits(result.scores[k], single[members[k]])) ++same;
                else fail(pairs[members[k]].id + ": prefix reuse " + (reuse ? "on" : "off") +
                          ", in a group, differs from the one-document score");
            }
        }
        header_print("info", "prefix reuse " << (reuse ? "on" : "off") << ": " << same << " / " << total
                                             << " group scores bit-identical to one-document scores");
    }
    reranker->set_prefix_reuse(true);

    // 4. A document longer than the context is cut to fit; the suffix stays.
    if (vm["truncate"].as<bool>() && !pairs.empty()) {
        const size_t limit = reranker->get_max_length();
        std::string document;
        document = pairs[0].document + "\n";
        while (reranker->encode_document(document).size() < limit + 64) document += document;
        const auto result = reranker->score(pairs[0].instruction, pairs[0].query, {document});
        const auto& s = result.scores[0];
        header_print("info", "truncation: " << s.tokens << " tokens, P(yes) " << s.relevance
                                            << (s.truncated ? ", truncated" : ", NOT truncated"));
        if (!s.truncated || s.tokens != limit || result.truncated != 1 || !std::isfinite(s.relevance))
            fail("truncation: expected one truncated document of exactly " + std::to_string(limit) + " tokens");
    }

    if (failures) {
        header_print("FAIL", failures << " check(s) failed");
        return 1;
    }
    header_print("info", "all checks passed");
    return 0;
}

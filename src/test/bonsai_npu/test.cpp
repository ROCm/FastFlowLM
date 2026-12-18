// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file test.cpp
/// \brief standalone harness for Bonsai
/// \note Three turns: a CLI-style prompt, a REST-style follow-up that restores
///       the prompt-cache checkpoint, then clear_context() and a fresh prompt.
///       Each turn reports the token that stopped it.
#include <iostream>
#include "utils/utils.hpp"
#include "utils/vm_args.hpp"
#include "AutoModel/modeling_bonsai.hpp"
#include "AutoModel/flm_backend.hpp"
#include "models/bonsai/flm/aie2p/bonsai_npu.hpp"
#include "model_list.hpp"

flm_rt::device npu_device_global;

/// \note builtin_backends.cpp names every engine and so links every prebuilt
///       library; this harness registers just the one it drives.
namespace flm::backend {
void register_builtin_backends(BackendRegistry& registry) {
    registry.register_backend("bonsai", kFlmBackendId, flm_factory<bonsai_npu>());
}
}  // namespace flm::backend

static void report_turn(AutoModel& chat, const chat_meta_info_t& meta_info) {
    std::vector<int> history = chat.get_history().second;
    std::cout << std::endl;
    std::cout << "prompt_tokens: " << meta_info.prompt_tokens
              << ", cached_prompt_tokens: " << meta_info.cached_prompt_tokens
              << ", generated_tokens: " << meta_info.generated_tokens
              << ", stop_reason: " << stop_reason_to_string(meta_info.stop_reason) << std::endl;
    std::cout << "last token: " << (history.empty() ? -1 : history.back())
              << ", context length: " << chat.get_current_context_length() << std::endl;
    std::cout << chat.show_profile() << std::endl;
}

int main(int argc, char* argv[]) {
    arg_utils::po::options_description desc("Allowed options");
    arg_utils::po::variables_map vm;
    desc.add_options()("model,m", arg_utils::po::value<std::string>()->default_value("bonsai:8b"), "Model tag");
    desc.add_options()("Length,l", arg_utils::po::value<int>()->default_value(256), "Max generated tokens per turn");
    desc.add_options()("Preemption,p", arg_utils::po::value<bool>()->default_value(false), "Preemption");
    arg_utils::po::store(arg_utils::po::parse_command_line(argc, argv, desc), vm);

    std::string tag = vm["model"].as<std::string>();
    int length = vm["Length"].as<int>();
    bool preemption = vm["Preemption"].as<bool>();
    std::cout << "Model: " << tag << std::endl;
    std::string exe_dir = utils::get_executable_directory();
    std::string model_dir = utils::get_models_directory();
    std::string model_list_path = exe_dir + "/model_list.json";
    model_list model_list(model_list_path, model_dir);

    header_print("info", "Initializing chat model...");
    std::string model_path = model_list.get_model_path(tag);
    nlohmann::json model_info = model_list.get_model_info(tag).second;
    std::cout << "Model path: " << model_path << std::endl;

    std::unique_ptr<AutoModel> chat = std::make_unique<Bonsai>(&npu_device_global);
    npu_device_global = flm_rt::device(0);
    chat->load_model(model_path, model_info, -1, preemption);
    header_print("info", "Model loaded");
    chat->set_topk(1);

    // Turn 1: a pure prompt, as `flm run` sends it.
    lm_uniform_input_t input;
    input.prompt = "My name is Ada and I live in Lisbon. In one sentence, what is Lisbon known for?";
    std::cout << "Prompt: " << input.prompt << std::endl << "Response: " << std::endl;
    chat_meta_info_t meta_info;
    chat->start_total_timer();
    chat->insert(meta_info, input);
    std::string answer = chat->generate(meta_info, length, std::cout);
    chat->stop_total_timer();
    report_turn(*chat, meta_info);

    // Turn 2: the whole conversation, as `flm serve` sends it on a prompt-cache
    // hit. restore() rewinds to the end of turn 1's prompt, so only the
    // assistant reply and the new user turn should be prefilled.
    lm_uniform_input_t follow_up;
    follow_up.messages = nlohmann::ordered_json::array();
    follow_up.messages.push_back({ {"role", "user"}, {"content", input.prompt} });
    follow_up.messages.push_back({ {"role", "assistant"}, {"content", answer} });
    follow_up.messages.push_back({ {"role", "user"}, {"content", "What is my name, and which city did I mention?"} });
    std::cout << "Prompt: " << follow_up.messages.back()["content"].get<std::string>() << std::endl << "Response: " << std::endl;
    chat_meta_info_t meta_info2;
    meta_info2.restore_allowed = true;
    chat->start_total_timer();
    chat->insert(meta_info2, follow_up);
    chat->generate(meta_info2, length, std::cout);
    chat->stop_total_timer();
    report_turn(*chat, meta_info2);

    // Turn 3: a fresh conversation.
    chat->clear_context();
    lm_uniform_input_t fresh;
    fresh.prompt = "What is 17 * 23? Answer briefly.";
    std::cout << "Prompt: " << fresh.prompt << std::endl << "Response: " << std::endl;
    chat_meta_info_t meta_info3;
    chat->start_total_timer();
    chat->insert(meta_info3, fresh);
    chat->generate(meta_info3, length, std::cout);
    chat->stop_total_timer();
    report_turn(*chat, meta_info3);

    return 0;
}

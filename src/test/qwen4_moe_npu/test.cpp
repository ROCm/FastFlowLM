// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file test.cpp
/// \brief Standalone harness for Qwen4_MOE (text-only v1)
/// \note Exercises three turns in short mode:
///       1. CLI-style prompt (thinking off)
///       2. REST-style follow-up on the same context (restore_allowed = true, prefix cache hit)
///       3. clear_context() + fresh prompt with thinking on
///       And an optional long-prompt prefill/decode mode (--Short 0).

#include <iostream>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#define NOMINMAX
#ifdef __WINDOWS__
#include <windows.h>
#endif
#include "utils/utils.hpp"
#include "utils/vm_args.hpp"
#include "AutoModel/modeling_qwen4_moe.hpp"
#include "AutoModel/flm_backend.hpp"
#include "models/qwen4_moe/flm/aie2p/qwen4_moe_npu.hpp"
#include "model_list.hpp"

flm_rt::device npu_device_global;

/// \note builtin_backends.cpp names every engine and so links every prebuilt
///       library; this harness registers just the one it drives.
namespace flm::backend {
void register_builtin_backends(BackendRegistry& registry) {
    registry.register_backend("qwen4-moe", kFlmBackendId, flm_factory<qwen4_moe_npu>());
}
}  // namespace flm::backend

static void report_turn(AutoModel& chat, const chat_meta_info_t& meta_info) {
    const std::vector<int> history = chat.get_history().second;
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
#ifdef __WINDOWS__
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
#endif

    arg_utils::po::options_description desc("Allowed options");
    arg_utils::po::variables_map vm;
    desc.add_options()
        ("model,m", arg_utils::po::value<std::string>()->default_value("qwen4-moe:35b-a3b"), "Model tag")
        ("Short,s", arg_utils::po::value<bool>()->default_value(true), "Short 3-turn prompt test")
        ("Length,l", arg_utils::po::value<int>()->default_value(256), "Max generated tokens per turn")
        ("Preemption,p", arg_utils::po::value<bool>()->default_value(false), "Preemption");
    arg_utils::po::store(arg_utils::po::parse_command_line(argc, argv, desc), vm);
    arg_utils::po::notify(vm);

    const std::string tag = vm["model"].as<std::string>();
    const bool short_prompt = vm["Short"].as<bool>();
    const int length = vm["Length"].as<int>();
    const bool preemption = vm["Preemption"].as<bool>();

    std::cout << "Model: " << tag << std::endl;
    const std::string exe_dir = utils::get_executable_directory();
    const std::string model_dir = utils::get_models_directory();
    const std::string model_list_path = exe_dir + "/model_list.json";
    model_list model_list(model_list_path, model_dir);

    header_print("info", "Initializing chat model...");
    const std::string model_path = model_list.get_model_path(tag);
    const nlohmann::json model_info = model_list.get_model_info(tag).second;
    std::cout << "Model path: " << model_path << std::endl;

    std::unique_ptr<AutoModel> chat = std::make_unique<Qwen4_MOE>(&npu_device_global);
    npu_device_global = flm_rt::device(0);

    chat->load_model(model_path, model_info, -1, preemption);
    header_print("info", "Model loaded");
    chat->set_topk(1);
    chat->configure_parameter("enable_think", false);

    if (short_prompt) {
        // Turn 1: CLI-style prompt with thinking off.
        lm_uniform_input_t input;
        input.prompt = "My name is Ada and I live in Lisbon. In one sentence, what is Lisbon known for?";
        std::cout << "Prompt: " << input.prompt << std::endl << "Response: " << std::endl;
        chat_meta_info_t meta_info;
        chat->start_total_timer();
        chat->insert(meta_info, input);
        const std::string answer = chat->generate(meta_info, length, std::cout);
        chat->stop_total_timer();
        report_turn(*chat, meta_info);

        // Turn 2: REST-style follow-up reusing the cached prefix from Turn 1.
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

        // Turn 3: Fresh context with thinking enabled.
        chat->clear_context();
        chat->configure_parameter("enable_think", true);
        lm_uniform_input_t fresh;
        fresh.prompt = "What is 17 * 23? Answer briefly.";
        std::cout << "Prompt: " << fresh.prompt << std::endl << "Response: " << std::endl;
        chat_meta_info_t meta_info3;
        chat->start_total_timer();
        chat->insert(meta_info3, fresh);
        chat->generate(meta_info3, 4 * length, std::cout);
        chat->stop_total_timer();
        report_turn(*chat, meta_info3);
    } else {
        std::ifstream file("../../../tb_files/8k.txt", std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Failed to open prompt file ../../../tb_files/8k.txt" << std::endl;
            return 1;
        }
        lm_uniform_input_t long_input;
        file.seekg(0, std::ios::end);
        long_input.prompt.resize(static_cast<size_t>(file.tellg()));
        file.seekg(0, std::ios::beg);
        file.read(long_input.prompt.data(), static_cast<std::streamsize>(long_input.prompt.size()));
        file.close();

        chat_meta_info_t meta_info;
        chat->start_total_timer();
        chat->insert(meta_info, long_input);
        chat->generate(meta_info, 32, std::cout);
        chat->stop_total_timer();
        report_turn(*chat, meta_info);
    }

    return 0;
}

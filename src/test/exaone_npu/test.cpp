// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <iostream>
#define NOMINMAX
#ifdef __WINDOWS__
#include <windows.h>
#endif
#include "utils/utils.hpp"
#include "utils/vm_args.hpp"
#include "AutoModel/modeling_exaone.hpp"
#include "AutoModel/flm_backend.hpp"
#include "models/exaone/flm/aie2p/exaone_npu.hpp"
#include "model_list.hpp"

flm_rt::device npu_device_global;

/// \note builtin_backends.cpp names every engine and so links every prebuilt
///       library; this harness registers just the one it drives.
namespace flm::backend {
void register_builtin_backends(BackendRegistry& registry) {
    registry.register_backend("exaone", kFlmBackendId, flm_factory<exaone_npu>());
}
}  // namespace flm::backend

static void ask(Exaone& chat, const std::string& prompt) {
    chat_meta_info_t meta_info;
    lm_uniform_input_t input;
    input.prompt = prompt;
    std::cout << "Prompt: " << prompt << std::endl << "Response: ";
    chat.start_total_timer();
    chat.generate_with_prompt(meta_info, input, 256, std::cout);
    chat.stop_total_timer();
    std::cout << std::endl << chat.show_profile() << std::endl;
}

int main(int argc, char* argv[]) {
#ifdef __WINDOWS__
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    arg_utils::po::options_description desc("Allowed options");
    arg_utils::po::variables_map vm;
    desc.add_options()("model,m", arg_utils::po::value<std::string>()->default_value("exaone3.5-q80:2.4b"), "Model tag");
    desc.add_options()("Preemption,p", arg_utils::po::value<bool>()->default_value(false), "Preemption");
    arg_utils::po::store(arg_utils::po::parse_command_line(argc, argv, desc), vm);

    const std::string tag = vm["model"].as<std::string>();
    const bool preemption = vm["Preemption"].as<bool>();
    std::cout << "Model: " << tag << std::endl;

    std::string list_path = utils::find_model_list(false);
    std::string models_dir = utils::get_models_directory();
    model_list list(list_path, models_dir);
    const std::string model_path = list.get_model_path(tag);
    const nlohmann::json model_info = list.get_model_info(tag).second;
    std::cout << "Model path: " << model_path << std::endl;

    npu_device_global = flm_rt::device(0);
    Exaone chat(&npu_device_global);
    chat.load_model(model_path, model_info, -1, preemption);
    chat.set_topk(1);

    ask(chat, "What is the capital of France?");
    ask(chat, "How far is it from Seoul?");
    chat.clear_context();
    ask(chat, "대한민국의 수도는 어디인가요?");

    return 0;
}

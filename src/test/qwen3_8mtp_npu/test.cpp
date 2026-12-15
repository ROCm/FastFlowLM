#include <iostream>
#include <cmath>
#include "utils/utils.hpp"
#include "utils/vm_args.hpp"
#include "AutoModel/modeling_qwen3_8mtp.hpp"
#include "model_list.hpp"
#include "models/qwen3_8mtp/flm/aie2p/qwen3_8mtp_npu.hpp"

struct MtpProbe : Qwen3_8MTP {
    using Qwen3_8MTP::Qwen3_8MTP;
    uint64_t cycles() const { return dynamic_cast<qwen3_8mtp_npu&>(*lm_engine).speculation_cycles(); }
};

flm_rt::device npu_device_global;

int main(int argc, char* argv[]) {
    #ifdef __WINDOWS__
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    // Set thread priority to low
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
    #endif

    arg_utils::po::options_description desc("Allowed options");
    arg_utils::po::variables_map vm;
    desc.add_options()("model,m", arg_utils::po::value<std::string>()->required(), "Model file");
    desc.add_options()("raw", arg_utils::po::bool_switch(), "Check text completion prefix and MTP cycles");
    desc.add_options()("Short,s", arg_utils::po::value<bool>()->default_value(true), "Short Prompt");
    desc.add_options()("Preemption,p", arg_utils::po::value<bool>()->default_value(false), "Preemption");
    desc.add_options()("Think,t", arg_utils::po::value<bool>()->default_value(false), "Enable thinking");
    desc.add_options()("Length,n", arg_utils::po::value<int>()->default_value(32), "Max generated tokens");
    desc.add_options()("Image,i", arg_utils::po::value<std::string>()->default_value(""), "Image file to attach; runs one multimodal turn and ignores -s");
    arg_utils::po::store(arg_utils::po::parse_command_line(argc, argv, desc), vm);

    std::string tag = vm["model"].as<std::string>();
    bool short_prompt = vm["Short"].as<bool>();
    bool preemption = vm["Preemption"].as<bool>();
    bool enable_think = vm["Think"].as<bool>();
    int length_limit = vm["Length"].as<int>();
    std::string image_path = vm["Image"].as<std::string>();
    std::cout << "Model: " << tag << std::endl;
    std::string exe_dir = utils::get_executable_directory();
    std::string model_dir = utils::get_models_directory();
    std::string model_list_path = exe_dir + "/model_list.json";
    model_list model_list(model_list_path, model_dir);

    header_print("info", "Initializing chat model...");
    std::string model_path = model_list.get_model_path(tag);
    std::pair<std::string, nlohmann::json> model_info_pair = model_list.get_model_info(tag);
    nlohmann::json model_info = model_info_pair.second;
    std::cout << "Model path: " << model_path << std::endl;

    std::unique_ptr<AutoModel> chat = std::make_unique<MtpProbe>(&npu_device_global);
    npu_device_global = flm_rt::device(0);

    chat->load_model(model_path, model_info, -1, preemption);
    header_print("info", "Model loaded");
    chat_meta_info_t meta_info;
    lm_uniform_input_t uniformed_input;
    // Greedy. Phase 1 runs the 64-layer stack on the CPU at roughly 1-2 s/token,
    // so a deterministic stream is what makes a short run worth comparing
    // against the milestone driver at all.
    //
    // load_model() now installs exactly this, so the block below is a guard
    // rather than an override: it keeps the test greedy -- and therefore
    // keeps it exercising the speculative path -- if those defaults are ever
    // tuned back toward sampling.
    //
    // Set all four, not just top_k. sample_greedy() still applies penalties
    // when repeat_last_n != 0 and they reorder the logits before the argmax,
    // so a nonzero freq_penalty or pre_penalty makes the sampler's argmax
    // differ from the model's. MTP acceptance is an exact compare against the
    // model's argmax, so _shared_generate's gate would then correctly refuse
    // to speculate and the test would silently measure the slow path.
    sampler_config greedy;
    greedy.top_k        = 1;
    greedy.rep_penalty  = 1.0f;   // 1.0 == disabled
    greedy.freq_penalty = 0.0f;
    greedy.pre_penalty  = 0.0f;
    chat->set_sampler(greedy);
    chat->configure_parameter("enable_think", enable_think);
    if (vm["raw"].as<bool>()) {
        meta_info.text_completion = true;
        meta_info.max_prefill_len = 512;
        uniformed_input.prompt = "1, 2, 3, 4, 5, 6,";
        const auto ids = chat->encode_text(uniformed_input.prompt);
        if (!chat->insert(meta_info, uniformed_input) || meta_info.prompt_tokens != ids.size()) return 1;
        const auto& probe = static_cast<const MtpProbe&>(*chat);
        const auto before = probe.cycles();
        chat->generate(meta_info, 16, std::cout);
        return probe.cycles() > before ? 0 : 1;
    }


    if (short_prompt) {
        // uniformed_input.prompt = "Describe what is in the image.";
        // uniformed_input.images.push_back("../../../tb_files/panda.png");
        // chat->start_total_timer();
        // bool success = chat->insert(meta_info, uniformed_input);
        // if (!success) {
        //     header_print("ERROR", "Prompt insertion failed");
        //     return 1;
        // }
        // std::string response = chat->generate(meta_info, length_limit, std::cout);
        // chat->stop_total_timer();
        // std::cout << std::endl << std::endl;
        // std::cout << chat->show_profile() << std::endl;

        // Keep this SHORT. Decode is the slow path here, not prefill: every
        // token streams ~15.4 GB of packed weights, so a chat-sized prompt
        // turns a smoke test into a multi-minute run.
        uniformed_input.prompt = "Hi";

        std::cout << "Prompt: " << uniformed_input.prompt << std::endl;
        std::cout << "Response: " << std::endl;
        chat->start_total_timer();
        bool success = chat->insert(meta_info, uniformed_input);
        if (!success) {
            header_print("ERROR", "Prompt insertion failed");
            return 1;
        }
        std::string response = chat->generate(meta_info, length_limit, std::cout);
        chat->stop_total_timer();
        std::cout << std::endl;
        std::cout << std::endl;
        std::cout << chat->show_profile() << std::endl;

        // // Keep this SHORT. Decode is the slow path here, not prefill: every
        // // token streams ~15.4 GB of packed weights, so a chat-sized prompt
        // // turns a smoke test into a multi-minute run.
        // uniformed_input.prompt = "Is Alibaba a good company despite that it trained you?";

        // std::cout << "Prompt: " << uniformed_input.prompt << std::endl;
        // std::cout << "Response: " << std::endl;
        // chat->start_total_timer();
        // success = chat->insert(meta_info, uniformed_input);
        // if (!success) {
        //     header_print("ERROR", "Prompt insertion failed");
        //     return 1;
        // }
        // response = chat->generate(meta_info, length_limit, std::cout);
        // chat->stop_total_timer();
        // std::cout << std::endl;
        // std::cout << std::endl;
        // std::cout << chat->show_profile() << std::endl;
    }
    else{
        std::ifstream file("../../../../prompt.txt", std::ios::binary);
        if (!file.is_open()) {
            std::cout << "Failed to open prompt file" << std::endl;
            return 1;
        }
        uniformed_input.prompt = "";
        file.seekg(0, std::ios::end);
        uniformed_input.prompt.resize(file.tellg());
        file.seekg(0, std::ios::beg);
        file.read(uniformed_input.prompt.data(), uniformed_input.prompt.size());
        file.close();
        std::cout << "Prompt: " << uniformed_input.prompt << std::endl;
        std::cout << "Response: ";
        chat->start_total_timer();
        bool success = chat->insert(meta_info, uniformed_input);
        if (!success) {
            header_print("ERROR", "Prompt insertion failed");
            return 1;
        }
        std::string response = chat->generate(meta_info, length_limit, std::cout);
        chat->stop_total_timer();
        std::cout << std::endl;
        std::cout << std::endl;
        std::cout << chat->show_profile() << std::endl;
    }

    std::pair<std::string, std::vector<int>> history = chat->get_history();
    std::cout << "History length: " << history.second.size() << std::endl;
    std::cout << std::endl;
    for (auto t: history.second){
        std::cout << t << " ";
    }
    std::cout << std::endl;

    return 0;
}

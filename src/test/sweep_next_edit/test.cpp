/// \file test.cpp
/// \brief standalone harness for SweepNextEdit
/// \note Turn 1: a raw prompt; the answer must equal the expected text and stop at <|file_sep|> or
///       <|endoftext|>. Without --prompt-file the prompt is the example of the model card's run_model.py and
///       the expected text is the greedy answer of transformers (fp32) on the same weights (one per size).
///       Turn 2: turn 1's prompt + answer + a new file header as one user message; the prompt cache must reuse
///       turn 1's tokens. Turn 3: clear_context() and the same text again; the answer must equal turn 2's for
///       the card example. A long --prompt-file prompt may run turn 2's new tokens and turn 3's whole prompt
///       through different attention paths (host / NPU), so there a different answer is only a warning.
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include "utils/utils.hpp"
#include "utils/vm_args.hpp"
#include "AutoModel/modeling_sweep_next_edit.hpp"
#include "AutoModel/flm_backend.hpp"
#include "models/sweep_next_edit/flm/aie2p/sweep_next_edit_npu.hpp"
#include "model_list.hpp"

flm_rt::device npu_device_global;

/// \note builtin_backends.cpp names every engine and so links every prebuilt
///       library; this harness registers just the one it drives.
namespace flm::backend {
void register_builtin_backends(BackendRegistry& registry) {
    registry.register_backend("sweep-next-edit", kFlmBackendId, flm_factory<sweep_next_edit_npu>());
}
}  // namespace flm::backend

static const char* kCardPrompt = R"SNE(<|file_sep|>utils.py
def get_time_of_day():
    from datetime import datetime
    hour = datetime.now().hour
    if hour < 12:
        return "morning"
    elif hour < 18:
        return "afternoon"
    else:
        return "evening"

<|file_sep|>greet.py.diff
original:
def greet():
    print("Hello!")
updated:
def greet(name):
    print(f"Hello, {name}!")
<|file_sep|>original/greet.py
def greet(name):
    print(f"Hello, {name}!")

greet("Alice")
<|file_sep|>current/greet.py
from utils import get_time_of_day

def greet(name):
    print(f"Hello, {name}!")

greet("Alice")
<|file_sep|>updated/greet.py)SNE";

static const char* kCardAnswer1_5b = R"SNE(
from utils import get_time_of_day

def greet(name):
    time_of_day = get_time_of_day()
    print(f"Hello, {name}! Good {time_of_day}.")

greet("Alice")
)SNE";

static const char* kCardAnswer0_5b = R"SNE(
from utils import get_time_of_day

def greet(name):
    print(f"Hello, {name}!")

greet("Alice")
)SNE";

static std::string card_answer(const std::string& tag) {
    if (tag == "sweep-next-edit:0.5b") return kCardAnswer0_5b;
    if (tag == "sweep-next-edit:1.5b") return kCardAnswer1_5b;
    throw std::runtime_error("No card answer for " + tag + "; pass --prompt-file and --expect-file");
}

static std::string read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open " + path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

static bool stopped_at_eos(const chat_meta_info_t& meta_info) {
    return meta_info.stop_reason == EOT_DETECTED;
}

static void report_turn(AutoModel& model, const chat_meta_info_t& meta_info) {
    std::cout << std::endl;
    std::cout << "prompt_tokens: " << meta_info.prompt_tokens
              << ", cached_prompt_tokens: " << meta_info.cached_prompt_tokens
              << ", generated_tokens: " << meta_info.generated_tokens
              << ", stop_reason: " << stop_reason_to_string(meta_info.stop_reason) << std::endl;
    std::cout << model.show_profile() << std::endl;
}

int main(int argc, char* argv[]) {
    arg_utils::po::options_description desc("Allowed options");
    arg_utils::po::variables_map vm;
    desc.add_options()("model,m", arg_utils::po::value<std::string>()->default_value("sweep-next-edit:1.5b"), "Model tag");
    desc.add_options()("Length,l", arg_utils::po::value<int>()->default_value(512), "Max generated tokens per turn");
    desc.add_options()("prompt-file", arg_utils::po::value<std::string>()->default_value(""), "Prompt text; empty = the model card example");
    desc.add_options()("expect-file", arg_utils::po::value<std::string>()->default_value(""), "Expected answer text; empty = no text check with --prompt-file");
    desc.add_options()("Preemption,p", arg_utils::po::value<bool>()->default_value(false), "Preemption");
    arg_utils::po::store(arg_utils::po::parse_command_line(argc, argv, desc), vm);

    const std::string tag = vm["model"].as<std::string>();
    const int length = vm["Length"].as<int>();
    std::string prompt = kCardPrompt;
    std::string expected;
    if (vm["prompt-file"].as<std::string>().empty()) {
        expected = card_answer(tag);
    } else {
        prompt = read_file(vm["prompt-file"].as<std::string>());
        expected = vm["expect-file"].as<std::string>().empty() ? "" : read_file(vm["expect-file"].as<std::string>());
    }
    std::cout << "Model: " << tag << std::endl;

    std::string exe_dir = utils::get_executable_directory();
    std::string model_dir = utils::get_models_directory();
    std::string model_list_path = exe_dir + "/model_list.json";
    model_list model_list(model_list_path, model_dir);
    std::string model_path = model_list.get_model_path(tag);
    nlohmann::json model_info = model_list.get_model_info(tag).second;
    std::cout << "Model path: " << model_path << std::endl;

    std::unique_ptr<AutoModel> model = std::make_unique<SweepNextEdit>(&npu_device_global);
    npu_device_global = flm_rt::device(0);
    model->load_model(model_path, model_info, -1, vm["Preemption"].as<bool>());
    header_print("info", "Model loaded, context " << model->get_max_length());

    int failures = 0;
    auto check = [&](const std::string& name, const std::string& answer, const chat_meta_info_t& meta_info) {
        if (!stopped_at_eos(meta_info)) {
            ++failures;
            header_print("FAIL", name << ": did not stop at <|file_sep|> or <|endoftext|>");
        }
        if (!expected.empty() && answer != expected) {
            ++failures;
            header_print("FAIL", name << ": answer differs from the expected text");
        }
    };

    // Turn 1: the raw prompt, as POST /v1/completions sends it; the prompt cache saves it.
    lm_uniform_input_t raw;
    raw.prompt = prompt;
    chat_meta_info_t meta_info1;
    meta_info1.restore_allowed = true;
    model->start_total_timer();
    model->insert(meta_info1, raw);
    std::cout << "Turn 1 answer:" << std::endl;
    std::string answer1 = model->generate(meta_info1, length, std::cout);
    model->stop_total_timer();
    report_turn(*model, meta_info1);
    check("turn 1", answer1, meta_info1);

    // Turn 2: turn 1's prompt and answer and a new file header, as one user message. The
    // template only joins message contents, and the prompt cache restores turn 1's snapshot (K/V rows with
    // the K shift of their positions), so only the new tokens are prefilled.
    const std::string extended = prompt + answer1 + "<|file_sep|>test_greet.py\n";
    const int short_length = std::min(length, 64);
    lm_uniform_input_t as_message;
    as_message.messages = nlohmann::ordered_json::array();
    as_message.messages.push_back({ {"role", "user"}, {"content", extended} });
    chat_meta_info_t meta_info2;
    meta_info2.restore_allowed = true;
    model->start_total_timer();
    model->insert(meta_info2, as_message);
    std::cout << "Turn 2 answer:" << std::endl;
    std::string answer2 = model->generate(meta_info2, short_length, std::cout);
    model->stop_total_timer();
    report_turn(*model, meta_info2);
    if (meta_info2.cached_prompt_tokens < meta_info1.prompt_tokens) {
        ++failures;
        header_print("FAIL", "turn 2: " << meta_info2.cached_prompt_tokens << " prompt tokens reused, turn 1's prompt had " << meta_info1.prompt_tokens);
    }

    // Turn 3: the same text in a fresh context, nothing reused: the same answer as turn 2.
    model->clear_context();
    lm_uniform_input_t fresh;
    fresh.prompt = extended;
    chat_meta_info_t meta_info3;
    model->start_total_timer();
    model->insert(meta_info3, fresh);
    std::cout << "Turn 3 answer:" << std::endl;
    std::string answer3 = model->generate(meta_info3, short_length, std::cout);
    model->stop_total_timer();
    report_turn(*model, meta_info3);
    if (meta_info3.cached_prompt_tokens != 0) {
        ++failures;
        header_print("FAIL", "turn 3: " << meta_info3.cached_prompt_tokens << " prompt tokens reused after clear_context()");
    }
    if (meta_info3.prompt_tokens != meta_info2.prompt_tokens) {
        ++failures;
        header_print("FAIL", "turn 3: " << meta_info3.prompt_tokens << " prompt tokens, turn 2 had " << meta_info2.prompt_tokens);
    }
    if (answer3 != answer2) {
        if (vm["prompt-file"].as<std::string>().empty()) {
            ++failures;
            header_print("FAIL", "turn 3: answer differs from turn 2 (restored prefix vs fresh prefill)");
        } else {
            header_print("WARN", "turn 3: answer differs from turn 2 (restored prefix vs fresh prefill, may differ in attention path)");
        }
    }

    if (failures) {
        header_print("FAIL", failures << " check(s) failed");
        return 1;
    }
    header_print("info", "all checks passed");
    return 0;
}

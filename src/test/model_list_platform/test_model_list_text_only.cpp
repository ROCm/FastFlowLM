/// \file test_model_list_text_only.cpp
/// \brief The shipped catalog as a text-only build (FLM_ENABLE_AUDIO=OFF, so FLM_NO_AUDIO) reads it
#include "model_list.hpp"
#include "../phi4_core/test_support.hpp"

#include <fstream>
#include <string>

static_assert(!flm::kBuildHasAudio, "build this test with FLM_NO_AUDIO");

namespace {

model_list open_text_only() {
    std::string path = FLM_TEST_MODEL_LIST_PATH;
    std::string exe_dir = ".";
    return model_list(path, exe_dir, "aie2p", {"flm"});
}

nlohmann::json shipped_catalog() {
    std::ifstream in(FLM_TEST_MODEL_LIST_PATH);
    return nlohmann::json::parse(in);
}

void test_speech_to_text_models_are_left_out() {
    auto models = open_text_only();
    const nlohmann::json catalog = shipped_catalog();
    int left_out = 0;
    for (const auto& [model_type, sizes] : catalog.at("models").items()) {
        for (const auto& [size, entry] : sizes.items()) {
            const std::string family = entry.at("details").at("family").get<std::string>();
            if (!flm::is_transcription_only_family(family)) continue;
            const std::string tag = model_type + ":" + size;
            TEST_REQUIRE(!models.is_model_supported(tag));
            TEST_REQUIRE(models.is_audio_model_left_out(tag));
            TEST_REQUIRE(models.is_audio_model_left_out(model_type));
            ++left_out;
        }
    }
    TEST_REQUIRE(left_out >= 5);
    TEST_REQUIRE(models.is_audio_model_left_out("whisper-v3:turbo"));
    TEST_REQUIRE(models.is_audio_model_left_out("whisper:medium"));
    TEST_REQUIRE(models.is_audio_model_left_out("r2t2"));
    TEST_REQUIRE(models.is_audio_model_left_out("cohere-transcribe2:nano"));
    TEST_REQUIRE(models.is_audio_model_left_out("parakeet-tdt-v2:0.6b"));
    TEST_REQUIRE(models.is_audio_model_left_out("parakeet-tdt-v3:0.6b"));
    TEST_REQUIRE(!models.is_audio_model_left_out("llama3.2:1b"));
    TEST_REQUIRE(models.is_model_supported("llama3.2:1b"));
    TEST_REQUIRE(models.is_model_supported("embed-gemma:300m"));
}

void test_chat_models_keep_everything_but_audio() {
    auto models = open_text_only();
    for (const char* tag : {"gemma4-it:e2b", "gemma4-it:e4b", "gemma4-it:12b"}) {
        TEST_REQUIRE(models.is_model_supported(tag));
        const auto info = models.get_model_info(tag).second;
        TEST_REQUIRE(info.at("asr") == false);
        TEST_REQUIRE(info.at("vlm") == true);
        const auto record = model_list::capabilities_of(info);
        TEST_REQUIRE(record.completion && record.vision && !record.audio);
    }
    for (const auto& model : models.get_all_models_openai().at("data")) {
        for (const auto& input : model.at("architecture").at("input_modalities")) {
            TEST_REQUIRE(input != "audio");
        }
    }
}

void test_a_local_speech_model_is_refused() {
    auto models = open_text_only();
    const nlohmann::json entry = {{"name", "/models/whisper"}, {"details", {{"family", "whisper"}}}};
    RequireContains(RequireThrows([&] { models.add_local_model("my-whisper", "local", entry); }),
                    "FLM_ENABLE_AUDIO=OFF");
}

}  // namespace

int main() {
    RunTest(test_speech_to_text_models_are_left_out, "speech-to-text models are left out");
    RunTest(test_chat_models_keep_everything_but_audio, "chat models keep everything but audio");
    RunTest(test_a_local_speech_model_is_refused, "a local speech model is refused");
    std::cout << "All model_list text-only tests passed\n";
    return 0;
}

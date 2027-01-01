/// \file builtin_frontends.cpp
/// \brief Causal-generation frontends shipped with FastFlowLM
#include "AutoModel/model_frontend.hpp"

#include "AutoModel/modeling_exaone.hpp"
#include "AutoModel/modeling_gemma3.hpp"
#include "AutoModel/modeling_gemma3_text.hpp"
#include "AutoModel/modeling_gemma4_12b.hpp"
#include "AutoModel/modeling_gemma4_moe.hpp"
#include "AutoModel/modeling_gemma4e.hpp"
#include "AutoModel/modeling_gpt_oss.hpp"
#include "AutoModel/modeling_hunyuan.hpp"
#include "AutoModel/modeling_hy_memory.hpp"
#include "AutoModel/modeling_inkling2.hpp"
#include "AutoModel/modeling_lfm2.hpp"
#include "AutoModel/modeling_lfm3.hpp"
#include "AutoModel/modeling_llama3.hpp"
#include "AutoModel/modeling_minicpm5.hpp"
#include "AutoModel/modeling_flint.hpp"
#include "AutoModel/modeling_muse_glimmer.hpp"
#include "AutoModel/modeling_qwen4.hpp"
#include "AutoModel/modeling_minicpm_ocr.hpp"
#include "AutoModel/modeling_minicpm_v.hpp"
#include "AutoModel/modeling_minicpm_v_moe.hpp"
#include "AutoModel/modeling_minicpm_v_bf16.hpp"
#include "AutoModel/modeling_minicpm_v_q80.hpp"
#include "AutoModel/modeling_nanbeige.hpp"
#include "AutoModel/modeling_bonsai.hpp"
#include "AutoModel/modeling_bonsai27b.hpp"
#include "AutoModel/modeling_phi4.hpp"
#include "AutoModel/modeling_qwen2.hpp"
#include "AutoModel/modeling_qwen2vl.hpp"
#include "AutoModel/modeling_qwen3.hpp"
#include "AutoModel/modeling_qwen3_5_omni.hpp"
#include "AutoModel/modeling_qwen3_5vl.hpp"
#include "AutoModel/modeling_qwen3_6_moe.hpp"
#include "AutoModel/modeling_qwen3_8mtp.hpp"
#include "AutoModel/modeling_qwen3_reranker.hpp"
#ifndef FLM_NO_AUDIO
#include "AutoModel/modeling_qwen3_asr.hpp"
#endif
#include "AutoModel/modeling_qwen3vl.hpp"
#include "AutoModel/modeling_sweep_next_edit.hpp"
#include "AutoModel/modeling_template_chat.hpp"

#include "AutoEmbeddingModel/modeling_gemma_embedding.hpp"
#include "AutoEmbeddingModel/modeling_embedding_gemma2.hpp"
#include "AutoEmbeddingModel/modeling_bert_embedding.hpp"

#include "device_runtime.hpp"

#include <memory>

namespace flm::frontend {
namespace {

void DeleteHostFrontend(void*, void* frontend) {
    delete static_cast<AutoModel*>(frontend);
}

template <class Frontend>
void Register(FrontendRegistry& registry, const char* family) {
    registry.register_frontend(
        family,
        [](void* device) {
            return own_frontend(std::make_unique<Frontend>(
                static_cast<flm_rt::device*>(device)));
        });
}

}  // namespace

FrontendPtr own_frontend(std::unique_ptr<AutoModel> frontend) {
    return FrontendPtr(
        frontend.release(),
        FrontendDeleter{nullptr, DeleteHostFrontend, nullptr});
}

void register_builtin_frontends(FrontendRegistry& registry) {
    registry.register_embedding("embed-gemma", [](void* device) {
        return std::make_unique<Gemma_Embedding>(static_cast<flm_rt::device*>(device));
    });
    registry.register_embedding("embed-gemma2", [](void* device) {
        return std::make_unique<EmbeddingGemma2>(static_cast<flm_rt::device*>(device));
    });
    registry.register_embedding("bert-embed", [](void* device) {
        return std::make_unique<Bert_Embedding>(static_cast<flm_rt::device*>(device));
    });
    Register<Llama3>(registry, "llama3");
    Register<DeepSeek_r1_8b>(registry, "deepseek-r1");
    Register<DeepSeek_r1_0528_8b>(registry, "deepseek-r1-0528");
    Register<Qwen2>(registry, "qwen2");
    Register<Qwen2VL>(registry, "qwen2vl");
    Register<Qwen3>(registry, "qwen3");
    Register<Qwen3_IT>(registry, "qwen3-it");
    Register<Qwen3_TK>(registry, "qwen3-tk");
    Register<Qwen3_Reranker>(registry, "qwen3-reranker");
    Register<Qwen3VL>(registry, "qwen3vl");
    Register<Qwen3VL_Flash>(registry, "qwen3vl-flash");
    Register<Qwen3_5VL>(registry, "qwen3.5");
    Register<Qwen3_5VL>(registry, "qwen3.5-dflash2");   // the same frontend; it speculates when the engine loaded the drafter
    Register<Qwen3_5VL>(registry, "ornith1.5");
    Register<Qwen3_5VL>(registry, "ornith1.5-dflash");   // the same frontend; it speculates when the engine loaded the drafter
    Register<MiniCPM_V>(registry, "minicpm-v-4.7");
    Register<MiniCPM_V_MOE>(registry, "minicpm-v-4.7-moe");
    Register<MiniCPM_V_BF16>(registry, "minicpm-v-4.7-bf16");
    Register<MiniCPM_V_Q80>(registry, "minicpm-v-4.7-q80");
    Register<MiniCPM_OCR>(registry, "minicpm-ocr");
    Register<Qwen3_5_Omni>(registry, "qwen3.5-omni");
    Register<Qwen3_6_MOE>(registry, "qwen3.6-moe");
    Register<Qwen3_8MTP>(registry, "qwen3.8-mtp");
    Register<Qwen3_8DFlash2>(registry, "qwen3.8-dflash2");
#ifndef FLM_NO_AUDIO
    Register<Qwen3_ASR>(registry, "r2t2");
    Register<Qwen3_ASR>(registry, "qwen3-asr");
#endif
    Register<Gemma3>(registry, "gemma3");
    Register<Gemma3_Text_Only>(registry, "gemma3-text");
    Register<Gemma4e>(registry, "gemma4e");
    Register<Gemma4e_Flash>(registry, "gemma4e-flash");
    Register<Gemma4e_DFlash>(registry, "gemma4e-dflash");
    Register<Gemma4e_DFlash_Flash>(registry, "gemma4e-dflash-flash");
    Register<Gemma4_12B>(registry, "gemma4-12b");
    Register<Gemma4_Moe>(registry, "gemma4-moe");
    Register<GPT_OSS>(registry, "gpt-oss");
    Register<LFM2>(registry, "lfm2");
    Register<LFM2_5_TK>(registry, "lfm2.5-tk");
    Register<LFM3>(registry, "lfm3");
    Register<LFM3>(registry, "lfm3-dspark");
    Register<MiniCPM5>(registry, "minicpm5");
    Register<Flint>(registry, "flint1.1");
    Register<MuseGlimmer>(registry, "muse-glimmer1.5");
    Register<MuseGlimmer>(registry, "muse-glimmer1.5-dflash2");   // the same frontend; it speculates when the engine loaded the drafter
    Register<Qwen4>(registry, "qwen4");
    Register<Qwen4>(registry, "qwen4-dflash2");   // the same frontend; it speculates when the engine loaded the drafter
    Register<Nanbeige>(registry, "nanbeige");
    Register<Bonsai>(registry, "bonsai");
    Register<Bonsai27B>(registry, "bonsai-2.5");
    Register<Hunyuan>(registry, "hunyuan");
    Register<HyMemory>(registry, "hy-memory");
    Register<Inkling2>(registry, "inkling-2");
    Register<Inkling2>(registry, "inkling-2-dflash2");   // the same frontend; it speculates when the engine loaded the drafter
    Register<Phi4>(registry, "phi4");
    Register<SweepNextEdit>(registry, "sweep-next-edit");
    Register<Exaone>(registry, "exaone");
    Register<Laguna>(registry, "laguna");
    Register<NemotronH>(registry, "nemotron-h");
    Register<Step3_5>(registry, "step3.5");
}

}  // namespace flm::frontend

/// \file builtin_backends.cpp
/// \brief The backends this build ships, keyed by model family
/// \note One place knows both the family names from model_list.json and the
///       engine types behind them. Everything else goes through the registry.
/// \note Every family using the shared backend path registers the flm backend.
///       Only families with a corelib engine also register a core backend, and
///       only families with an OGA package an oga-hipep backend, each only when
///       this build has it.
#include "AutoModel/flm_backend.hpp"
#include "AutoModel/model_backend.hpp"
#include "models/exaone/flm/aie2p/exaone_npu.hpp"
#include "models/gemma/flm/aie2p/gemma_npu.hpp"
#include "models/gemma4_12b/flm/aie2p/gemma4_12b_npu.hpp"
#include "models/gemma4_moe/flm/aie2p/gemma4_moe_npu.hpp"
#include "models/gemma4e/flm/aie2p/gemma4e_npu.hpp"
#include "models/gemma4e_dflash/flm/aie2p/gemma4e_dflash.hpp"
#include "models/gemma4e_dflash_flash/flm/aie2p/gemma4e_dflash_flash.hpp"
#include "models/gemma4e_flash/flm/aie2p/gemma4e_flash.hpp"
#include "models/gemma_text/flm/aie2p/gemma_text_npu.hpp"
#include "models/gpt_oss/flm/aie2p/gpt_oss_npu.hpp"
#include "models/hunyuan/flm/aie2p/hunyuan_npu.hpp"
#include "models/flint/flm/aie2p/flint_npu.hpp"
#include "models/muse_glimmer/flm/aie2p/muse_glimmer_npu.hpp"
#include "models/hy_mem/flm/aie2p/hy_mem_npu.hpp"
#include "models/inkling2/flm/aie2p/inkling2_npu.hpp"
#include "models/lfm2/flm/aie2p/lfm2_npu.hpp"
#include "models/lfm3/flm/aie2p/lfm3_npu.hpp"
#include "models/llama/flm/aie2p/llama_npu.hpp"
#include "models/minicpm5_moe/flm/aie2p/minicpm5_moe_npu.hpp"
#include "models/minicpm_ocr/flm/aie2p/minicpm_ocr_npu.hpp"
#include "models/minicpm_v_4_7/flm/aie2p/minicpm_v_4_7_npu.hpp"
#include "models/minicpm_v_4_7_moe/flm/aie2p/minicpm_v_4_7_moe_npu.hpp"
#include "models/minicpm_v_4_7_bf16/flm/aie2p/minicpm_v_4_7_bf16_npu.hpp"
#include "models/minicpm_v_4_7_q80/flm/aie2p/minicpm_v_4_7_q80_npu.hpp"
#include "models/nanbeige/flm/aie2p/nanbeige_npu.hpp"
#include "models/bonsai/flm/aie2p/bonsai_npu.hpp"
#include "models/bonsai27b/flm/aie2p/bonsai27b_npu.hpp"
#include "models/phi4/flm/aie2p/phi4_npu.hpp"
#include "models/qwen2/flm/aie2p/qwen2_npu.hpp"
#include "models/qwen2vl/flm/aie2p/qwen2vl_npu.hpp"
#include "models/qwen3/flm/aie2p/qwen3_npu.hpp"
#include "models/qwen3_rerank/flm/aie2p/qwen3_rerank_npu.hpp"
#include "models/qwen3_5vl/flm/aie2p/qwen3_5vl_npu.hpp"
#include "models/qwen3_6_moe/flm/aie2p/qwen3_6_moe_npu.hpp"
#include "models/qwen3_8mtp/flm/aie2p/qwen3_8mtp_npu.hpp"
#ifndef FLM_NO_AUDIO
#include "models/qwen3_asr/flm/aie2p/qwen3_asr_npu.hpp"
#endif
#include "models/qwen3vl/flm/aie2p/qwen3vl_npu.hpp"
#include "models/qwen3vl_flash/flm/aie2p/qwen3vl_flash.hpp"
#include "models/qwen4_moe/flm/aie2p/qwen4_moe_npu.hpp"
#include "models/sweep_next_edit/flm/aie2p/sweep_next_edit_npu.hpp"

#if defined(FLM_MINICPM_V_FAKE_ENGINE)
#include "AutoModel/minicpm_v_q80_fake_engine.hpp"
#endif
#if defined(FLM_ENABLE_CORE)
#include "models/gemma4/core/dev04/gemma4_core_backend.hpp"
#include "models/hunyuan/core/dev04/hunyuan_core_backend.hpp"
#include "models/lfm2/core/dev04/lfm2_core_backend.hpp"
#include "models/llama/core/dev04/llama_core_backend.hpp"
#include "models/phi4/core/dev04/phi4_core_backend.hpp"
#include "models/qwen3/core/dev04/qwen3_core_backend.hpp"
#include "models/qwen35/core/dev04/qwen35_core_backend.hpp"
#include "models/qwen36/core/dev04/qwen36_core_backend.hpp"
#include "models/qwen38/core/dev04/qwen38_core_backend.hpp"
#include "models/qwen4/core/dev04/qwen4_core_backend.hpp"
#endif
#if defined(FLM_ENABLE_OGA_HIPEP)
#include "oga/oga_hipep_backend.hpp"
#endif

namespace flm::backend {
namespace {

constexpr std::uint32_t kQwen38MtpContextLimit = 16377;

/// \brief register the flm backend for one family
/// \tparam Engine the concrete engine type
/// \param registry the registry to populate
/// \param family the family name, as in details.family
template <class Engine>
void RegisterFlm(BackendRegistry& registry, const char* family) {
    registry.register_backend(
        family, kFlmBackendId, flm_factory<Engine>(),
        make_flm_traits());
}

}  // namespace

void register_builtin_backends(BackendRegistry& registry) {
    RegisterFlm<llama_npu>(registry, "llama3");
    RegisterFlm<llama_npu>(registry, "deepseek-r1");
    RegisterFlm<qwen3_npu>(registry, "deepseek-r1-0528");
    RegisterFlm<qwen2_npu>(registry, "qwen2");
    RegisterFlm<qwen2vl_npu>(registry, "qwen2vl");
    RegisterFlm<qwen3_npu>(registry, "qwen3");
    RegisterFlm<qwen3_npu>(registry, "qwen3-it");
    RegisterFlm<qwen3_npu>(registry, "qwen3-tk");
    RegisterFlm<qwen3_rerank_npu>(registry, "qwen3-reranker");
    RegisterFlm<qwen3vl_npu>(registry, "qwen3vl");
    RegisterFlm<qwen3vl_flash>(registry, "qwen3vl-flash");
    RegisterFlm<qwen3_5vl_npu>(registry, "qwen3.5");
    RegisterFlm<qwen3_5vl_npu>(registry, "qwen3.5-dflash2");   // the same engine; the draft package turns the DFlash2 drafter on
    RegisterFlm<qwen3_5vl_npu>(registry, "ornith1.5");         // Qwen3.5-9B architecture, its own weights
    RegisterFlm<qwen3_5vl_npu>(registry, "ornith1.5-dflash");  // the same engine; the draft package turns the DFlash drafter on
    RegisterFlm<minicpm_v_4_7_npu>(registry, "minicpm-v-4.7");
    RegisterFlm<minicpm_ocr_npu>(registry, "minicpm-ocr");
    RegisterFlm<minicpm_v_4_7_moe_npu>(registry, "minicpm-v-4.7-moe");
    RegisterFlm<minicpm_v_4_7_bf16_npu>(registry, "minicpm-v-4.7-bf16");
    RegisterFlm<minicpm_v_4_7_q80_npu>(registry, "minicpm-v-4.7-q80");
#if defined(FLM_MINICPM_V_FAKE_ENGINE)
    // test builds: FLM_MINICPM_V_FAKE=1 swaps the q80 engine for a CPU stand-in that never opens the NPU
    if (minicpm_v_q80_fake_engine::enabled()) {
        registry.replace_backend("minicpm-v-4.7-q80", kFlmBackendId, minicpm_v_q80_fake_factory(), minicpm_v_q80_fake_traits());
    }
#endif
    RegisterFlm<qwen3_6_moe_npu>(registry, "qwen3.6-moe");
    registry.register_backend("qwen3.8-mtp", kFlmBackendId,
                              flm_factory<qwen3_8mtp_npu>(),
                              make_flm_traits(kQwen38MtpContextLimit));
    registry.register_backend("qwen3.8-dflash2", kFlmBackendId,
                              flm_factory<qwen3_8mtp_npu>(),
                              make_flm_traits(kQwen38MtpContextLimit));   // the same engine; the draft package turns the DFlash2 drafter on
#ifndef FLM_NO_AUDIO
    RegisterFlm<qwen3_asr_npu>(registry, "r2t2");
    RegisterFlm<qwen3_asr_npu>(registry, "qwen3-asr");   // the same engine and kernels: Qwen3-ASR-1.7B, of which r2t2 is a fine-tune
#endif
    RegisterFlm<gemma_npu>(registry, "gemma3");
    RegisterFlm<gemma_text_npu>(registry, "gemma3-text");
    RegisterFlm<gemma4e_npu>(registry, "gemma4e");
    RegisterFlm<gemma4e_flash>(registry, "gemma4e-flash");
    RegisterFlm<gemma4e_dflash>(registry, "gemma4e-dflash");
    RegisterFlm<gemma4e_dflash_flash>(registry, "gemma4e-dflash-flash");
    RegisterFlm<gemma4_12b_npu>(registry, "gemma4-12b");
    RegisterFlm<gemma4_moe_npu>(registry, "gemma4-moe");
    RegisterFlm<hunyuan_npu>(registry, "hunyuan");
    RegisterFlm<hy_mem_npu>(registry, "hy-memory");
    RegisterFlm<inkling2_npu>(registry, "inkling-2");
    RegisterFlm<inkling2_npu>(registry, "inkling-2-dflash2");   // the same engine; the draft package turns the DFlash2 drafter on
    RegisterFlm<gpt_oss_npu>(registry, "gpt-oss");
    RegisterFlm<lfm2_npu>(registry, "lfm2");
    RegisterFlm<lfm2_npu>(registry, "lfm2.5-tk");
    RegisterFlm<lfm3_npu>(registry, "lfm3");
    RegisterFlm<lfm3_npu>(registry, "lfm3-dspark");
    RegisterFlm<minicpm5_moe_npu>(registry, "minicpm5");
    RegisterFlm<flint_npu>(registry, "flint1.1");
    RegisterFlm<muse_glimmer_npu>(registry, "muse-glimmer1.5");
    RegisterFlm<muse_glimmer_npu>(registry, "muse-glimmer1.5-dflash2");   // the same engine; the draft package turns the DFlash2 drafter on
    RegisterFlm<qwen4_moe_npu>(registry, "qwen4");
    RegisterFlm<qwen4_moe_npu>(registry, "qwen4-dflash2");   // the same engine; the draft package turns the DFlash2 drafter on
    RegisterFlm<nanbeige_npu>(registry, "nanbeige");
    RegisterFlm<bonsai_npu>(registry, "bonsai");
    RegisterFlm<bonsai27b_npu>(registry, "bonsai-2.5");
    RegisterFlm<phi4_npu>(registry, "phi4");
    RegisterFlm<sweep_next_edit_npu>(registry, "sweep-next-edit");
    RegisterFlm<exaone_npu>(registry, "exaone");

#if defined(FLM_ENABLE_CORE)
    registry.register_backend("gemma4e", flm::backend::kCoreBackendId,
                              flm::gemma4::core_factory(),
                              flm::gemma4::core_traits());
    registry.register_backend("phi4", flm::backend::kCoreBackendId,
                              flm::phi4::core_factory(),
                              flm::phi4::core_traits());
    registry.register_backend("qwen3", flm::backend::kCoreBackendId,
                              flm::qwen3::core_factory(),
                              flm::qwen3::core_traits());
    registry.register_backend("qwen3.5", flm::backend::kCoreBackendId,
                              flm::qwen35::core_factory(),
                              flm::qwen35::core_traits());
    registry.register_backend("qwen3.6-moe", flm::backend::kCoreBackendId,
                              flm::qwen36::core_factory(),
                              flm::qwen36::core_traits());
    registry.register_backend("qwen3.8-mtp", flm::backend::kCoreBackendId,
                              flm::qwen38::core_factory(),
                              flm::qwen38::core_traits());
    registry.register_backend("qwen4", flm::backend::kCoreBackendId,
                              flm::qwen4::core_factory(),
                              flm::qwen4::core_traits());
    registry.register_backend("llama3", flm::backend::kCoreBackendId,
                              flm::llama::core_factory(),
                              flm::llama::core_traits());
    registry.register_backend("lfm2", flm::backend::kCoreBackendId,
                              flm::lfm2::core_factory(),
                              flm::lfm2::core_traits());
    registry.register_backend("hunyuan", flm::backend::kCoreBackendId,
                              flm::hunyuan::core_factory(),
                              flm::hunyuan::core_traits());
#endif
#if defined(FLM_ENABLE_OGA_HIPEP)
    registry.register_backend("qwen3.5", flm::backend::kOgaHipepBackendId,
                              flm::oga::hipep_factory(),
                              flm::oga::hipep_traits());
    registry.register_backend("qwen2", flm::backend::kOgaHipepBackendId,
                              flm::oga::hipep_factory(),
                              flm::oga::hipep_traits());
    registry.register_backend("gemma3", flm::backend::kOgaHipepBackendId,
                              flm::oga::hipep_factory(),
                              flm::oga::hipep_traits());
    registry.register_backend("gemma4e", flm::backend::kOgaHipepBackendId,
                              flm::oga::hipep_factory(),
                              flm::oga::hipep_traits());
    // The Gemma 4 12B GPU package (gemma4-it-oga-hipep:12b) runs on the 12B's
    // own frontend, as gemma4-it:12b does on the NPU.
    registry.register_backend("gemma4-12b", flm::backend::kOgaHipepBackendId,
                              flm::oga::hipep_factory(),
                              flm::oga::hipep_traits());
    registry.register_backend("gpt-oss", flm::backend::kOgaHipepBackendId,
                              flm::oga::hipep_factory(),
                              flm::oga::hipep_traits());
    // OGA has no MiniCPM-V image processor: the frontend preprocesses the pictures.
    // The one package whose conversations were run as a batch on hip-ep, so the one
    // registration that names the feature; every other family, and every NPU backend,
    // states none and answers `batch_messages` with HTTP 400 before anything is loaded.
    // The factory reads it from these traits (BackendContext::traits).
    registry.register_backend("minicpm-v-4.7", flm::backend::kOgaHipepBackendId,
                              flm::oga::hipep_factory(),
                              flm::oga::hipep_traits(flm::backend::BackendFeature::kChatBatch));
    // Text models with no NPU engine: their packages run only here.
    registry.register_backend("laguna", flm::backend::kOgaHipepBackendId,
                              flm::oga::hipep_factory(),
                              flm::oga::hipep_traits());
    registry.register_backend("nemotron-h", flm::backend::kOgaHipepBackendId,
                              flm::oga::hipep_factory(),
                              flm::oga::hipep_traits());
    registry.register_backend("step3.5", flm::backend::kOgaHipepBackendId,
                              flm::oga::hipep_factory(),
                              flm::oga::hipep_traits());
#endif
}

}  // namespace flm::backend

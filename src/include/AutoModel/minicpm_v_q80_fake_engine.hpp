/// \file minicpm_v_q80_fake_engine.hpp
/// \brief A CPU stand-in for minicpm_v_4_7_q80_npu, for testing the server and the batch session without an NPU
/// \note Test builds only (-DFLM_MINICPM_V_FAKE_ENGINE), and then only with FLM_MINICPM_V_FAKE=1 at run time.
///       Notes on how it works: Plans minicpm_v_4_7_q80_speedup/tasks/S5c/NOTES.md.
#pragma once
#if defined(FLM_MINICPM_V_FAKE_ENGINE)

#include "causal_lm.hpp"
#include "flm_batch_api.h"
#include "lm_config.hpp"
#include "AutoModel/model_backend.hpp"

#include <cstdint>
#include <string>
#include <vector>

class minicpm_v_q80_fake_engine final : public causal_lm {
public:
    // The same fields in the same order as minicpm_v_4_7_q80_npu: MiniCPM_V_Q80 reads them through a reinterpret_cast.
    unsigned int MINICPM_V_PATCH_SIZE = 0;
    unsigned int MINICPM_V_IMAGE_SIZE = 0;
    unsigned int MINICPM_V_MAX_SLICE_NUMS = 0;
    unsigned int MINICPM_V_INSERT_LAYER_ID = 0;
    unsigned int MINICPM_V_SPATIAL_MERGE_SIZE = 0;
    unsigned int MINICPM_V_TEMPORAL_PATCH_SIZE = 0;
    unsigned int MINICPM_V_DOWNSAMPLE_FACTOR = 0;
    float MINICPM_V_VISION_RESCALE_FACTOR = 0.0f;
    float MINICPM_V_VISION_RESCALE_IMAGE_MEAN = 0.0f;
    float MINICPM_V_VISION_RESCALE_IMAGE_STD = 0.0f;
    void* impl_unused_ = nullptr;

    minicpm_v_q80_fake_engine(const LM_Config& config, uint32_t max_length);

    /// \brief FLM_MINICPM_V_FAKE=1
    static bool enabled();
    const flm_batch_api* batch_api() const;

    buffer<bf16> forward(int ids) override;
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr) override;
    void set_context_length(int L) override;
    void load_weights(Q4NX& q4nx) override;
    void update_max_length(uint32_t MAX_L) override;
    void clear_context() override;
    buffer<bf16> get_k_cache(int layer_idx, int idx) override;
    buffer<bf16> get_v_cache(int layer_idx, int idx) override;
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;

    int max_slots() const { return (int)slots_.size(); }
    int capacity() const { return (int)max_length_; }
    int vocab() const { return vocab_; }
    int select_slot(int slot);
    int decode_step(int n, const int* slots, const int* ids, const uint16_t** logits);
    int slot_length(int slot) const;
    int slot_clear(int slot);
    const char* last_error() const { return error_.c_str(); }

private:
    struct slot_t {
        uint64_t key = 0;          ///< hash of every prefill call since the slot was emptied
        int length = 0;
        int calls = 0;             ///< prefill calls since the slot was emptied
        std::vector<int> answer;   ///< what this context "says"; then EOS
        size_t pos = 0;            ///< answer tokens fed back so far
    };
    void reset(slot_t& s);
    int target(const slot_t& s) const;
    void write_row(int row, int token);

    int vocab_ = 0;
    int eos_ = 0;
    uint32_t max_length_ = 0;
    int selected_ = 0;
    std::vector<slot_t> slots_;
    slot_t checkpoint_;
    std::vector<bf16> rows_;      ///< max_slots rows of logits
    std::vector<int> row_peak_;   ///< the one non-zero entry of each row
    long long steps_ = 0;
    std::string error_;
};

namespace flm::backend {
BackendFactory minicpm_v_q80_fake_factory();
BackendTraits minicpm_v_q80_fake_traits();
}

#endif

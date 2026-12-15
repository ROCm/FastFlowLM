// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "models/minicpm_v_4_7_q80/minicpm_v_4_7_q80_npu.hpp"
#include "minicpm_v_4_7_q80_npu_sequence.hpp"
#include "image/image_module.hpp"
#include "image/mrope.hpp"
#include "image/vision_model_def.hpp"
#include "modules/gemm.hpp"
#include "minicpm_v_q80_model_def.hpp"
#include "minicpm_v_q80_prefill.hpp"
#include "utils/avx512_util.hpp"
#include "minicpm_v_q80_decode_wait.hpp"
#include "embedding_bf16_mapped.hpp"

struct minicpm_v_4_7_q80_npu::Impl{
    /// @brief constexprs
    static constexpr f32 inv_freq[32] = {
        1.000000000e+00, 6.042963862e-01, 3.651741445e-01, 2.206733972e-01, 1.333521456e-01, 8.058421314e-02, 4.869675264e-02, 2.942727320e-02,
        1.778279431e-02, 1.074607857e-02, 6.493816618e-03, 3.924189601e-03, 2.371373819e-03, 1.433012658e-03, 8.659643354e-04, 5.232990952e-04,
        3.162277862e-04, 1.910952997e-04, 1.154781930e-04, 6.978305464e-05, 4.216965317e-05, 2.548296652e-05, 1.539926416e-05, 9.305720596e-06,
        5.623413472e-06, 3.398208264e-06, 2.053524895e-06, 1.240937763e-06, 7.498942409e-07, 4.531583784e-07, 2.738419767e-07, 1.654817083e-07,
    };

    static constexpr int image_soft_token_id = 248056;
    static constexpr int full_attention_interval = 4;
    static constexpr int LC = 16;

    LM_Config config;
    npu_xclbin_manager *npu;
    bool is_checkpoint_valid;
    bool is_vlm;
    int checkpoint_context_length;
    int checkpoint_general_token_idx;
    minicpm_v_q80_desc desc;
    std::unique_ptr<minicpm_v_q80_prefill_context> pctx;
    uint32_t MAX_L;
    std::vector<buffer<bf16>> cache_checkpoint;

    npu_app_manager* layer_app_manager;

    npu_app layer;
    npu_app first_linear_layer;
    npu_app linear_layer;
    npu_app set_layer_rtp;
    npu_app lm_head;

    int vocab_size;
    int vocab_size_padded;
    uint32_t V_offset;

    std::unique_ptr<minicpm_v_4_7_q80_npu_sequence> sequence;

    /// @brief the vision tower (image/). The desc must outlive the tower, which
    ///        holds it by reference -- hence declared first.
    minicpm_v_q80_vision_desc vision_desc;
    std::unique_ptr<mcv_q80::image_module> image_mod;
    mcv_q80::canvas_token_ids canvas_ids;
    static constexpr int video_token_id = 248057;

    minicpm_v_4_7_q80_npu* parent_ptr;

    // size
    std::vector<buffer<bf16>> rms_weights;
    std::vector<buffer<bf16>> rope_rms_weights;
    std::vector<buffer<u8>> proj_weights;
    std::vector<buffer<u8>> mm_weights;   //!< per layer, bfp16 copies of the prefill projections (PREFILL_MM=npu only)
    std::vector<buffer<bf16>> kv_caches;
    std::vector<buffer<bf16>> alpha_proj_cpu;
    std::vector<buffer<bf16>> beta_proj_cpu;

    buffer<bf16> x;
    /// @brief bf16 token embedding table, model.embed_tokens.weight (mapped from model.q4nx,
    ///        copied if it cannot be mapped). The Q8_0 package stores it as bf16 (never rows of the Q8_0 lm_head).
    std::unique_ptr<minicpm_v_q80_embedding_mapped> embedding;

    /// @brief token embedding lookup
    void embed_forward(int id, vdtype& y){
        this->embedding->forward(id, y);
    }

    /// @brief batch the page-ins of a prompt's embedding rows (no-op unless the table is mapped)
    void embed_prefetch(const int* ids, size_t n){
        if (this->embedding) this->embedding->prefetch(ids, n);
    }

    buffer<bf16> logits;
    buffer<bf16> logits_valid;
    buffer<u8> lm_head_weights;
    /// @brief decode on the array: the lm_head is a run of layer.xclbin (mode 2), so a decode token needs one xclbin / hw context. lm_head_weights
    ///        are then in the projection engine's layout (minicpm_v_q80_desc::reorder_cpy_lm_head_in_layer) and the final norm weight sits in lm_head_norm.
    buffer<bf16> lm_head_norm;
    /// @brief the one-token hidden state of a host decode (MINICPM_V_DECODE_ON_NPU == 0)
    buffer<bf16> decode_hidden;

    flm_rt::runlist layers_run;
    minicpm_q80_wait::Waiter wait_layers, wait_lm;
#if MINICPM_V_DECODE_PROFILE
    std::vector<flm_rt::run> prof_runs;
#endif
    flm_rt::run lm_head_run;
#ifdef FLM_MINICPM_FAULT_RELOAD
    std::unique_ptr<npu_app> fault_dummy;   //!< an empty sequence on conv.xclbin: dispatching it makes the firmware reload the layer design
    void fault_layers();                    //!< one token's layer runs, one by one, with the reloads FLM_MINICPM_FAULT_RELOAD asks for
    void fault_before_lm_head();
#endif
    int current_context_length;
    /// @brief K/V rows (per attention layer) that any request since the last clear_context() may have written
    int kv_hwm_rows = 0;
    int general_token_idx;

    /// @brief  initialize the minicpm_v_4_7_q80_npu
    /// @param config
    /// @param npu_instance
    Impl(LM_Config config, npu_xclbin_manager *npu_instance, minicpm_v_4_7_q80_npu* parent_ptr, int MAX_L = 4096);
    ~Impl();

    /// @brief forward the minicpm_v_4_7_q80_npu
    buffer<bf16> forward(int ids);
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr);
    buffer<bf16> _prefill_with_mm(std::vector<int>& ids, void* payload = nullptr);
    void _prefill_hash(int L, int L_begin, buffer<bf16>& hidden);

    void set_context_length(int L, int new_general_token_idx);
    void load_weights(Q4NX& q4nx);
    void update_max_length(uint32_t MAX_L);
    void clear_context();

    buffer<bf16> get_k_cache(int layer_idx, int idx);
    buffer<bf16> get_v_cache(int layer_idx, int idx);
    buffer<bf16> get_logits(buffer<bf16>& x);
    /// @brief (re)create the persistent lm_head run from the lm_head app and the engine's buffers
    void make_lm_head_run();
    /// @brief after a request failed with an exception: a persistent run that was started but never waited for (an exception between start() and wait())
    ///        or ended in an error state cannot be started again ("bad command state, can't launch"), so every later request would fail until the server
    ///        restarted. Waits for an in-flight lm_head run, parks it (never destroys it: XRT aborts the process for a run destroyed while in flight), creates
    ///        a new one and resets the persistent runlist. Never throws.
    void npu_recover(const char* where);
    int npu_recoveries = 0;
#ifdef FLM_MINICPM_FAULT_RUNSTATE
    /// test builds only: FLM_MINICPM_FAULT_RUNSTATE=p:K (K-th prefill-end logits run) or d:K (K-th decode lm_head round) throws between start() and wait() of the lm_head run, which leaves the persistent run object started but never waited for
    int fault_calls_p = 0, fault_calls_d = 0;
    void fault_runstate(const char* kind){
        const char* e = std::getenv("FLM_MINICPM_FAULT_RUNSTATE");
        if (!e || e[0] != kind[0] || e[1] != ':') return;
        int& calls = (kind[0] == 'p') ? fault_calls_p : fault_calls_d;
        if (++calls != std::atoi(e + 2)) return;
        throw std::runtime_error("injected fault: an exception while the lm_head run was in flight");
    }
#endif

    int get_current_context_length();

    /// @brief build the vision tower on the array, or leave the engine text-only
    void _load_vision();
    void _vision_warm_up();
    /// @brief encode the payload's views into [rows][D] bf16 rows for the prompt's
    ///        image_token_id positions; fills `views` with the payload's grids
    ///        (n_image_tokens < 0: no check against the prompt)
    std::vector<bf16> _encode_images(const minicpm_v_q80_image_payload_t* p, int n_image_tokens,
                                     std::vector<mcv_q80::view_grid>& views);
    void _set_rope_rms_weights(int idx);
    void _check_descriptors(Q4NX& q4nx);
    void _lm_head_host();
    inline bool is_attn_layer(int layer_idx) {return (layer_idx % full_attention_interval) == (full_attention_interval - 1); }
    inline bool is_first_linear_layer(int layer_idx) {return (layer_idx % full_attention_interval) == 0; }

    int checkpoint();
    int restore();
    void _allocate_checkpoint_buffers();

    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);
    size_t state_row_bytes();
    size_t state_fixed_bytes();

    // ---- several contexts ("slots", flm_batch_api.h), only with FLM_MINICPM_V_BATCH >= 2 and layer_batch.xclbin ----
    /// @brief what one context owns. The selected slot's lives in the members above (kv_caches, the attention layers' rope_rms_weights,
    ///        the lengths, the checkpoint), so every causal_lm call works on it unchanged; the others are parked here.
    struct batch_slot_t {
        std::vector<buffer<bf16>> kv_caches;
        std::vector<buffer<bf16>> rope_attn;   //!< indexed by layer; only the attention layers' entries hold a buffer
        int current_context_length = 0;
        int general_token_idx = 0;
        int kv_hwm_rows = 0;
        bool is_checkpoint_valid = false;
        int checkpoint_context_length = 0;
        int checkpoint_general_token_idx = 0;
        std::vector<buffer<bf16>> cache_checkpoint;
    };
    /// @brief one decode runlist of the batch path and what it was built for (slot ids and their lengths)
    struct batch_runlist_t {
        flm_rt::runlist rl;
        bool built = false;
        std::vector<int> key;
    };
    static constexpr int batch_rows_max = 8;    //!< rows one lm_head run of layer_batch.xclbin takes
    int batch_slots = 1;                        //!< contexts held; 1 = today's engine (no batch table)
    int batch_selected = 0;
    bool batch_parked = false;                  //!< inside batch_decode_step: every slot, the selected one too, is in batch_slot
    bool batch_members_stale = false;           //!< a step moved the selected slot on: forward()'s runlist is rebuilt before it runs
    std::vector<batch_slot_t> batch_slot;
    std::vector<buffer<bf16>> batch_x;          //!< per slot: x of its layer runs
    std::vector<std::unique_ptr<npu_app>> batch_attn_app;   //!< per slot: its attention layers (the sequence carries its length)
    std::vector<std::unique_ptr<npu_app>> batch_lm_app;     //!< [r - 1]: the lm_head for r rows
    std::vector<flm_rt::run> batch_lm_run;
    buffer<bf16> batch_x_rows;                  //!< the lm_head's input, one row per slot of the step
    buffer<bf16> batch_logits;                  //!< the lm_head's output, [round][row][512]
    std::vector<bf16> batch_out;                //!< what decode_step hands out: one vocab_size row per slot of the step
    batch_runlist_t batch_rl[2];
    int batch_rl_next = 0;
    minicpm_q80_wait::Waiter batch_wait_layers[batch_rows_max + 1], batch_wait_lm[batch_rows_max + 1];
    std::string batch_error;

    /// @brief FLM_MINICPM_V_BATCH asks for >= 2 slots and layer_batch.xclbin is there: then decode runs on it, for every slot count
    static int batch_requested_slots();
    void batch_setup_apps();                    //!< in the constructor, once layer_app_manager is layer_batch.xclbin's
    void batch_alloc_slots();                   //!< in the constructor, after the members' buffers
    void batch_copy_rope_weights();             //!< in load_weights: q/k norm weights into every parked slot's rope buffers
    void batch_exchange(int slot);              //!< swap the members with batch_slot[slot]
    void batch_park();
    void batch_unpark();
    int batch_select_slot(int slot);
    int batch_slot_length(int slot);
    int batch_slot_clear(int slot);
    int batch_decode_step(int n, const int* slots, const int* ids, const uint16_t** logits);
    void batch_update_max_length(uint32_t MAX_L);
    void batch_build_runlist(batch_runlist_t& r, const std::vector<int>& slots);
    void batch_write_rope(std::vector<buffer<bf16>>& rope, int idx);
    void batch_recover();

    // ---- vision ahead (flm_batch_api.h version 2, FLM_MINICPM_V_VISION_AHEAD in the app) ----
    /// @brief the vision rows of a payload whose prefill has not run yet
    struct vision_ahead_t {
        const void* payload = nullptr;
        const bf16* pixels = nullptr;           //!< the payload's pixel buffer and sizes when it was encoded: a reused address does not match
        size_t n_pixels = 0;
        size_t n_views = 0;
        std::vector<bf16> rows;
        std::vector<mcv_q80::view_grid> views;
    };
    std::vector<vision_ahead_t> vision_ahead;
    int vision_ahead_run(const void* payload, int keep);
    void vision_ahead_drop(const void* payload);
    /// @brief moves the kept rows of `p` out (and forgets them); false if none are kept for it
    bool vision_ahead_take(const minicpm_v_q80_image_payload_t* p, std::vector<bf16>& rows, std::vector<mcv_q80::view_grid>& views);

    // ---- b2 (minicpm_v_q80_batch_rows.hpp): layer_rows<B>.xclbin runs every layer once for B rows ----
    int b2_rows = 0;                            //!< B of the loaded layer_rows xclbin; 0 = off (steps run on layer_batch.xclbin, one row per run)
    /// @brief the apps and runlists of one group of rows (more active slots than rows run as several groups, one after another)
    struct b2_group_t {
        std::unique_ptr<npu_app> attn, linear, first_linear;
        batch_runlist_t rl[2];
        int rl_next = 0;
        std::vector<int> lin_key;               //!< the slots the linear sequences were made for
    };
    std::vector<b2_group_t> b2_group;
#if !defined(FLM_USE_HRX)
    npu_app_manager* b2_app_manager = nullptr;
    std::vector<std::unique_ptr<npu_app>> b2_lm_app;     //!< [r - 1]: the lm_head for r rows, on layer_rows<B>.xclbin
    std::vector<flm_rt::run> b2_lm_run;
    std::vector<buffer<bf16>> b2_cache;         //!< per layer: slot s's cache at s * stride, then the dummy rows' areas
    std::vector<std::vector<std::unique_ptr<xrt::bo>>> b2_sub;   //!< [layer][slot]: the slot's part of b2_cache (its kv_caches entry wraps it)
    size_t b2_stride_attn = 0;
    size_t b2_stride_linear = 0;
    std::vector<buffer<bf16>> b2_rope;          //!< per attention layer: one rope block per row
    buffer<bf16> b2_x;                          //!< the rows' x, one after another (in and out of every layer run, then the lm_head's input)
    buffer<bf16> b2_logits;
    std::vector<bf16> b2_x_dummy;               //!< x of an idle row: the embedding of token 0
#endif
    static std::string b2_pick_xclbin(const std::string& dir, int slots, int& rows);
    void b2_setup();
    void b2_alloc_caches();
    void b2_update_max_length(uint32_t MAX_L);
    void b2_rows_of(const std::vector<int>& sl);
    void b2_build_runlist(b2_group_t& g, batch_runlist_t& r, const std::vector<int>& sl);
    int b2_decode_group(int g, int n, const int* slots, const int* ids, bf16* out);
    bool b2_prefill_logits(buffer<bf16>& predict);
};

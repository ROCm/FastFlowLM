// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#ifndef __LLAMA_PREFILL_HPP__
#define __LLAMA_PREFILL_HPP__
#include "modules/gemm.hpp"
#include "modules/dequant.hpp"
#include "modules/mha.hpp"
#include "tensor_2d.hpp"
#include "llama_model_def.hpp"
#include "llama_cpu_functions.hpp"
#include "llama_acc16.hpp"
#include "llama_launch.hpp"
#include <filesystem>
#include <map>

// ---------------------------------------------------------------------------
// Prefill profiling.
// Enable by compiling with -DLLAMA_PREFILL_PROFILE (all code below compiles to
// nothing otherwise, so it is zero-cost when disabled).
//
//   PREFILL_PROF_INIT();               // once at the start of a function
//   ... work ...
//   PREFILL_PROF_TICK("dequant");      // prints time since the previous tick
// ---------------------------------------------------------------------------
// #define LLAMA_PREFILL_PROFILE
#ifdef LLAMA_PREFILL_PROFILE
#define PREFILL_PROF_INIT() time_utils::time_point __prof_t = time_utils::now()
#define PREFILL_PROF_TICK(name)                                                \
    do {                                                                       \
        time_utils::time_point __prof_now = time_utils::now();                 \
        time_utils::time_with_unit __prof_d =                                  \
            time_utils::re_unit(time_utils::duration_us(__prof_t, __prof_now));\
        header_print("prefill-prof", name << ": " << __prof_d.first << " "     \
                                          << __prof_d.second);                 \
        __prof_t = __prof_now;                                                 \
    } while (0)
#else
#define PREFILL_PROF_INIT() do {} while (0)
#define PREFILL_PROF_TICK(name) do {} while (0)
#endif

/// @brief Row geometry of one prefill call.
///
/// The attention kernel consumes whole chunks, so the batch is padded in front
/// (L_offset rows belonging to already-cached tokens) and at the back (up to
/// L_padded rows), and every gemm runs over the full L_padded rows.
struct llama_prefill_shape {
    int L_in = 0;             ///< tokens handed to this call
    int L_begin = 0;          ///< context length before this call
    int L_offset = 0;         ///< rows of chunk padding in front of the first new token
    int L_padded = 0;         ///< rows every gemm runs over
    int L_begin_chunked = 0;  ///< chunk-aligned start fed to the mha kernel
    int L_end_chunked = 0;    ///< chunk-aligned end fed to the mha kernel
};

/// @brief Buffers shared by every block of a prefill layer.
struct llama_common_buffers {
    buffer<bf16> x;         ///< device: rms-normed activations, block input
    buffer<bf16> o;         ///< device: block output (attn o_proj, then mlp down_proj)
    buffer<bf16> residual;  ///< host: the running residual stream

    tensor_2d<bf16> x_2d;
    tensor_2d<bf16> residual_2d;

    llama_common_buffers() {}
};

/// @brief Dequantizes one layer's q4_1 weights into the bf16 buffers the prefill
///        gemms consume.
///
/// The four matrices are launched together and waited on separately so the
/// caller can overlap the host-side rms norm with the last one.
struct llama_dequant_prefill_context {
    llama_desc* desc;
    Dequant* seq_gen;
    bool use_runlist;

    npu_app dequant_qkvo;
    npu_app dequant_gate;
    npu_app dequant_up;
    npu_app dequant_down;
    flm_rt::runlist dequant_all;
    flm_rt::run pending_run;

    buffer<bf16> qkvo_weights;
    buffer<bf16> gate_weights;
    buffer<bf16> up_weights;
    buffer<bf16> down_weights;

    llama_dequant_prefill_context(
        llama_desc* desc,
        Dequant* seq_gen,
        npu_app_manager* dequant_app_manager,
        bool use_runlist
    ) : desc(desc), seq_gen(seq_gen), use_runlist(use_runlist)
    {
        this->dequant_qkvo = dequant_app_manager->create_app();
        this->dequant_gate = dequant_app_manager->create_app();
        this->dequant_up = dequant_app_manager->create_app();
        this->dequant_down = dequant_app_manager->create_app();
        if (use_runlist) {
            this->dequant_all = dequant_app_manager->create_runlist();
        }

        const uint32_t D = desc->D;
        const uint32_t QKVO = desc->get_qkvo_out_dim();
        const uint32_t I = desc->intermediate_size;

        this->qkvo_weights = this->dequant_qkvo.create_bo_buffer<bf16>((size_t)D * QKVO);
        this->gate_weights = this->dequant_gate.create_bo_buffer<bf16>((size_t)D * I);
        this->up_weights   = this->dequant_up.create_bo_buffer<bf16>((size_t)D * I);
        this->down_weights = this->dequant_down.create_bo_buffer<bf16>((size_t)D * I);

        // up and gate share one band and are told apart by the mode argument
        seq_gen->generate_dequant_q4_1_seq(this->dequant_qkvo.seq(), D, QKVO, desc->get_qkvo_offset(), 0);
        seq_gen->generate_dequant_q4_1_seq(this->dequant_gate.seq(), D, I, desc->get_upgate_offset(), 2);
        seq_gen->generate_dequant_q4_1_seq(this->dequant_up.seq(), D, I, desc->get_upgate_offset(), 1);
        seq_gen->generate_dequant_q4_1_seq(this->dequant_down.seq(), I, D, desc->get_down_offset(), 0);
    }

    /// @brief Launches all four dequants; the last one is still in flight on return.
    void start(buffer<u8>& proj_weights) {
        auto qkvo_run = this->dequant_qkvo.create_run(this->qkvo_weights, proj_weights);
        auto gate_run = this->dequant_gate.create_run(this->gate_weights, proj_weights);
        auto up_run   = this->dequant_up.create_run(this->up_weights, proj_weights);
        auto down_run = this->dequant_down.create_run(this->down_weights, proj_weights);

        if (use_runlist) {
            this->dequant_all.reset();
            this->dequant_all.add(qkvo_run);
            this->dequant_all.add(gate_run);
            this->dequant_all.add(up_run);
            this->dequant_all.add(down_run);
            this->dequant_all.execute();
        }
        else {
            // preemption is enabled: the runlist is unavailable, so the first
            // three are serialized and only the last one overlaps the caller.
            qkvo_run.start();
            flm::npu::wait_for_completion(qkvo_run, "qkvo_run");
            gate_run.start();
            flm::npu::wait_for_completion(gate_run, "gate_run");
            up_run.start();
            flm::npu::wait_for_completion(up_run, "up_run");
            down_run.start();
            this->pending_run = down_run;
        }
    }

    void wait() {
        if (use_runlist) {
            flm::npu::wait_for_completion(this->dequant_all, "dequant_all");
        }
        else {
            flm::npu::wait_for_completion(this->pending_run, "pending_run");
        }
    }
};

/// @brief Attention half of one prefill layer: q/k/v projections, rope, kv cache
///        fill, mha, output projection.
struct llama_attn_block_prefill_context {
    llama_desc* desc;
    Gemm* gemm_seq_gen;
    MHA* mha_seq_gen;
    llama_common_buffers* common_bufs;

    int L_padded_old = -1;
    int L_begin_chunked_old = -1;
    int L_end_chunked_old = -1;
    uint32_t MAX_L = 0;

    npu_app q_proj;
    npu_app k_proj;
    npu_app v_proj;
    npu_app o_proj;
    npu_app mha_engine;

    buffer<bf16> q;
    buffer<bf16> k;
    buffer<bf16> v;
    buffer<bf16> attn_out;

    tensor_2d<bf16> q_2d;
    tensor_2d<bf16> k_2d;

    /// @brief where the four quarter-cache bands start inside a layer's kv cache
    size_t K03_offset = 0;
    size_t K47_offset = 0;
    size_t V03_offset = 0;
    size_t V47_offset = 0;

    llama_attn_block_prefill_context(
        llama_desc* desc,
        Gemm* gemm_seq_gen,
        MHA* mha_seq_gen,
        llama_common_buffers* common_bufs,
        npu_app_manager* gemm_app_manager,
        npu_app_manager* mha_app_manager
    ) : desc(desc), gemm_seq_gen(gemm_seq_gen), mha_seq_gen(mha_seq_gen), common_bufs(common_bufs)
    {
        this->q_proj = gemm_app_manager->create_app();
        this->k_proj = gemm_app_manager->create_app();
        this->v_proj = gemm_app_manager->create_app();
        this->o_proj = gemm_app_manager->create_app();
        this->mha_engine = mha_app_manager->create_app();
    }

    void set_kv_layout(size_t K03, size_t K47, size_t V03, size_t V47) {
        this->K03_offset = K03;
        this->K47_offset = K47;
        this->V03_offset = V03;
        this->V47_offset = V47;
        // the mha sequence bakes in the cache layout, so force a regeneration
        this->L_begin_chunked_old = -1;
    }

    void set_max_length(uint32_t MAX_L) {
        this->MAX_L = MAX_L;
        this->L_begin_chunked_old = -1;
    }

    /// @brief Regenerates the sequences and grows the scratch buffers for a shape.
    void setup(const llama_prefill_shape& s) {
        const uint32_t D = desc->D;
        const uint32_t DQ = desc->DQ;
        const uint32_t DK = desc->DK;
        const uint32_t DV = desc->DV;
        const bool has_bias = false;
        const uint32_t bias_offset = 0;

        if (L_padded_old != s.L_padded) {
            // element offsets into the dequantized band, not the packed one.
            // The band is laid out K | V | Q | O (see llama_desc::build).
            gemm_seq_gen->generate_seq(this->k_proj.seq(), s.L_padded, D, DK, 0,
                has_bias, Gemm::NO_Activation, bias_offset);
            gemm_seq_gen->generate_seq(this->v_proj.seq(), s.L_padded, D, DV, D * DK,
                has_bias, Gemm::NO_Activation, bias_offset);
            gemm_seq_gen->generate_seq(this->q_proj.seq(), s.L_padded, D, DQ, D * (DK + DV),
                has_bias, Gemm::NO_Activation, bias_offset);
            gemm_seq_gen->generate_seq(this->o_proj.seq(), s.L_padded, DQ, D, D * (DK + DV + DQ),
                has_bias, Gemm::NO_Activation, bias_offset);
            // the sequences bake in L_padded, so the buffers are re-cut to match
            this->q = this->q_proj.create_bo_buffer<bf16>((size_t)s.L_padded * DQ);
            // for some reason, a host buffer for k_proj causes issues, use a device buffer instead
            this->k = this->k_proj.create_bo_buffer<bf16>((size_t)s.L_padded * DK);
            this->v = this->v_proj.create_bo_buffer<bf16>((size_t)s.L_padded * DV);
            this->attn_out = this->mha_engine.create_bo_buffer<bf16>((size_t)s.L_padded * DQ);
        }
        if (L_begin_chunked_old != s.L_begin_chunked || L_end_chunked_old != s.L_end_chunked) {
            mha_seq_gen->generate_mha_sequence(this->mha_engine.seq(), s.L_begin_chunked, s.L_end_chunked, this->MAX_L, false);
        }
        this->q_2d.assign(this->q, DQ, s.L_offset);
        this->k_2d.assign(this->k, DK, s.L_offset);

        L_padded_old = s.L_padded;
        L_begin_chunked_old = s.L_begin_chunked;
        L_end_chunked_old = s.L_end_chunked;
    }

    /// @brief Runs the attention block; the result lands in common_bufs->o.
    buffer<bf16> forward(const llama_prefill_shape& s, buffer<bf16>& qkvo_weights, buffer<bf16>& kv_cache) {
        PREFILL_PROF_INIT();
        // These round trips look redundant, but dropping them corrupts the
        // weights the gemm reads. Keep them until the sync is understood.

        this->q_proj(this->q, common_bufs->x, qkvo_weights);
        this->q.sync_from_device();

        auto run_k = this->k_proj.create_run(this->k, common_bufs->x, qkvo_weights);
        run_k.start();
        #pragma omp parallel for schedule(static) if(llama_cpu_func::host_opt_enabled() && s.L_in >= 64)
        for (int ll = 0; ll < s.L_in; ll++) {
            llama_cpu_func::_rope(this->q_2d[ll], ll + s.L_begin, desc->DH, desc->inv_freq);
        }
        this->q.sync_to_device();
        flm::npu::wait_for_completion(run_k, "run_k");
        this->k.sync_from_device();

        auto run_v = this->v_proj.create_run(this->v, common_bufs->x, qkvo_weights);
        run_v.start();
        #pragma omp parallel for schedule(static) if(llama_cpu_func::host_opt_enabled() && s.L_in >= 64)
        for (int ll = 0; ll < s.L_in; ll++) {
            llama_cpu_func::_rope(this->k_2d[ll], ll + s.L_begin, desc->DH, desc->inv_freq);
        }
        this->k.sync_to_device();
        flm::npu::wait_for_completion(run_v, "run_v");
        this->v.sync_from_device();
        PREFILL_PROF_TICK("attn:qkv_proj");

        this->fill_kv_cache(kv_cache, s);
        if (llama_cpu_func::host_opt_enabled()) {
            const size_t k_row_bytes = (size_t)(desc->DK / 2) * sizeof(bf16);
            const size_t v_row_bytes = (size_t)(desc->DV / 2) * sizeof(bf16);
            const size_t k_bytes = (size_t)s.L_in * k_row_bytes;
            const size_t v_bytes = (size_t)s.L_in * v_row_bytes;
            kv_cache.sync_range_to_device_exact((this->K03_offset + (size_t)s.L_begin * (desc->DK / 2)) * sizeof(bf16), k_bytes);
            kv_cache.sync_range_to_device_exact((this->K47_offset + (size_t)s.L_begin * (desc->DK / 2)) * sizeof(bf16), k_bytes);
            kv_cache.sync_range_to_device_exact((this->V03_offset + (size_t)s.L_begin * (desc->DV / 2)) * sizeof(bf16), v_bytes);
            kv_cache.sync_range_to_device_exact((this->V47_offset + (size_t)s.L_begin * (desc->DV / 2)) * sizeof(bf16), v_bytes);
        } else {
            kv_cache.sync_to_device();
        }
        PREFILL_PROF_TICK("attn:fill_kv_cache");

        this->attn_out.sync_from_device();
        this->mha_engine(this->attn_out, this->q, kv_cache);
        this->attn_out.sync_from_device();
        PREFILL_PROF_TICK("attn:mha");

        common_bufs->o.sync_from_device();
        this->o_proj(common_bufs->o, this->attn_out, qkvo_weights);
        common_bufs->o.sync_from_device();
        PREFILL_PROF_TICK("attn:o_proj");

        return common_bufs->o;
    }

    /// @brief Scatters the freshly projected k/v rows into the layer's kv cache.
    void fill_kv_cache(buffer<bf16>& kv_cache, const llama_prefill_shape& s) {
        const uint32_t DK = desc->DK;
        const uint32_t DV = desc->DV;
        // the cache splits each row into two half-rows, one per core pair
        tensor_2d<bf16> k_half(this->k, DK / 2, s.L_offset * 2);
        tensor_2d<bf16> v_half(this->v, DV / 2, s.L_offset * 2);

        if (llama_cpu_func::host_opt_enabled()) {
            const size_t k_row_bytes = (size_t)(DK / 2) * sizeof(bf16);
            const size_t v_row_bytes = (size_t)(DV / 2) * sizeof(bf16);
            const size_t k_bytes = (size_t)s.L_in * k_row_bytes;
            const size_t v_bytes = (size_t)s.L_in * v_row_bytes;
            kv_cache.sync_range_from_device_exact((this->K03_offset + (size_t)s.L_begin * (DK / 2)) * sizeof(bf16), k_bytes);
            kv_cache.sync_range_from_device_exact((this->K47_offset + (size_t)s.L_begin * (DK / 2)) * sizeof(bf16), k_bytes);
            kv_cache.sync_range_from_device_exact((this->V03_offset + (size_t)s.L_begin * (DV / 2)) * sizeof(bf16), v_bytes);
            kv_cache.sync_range_from_device_exact((this->V47_offset + (size_t)s.L_begin * (DV / 2)) * sizeof(bf16), v_bytes);
        } else {
            kv_cache.sync_from_device();
        }

        bf16* k_03_ptr = kv_cache.data() + this->K03_offset + (size_t)s.L_begin * DK / 2;
        bf16* k_47_ptr = kv_cache.data() + this->K47_offset + (size_t)s.L_begin * DK / 2;
        bf16* v_03_ptr = kv_cache.data() + this->V03_offset + (size_t)s.L_begin * DV / 2;
        bf16* v_47_ptr = kv_cache.data() + this->V47_offset + (size_t)s.L_begin * DV / 2;

        for (int l = 0; l < s.L_in; l++) {
            memcpy(k_03_ptr, k_half[2 * l].data(), DK / 2 * sizeof(bf16));
            memcpy(k_47_ptr, k_half[2 * l + 1].data(), DK / 2 * sizeof(bf16));
            memcpy(v_03_ptr, v_half[2 * l].data(), DV / 2 * sizeof(bf16));
            memcpy(v_47_ptr, v_half[2 * l + 1].data(), DV / 2 * sizeof(bf16));

            k_03_ptr += DK / 2;
            k_47_ptr += DK / 2;
            v_03_ptr += DV / 2;
            v_47_ptr += DV / 2;
        }
    }
};

/// @brief Feed-forward half of one prefill layer: up, SiLU-gate, glu, down.
struct llama_mlp_prefill_context {
    llama_desc* desc;
    Gemm* gemm_seq_gen;
    llama_common_buffers* common_bufs;

    int L_padded_old = -1;

    npu_app up_proj;
    npu_app gate_proj;
    npu_app down_proj;

    buffer<bf16> up;
    buffer<bf16> gate;
    buffer<bf16> hid;

    llama_mlp_prefill_context(
        llama_desc* desc,
        Gemm* gemm_seq_gen,
        llama_common_buffers* common_bufs,
        npu_app_manager* gemm_app_manager
    ) : desc(desc), gemm_seq_gen(gemm_seq_gen), common_bufs(common_bufs)
    {
        this->up_proj = gemm_app_manager->create_app();
        this->gate_proj = gemm_app_manager->create_app();
        this->down_proj = gemm_app_manager->create_app();
    }

    void setup(const llama_prefill_shape& s) {
        const uint32_t D = desc->D;
        const uint32_t I = desc->intermediate_size;
        const bool has_bias = false;
        const uint32_t bias_offset = 0;

        if (L_padded_old != s.L_padded) {
            // each matrix has its own dequantized buffer, hence weight offset 0
            gemm_seq_gen->generate_seq(this->up_proj.seq(), s.L_padded, D, I, 0,
                has_bias, Gemm::NO_Activation, bias_offset);
            gemm_seq_gen->generate_seq(this->gate_proj.seq(), s.L_padded, D, I, 0,
                has_bias, Gemm::SiLU, bias_offset);
            gemm_seq_gen->generate_seq(this->down_proj.seq(), s.L_padded, I, D, 0,
                has_bias, Gemm::NO_Activation, bias_offset);
            this->up = this->up_proj.create_bo_buffer<bf16>((size_t)s.L_padded * I);
            this->gate = this->gate_proj.create_bo_buffer<bf16>((size_t)s.L_padded * I);
            this->hid = this->down_proj.create_bo_buffer<bf16>((size_t)s.L_padded * I);
            L_padded_old = s.L_padded;
        }
    }

    /// @brief Runs the mlp block; the result lands in common_bufs->o.
    buffer<bf16> forward(buffer<bf16>& up_weights, buffer<bf16>& gate_weights, buffer<bf16>& down_weights) {
        PREFILL_PROF_INIT();

        this->up_proj(this->up, common_bufs->x, up_weights);
        this->up.sync_from_device();


        this->gate_proj(this->gate, common_bufs->x, gate_weights);
        this->gate.sync_from_device();
        PREFILL_PROF_TICK("mlp:up+gate_proj");

        llama_cpu_func::_elementwise_mul(this->hid, this->up, this->gate);

        // see the note in the attention block: these round trips are load-bearing
  
        this->hid.sync_to_device();
        common_bufs->o.sync_from_device();
        common_bufs->o.sync_to_device();

        this->down_proj(common_bufs->o, this->hid, down_weights);
        common_bufs->o.sync_from_device();
        PREFILL_PROF_TICK("mlp:down_proj");

        return common_bufs->o;
    }
};

/// @brief One prefill pass over the model, one layer at a time.
///
/// Owns the xclbins, the sequence generators and every scratch buffer the
/// prefill path needs; the model only hands it weights and a kv cache.
struct llama_prefill_context {
    llama_desc* desc;
    llama_common_buffers common_bufs;

    std::unique_ptr<Gemm> gemm_seq_gen;
    std::unique_ptr<Dequant> dequant_seq_gen;
    std::unique_ptr<MHA> mha_seq_gen;

    std::unique_ptr<llama_dequant_prefill_context> dequant_block;
    std::unique_ptr<llama_attn_block_prefill_context> attn_block;
    std::unique_ptr<llama_mlp_prefill_context> mlp;

    // for xclbins
    npu_app_manager* gemm_app_manager = nullptr;
    npu_app_manager* dequant_app_manager = nullptr;
    npu_app_manager* mha_app_manager = nullptr;
    npu_app_manager* acc16_app_manager = nullptr;

    /// @brief SHARE_Q4_1 acc16 prefill path (zero extra weight RAM, bypasses dequant.xclbin & MM_host7).
    bool use_acc16 = false;
    llama_launch sw{{"cold_mm", "mm_then_attn", "attn_then_mm"}, "LLAMA"};
    bool sw_ready() const { return sw.ready; }
    void begin_pass() {
#if !defined(FLM_USE_HRX)
        if (this->sw.ready) {
            auto r = this->sw.make_run("cold_mm");
            r.start();
            flm::npu::wait_for_completion(r, "llama_cold_mm");
        }
#endif
    }
    uint32_t acc16_max_l = 0;
    size_t acc16_K03_offset = 0;
    size_t acc16_K47_offset = 0;
    size_t acc16_V03_offset = 0;
    size_t acc16_V47_offset = 0;
    int acc16_mha_begin_old = -1;
    int acc16_mha_end_old = -1;
    int acc16_cap_rows = 0;

    struct acc16_shape_apps {
        npu_app qkv;
        npu_app o;
        npu_app up_gate;
        npu_app down;
    };
    std::map<int, std::unique_ptr<acc16_shape_apps>> acc16_apps;
    acc16_shape_apps* acc16_cur = nullptr;
    npu_app acc16_mha;

    buffer<uint8_t> acc16_x_bfp;
    buffer<uint8_t> acc16_hid_bfp;
    buffer<bf16> acc16_qkv;
    buffer<bf16> acc16_q;
    buffer<bf16> acc16_attn_out;
    buffer<bf16> acc16_up_gate;

    /// @brief the mha kernel refuses batches shorter than this
    static constexpr int L_MIN = 256;

    int L_padded_old = -1;

    static bool acc16_shapes_supported(const llama_desc& d) {
        return (d.D % llama_acc16::ROUND_N == 0) &&
               (d.DQ % llama_acc16::ROUND_N == 0) &&
               ((d.DK + d.DV + d.DQ) % llama_acc16::ROUND_N == 0) &&
               (d.intermediate_size % llama_acc16::ROUND_N == 0) &&
               (d.D % llama_acc16::K_SLICE == 0) &&
               (d.DQ % llama_acc16::K_SLICE == 0) &&
               (d.intermediate_size % llama_acc16::K_SLICE == 0);
    }

    llama_prefill_context() {}
    llama_prefill_context(
        npu_xclbin_manager* npu,
        llama_desc* model_desc,
        LM_Config& config,
        uint32_t MAX_L
    ) : desc(model_desc), acc16_max_l(MAX_L) {
        const char* xdir = std::getenv("LLAMA_XCLBIN_DIR");
        const std::string dir = (xdir && xdir[0])
            ? std::string(xdir)
            : utils::path_join(config.exec_path, "xclbins", config.model_name);
        const std::string acc16_path = utils::path_join(dir, "mm_acc16_q41.xclbin");
        const char* no_acc16 = std::getenv("LLAMA_NO_ACC16");
        const bool want_acc16 = !(no_acc16 && no_acc16[0] == '1') &&
                                acc16_shapes_supported(*desc) &&
                                std::filesystem::exists(acc16_path);

        this->mha_seq_gen = std::make_unique<MHA>(desc->mha_type, desc->num_kv_heads);

        if (want_acc16) {
            this->use_acc16 = true;
            this->acc16_app_manager = npu->register_xclbin(acc16_path);
            if (!npu->is_preemption_enabled()) {
                this->sw.ensure(this->acc16_app_manager, utils::path_join(dir, "llama_prefill.switches"));
            }
            this->mha_app_manager = this->sw.ready
                ? this->acc16_app_manager
                : npu->register_xclbin(utils::path_join(dir, "attn.xclbin"));
            this->acc16_mha = this->mha_app_manager->create_app();
            return;
        }

        this->mha_app_manager = npu->register_xclbin(utils::path_join(dir, "attn.xclbin"));

        this->gemm_app_manager = npu->register_xclbin(utils::path_join(dir, "mm.xclbin"));
        this->dequant_app_manager = npu->register_xclbin(utils::path_join(dir, "dequant.xclbin"));

        this->gemm_seq_gen = std::make_unique<Gemm>(config);
        this->dequant_seq_gen = std::make_unique<Dequant>(config);

        this->dequant_block = std::make_unique<llama_dequant_prefill_context>(
            desc,
            dequant_seq_gen.get(),
            dequant_app_manager,
            !npu->is_preemption_enabled()
        );

        this->attn_block = std::make_unique<llama_attn_block_prefill_context>(
            desc,
            gemm_seq_gen.get(),
            mha_seq_gen.get(),
            &common_bufs,
            gemm_app_manager,
            mha_app_manager
        );

        this->mlp = std::make_unique<llama_mlp_prefill_context>(
            desc,
            gemm_seq_gen.get(),
            &common_bufs,
            gemm_app_manager
        );

        this->attn_block->set_max_length(MAX_L);
    }

    void set_max_length(uint32_t MAX_L) {
        this->acc16_max_l = MAX_L;
        this->acc16_mha_begin_old = -1;
        if (this->attn_block) this->attn_block->set_max_length(MAX_L);
    }
    void set_kv_layout(size_t K03, size_t K47, size_t V03, size_t V47) {
        this->acc16_K03_offset = K03;
        this->acc16_K47_offset = K47;
        this->acc16_V03_offset = V03;
        this->acc16_V47_offset = V47;
        this->acc16_mha_begin_old = -1;
        if (this->attn_block) this->attn_block->set_kv_layout(K03, K47, V03, V47);
    }

    /// @brief Computes the row geometry of a prefill call and readies every block.
    /// @param L_in     number of tokens to prefill
    /// @param L_begin  context length already in the kv cache
    llama_prefill_shape setup(int L_in, int L_begin) {
        llama_prefill_shape s;
        s.L_in = L_in;
        s.L_begin = L_begin;

        const int l_min = this->use_acc16 ? (int)llama_acc16::ROUND_M : L_MIN;
        uint32_t L_chunk = this->mha_seq_gen->get_chunk_size();
        s.L_begin_chunked = (L_begin / L_chunk) * L_chunk;
        s.L_offset = L_begin - s.L_begin_chunked;
        s.L_end_chunked = s.L_begin_chunked + (L_in + s.L_offset + l_min - 1) / l_min * l_min;
        s.L_padded = s.L_end_chunked - s.L_begin_chunked;

        if (this->use_acc16) {
            const uint32_t D = desc->D, DQ = desc->DQ, DK = desc->DK, DV = desc->DV, I = desc->intermediate_size;
            if (s.L_padded > this->acc16_cap_rows) {
                this->acc16_cap_rows = s.L_padded;
                const uint32_t max_in = std::max(D, DQ);
                this->acc16_x_bfp    = this->acc16_app_manager->create_bo_buffer<uint8_t>(llama_acc16::x_bytes(this->acc16_cap_rows, max_in));
                this->acc16_hid_bfp  = this->acc16_app_manager->create_bo_buffer<uint8_t>(llama_acc16::x_bytes(this->acc16_cap_rows, I));
                this->acc16_qkv      = this->acc16_app_manager->create_bo_buffer<bf16>((size_t)this->acc16_cap_rows * (DK + DV + DQ));
                this->acc16_q        = this->mha_app_manager->create_bo_buffer<bf16>((size_t)this->acc16_cap_rows * DQ);
                this->acc16_attn_out = this->mha_app_manager->create_bo_buffer<bf16>((size_t)this->acc16_cap_rows * DQ);
                this->acc16_up_gate  = this->acc16_app_manager->create_bo_buffer<bf16>((size_t)this->acc16_cap_rows * (2 * I));
                common_bufs.o        = this->acc16_app_manager->create_bo_buffer<bf16>((size_t)this->acc16_cap_rows * D);
                common_bufs.residual = buffer<bf16>((size_t)this->acc16_cap_rows * D);
            }
            // Zero only the active L_padded rows of residual & q padding
            std::memset(common_bufs.residual.data(), 0, (size_t)s.L_padded * D * sizeof(bf16));
            common_bufs.residual_2d.assign(common_bufs.residual, D, s.L_offset);

            auto it = this->acc16_apps.find(s.L_padded);
            if (it == this->acc16_apps.end()) {
                auto apps = std::make_unique<acc16_shape_apps>();
                apps->qkv     = this->acc16_app_manager->create_app();
                apps->o       = this->acc16_app_manager->create_app();
                apps->up_gate = this->acc16_app_manager->create_app();
                apps->down    = this->acc16_app_manager->create_app();
                llama_acc16::gen_seq(apps->qkv.seq(),     s.L_padded, D,  DK + DV + DQ, desc->get_qkvo_offset(),   0, 0);
                llama_acc16::gen_seq(apps->o.seq(),       s.L_padded, DQ, D,            desc->get_attn_o_offset(), 0, 0);
                llama_acc16::gen_seq(apps->up_gate.seq(), s.L_padded, D,  2 * I,        desc->get_upgate_offset(), 0, 0);
                llama_acc16::gen_seq(apps->down.seq(),    s.L_padded, I,  D,            desc->get_down_offset(),   0, 0, 0, 0, true);
                it = this->acc16_apps.emplace(s.L_padded, std::move(apps)).first;
            }
            this->acc16_cur = it->second.get();

            if (this->acc16_mha_begin_old != s.L_begin_chunked || this->acc16_mha_end_old != s.L_end_chunked) {
                this->mha_seq_gen->generate_mha_sequence(this->acc16_mha.seq(), s.L_begin_chunked, s.L_end_chunked, this->acc16_max_l, false);
                this->acc16_mha_begin_old = s.L_begin_chunked;
                this->acc16_mha_end_old   = s.L_end_chunked;
            }
            return s;
        }

        if (L_padded_old != s.L_padded) {
            common_bufs.x = this->gemm_app_manager->create_bo_buffer<bf16>((size_t)s.L_padded * desc->D);
            common_bufs.o = this->gemm_app_manager->create_bo_buffer<bf16>((size_t)s.L_padded * desc->D);
            common_bufs.residual = buffer<bf16>((size_t)s.L_padded * desc->D);
            L_padded_old = s.L_padded;
        }
        // rows outside [L_offset, L_offset + L_in) are padding; they still take
        // part in every gemm, so leave no stale values in them.
        common_bufs.residual.memset((bf16)0.0f);

        common_bufs.x_2d.assign(common_bufs.x, desc->D, s.L_offset);
        common_bufs.residual_2d.assign(common_bufs.residual, desc->D, s.L_offset);

        this->attn_block->setup(s);
        this->mlp->setup(s);

        return s;
    }

    /// @brief Row `i` of the residual stream, where the embeddings are written.
    buffer<bf16>& residual_row(int i) { return common_bufs.residual_2d[i]; }

    /// @brief SHARE_Q4_1 acc16 forward pass for one decoder layer.
    buffer<bf16> forward_acc16(
        const llama_prefill_shape& s,
        buffer<u8>& proj_weights,
        buffer<bf16>& rms_weights,
        buffer<bf16>& kv_cache
    ) {
        PREFILL_PROF_INIT();
        const uint32_t D = desc->D, DQ = desc->DQ, DK = desc->DK, DV = desc->DV, I = desc->intermediate_size;
        const uint32_t QKV_DIM = DK + DV + DQ;
        const size_t x_sz   = llama_acc16::x_bytes(s.L_padded, D);
        const size_t qkv_sz = (size_t)s.L_padded * QKV_DIM * sizeof(bf16);
        const size_t q_sz   = (size_t)s.L_padded * DQ * sizeof(bf16);
        const size_t o_sz   = (size_t)s.L_padded * D * sizeof(bf16);
        const size_t ug_sz  = (size_t)s.L_padded * (2 * I) * sizeof(bf16);
        const size_t hid_sz = llama_acc16::x_bytes(s.L_padded, I);

        // 1. Input RMSNorm + bfp16 pack -> QKV projection (K | V | Q contiguous)
        llama_acc16::rms_norm_and_pack_x_bf16(
            this->acc16_x_bfp.data(), common_bufs.residual.data(), rms_weights.data(),
            s.L_padded, s.L_offset, s.L_in, D
        );
        this->acc16_x_bfp.sync_to_device_bytes(x_sz);
        this->acc16_cur->qkv(this->acc16_qkv, this->acc16_x_bfp, proj_weights);
        this->acc16_qkv.sync_from_device_bytes(qkv_sz);
        PREFILL_PROF_TICK("acc16:qkv_proj");

        // 2. Extract K|V|Q, apply RoPE to Q & K, scatter K/V into striped kv_cache
        const size_t k_half_elems = DK / 2;
        const size_t v_half_elems = DV / 2;
        const size_t k_bytes = (size_t)s.L_in * k_half_elems * sizeof(bf16);
        const size_t v_bytes = (size_t)s.L_in * v_half_elems * sizeof(bf16);
        kv_cache.sync_range_from_device_exact((this->acc16_K03_offset + (size_t)s.L_begin * k_half_elems) * sizeof(bf16), k_bytes);
        kv_cache.sync_range_from_device_exact((this->acc16_K47_offset + (size_t)s.L_begin * k_half_elems) * sizeof(bf16), k_bytes);
        kv_cache.sync_range_from_device_exact((this->acc16_V03_offset + (size_t)s.L_begin * v_half_elems) * sizeof(bf16), v_bytes);
        kv_cache.sync_range_from_device_exact((this->acc16_V47_offset + (size_t)s.L_begin * v_half_elems) * sizeof(bf16), v_bytes);

        if (s.L_offset > 0)
            std::memset(this->acc16_q.data(), 0, (size_t)s.L_offset * DQ * sizeof(bf16));
        if (s.L_offset + s.L_in < s.L_padded)
            std::memset(this->acc16_q.data() + (size_t)(s.L_offset + s.L_in) * DQ, 0,
                        (size_t)(s.L_padded - s.L_offset - s.L_in) * DQ * sizeof(bf16));

        bf16* k03_base = kv_cache.data() + this->acc16_K03_offset + (size_t)s.L_begin * k_half_elems;
        bf16* k47_base = kv_cache.data() + this->acc16_K47_offset + (size_t)s.L_begin * k_half_elems;
        bf16* v03_base = kv_cache.data() + this->acc16_V03_offset + (size_t)s.L_begin * v_half_elems;
        bf16* v47_base = kv_cache.data() + this->acc16_V47_offset + (size_t)s.L_begin * v_half_elems;

        #pragma omp parallel for schedule(static) if(s.L_in >= 32)
        for (int l = 0; l < s.L_in; l++) {
            const int row = s.L_offset + l;
            bf16* qkv_row = this->acc16_qkv.data() + (size_t)row * QKV_DIM;
            bf16* k_src = qkv_row;
            bf16* v_src = qkv_row + DK;
            bf16* q_src = qkv_row + DK + DV;
            bf16* q_dst = this->acc16_q.data() + (size_t)row * DQ;

            std::memcpy(q_dst, q_src, DQ * sizeof(bf16));
            buffer<bf16> q_view(q_dst, DQ);
            llama_cpu_func::_rope(q_view, l + s.L_begin, desc->DH, desc->inv_freq);

            bf16 k_tmp_arr[2048];
            assert(DK <= 2048);
            std::memcpy(k_tmp_arr, k_src, DK * sizeof(bf16));
            buffer<bf16> k_view(k_tmp_arr, DK);
            llama_cpu_func::_rope(k_view, l + s.L_begin, desc->DH, desc->inv_freq);

            std::memcpy(k03_base + (size_t)l * k_half_elems, k_tmp_arr,                k_half_elems * sizeof(bf16));
            std::memcpy(k47_base + (size_t)l * k_half_elems, k_tmp_arr + k_half_elems, k_half_elems * sizeof(bf16));
            std::memcpy(v03_base + (size_t)l * v_half_elems, v_src,                v_half_elems * sizeof(bf16));
            std::memcpy(v47_base + (size_t)l * v_half_elems, v_src + v_half_elems, v_half_elems * sizeof(bf16));
        }

        this->acc16_q.sync_to_device_bytes(q_sz);
        kv_cache.sync_range_to_device_exact((this->acc16_K03_offset + (size_t)s.L_begin * k_half_elems) * sizeof(bf16), k_bytes);
        kv_cache.sync_range_to_device_exact((this->acc16_K47_offset + (size_t)s.L_begin * k_half_elems) * sizeof(bf16), k_bytes);
        kv_cache.sync_range_to_device_exact((this->acc16_V03_offset + (size_t)s.L_begin * v_half_elems) * sizeof(bf16), v_bytes);
        kv_cache.sync_range_to_device_exact((this->acc16_V47_offset + (size_t)s.L_begin * v_half_elems) * sizeof(bf16), v_bytes);
        PREFILL_PROF_TICK("acc16:rope+kv");

        // 3. Attention (MHA)
#if !defined(FLM_USE_HRX)
        if (this->sw.ready) {
            std::vector<llama_launch::hop> hops;
            hops.push_back({"mm_then_attn", {this->acc16_mha.create_run(this->acc16_attn_out, this->acc16_q, kv_cache)}});
            this->sw.window_warm(this->acc16_app_manager, hops, "attn_then_mm");
        } else {
            this->acc16_mha(this->acc16_attn_out, this->acc16_q, kv_cache);
        }
#else
        this->acc16_mha(this->acc16_attn_out, this->acc16_q, kv_cache);
#endif
        this->acc16_attn_out.sync_from_device_bytes(q_sz);
        PREFILL_PROF_TICK("acc16:mha");

        // 4. O projection + residual add
        llama_acc16::pack_x_bf16(this->acc16_x_bfp.data(), this->acc16_attn_out.data(), s.L_padded, s.L_offset, s.L_in, DQ);
        this->acc16_x_bfp.sync_to_device_bytes(llama_acc16::x_bytes(s.L_padded, DQ));
        this->acc16_cur->o(common_bufs.o, this->acc16_x_bfp, proj_weights);
        common_bufs.o.sync_from_device_bytes(o_sz);
        {
            const size_t n = (size_t)s.L_in * D;
            bf16* res_p = common_bufs.residual.data() + (size_t)s.L_offset * D;
            bf16* o_p   = common_bufs.o.data()        + (size_t)s.L_offset * D;
            buffer<bf16> rv(res_p, n), ov(o_p, n);
            llama_cpu_func::_residual_add(rv, ov, rv);
        }
        PREFILL_PROF_TICK("acc16:o_proj");

        // 5. Post-attention RMSNorm + bfp16 pack -> fused UP|GATE projection
        llama_acc16::rms_norm_and_pack_x_bf16(
            this->acc16_x_bfp.data(), common_bufs.residual.data(), rms_weights.data() + D,
            s.L_padded, s.L_offset, s.L_in, D
        );
        this->acc16_x_bfp.sync_to_device_bytes(x_sz);
        this->acc16_cur->up_gate(this->acc16_up_gate, this->acc16_x_bfp, proj_weights);
        this->acc16_up_gate.sync_from_device_bytes(ug_sz);
        PREFILL_PROF_TICK("acc16:up_gate_proj");

        // 6. SwiGLU + bfp16 pack -> DOWN projection + residual add
        llama_acc16::swiglu_interleaved_and_pack_x_bf16(
            this->acc16_hid_bfp.data(), this->acc16_up_gate.data(), s.L_padded, s.L_offset, s.L_in, I
        );
        this->acc16_hid_bfp.sync_to_device_bytes(hid_sz);
        this->acc16_cur->down(common_bufs.o, this->acc16_hid_bfp, proj_weights);
        common_bufs.o.sync_from_device_bytes(o_sz);
        {
            const size_t n = (size_t)s.L_in * D;
            bf16* res_p = common_bufs.residual.data() + (size_t)s.L_offset * D;
            bf16* o_p   = common_bufs.o.data()        + (size_t)s.L_offset * D;
            buffer<bf16> rv(res_p, n), ov(o_p, n);
            llama_cpu_func::_residual_add(rv, ov, rv);
        }
        PREFILL_PROF_TICK("acc16:down_proj");

        return common_bufs.residual;
    }

    /// @brief Runs one decoder layer over the whole batch, in place on the residual.
    buffer<bf16> forward(
        int layer_idx,
        const llama_prefill_shape& s,
        buffer<u8>& proj_weights,
        buffer<bf16>& rms_weights,
        buffer<bf16>& kv_cache
    ) {
        if (this->use_acc16) {
            return this->forward_acc16(s, proj_weights, rms_weights, kv_cache);
        }
        PREFILL_PROF_INIT();
        tensor_2d<bf16> rms_w(rms_weights, desc->D);

        // step 1: dequantize this layer's weights, overlapping the input norm
        this->dequant_block->start(proj_weights);
        #pragma omp parallel for schedule(static) if(llama_cpu_func::host_opt_enabled() && s.L_in >= 64)
        for (int i = 0; i < s.L_in; i++) {
            llama_cpu_func::_rms_norm(common_bufs.x_2d[i], common_bufs.residual_2d[i], rms_w[0]);
        }
        common_bufs.x.sync_to_device();
        this->dequant_block->wait();
        PREFILL_PROF_TICK("layer:dequant+input_rms_norm");

        // step 2: attention
        auto attn_out = this->attn_block->forward(s, this->dequant_block->qkvo_weights, kv_cache);
        llama_cpu_func::_residual_add(common_bufs.residual, attn_out, common_bufs.residual);
        PREFILL_PROF_TICK("layer:attn_block_total");

        // step 3: post-attention norm
        #pragma omp parallel for schedule(static) if(llama_cpu_func::host_opt_enabled() && s.L_in >= 64)
        for (int i = 0; i < s.L_in; i++) {
            llama_cpu_func::_rms_norm(common_bufs.x_2d[i], common_bufs.residual_2d[i], rms_w[1]);
        }
        common_bufs.x.sync_to_device();
        PREFILL_PROF_TICK("layer:post_attn_rms_norm");

        // step 4: mlp
        auto mlp_out = this->mlp->forward(
            this->dequant_block->up_weights,
            this->dequant_block->gate_weights,
            this->dequant_block->down_weights
        );
        llama_cpu_func::_residual_add(common_bufs.residual, mlp_out, common_bufs.residual);
        PREFILL_PROF_TICK("layer:mlp_block_total");

        return common_bufs.residual;
    }
};

#endif

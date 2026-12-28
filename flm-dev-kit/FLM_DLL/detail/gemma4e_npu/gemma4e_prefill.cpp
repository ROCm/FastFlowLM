// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "flm_override.hpp"
#include "gemma4e_prefill.hpp"
#include "metrices.hpp"
#include "gemma4e_prof.hpp"

// ---------------------------------------------------------------------------
// attention block
// ---------------------------------------------------------------------------

void gemma4e_attn_block_prefill_context::_forward_swa(
    const gemma4e_prefill_shape& s,
    gemma4e_layer_type_t type,
    buffer<bf16>& qkv_weights,
    buffer<bf16>& o_weights,
    buffer<bf16>& kv_cache,
    buffer<bf16>& q_norm,
    buffer<bf16>& k_norm,
    SafeTensors* reference,
    gemma4e_bfp::gemma4e_bfp_block* bfp,
    buffer<u8>* proj_weights,
    gemma4e_e4b_acc16::gemma4e_acc16_block* acc16
){
    const bool is_skip = is_skip_layer(type);
    PROF_BEGIN();
    const int D = desc->D;
    const int SWA_DQ = desc->SWA_DQ;
    const int SWA_DK = desc->SWA_DK;
    const int SWA_DV = desc->SWA_DV;

    bool qkv_done = false;
    buffer<bf16>* k_src = &bufs->k_buffer;
    buffer<bf16>* v_src = &bufs->v_buffer;

    if (acc16) {
        if (!acc16->x_hidden_ready) {
            acc16->pack(acc16->x_hidden, bufs->hidden_state_buffer, s.L_padded_512, s.L_offset, s.L_offset + s.L_effective, D);
            PROF_TICK("attn.pack");
        }
        acc16->x_hidden_ready = false;
        if (!is_skip && acc16->kv_mode(type) == gemma4e_e4b_acc16::gemma4e_acc16_block::QKV_FUSED) {
            const int stride = SWA_DQ + SWA_DK + SWA_DV;
            acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::QKV, type)(acc16->kv_tmp, acc16->x_hidden, *proj_weights);
            PROF_TICK("attn.q.npu");
            acc16->kv_tmp.sync_range_from_device_exact(0, (size_t)s.L_padded_512 * stride * sizeof(bf16));
            // Clear padding rows of q_buffer so stale values from earlier requests never poison attention.
            if (s.L_offset > 0)
                std::memset(bufs->q_buffer.data(), 0, (size_t)s.L_offset * SWA_DQ * sizeof(bf16));
            if (s.L_offset + s.L_effective < s.L_padded_512)
                std::memset(bufs->q_buffer.data() + (size_t)(s.L_offset + s.L_effective) * SWA_DQ, 0,
                            (size_t)(s.L_padded_512 - s.L_offset - s.L_effective) * SWA_DQ * sizeof(bf16));
            for (int r = s.L_offset; r < s.L_offset + s.L_effective; r++) {
                const bf16* src = acc16->kv_tmp.data() + (size_t)r * stride;
                std::memcpy(bufs->q_buffer.data() + (size_t)r * SWA_DQ, src, (size_t)SWA_DQ * sizeof(bf16));
                std::memcpy(acc16->k_host.data() + (size_t)r * SWA_DK, src + SWA_DQ, (size_t)SWA_DK * sizeof(bf16));
                std::memcpy(acc16->v_host.data() + (size_t)r * SWA_DV, src + SWA_DQ + SWA_DK, (size_t)SWA_DV * sizeof(bf16));
            }
            k_src = &acc16->k_host;
            v_src = &acc16->v_host;
            qkv_done = true;
        } else {
            acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::Q, type)(bufs->q_buffer, acc16->x_hidden, *proj_weights);
            PROF_TICK("attn.q.npu");
            if (!(!is_skip && acc16->kv_mode(type) == gemma4e_e4b_acc16::gemma4e_acc16_block::KV_FUSED && gemma4e_e4b_has_avx512())) {
                gemma4e_e4b_acc16::parallel_sync_from_device(bufs->q_buffer, (size_t)s.L_padded_512 * SWA_DQ * sizeof(bf16));
            }
        }
    }
    else if (bfp) {
        bfp->pack(bfp->x_hidden, bufs->hidden_state_buffer, s.L_padded_512, D);
        PROF_TICK("attn.pack");
        bfp->app(gemma4e_bfp::gemma4e_bfp_block::Q, type)(bufs->q_buffer, bfp->x_hidden, *proj_weights);
        PROF_TICK("attn.q.npu");
        bufs->q_buffer.sync_from_device();
    }
    else {
        FLM_OVERRIDE(q_swa_proj, q_swa_proj(bufs->q_buffer, bufs->hidden_state_buffer, qkv_weights), this->desc, type, s);
        bufs->q_buffer.sync_from_device();
    }
    PROF_TICK("attn.q_proj");

    DEBUG_BLOCK(2,
        buffer<bf16> q_ref;
        reference->load_weights(q_ref, "q_proj");
        buffer<bf16> q_valid = buffer<bf16>(bufs->q_buffer.data(), s.L_effective * SWA_DQ);
        buffer<bf16> q_valid_ref = buffer<bf16>(q_ref.data(), s.L_effective * SWA_DQ);
        print_error_metrics(get_error_metrics(q_valid, q_valid_ref), "SWA Q Projection Error: ");
    )
    bool swa_kv_packed_in_l1 = false;
    if (is_skip){
        gemma4e_cpu_func::_rope_rms_batch(bufs->q_buffer.data(), SWA_DQ, s.L_offset, s.L_begin, s.L_effective, q_norm.data(), type, desc->get_DH(type));
        bufs->q_buffer.sync_to_device();
    }
    else if (qkv_done) {
        gemma4e_cpu_func::_rope_rms_batch(bufs->q_buffer.data(), SWA_DQ, s.L_offset, s.L_begin, s.L_effective, q_norm.data(), type, desc->get_DH(type));
        bufs->q_buffer.sync_range_to_device_exact(0, (size_t)s.L_padded_512 * SWA_DQ * sizeof(bf16));
        gemma4e_cpu_func::_rope_rms_batch(k_src->data(), SWA_DK, s.L_offset, s.L_begin, s.L_effective, k_norm.data(), type, desc->get_DH(type));
        gemma4e_cpu_func::_rms_norm_batch(v_src->data(), v_src->data(), nullptr, SWA_DV, SWA_DV, s.L_effective, s.L_offset, s.L_offset);
    }
    else if (acc16 && acc16->kv_mode(type) == gemma4e_e4b_acc16::gemma4e_acc16_block::KV_FUSED) {
        auto run_kv = acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::KV, type).create_run(acc16->kv_tmp, acc16->x_hidden, *proj_weights);
        run_kv.start();
        if (gemma4e_e4b_has_avx512()) {
            gemma4e_e4b_acc16::rope_rms_pool_avx512(bufs->q_buffer.data(), SWA_DQ, s.L_offset, s.L_begin, s.L_effective,
                q_norm.data(), gemma4e_cpu_func::inv_freq_swa, desc->get_DH(type), &bufs->q_buffer);
        } else {
            gemma4e_cpu_func::_rope_rms_batch(bufs->q_buffer.data(), SWA_DQ, s.L_offset, s.L_begin, s.L_effective, q_norm.data(), type, desc->get_DH(type));
            gemma4e_e4b_acc16::parallel_sync_to_device(bufs->q_buffer, (size_t)s.L_padded_512 * SWA_DQ * sizeof(bf16));
        }
        flm::npu::wait_for_completion(run_kv, "SWA KV projection");
        k_src = &acc16->k_host;
        v_src = &acc16->v_host;
#if !defined(FLM_USE_HRX)
        if (sw_launch && sw_launch->ready && s.L_begin == 0 && s.L_offset == 0 && gemma4e_e4b_has_avx512()) {
            const int t_begin = s.sliding_l_begin / 16;
            const int t_end   = ((s.L_end_chunked + 127) / 128) * 8;
            const int keep_start = std::max(0, s.L_effective - (int)desc->SLIDING_LENGTH);
            gemma4e_e4b_sw::swa_kv_tmp_to_bfp16_avx512(
                kv_swa_bfp, acc16->kv_tmp, k_src->data(), v_src->data(),
                t_begin, t_end, s.L_effective, keep_start,
                (int)kv_swa_bfp_rows, (int)desc->num_kv_heads, (int)desc->SWA_DH,
                k_norm.data(), gemma4e_cpu_func::inv_freq_swa);
            swa_kv_packed_in_l1 = true;
        } else
#endif
        {
            const int stride = SWA_DK + SWA_DV;
            gemma4e_e4b_acc16::parallel_sync_from_device(acc16->kv_tmp, (size_t)s.L_padded_512 * stride * sizeof(bf16));
            if (gemma4e_e4b_has_avx512()) {
                gemma4e_e4b_acc16::kv_fused_rope_norm_pool_avx512(
                    k_src->data(), v_src->data(), acc16->kv_tmp.data(), SWA_DK, SWA_DV,
                    s.L_offset, s.L_begin, s.L_effective, k_norm.data(), gemma4e_cpu_func::inv_freq_swa, desc->get_DH(type));
            } else {
                for (int r = s.L_offset; r < s.L_offset + s.L_effective; r++) {
                    const bf16* src = acc16->kv_tmp.data() + (size_t)r * stride;
                    std::memcpy(k_src->data() + (size_t)r * SWA_DK, src, (size_t)SWA_DK * sizeof(bf16));
                    std::memcpy(v_src->data() + (size_t)r * SWA_DV, src + SWA_DK, (size_t)SWA_DV * sizeof(bf16));
                }
                gemma4e_cpu_func::_rope_rms_batch(k_src->data(), SWA_DK, s.L_offset, s.L_begin, s.L_effective, k_norm.data(), type, desc->get_DH(type));
                gemma4e_cpu_func::_rms_norm_batch(v_src->data(), v_src->data(), nullptr, SWA_DV, SWA_DV, s.L_effective, s.L_offset, s.L_offset);
            }
        }
    }
    else {
        auto run_k = acc16
            ? acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::K, type).create_run(bufs->k_buffer, acc16->x_hidden, *proj_weights)
            : (bfp
                ? bfp->app(gemma4e_bfp::gemma4e_bfp_block::K, type).create_run(bufs->k_buffer, bfp->x_hidden, *proj_weights)
                : FLM_OVERRIDE(k_swa_proj,
                    k_swa_proj.create_run(bufs->k_buffer, bufs->hidden_state_buffer, qkv_weights), this->desc, type, s));
        run_k.start();
        gemma4e_cpu_func::_rope_rms_batch(bufs->q_buffer.data(), SWA_DQ, s.L_offset, s.L_begin, s.L_effective, q_norm.data(), type, desc->get_DH(type));
        bufs->q_buffer.sync_to_device();
        flm::npu::wait_for_completion(run_k, "SWA K projection");
        bufs->k_buffer.sync_from_device();
        auto run_v = acc16
            ? acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::V, type).create_run(bufs->v_buffer, acc16->x_hidden, *proj_weights)
            : (bfp
                ? bfp->app(gemma4e_bfp::gemma4e_bfp_block::V, type).create_run(bufs->v_buffer, bfp->x_hidden, *proj_weights)
                : FLM_OVERRIDE(v_swa_proj,
                    v_swa_proj.create_run(bufs->v_buffer, bufs->hidden_state_buffer, qkv_weights), this->desc, type, s));
        run_v.start();
        gemma4e_cpu_func::_rope_rms_batch(bufs->k_buffer.data(), SWA_DK, s.L_offset, s.L_begin, s.L_effective, k_norm.data(), type, desc->get_DH(type));
        bufs->k_buffer.sync_to_device();
        flm::npu::wait_for_completion(run_v, "SWA V projection");
        bufs->v_buffer.sync_from_device();
        gemma4e_cpu_func::_rms_norm_batch(bufs->v_buffer.data(), bufs->v_buffer.data(), nullptr, SWA_DV, SWA_DV, s.L_effective, s.L_offset, s.L_offset);
        bufs->v_buffer.sync_to_device();
    }

    DEBUG_BLOCK(2,
        buffer<bf16> q_ref;
        reference->load_weights(q_ref, "q_embed");
        buffer<bf16> q_valid = buffer<bf16>(bufs->q_buffer.data(), s.L_effective * SWA_DQ);
        buffer<bf16> q_valid_ref = buffer<bf16>(q_ref.data(), s.L_effective * SWA_DQ);
        print_error_metrics(get_error_metrics(q_valid, q_valid_ref), "SWA Q Projection Error: ");
        if (!is_skip){
            buffer<bf16> k_ref;
            reference->load_weights(k_ref, "k_embed");
            buffer<bf16> k_valid = buffer<bf16>(bufs->k_buffer.data(), s.L_effective * SWA_DK);
            buffer<bf16> k_valid_ref = buffer<bf16>(k_ref.data(), s.L_effective * SWA_DK);
            print_error_metrics(get_error_metrics(k_valid, k_valid_ref), "SWA K Projection Error: ");

            buffer<bf16> v_ref;
            reference->load_weights(v_ref, "v_norm");
            buffer<bf16> v_valid = buffer<bf16>(bufs->v_buffer.data(), s.L_effective * SWA_DV);
            buffer<bf16> v_valid_ref = buffer<bf16>(v_ref.data(), s.L_effective * SWA_DV);
            print_error_metrics(get_error_metrics(v_valid, v_valid_ref), "SWA V Projection Error: ");
        }
    )
    PROF_TICK("attn.kv_proj+rope");
#if !defined(FLM_USE_HRX)
    if (sw_launch && sw_launch->ready) {
        const size_t k_bytes = (size_t)desc->num_kv_heads * gemma4e_e4b_sw::kv_bfp16_bytes(kv_swa_bfp_rows, desc->SWA_DH);
        const int t_begin = s.sliding_l_begin / 16;
        const int t_end   = ((s.L_end_chunked + 127) / 128) * 8;
        if (!is_skip && s.L_begin == 0 && s.L_offset == 0) {
            if (!swa_kv_packed_in_l1) {
                gemma4e_e4b_sw::pack_kv_bfp16_tiles(
                    kv_swa_bfp.data(), kv_swa_bfp.data() + k_bytes,
                    k_src->data(), v_src->data(),
                    t_begin, t_end, s.L_effective,
                    (int)kv_swa_bfp_rows, (int)desc->num_kv_heads, (int)desc->SWA_DH);
                gemma4e_e4b_acc16::parallel_sync_to_device(kv_swa_bfp, 2 * k_bytes);
            }
            if (!sw_swa_rl) {
                sw_swa_rl = std::make_unique<xrt::runlist>(sw_mm_mgr->create_runlist());
                sw_swa_rl->add(sw_launch->make_run("mm_then_swa"));
                sw_swa_rl->add(sw_swa_engine.create_run(bufs->attn_out_buffer, bufs->q_buffer, kv_swa_bfp));
                sw_swa_rl->add(sw_launch->make_run("swa_then_mm"));
            }
            sw_swa_rl->execute();
            const int SL = (int)desc->SLIDING_LENGTH;
            const int keep = std::min(s.L_effective, SL);
            const int start_i = s.L_effective - keep;
            bf16* dk_dst = kv_cache.data();
            bf16* dv_dst = kv_cache.data() + (size_t)SL * SWA_DK;
            for (int i = start_i; i < s.L_effective; i++) {
                const int ring = i % SL;
                std::memcpy(dk_dst + (size_t)ring * SWA_DK, k_src->data() + (size_t)i * SWA_DK, (size_t)SWA_DK * sizeof(bf16));
                std::memcpy(dv_dst + (size_t)ring * SWA_DV, v_src->data() + (size_t)i * SWA_DV, (size_t)SWA_DV * sizeof(bf16));
            }
            kv_cache.sync_to_device();
            sw_swa_rl->wait();
            PROF_TICK("attn.core.swa");
        } else {
            if (!is_skip) {
                sync_sliding_kv_cache(*k_src, *v_src, kv_cache_sliding_prefill, kv_cache, s.L_offset, s.L_begin, s.L_effective, s.sliding_l_begin, s.L_end_chunked, SWA_DK, SWA_DV);
            }
            PROF_TICK("attn.cache_sync");
            gemma4e_e4b_sw::pack_kv_bfp16_tiles(
                kv_swa_bfp.data(), kv_swa_bfp.data() + k_bytes,
                kv_cache_sliding_prefill.data(), kv_cache_sliding_prefill.data() + (size_t)MAX_L * SWA_DK,
                t_begin, t_end, s.L_begin + s.L_effective,
                (int)kv_swa_bfp_rows, (int)desc->num_kv_heads, (int)desc->SWA_DH);
            kv_swa_bfp.sync_to_device();
            sw_launch->run_guest(sw_mm_mgr, "mm_then_swa",
                sw_swa_engine.create_run(bufs->attn_out_buffer, bufs->q_buffer, kv_swa_bfp),
                "swa_then_mm");
            bufs->attn_out_buffer.sync_range_from_device_exact(0, (size_t)s.L_padded * SWA_DQ * sizeof(bf16));
            PROF_TICK("attn.core.swa");
        }
    } else
#endif
    {
        if (!is_skip){
            sync_sliding_kv_cache(*k_src, *v_src, kv_cache_sliding_prefill, kv_cache, s.L_offset, s.L_begin, s.L_effective, s.sliding_l_begin, s.L_end_chunked, SWA_DK, SWA_DV);
        }
        else{
            kv_cache_sliding_prefill.sync_from_device();
            kv_cache_sliding_prefill.sync_to_device();
        }
        PROF_TICK("attn.cache_sync");
        FLM_OVERRIDE(swa_attn_core,
            this->swa_engine(bufs->attn_out_buffer, bufs->q_buffer, kv_cache_sliding_prefill), type, s, this->MAX_L);
        bufs->attn_out_buffer.sync_from_device();
        PROF_TICK("attn.core.swa");
    }
    DEBUG_BLOCK(2,
        buffer<bf16> attn_out_ref;
        reference->load_weights(attn_out_ref, "attention_output");
        buffer<bf16> attn_out_valid = buffer<bf16>(bufs->attn_out_buffer.data(), s.L_effective * SWA_DQ);
        buffer<bf16> attn_out_valid_ref = buffer<bf16>(attn_out_ref.data(), s.L_effective * SWA_DQ);
        print_error_metrics(get_error_metrics(attn_out_valid, attn_out_valid_ref), "SWA Attention Output Error: ");
    )

    if (acc16) {
        const bool sync_attn_out = (sw_launch && sw_launch->ready && !is_skip && s.L_begin == 0 && s.L_offset == 0);
        if (acc16->has_half_pipe()) {
            const int H = s.L_padded_512 / 2;
            gemma4e_e4b_acc16::pack_x_bf16_range(acc16->x_attn.data(), reinterpret_cast<const uint16_t*>(bufs->attn_out_buffer.data()),
                0, H, s.L_offset, s.L_offset + s.L_effective, SWA_DQ, sync_attn_out ? &bufs->attn_out_buffer : nullptr, &acc16->x_attn);
            auto run_o0 = acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::O_H0, type).create_run(bufs->hidden_state_buffer, acc16->x_attn, *proj_weights);
            run_o0.start();
            gemma4e_e4b_acc16::pack_x_bf16_range(acc16->x_attn.data(), reinterpret_cast<const uint16_t*>(bufs->attn_out_buffer.data()),
                H, s.L_padded_512, s.L_offset, s.L_offset + s.L_effective, SWA_DQ, sync_attn_out ? &bufs->attn_out_buffer : nullptr, &acc16->x_attn);
            flm::npu::wait_for_completion(run_o0, "SWA O_H0");
            // Launch O_H1 async so caller can overlap post_res_norm_pack(h0) with O_H1!
            acc16->pending_o_h1 = acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::O_H1, type).create_run(bufs->hidden_state_buffer, acc16->x_attn, *proj_weights);
            acc16->pending_o_h1.start();
            acc16->has_pending_o_h1 = true;
            PROF_TICK("attn.o.npu");
        } else {
            acc16->pack(acc16->x_attn, bufs->attn_out_buffer, s.L_padded_512, s.L_offset, s.L_offset + s.L_effective, SWA_DQ, sync_attn_out);
            PROF_TICK("attn.pack");
            acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::O, type)(bufs->hidden_state_buffer, acc16->x_attn, *proj_weights);
            PROF_TICK("attn.o.npu");
        }
        if (!gemma4e_e4b_has_avx512()) {
            gemma4e_e4b_acc16::parallel_sync_from_device(bufs->hidden_state_buffer, (size_t)s.L_padded_512 * D * sizeof(bf16));
        }
    }
    else if (bfp) {
        bfp->pack(bfp->x_attn, bufs->attn_out_buffer, s.L_padded_512, SWA_DQ);
        PROF_TICK("attn.pack");
        bfp->app(gemma4e_bfp::gemma4e_bfp_block::O, type)(bufs->hidden_state_buffer, bfp->x_attn, *proj_weights);
        PROF_TICK("attn.o.npu");
        bufs->hidden_state_buffer.sync_from_device();
    }
    else {
        FLM_OVERRIDE(o_swa_proj,
            this->o_swa_proj(bufs->hidden_state_buffer, bufs->attn_out_buffer, o_weights), this->desc, type, s);
        bufs->hidden_state_buffer.sync_from_device();
    }
    PROF_TICK("attn.o_proj");

    DEBUG_BLOCK(2,
        buffer<bf16> o_proj_ref;
        reference->load_weights(o_proj_ref, "after_o_proj");
        buffer<bf16> o_proj_valid = buffer<bf16>(bufs->hidden_state_buffer.data(), s.L_effective * D);
        buffer<bf16> o_proj_valid_ref = buffer<bf16>(o_proj_ref.data(), s.L_effective * D);
        print_error_metrics(get_error_metrics(o_proj_valid, o_proj_valid_ref), "SWA O Projection Error: ");
    )
}

void gemma4e_attn_block_prefill_context::_forward_global(
    const gemma4e_prefill_shape& s,
    gemma4e_layer_type_t type,
    buffer<bf16>& qkv_weights,
    buffer<bf16>& o_weights,
    buffer<bf16>& kv_cache,
    buffer<bf16>& q_norm,
    buffer<bf16>& k_norm,
    SafeTensors* reference,
    gemma4e_bfp::gemma4e_bfp_block* bfp,
    buffer<u8>* proj_weights,
    gemma4e_e4b_acc16::gemma4e_acc16_block* acc16
){
    const bool is_skip = is_skip_layer(type);
    PROF_BEGIN();
    const int D = desc->D;
    const int DQ = desc->DQ;
    const int DK = desc->DK;
    const int DV = desc->DV;
    buffer<bf16>* k_src = &bufs->k_buffer;
    buffer<bf16>* v_src = &bufs->v_buffer;

    if (acc16) {
        if (!acc16->x_hidden_ready) {
            acc16->pack(acc16->x_hidden, bufs->hidden_state_buffer, s.L_padded_512, s.L_offset, s.L_offset + s.L_effective, D);
            PROF_TICK("attn.pack");
        }
        acc16->x_hidden_ready = false;
        acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::Q, type)(bufs->q_buffer, acc16->x_hidden, *proj_weights);
        PROF_TICK("attn.q.npu");
        bufs->q_buffer.sync_range_from_device_exact(0, (size_t)s.L_padded_512 * DQ * sizeof(bf16));
    }
    else if (bfp) {
        bfp->pack(bfp->x_hidden, bufs->hidden_state_buffer, s.L_padded_512, D);
        PROF_TICK("attn.pack");
        bfp->app(gemma4e_bfp::gemma4e_bfp_block::Q, type)(bufs->q_buffer, bfp->x_hidden, *proj_weights);
        PROF_TICK("attn.q.npu");
        bufs->q_buffer.sync_from_device();
    }
    else {
        FLM_OVERRIDE(q_global_proj, q_global_proj(bufs->q_buffer, bufs->hidden_state_buffer, qkv_weights), this->desc, type, s);
        bufs->q_buffer.sync_from_device();
    }
    PROF_TICK("attn.q_proj");

    DEBUG_BLOCK(2,
        buffer<bf16> q_ref;
        reference->load_weights(q_ref, "q_proj");
        buffer<bf16> q_valid = buffer<bf16>(bufs->q_buffer.data(), s.L_effective * DQ);
        buffer<bf16> q_valid_ref = buffer<bf16>(q_ref.data(), s.L_effective * DQ);
        print_error_metrics(get_error_metrics(q_valid, q_valid_ref), "Q Projection Error: ");
    )
    if (is_skip){
        gemma4e_cpu_func::_rope_rms_batch(bufs->q_buffer.data(), DQ, s.L_offset, s.L_begin, s.L_effective, q_norm.data(), type, desc->get_DH(type));
        bufs->q_buffer.sync_to_device();
    }
    else if (acc16 && acc16->kv_mode(type) == gemma4e_e4b_acc16::gemma4e_acc16_block::KV_FUSED) {
        auto run_kv = acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::KV, type).create_run(acc16->kv_tmp, acc16->x_hidden, *proj_weights);
        run_kv.start();
        gemma4e_cpu_func::_rope_rms_batch(bufs->q_buffer.data(), DQ, s.L_offset, s.L_begin, s.L_effective, q_norm.data(), type, desc->get_DH(type));
        bufs->q_buffer.sync_range_to_device_exact(0, (size_t)s.L_padded_512 * DQ * sizeof(bf16));
        flm::npu::wait_for_completion(run_kv, "global KV projection");
        const int stride = DK + DV;
        acc16->kv_tmp.sync_range_from_device_exact(0, (size_t)s.L_padded_512 * stride * sizeof(bf16));
        for (int r = s.L_offset; r < s.L_offset + s.L_effective; r++) {
            const bf16* src = acc16->kv_tmp.data() + (size_t)r * stride;
            std::memcpy(acc16->k_host.data() + (size_t)r * DK, src, (size_t)DK * sizeof(bf16));
            std::memcpy(acc16->v_host.data() + (size_t)r * DV, src + DK, (size_t)DV * sizeof(bf16));
        }
        k_src = &acc16->k_host;
        v_src = &acc16->v_host;
        gemma4e_cpu_func::_rope_rms_batch(k_src->data(), DK, s.L_offset, s.L_begin, s.L_effective, k_norm.data(), type, desc->get_DH(type));
        gemma4e_cpu_func::_rms_norm_batch(v_src->data(), v_src->data(), nullptr, DV, DV, s.L_effective, s.L_offset, s.L_offset);
    }
    else {
        auto run_k = acc16
            ? acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::K, type).create_run(bufs->k_buffer, acc16->x_hidden, *proj_weights)
            : (bfp
                ? bfp->app(gemma4e_bfp::gemma4e_bfp_block::K, type).create_run(bufs->k_buffer, bfp->x_hidden, *proj_weights)
                : FLM_OVERRIDE(k_global_proj,
                    k_global_proj.create_run(bufs->k_buffer, bufs->hidden_state_buffer, qkv_weights), this->desc, type, s));
        run_k.start();
        gemma4e_cpu_func::_rope_rms_batch(bufs->q_buffer.data(), DQ, s.L_offset, s.L_begin, s.L_effective, q_norm.data(), type, desc->get_DH(type));
        bufs->q_buffer.sync_to_device();
        flm::npu::wait_for_completion(run_k, "global K projection");
        bufs->k_buffer.sync_from_device();

        auto run_v = acc16
            ? acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::V, type).create_run(bufs->v_buffer, acc16->x_hidden, *proj_weights)
            : (bfp
                ? bfp->app(gemma4e_bfp::gemma4e_bfp_block::V, type).create_run(bufs->v_buffer, bfp->x_hidden, *proj_weights)
                : FLM_OVERRIDE(v_global_proj,
                    v_global_proj.create_run(bufs->v_buffer, bufs->hidden_state_buffer, qkv_weights), this->desc, type, s));
        run_v.start();
        gemma4e_cpu_func::_rope_rms_batch(bufs->k_buffer.data(), DK, s.L_offset, s.L_begin, s.L_effective, k_norm.data(), type, desc->get_DH(type));
        bufs->k_buffer.sync_to_device();
        flm::npu::wait_for_completion(run_v, "global V projection");

        bufs->v_buffer.sync_from_device();
        gemma4e_cpu_func::_rms_norm_batch(bufs->v_buffer.data(), bufs->v_buffer.data(), nullptr, DV, DV, s.L_effective, s.L_offset, s.L_offset);
        bufs->v_buffer.sync_to_device();
    }

    DEBUG_BLOCK(2,
        buffer<bf16> q_ref;
        reference->load_weights(q_ref, "q_embed");
        buffer<bf16> q_valid = buffer<bf16>(bufs->q_buffer.data(), s.L_effective * DQ);
        buffer<bf16> q_valid_ref = buffer<bf16>(q_ref.data(), s.L_effective * DQ);
        print_error_metrics(get_error_metrics(q_valid, q_valid_ref), "Q Projection Error: ");

        buffer<bf16> k_ref;
        reference->load_weights(k_ref, "k_embed");
        buffer<bf16> k_valid = buffer<bf16>(bufs->k_buffer.data(), s.L_effective * DK);
        buffer<bf16> k_valid_ref = buffer<bf16>(k_ref.data(), s.L_effective * DK);
        print_error_metrics(get_error_metrics(k_valid, k_valid_ref), "K Projection Error: ");

        buffer<bf16> v_ref;
        reference->load_weights(v_ref, "v_norm");
        buffer<bf16> v_valid = buffer<bf16>(bufs->v_buffer.data(), s.L_effective * DV);
        buffer<bf16> v_valid_ref = buffer<bf16>(v_ref.data(), s.L_effective * DV);
        print_error_metrics(get_error_metrics(v_valid, v_valid_ref), "V Projection Error: ");
    )
    PROF_TICK("attn.kv_proj+rope");
#if !defined(FLM_USE_HRX)
    if (sw_launch && sw_launch->ready) {
        const size_t k_bytes = (size_t)desc->num_kv_heads * gemma4e_e4b_sw::kv_bfp16_bytes(kv_glb_bfp_rows, desc->DH);
        const int t_end = ((s.L_end_chunked + 127) / 128) * 8;
        if (!is_skip && s.L_begin == 0 && s.L_offset == 0) {
            gemma4e_e4b_sw::pack_kv_bfp16_tiles(
                kv_glb_bfp.data(), kv_glb_bfp.data() + k_bytes,
                k_src->data(), v_src->data(),
                0, t_end, s.L_effective,
                (int)kv_glb_bfp_rows, (int)desc->num_kv_heads, (int)desc->DH);
            gemma4e_e4b_acc16::parallel_sync_to_device(kv_glb_bfp, 2 * k_bytes);
            if (!sw_attn_g_rl) {
                sw_attn_g_rl = std::make_unique<xrt::runlist>(sw_mm_mgr->create_runlist());
                sw_attn_g_rl->add(sw_launch->make_run("mm_then_attn_g"));
                sw_attn_g_rl->add(sw_attn_g_engine.create_run(bufs->attn_out_buffer, bufs->q_buffer, kv_glb_bfp));
                sw_attn_g_rl->add(sw_launch->make_run("attn_g_then_mm"));
            }
            sw_attn_g_rl->execute();
            const size_t v_base = (size_t)MAX_L * DK * sizeof(bf16);
            std::memcpy(kv_cache.data(), k_src->data(), (size_t)s.L_effective * DK * sizeof(bf16));
            std::memcpy(kv_cache.data() + (size_t)MAX_L * DK, v_src->data(), (size_t)s.L_effective * DV * sizeof(bf16));
            kv_cache.sync_range_to_device_exact(0, (size_t)s.L_effective * DK * sizeof(bf16));
            kv_cache.sync_range_to_device_exact(v_base, (size_t)s.L_effective * DV * sizeof(bf16));
            sw_attn_g_rl->wait();
            PROF_TICK("attn.core.global");
        } else {
            if (!is_skip) {
                sync_kv_cache(*k_src, *v_src, kv_cache_global_prefill, kv_cache, s.L_offset, s.L_begin, s.L_effective, DK, DV);
            }
            PROF_TICK("attn.cache_sync");
            gemma4e_e4b_sw::pack_kv_bfp16_tiles(
                kv_glb_bfp.data(), kv_glb_bfp.data() + k_bytes,
                kv_cache_global_prefill.data(), kv_cache_global_prefill.data() + (size_t)MAX_L * DK,
                0, t_end, s.L_begin + s.L_effective,
                (int)kv_glb_bfp_rows, (int)desc->num_kv_heads, (int)desc->DH);
            kv_glb_bfp.sync_to_device();
            sw_launch->run_guest(sw_mm_mgr, "mm_then_attn_g",
                sw_attn_g_engine.create_run(bufs->attn_out_buffer, bufs->q_buffer, kv_glb_bfp),
                "attn_g_then_mm");
            bufs->attn_out_buffer.sync_range_from_device_exact(0, (size_t)s.L_padded * DQ * sizeof(bf16));
            PROF_TICK("attn.core.global");
        }
    } else
#endif
    {
        if (!is_skip){
            sync_kv_cache(*k_src, *v_src, kv_cache_global_prefill, kv_cache, s.L_offset, s.L_begin, s.L_effective, DK, DV);
        }
        else {
            kv_cache_global_prefill.sync_from_device();
            kv_cache_global_prefill.sync_to_device();
        }
        PROF_TICK("attn.cache_sync");
        FLM_OVERRIDE(global_attn_core,
            this->mha_engine(bufs->attn_out_buffer, bufs->q_buffer, kv_cache_global_prefill), type, s, this->MAX_L);
        DEBUG_BLOCK(2,
            header_print("info", "Attn done!");
        )
        bufs->attn_out_buffer.sync_from_device();
        PROF_TICK("attn.core.global");
    }
    DEBUG_BLOCK(2,
        buffer<bf16> attn_out_ref;
        reference->load_weights(attn_out_ref, "attention_output");
        buffer<bf16> attn_out_valid = buffer<bf16>(bufs->attn_out_buffer.data(), s.L_effective * DQ);
        buffer<bf16> attn_out_valid_ref = buffer<bf16>(attn_out_ref.data(), s.L_effective * DQ);
        print_error_metrics(get_error_metrics(attn_out_valid, attn_out_valid_ref), "Attention Output Error: ");
    )

    if (acc16) {
        const bool sync_attn_out = (sw_launch && sw_launch->ready && !is_skip && s.L_begin == 0 && s.L_offset == 0);
        if (acc16->has_half_pipe()) {
            const int H = s.L_padded_512 / 2;
            gemma4e_e4b_acc16::pack_x_bf16_range(acc16->x_attn.data(), reinterpret_cast<const uint16_t*>(bufs->attn_out_buffer.data()),
                0, H, s.L_offset, s.L_offset + s.L_effective, DQ, sync_attn_out ? &bufs->attn_out_buffer : nullptr, &acc16->x_attn);
            auto run_o0 = acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::O_H0, type).create_run(bufs->hidden_state_buffer, acc16->x_attn, *proj_weights);
            run_o0.start();
            gemma4e_e4b_acc16::pack_x_bf16_range(acc16->x_attn.data(), reinterpret_cast<const uint16_t*>(bufs->attn_out_buffer.data()),
                H, s.L_padded_512, s.L_offset, s.L_offset + s.L_effective, DQ, sync_attn_out ? &bufs->attn_out_buffer : nullptr, &acc16->x_attn);
            flm::npu::wait_for_completion(run_o0, "Global O_H0");
            acc16->pending_o_h1 = acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::O_H1, type).create_run(bufs->hidden_state_buffer, acc16->x_attn, *proj_weights);
            acc16->pending_o_h1.start();
            acc16->has_pending_o_h1 = true;
            PROF_TICK("attn.o.npu");
        } else {
            acc16->pack(acc16->x_attn, bufs->attn_out_buffer, s.L_padded_512, s.L_offset, s.L_offset + s.L_effective, DQ, sync_attn_out);
            PROF_TICK("attn.pack");
            acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::O, type)(bufs->hidden_state_buffer, acc16->x_attn, *proj_weights);
            PROF_TICK("attn.o.npu");
        }
        if (!gemma4e_e4b_has_avx512()) {
            gemma4e_e4b_acc16::parallel_sync_from_device(bufs->hidden_state_buffer, (size_t)s.L_padded_512 * D * sizeof(bf16));
        }
    }
    else if (bfp) {
        bfp->pack(bfp->x_attn, bufs->attn_out_buffer, s.L_padded_512, DQ);
        PROF_TICK("attn.pack");
        bfp->app(gemma4e_bfp::gemma4e_bfp_block::O, type)(bufs->hidden_state_buffer, bfp->x_attn, *proj_weights);
        PROF_TICK("attn.o.npu");
        bufs->hidden_state_buffer.sync_from_device();
    }
    else {
        FLM_OVERRIDE(o_global_proj,
            this->o_global_proj(bufs->hidden_state_buffer, bufs->attn_out_buffer, o_weights), this->desc, type, s);
        bufs->hidden_state_buffer.sync_from_device();
    }
    PROF_TICK("attn.o_proj");

    DEBUG_BLOCK(2,
        buffer<bf16> o_proj_ref;
        reference->load_weights(o_proj_ref, "after_o_proj");
        buffer<bf16> o_proj_valid = buffer<bf16>(bufs->hidden_state_buffer.data(), s.L_effective * D);
        buffer<bf16> o_proj_valid_ref = buffer<bf16>(o_proj_ref.data(), s.L_effective * D);
        print_error_metrics(get_error_metrics(o_proj_valid, o_proj_valid_ref), "O Projection Error: ");
    )
}

void gemma4e_attn_block_prefill_context::sync_kv_cache(
    buffer<bf16>& buffer_k,
    buffer<bf16>& buffer_v,
    buffer<bf16>& prefill_cache,
    buffer<bf16>& decoding_cache,
    int L_offset,
    int L_begin,
    int L_effective,
    int DK, int DV
){
    bf16* prefill_k_cache_ptr = prefill_cache.data();
    bf16* prefill_v_cache_ptr = prefill_cache.data() + (size_t)MAX_L * DK;
    bf16* decoding_k_cache_ptr = decoding_cache.data();
    bf16* decoding_v_cache_ptr = decoding_cache.data() + (size_t)MAX_L * DK;
    // copy the existing cache up to L_begin from decoding_cache to prefill_cache, and then copy the new k cache from buffer_k and v cache from buffer_v to prefill_cache at the appropriate location, then sync the prefill_cache to device for the attention run
    // sync only the rows involved: the buffers span the whole context (MAX_L rows), a batch touches [0, L_begin + L_effective)
    const size_t k_bytes = (size_t)(L_begin + L_effective) * DK * sizeof(bf16);
    const size_t v_bytes = (size_t)(L_begin + L_effective) * DV * sizeof(bf16);
    const size_t v_base  = (size_t)MAX_L * DK * sizeof(bf16);
    if (L_begin > 0) {
        decoding_cache.sync_range_from_device_exact(0, (size_t)L_begin * DK * sizeof(bf16));
        decoding_cache.sync_range_from_device_exact(v_base, (size_t)L_begin * DV * sizeof(bf16));
    }
    prefill_cache.sync_range_from_device_exact(0, k_bytes);
    prefill_cache.sync_range_from_device_exact(v_base, v_bytes);
    memcpy(prefill_k_cache_ptr, decoding_k_cache_ptr, (size_t)L_begin * DK * sizeof(bf16)); // copy the existing cache up to L_begin
    memcpy(prefill_v_cache_ptr, decoding_v_cache_ptr, (size_t)L_begin * DV * sizeof(bf16)); // copy the existing cache up to L_begin

    prefill_k_cache_ptr += L_begin * DK;
    prefill_v_cache_ptr += L_begin * DV;
    decoding_k_cache_ptr += L_begin * DK;
    decoding_v_cache_ptr += L_begin * DV;

    // copy the new k cache and v cache to the appropriate location in prefill_cache and decoding_cache
    bf16* new_k_cache_ptr = buffer_k.data() + L_offset * DK;
    bf16* new_v_cache_ptr = buffer_v.data() + L_offset * DV;

    memcpy(prefill_k_cache_ptr, new_k_cache_ptr, (size_t)L_effective * DK * sizeof(bf16));
    memcpy(prefill_v_cache_ptr, new_v_cache_ptr, (size_t)L_effective * DV * sizeof(bf16));
    memcpy(decoding_k_cache_ptr, new_k_cache_ptr, (size_t)L_effective * DK * sizeof(bf16));
    memcpy(decoding_v_cache_ptr, new_v_cache_ptr, (size_t)L_effective * DV * sizeof(bf16));
    global_scratch_rows = std::max(global_scratch_rows, static_cast<size_t>(L_begin + L_effective));

    decoding_cache.sync_range_to_device_exact((size_t)L_begin * DK * sizeof(bf16), (size_t)L_effective * DK * sizeof(bf16));
    decoding_cache.sync_range_to_device_exact(v_base + (size_t)L_begin * DV * sizeof(bf16), (size_t)L_effective * DV * sizeof(bf16));
    prefill_cache.sync_range_to_device_exact(0, k_bytes);
    prefill_cache.sync_range_to_device_exact(v_base, v_bytes);
}

void gemma4e_attn_block_prefill_context::sync_sliding_kv_cache(
    buffer<bf16>& buffer_k,
    buffer<bf16>& buffer_v,
    buffer<bf16>& prefill_cache,
    buffer<bf16>& decoding_cache,
    int L_offset,
    int L_begin,
    int L_effective,
    int sliding_l_begin,
    int L_end_chunked,
    int DK, int DV
){
    const int SLIDING_LENGTH = desc->SLIDING_LENGTH;
    auto linear2ring = [sliding = SLIDING_LENGTH](int l) { return l % sliding; };
    int in_memory = (L_begin - SLIDING_LENGTH) > 0 ? L_begin - SLIDING_LENGTH : 0;
    int l_idx = in_memory % SLIDING_LENGTH;
    int local_offset = in_memory - sliding_l_begin;
    int local_length = L_end_chunked - sliding_l_begin;
    DEBUG_BLOCK(2,
        std::cout << "DEBUG: L_begin: " << L_begin << ", L_end_chunked: " << L_end_chunked << ", sliding_l_begin: " << sliding_l_begin << std::endl;
        std::cout << "DEBUG: in_memory: " << in_memory << std::endl;
        std::cout << "DEBUG: local_offset: " << local_offset << ", local_length: " << local_length << std::endl;
    )
    // | sliding_l_begin -> in_memory | in_memory -> L_begin | L_begin -> L_end | L_end -> L_end_chunked |
    // | Part 1                       | Part 2               | Part 3           | Part 4                 |

    int part_1_length = in_memory - sliding_l_begin;
    int part_2_length = L_begin - in_memory;
    int part_3_length = L_effective;
    int part_4_length = L_end_chunked - L_begin - L_effective;

    bf16* prefill_k_cache_ptr = prefill_cache.data() + sliding_l_begin * DK;
    bf16* prefill_v_cache_ptr = prefill_cache.data() + sliding_l_begin * DV + (size_t)MAX_L * DK;
    bf16* decoding_k_cache_ptr = decoding_cache.data();
    bf16* decoding_v_cache_ptr = decoding_cache.data() + SLIDING_LENGTH * DK;

    // copy the existing cache up to L_begin from decoding_cache to prefill_cache, and then copy the new k cache from buffer_k and v cache from buffer_v to prefill_cache at the appropriate location, then sync the prefill_cache to device for the attention run
    decoding_cache.sync_from_device();
    // the scratch spans the whole context; this call reads and writes its rows [sliding_l_begin, L_end_chunked) only
    const size_t scratch_rows = (size_t)(L_end_chunked - sliding_l_begin);
    const size_t scratch_k_offset = (size_t)sliding_l_begin * DK * sizeof(bf16);
    const size_t scratch_v_offset = (size_t)MAX_L * DK * sizeof(bf16) + (size_t)sliding_l_begin * DV * sizeof(bf16);
    prefill_cache.sync_range_from_device_exact(scratch_k_offset, scratch_rows * DK * sizeof(bf16));
    prefill_cache.sync_range_from_device_exact(scratch_v_offset, scratch_rows * DV * sizeof(bf16));

    // part 1: padded, no actual data exists
    if (part_1_length > 0){
        memset(prefill_k_cache_ptr, 0, (size_t)part_1_length * DK * sizeof(bf16));
        memset(prefill_v_cache_ptr, 0, (size_t)part_1_length * DV * sizeof(bf16));
        prefill_k_cache_ptr += part_1_length * DK;
        prefill_v_cache_ptr += part_1_length * DV;
    }

    // part 2: copy from the existing cache in decoding_cache, but we need to copy in the order of the ring buffer
    for (int i = 0; i < part_2_length; i++){
        int ring_idx = linear2ring(in_memory + i);
        memcpy(prefill_k_cache_ptr, decoding_k_cache_ptr + ring_idx * DK, DK * sizeof(bf16));
        memcpy(prefill_v_cache_ptr, decoding_v_cache_ptr + ring_idx * DV, DV * sizeof(bf16));
        prefill_k_cache_ptr += DK;
        prefill_v_cache_ptr += DV;
    }

    // copy the new k cache and v cache to the appropriate location in prefill_cache and decoding_cache
    bf16* new_k_cache_ptr = buffer_k.data() + L_offset * DK;
    bf16* new_v_cache_ptr = buffer_v.data() + L_offset * DV;
    //part 3: copy the new k cache and v cache from buffer_k and buffer_v to prefill_cache and decoding_cache, but we also need to copy in the order of the ring buffer
    for (int i = 0; i < part_3_length; i++){
        int ring_idx = linear2ring(L_begin + i);
        memcpy(prefill_k_cache_ptr, new_k_cache_ptr + i * DK, DK * sizeof(bf16));
        memcpy(prefill_v_cache_ptr, new_v_cache_ptr + i * DV, DV * sizeof(bf16));
        memcpy(decoding_k_cache_ptr + ring_idx * DK, new_k_cache_ptr + i * DK, DK * sizeof(bf16));
        memcpy(decoding_v_cache_ptr + ring_idx * DV, new_v_cache_ptr + i * DV, DV * sizeof(bf16));
        prefill_k_cache_ptr += DK;
        prefill_v_cache_ptr += DV;
    }

    // // part 4: padded, no actual data exists
    // memset(prefill_k_cache_ptr, 0, part_4_length * DK * sizeof(bf16));
    // memset(prefill_v_cache_ptr, 0, part_4_length * DV * sizeof(bf16));
    sliding_scratch_rows = std::max(sliding_scratch_rows, static_cast<size_t>(L_begin + L_effective));
    decoding_cache.sync_to_device();
    prefill_cache.sync_range_to_device_exact(scratch_k_offset, scratch_rows * DK * sizeof(bf16));
    prefill_cache.sync_range_to_device_exact(scratch_v_offset, scratch_rows * DV * sizeof(bf16));
}

// ---------------------------------------------------------------------------
// mlp block
// ---------------------------------------------------------------------------

void gemma4e_mlp_prefill_context::forward(
    const gemma4e_prefill_shape& s,
    bool double_wide,
    buffer<bf16>& gate_weights,
    buffer<bf16>& up_weights,
    buffer<bf16>& down_weights,
    SafeTensors* reference,
    gemma4e_layer_type_t type,
    gemma4e_bfp::gemma4e_bfp_block* bfp,
    buffer<u8>* proj_weights,
    gemma4e_e4b_acc16::gemma4e_acc16_block* acc16,
    int layer_idx
){
    npu_app& gate = double_wide ? this->gate_skip_proj : this->gate_proj;
    npu_app& up   = double_wide ? this->up_skip_proj   : this->up_proj;
    npu_app& down = double_wide ? this->down_skip_proj : this->down_proj;
    const int I = double_wide ? desc->INTERMEDIATE_SIZE * 2 : desc->INTERMEDIATE_SIZE;

    PROF_BEGIN();
    if (acc16) {
        if (!acc16->x_hidden_ready) {
            acc16->pack(acc16->x_hidden, bufs->hidden_state_buffer, s.L_padded_512, s.L_offset, s.L_offset + s.L_effective, desc->D);
            PROF_TICK("mlp.pack");
        }
        acc16->x_hidden_ready = false;
#if !defined(FLM_USE_HRX)
        if (sw_launch && sw_launch->ready && layer_idx >= 0) {
            if (sw_ffn_rls_rows != s.L_padded_512 || (int)sw_ffn_rls.size() < (int)desc->num_hidden_layers) {
                sw_ffn_rls.clear();
                sw_ffn_rls.resize(desc->num_hidden_layers);
                sw_ffn_rls_rows = s.L_padded_512;
            }
            if (!sw_ffn_rls[layer_idx]) {
                auto rl = std::make_unique<xrt::runlist>(sw_mm_mgr->create_runlist());
                rl->add(sw_launch->make_run("mm_then_mm_glu"));
                rl->add(acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::UP_GATE, type).create_run(acc16->x_hid, acc16->x_hidden, *proj_weights));
                rl->add(sw_launch->make_run("mm_glu_then_mm"));
                rl->add(acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::DOWN, type).create_run(bufs->hidden_state_buffer, acc16->x_hid, *proj_weights));
                sw_ffn_rls[layer_idx] = std::move(rl);
            }
            sw_ffn_rls[layer_idx]->execute();
            sw_ffn_rls[layer_idx]->wait();
            PROF_TICK("mlp.up_gate+down.npu");
        } else
#endif
        {
            acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::UP_GATE, type)(acc16->x_hid, acc16->x_hidden, *proj_weights);
            PROF_TICK("mlp.up_gate.npu");
            acc16->app(gemma4e_e4b_acc16::gemma4e_acc16_block::DOWN, type)(bufs->hidden_state_buffer, acc16->x_hid, *proj_weights);
            PROF_TICK("mlp.down.npu");
        }
        if (!gemma4e_e4b_has_avx512()) {
            gemma4e_e4b_acc16::parallel_sync_from_device(bufs->hidden_state_buffer, (size_t)s.L_padded_512 * desc->D * sizeof(bf16));
        }
        PROF_TICK("mlp.down");
    }
    else if (bfp) {
        // gate and up read the pre-ffn norm output packed as block-float tiles; down reads the product, packed the same way
        bfp->pack(bfp->x_hidden, bufs->hidden_state_buffer, s.L_padded_512, desc->D);
        PROF_TICK("mlp.pack");
        bfp->app(gemma4e_bfp::gemma4e_bfp_block::GATE, type)(bufs->gate_buffer, bfp->x_hidden, *proj_weights);
        PROF_TICK("mlp.gate.npu");
        bufs->gate_buffer.sync_from_device();
        PROF_TICK("mlp.gate");
        bfp->app(gemma4e_bfp::gemma4e_bfp_block::UP, type)(bufs->up_buffer, bfp->x_hidden, *proj_weights);
        PROF_TICK("mlp.up.npu");
        bufs->up_buffer.sync_from_device();
        PROF_TICK("mlp.up");

        // gate * up and its packing into block-float tiles in one pass: no bf16 intermediate
        bfp->pack_gate_up(bufs->gate_buffer, bufs->up_buffer, s.L_offset, s.L_offset + s.L_effective, s.L_padded_512, I);
        PROF_TICK("mlp.glu_pack");

        bfp->app(gemma4e_bfp::gemma4e_bfp_block::DOWN, type)(bufs->hidden_state_buffer, bfp->x_mlp, *proj_weights);
        PROF_TICK("mlp.down.npu");
        bufs->hidden_state_buffer.sync_from_device();
        PROF_TICK("mlp.down");
    }
    else {
        bufs->hidden_state_buffer.sync_to_device();
        FLM_OVERRIDE(gate_proj, gate(bufs->gate_buffer, bufs->hidden_state_buffer, gate_weights), this->desc, double_wide, s);
        bufs->gate_buffer.sync_from_device();
        PROF_TICK("mlp.gate");
        FLM_OVERRIDE(up_proj, up(bufs->up_buffer, bufs->hidden_state_buffer, up_weights), this->desc, double_wide, s);
        bufs->up_buffer.sync_from_device();
        PROF_TICK("mlp.up");

        gemma4e_cpu_func::_elementwise_mul_batch(bufs->hid_buffer.data(), bufs->gate_buffer.data(), bufs->up_buffer.data(), I, s.L_effective, s.L_offset, s.L_offset, s.L_offset);

        bufs->hid_buffer.sync_to_device();
        PROF_TICK("mlp.cpu_glu");

        FLM_OVERRIDE(down_proj, down(bufs->hidden_state_buffer, bufs->hid_buffer, down_weights), this->desc, double_wide, s);
        bufs->hidden_state_buffer.sync_from_device();
        PROF_TICK("mlp.down");

    }

    DEBUG_BLOCK(2,
        buffer<bf16> down_ref;
        reference->load_weights(down_ref, "mlp_output");
        buffer<bf16> down_valid = buffer<bf16>(bufs->hidden_state_buffer.data(), (size_t)s.L_effective * desc->D);
        buffer<bf16> down_valid_ref = buffer<bf16>(down_ref.data(), (size_t)s.L_effective * desc->D);
        print_error_metrics(get_error_metrics(down_valid, down_valid_ref), "MLP Error: ");
    )
}

// ---------------------------------------------------------------------------
// per layer input path
// ---------------------------------------------------------------------------

void gemma4e_pli_prefill_context::setup(const gemma4e_prefill_shape& s){
    if (L_padded_512_old == s.L_padded_512) {
        return;
    }
    const int D = desc->D;
    const int PLI_D = desc->PLI_D;
    const int num_hidden_layers = desc->num_hidden_layers;
    Gemma4e_ImageEncoder* enc = this->image_encoder;

    if (sw_launch && sw_launch->ready) {
        const uint32_t down_out = num_hidden_layers * PLI_D;
        const uint32_t down_out_pad = (down_out % 512 == 0) ? down_out : ((down_out + 1023) / 1024) * 1024;
        if (s.L_padded_512 > w16_gate_out_rows) {
            w16_gate_out = sw_npu_mgr->create_bo_buffer<bf16>((size_t)s.L_padded_512 * 1024);
            if (down_out_pad != down_out) {
                w16_down_out = sw_npu_mgr->create_bo_buffer<bf16>((size_t)s.L_padded_512 * down_out_pad);
            }
            w16_gate_out_rows = s.L_padded_512;
        }
        gemma4e_e4b_acc16::gen_seq_w16(this->sw_pli_down_proj.seq(), s.L_padded_512, D, down_out_pad, 0, 0, 0);
        gemma4e_e4b_acc16::gen_seq_w16(this->sw_pli_gate_proj.seq(), s.L_padded_512, D, 1024, 0, 0, 2 /*GELU*/);
        gemma4e_e4b_acc16::gen_seq_w16(this->sw_pli_up_proj.seq(),   s.L_padded_512, PLI_D, D, 0, 0, 0);
#if !defined(FLM_USE_HRX)
        sw_gate_rls.clear();
        sw_up_rls.clear();
#endif
        L_padded_512_old = s.L_padded_512;
        return;
    }

    npu_app& d_app = this->pli_down_proj;
    npu_app& g_app = this->pli_gate_proj;
    npu_app& u_app = this->pli_up_proj;

    generate_mm_sequence<bf16, bf16>(*d_app.seq(),
            s.L_padded_512, D, num_hidden_layers * PLI_D,
            enc->MM_tile_M, enc->MM_tile_K, enc->MM_tile_N,
            8,8,8,
            enc->rtp_address, enc->rtp_sync_lock_id,
            enc->MM_ROW_SIZE, enc->MM_COL_SIZE,
            0,0,0,
            enc->IS_B_ROW_MAJOR, enc->ENABLE_AXI4, true,
            false, 0,// no activation
            0,  -10000.0, 1000000.0, // do not clamp on output
            false, 0 // no need to reorder it
    );

    generate_mm_sequence<bf16, bf16>(*g_app.seq(),
            s.L_padded_512, D, PLI_D,
            enc->MM_tile_M, enc->MM_tile_K, enc->MM_tile_N,
            8,8,8,
            enc->rtp_address, enc->rtp_sync_lock_id,
            enc->MM_ROW_SIZE, enc->MM_COL_SIZE,
            0,0,0,
            enc->IS_B_ROW_MAJOR, enc->ENABLE_AXI4, true,
            false, 1,// no activation
            0,  -10000.0, 1000000.0, // do not clamp on output
            false, 0 // no need to reorder it
    );

    generate_mm_sequence<bf16, bf16>(*u_app.seq(),
            s.L_padded_512, PLI_D, D,
            enc->MM_tile_M, enc->MM_tile_K, enc->MM_tile_N,
            8,8,8,
            enc->rtp_address, enc->rtp_sync_lock_id,
            enc->MM_ROW_SIZE, enc->MM_COL_SIZE,
            0,PLI_D * D,0,
            enc->IS_B_ROW_MAJOR, enc->ENABLE_AXI4, true,
            false, 0,// no activation
            0,  -10000.0, 1000000.0, // do not clamp on output
            false, 0 // no need to reorder it
    );
    L_padded_512_old = s.L_padded_512;
}

void gemma4e_pli_prefill_context::pre_pass(
    const gemma4e_prefill_shape& s,
    buffer<bf16>& pli_down_weights,
    buffer<bf16>& pli_input_norm
){
    PROF_BEGIN();
    const int D = desc->D;
    const int PLI_D = desc->PLI_D;
    const int num_hidden_layers = desc->num_hidden_layers;

    // the down projection reads the token embeddings, which start life in the residual
    memcpy(bufs->hidden_state_buffer.data() + (size_t)s.L_offset * D, bufs->residual_buffer.data() + (size_t)s.L_offset * D, (size_t)s.L_effective * D * sizeof(bf16));
    bufs->hidden_state_buffer.sync_to_device();
    PROF_TICK("pre.copy_sync");
    const uint32_t down_out = num_hidden_layers * PLI_D;
    const uint32_t down_out_pad = (down_out % 512 == 0) ? down_out : ((down_out + 1023) / 1024) * 1024;
    buffer<bf16>* down_buf = &bufs->pli_down_buffer;
    uint32_t down_ld = down_out;
#if !defined(FLM_USE_HRX)
    if (sw_launch && sw_launch->ready) {
        if (w16_down.size() == 0) {
            w16_down = sw_npu_mgr->create_bo_buffer<uint8_t>(gemma4e_e4b_acc16::w16_bytes(D, down_out_pad));
            gemma4e_e4b_acc16::pack_w16_from_prefill(w16_down.data(), pli_down_weights.data(), D, down_out, down_out_pad);
            w16_down.sync_to_device();
        }
        if (down_out_pad != down_out) { down_buf = &w16_down_out; down_ld = down_out_pad; }
        sw_launch->run_guest(sw_mm_mgr, "mm_then_pli",
            sw_pli_down_proj.create_run(*down_buf, bufs->hidden_state_buffer, w16_down),
            "pli_then_mm");
    } else
#endif
    {
        FLM_OVERRIDE(pli_down_proj, this->pli_down_proj(bufs->hidden_state_buffer, pli_down_weights, bufs->pli_down_buffer), this->desc, s);
    }
    PROF_TICK("pre.gemm");
    down_buf->sync_range_from_device_exact(0, (size_t)s.L_padded_512 * down_ld * sizeof(bf16));
    PROF_TICK("pre.sync_back");

    if (gemma4e_e4b_has_avx512()) {
        gemma4e_e4b_acc16::pli_pre_epilogue_avx512(
            reinterpret_cast<uint16_t*>(bufs->pli_embed_buffer.data()),
            reinterpret_cast<const uint16_t*>(down_buf->data()),
            reinterpret_cast<const uint16_t*>(pli_input_norm.data()),
            s.L_offset, s.L_effective, D, PLI_D, num_hidden_layers, down_ld);
        PROF_TICK("pre.scale");
    } else {
        gemma4e_cpu_func::_elementwise_scale_batch(bufs->pli_down_buffer.data(), 1.0 / sqrtf((float)D), PLI_D * num_hidden_layers, s.L_effective, s.L_offset);
        PROF_TICK("pre.scale");
        gemma4e_cpu_func::_rms_norm_batch(bufs->pli_down_buffer.data(), bufs->pli_down_buffer.data(), pli_input_norm.data(), PLI_D, num_hidden_layers * PLI_D, s.L_effective, s.L_offset, s.L_offset);
        PROF_TICK("pre.rms");
        gemma4e_cpu_func::_residual_add_batch(bufs->pli_embed_buffer.data(), bufs->pli_down_buffer.data(), bufs->pli_embed_buffer.data(), num_hidden_layers * PLI_D, s.L_effective, s.L_offset, s.L_offset, s.L_offset);
        PROF_TICK("pre.resid");
        gemma4e_cpu_func::_elementwise_scale_batch(bufs->pli_embed_buffer.data(), 1.0 / sqrtf((float)2.0), PLI_D * num_hidden_layers, s.L_effective, s.L_offset);
        PROF_TICK("pre.scale2");
    }
}

void gemma4e_pli_prefill_context::layer_pass(
    const gemma4e_prefill_shape& s,
    int layer_idx,
    buffer<bf16>& pli_gate_up_weights,
    buffer<bf16>& pli_final_norm
){
    const int D = desc->D;
    const int PLI_D = desc->PLI_D;
    PROF_BEGIN();
    const int num_hidden_layers = desc->num_hidden_layers;

#if !defined(FLM_USE_HRX)
    if (sw_launch && sw_launch->ready) {
        if ((int)w16_gate.size() < num_hidden_layers) {
            w16_gate.resize(num_hidden_layers);
            w16_up.resize(num_hidden_layers);
        }
        if (w16_gate[layer_idx].size() == 0) {
            w16_gate[layer_idx] = sw_npu_mgr->create_bo_buffer<uint8_t>(gemma4e_e4b_acc16::w16_bytes(D, 1024));
            gemma4e_e4b_acc16::pack_w16_from_prefill(w16_gate[layer_idx].data(), pli_gate_up_weights.data(), D, PLI_D, 1024);
            w16_gate[layer_idx].sync_to_device();
            w16_up[layer_idx] = sw_npu_mgr->create_bo_buffer<uint8_t>(gemma4e_e4b_acc16::w16_bytes(PLI_D, D));
            gemma4e_e4b_acc16::pack_w16_from_prefill(w16_up[layer_idx].data(), pli_gate_up_weights.data() + (size_t)PLI_D * D, PLI_D, D, D);
            w16_up[layer_idx].sync_to_device();
        }
        if ((int)sw_gate_rls.size() < num_hidden_layers) {
            sw_gate_rls.resize(num_hidden_layers);
            sw_up_rls.resize(num_hidden_layers);
        }
        if (!sw_gate_rls[layer_idx]) {
            auto rlg = std::make_unique<xrt::runlist>(sw_mm_mgr->create_runlist());
            rlg->add(sw_launch->make_run("mm_then_pli"));
            rlg->add(sw_pli_gate_proj.create_run(w16_gate_out, bufs->hidden_state_buffer, w16_gate[layer_idx]));
            sw_gate_rls[layer_idx] = std::move(rlg);
            auto rlu = std::make_unique<xrt::runlist>(sw_mm_mgr->create_runlist());
            rlu->add(sw_pli_up_proj.create_run(bufs->hidden_state_buffer, bufs->pli_hid_buffer, w16_up[layer_idx]));
            rlu->add(sw_launch->make_run("pli_then_mm"));
            sw_up_rls[layer_idx] = std::move(rlu);
        }
        sw_gate_rls[layer_idx]->execute();
        sw_gate_rls[layer_idx]->wait();
        PROF_TICK("pli.gate");

        if (gemma4e_e4b_has_avx512()) {
            gemma4e_e4b_acc16::pli_mul_pool_avx512(
                reinterpret_cast<uint16_t*>(bufs->pli_hid_buffer.data()),
                reinterpret_cast<const uint16_t*>(w16_gate_out.data()), 1024,
                reinterpret_cast<const uint16_t*>(bufs->pli_embed_buffer.data() + (size_t)layer_idx * PLI_D),
                num_hidden_layers * PLI_D, s.L_offset, s.L_effective, PLI_D,
                &w16_gate_out, &bufs->pli_hid_buffer);
        } else {
            gemma4e_e4b_acc16::parallel_sync_from_device(w16_gate_out, (size_t)s.L_padded_512 * 1024 * sizeof(bf16));
            for (int r = s.L_offset; r < s.L_offset + s.L_effective; r++) {
                const bf16* gp = w16_gate_out.data() + (size_t)r * 1024;
                const bf16* ep = bufs->pli_embed_buffer.data() + (size_t)r * num_hidden_layers * PLI_D + (size_t)layer_idx * PLI_D;
                bf16* hd = bufs->pli_hid_buffer.data() + (size_t)r * PLI_D;
                for (int d = 0; d < PLI_D; d++) hd[d] = (bf16)((float)gp[d] * (float)ep[d]);
            }
            gemma4e_e4b_acc16::parallel_sync_to_device(bufs->pli_hid_buffer, (size_t)s.L_padded_512 * PLI_D * sizeof(bf16));
        }
        PROF_TICK("pli.cpu_glu");
        sw_up_rls[layer_idx]->execute();
        sw_up_rls[layer_idx]->wait();
        if (!gemma4e_e4b_has_avx512()) {
            gemma4e_e4b_acc16::parallel_sync_from_device(bufs->hidden_state_buffer, (size_t)s.L_padded_512 * D * sizeof(bf16));
        }
        PROF_TICK("pli.up");
        if (!gemma4e_e4b_has_avx512()) {
            gemma4e_cpu_func::_rms_norm_batch(bufs->hidden_state_buffer.data(), bufs->hidden_state_buffer.data(), pli_final_norm.data(), D, D, s.L_effective, s.L_offset, s.L_offset);
        }
        return;
    }
#endif
    FLM_OVERRIDE(pli_gate_proj, this->pli_gate_proj(bufs->hidden_state_buffer, pli_gate_up_weights, bufs->pli_gate_buffer), this->desc, layer_idx, s);
    bufs->pli_gate_buffer.sync_from_device();
    PROF_TICK("pli.gate");

    // this layer's slice of the per-layer embeddings gates the projection
    gemma4e_cpu_func::_elementwise_mul_batch(bufs->pli_hid_buffer.data(), bufs->pli_gate_buffer.data(), bufs->pli_embed_buffer.data() + (size_t)layer_idx * PLI_D, PLI_D, num_hidden_layers * PLI_D, s.L_effective, s.L_offset, s.L_offset, s.L_offset);

    bufs->pli_hid_buffer.sync_to_device();
    PROF_TICK("pli.cpu_glu");
    FLM_OVERRIDE(pli_up_proj, this->pli_up_proj(bufs->pli_hid_buffer, pli_gate_up_weights, bufs->hidden_state_buffer), this->desc, layer_idx, s);
    bufs->hidden_state_buffer.sync_from_device();
    PROF_TICK("pli.up");
    gemma4e_cpu_func::_rms_norm_batch(bufs->hidden_state_buffer.data(), bufs->hidden_state_buffer.data(), pli_final_norm.data(), D, D, s.L_effective, s.L_offset, s.L_offset);
    bufs->hidden_state_buffer.sync_to_device();
}

// ---------------------------------------------------------------------------
// one decoder layer
// ---------------------------------------------------------------------------

void gemma4e_prefill_context::forward(
    int layer_idx,
    gemma4e_layer_type_t type,
    const gemma4e_prefill_shape& s,
    buffer<u8>& proj_weights,
    buffer<bf16>& rms_weights,
    buffer<bf16>& rope_rms_weights,
    buffer<bf16>& pli_gate_up_weights,
    buffer<bf16>& kv_cache,
    float layer_scale,
    SafeTensors* reference,
    const bf16* next_in_norm
){
    const int D = desc->D;
    const bool is_skip = is_skip_layer(type);

    FLM_OVERRIDE(prefill_layer_begin, (void)0, this->desc, layer_idx, type, s);
    PROF_GROUP(tail_active ? "tail" : "full");
    PROF_BEGIN();

    gemma4e_e4b_acc16::gemma4e_acc16_block* acc16_layer = (this->e4b_acc16 && !tail_active && !is_skip) ? this->e4b_acc16.get() : nullptr;
    gemma4e_bfp::gemma4e_bfp_block* bfp_layer = (!acc16_layer && this->bfp && !tail_active && !is_skip) ? this->bfp.get() : nullptr;
    if (!acc16_layer && !bfp_layer) {
        if ((this->e4b_acc16 || this->bfp) && !tail_active) {
            this->attn_block->setup(s);
            this->mlp->setup(s);
        }
        this->dequant_block->run(type, proj_weights);
    }
    PROF_TICK("dequant");

    DEBUG_BLOCK(1,
    header_print_r("info", "Running layer " + std::to_string(layer_idx) + " of type " + std::to_string(type));
    )

    // every norm weight of this layer, located through the descriptor
    buffer<bf16> input_layernorm_weight(rms_weights.data(), D);
    buffer<bf16> post_attention_layernorm_weight(rms_weights.data() + D, D);
    buffer<bf16> pre_feedforward_layernorm_weight(rms_weights.data() + D * 2, D);
    buffer<bf16> post_feedforward_layernorm_weight(rms_weights.data() + D * 3, D);
    buffer<bf16> pli_final_norm(rope_rms_weights.data() + desc->get_post_pli_norm_offset(type), D);
    buffer<bf16> q_norm(rope_rms_weights.data() + desc->get_q_norm_offset(type), desc->get_DH(type));
    buffer<bf16> k_norm(rope_rms_weights.data() + desc->get_k_norm_offset(type), desc->get_DH(type));

    const bool fused_host = (acc16_layer != nullptr) && gemma4e_e4b_has_avx512();

    // input layernorm (+ bfp16 pack directly from residual_buffer when fused_host; skipped if previous layer already fused it!)
    if (fused_host) {
        if (!acc16_layer->x_hidden_ready) {
            gemma4e_e4b_acc16::rms_norm_pack_x_avx512(
                acc16_layer->x_hidden.data(),
                reinterpret_cast<const uint16_t*>(bufs.residual_buffer.data()),
                reinterpret_cast<const uint16_t*>(input_layernorm_weight.data()),
                s.L_padded_512, s.L_offset, s.L_effective, D);
            gemma4e_e4b_acc16::parallel_sync_to_device(acc16_layer->x_hidden, gemma4e_e4b_acc16::x_bytes(s.L_padded_512, D));
            acc16_layer->x_hidden_ready = true;
        }
    } else {
        gemma4e_cpu_func::_rms_norm_batch(bufs.hidden_state_buffer.data(), bufs.residual_buffer.data(), input_layernorm_weight.data(), D, D, s.L_effective, s.L_offset, s.L_offset);
        bufs.hidden_state_buffer.sync_to_device();
    }

    DEBUG_BLOCK(2,
        buffer<bf16> norm_ref;
        reference->load_weights(norm_ref, "input_layernorm_output");
        buffer<bf16> norm_valid = buffer<bf16>(bufs.hidden_state_buffer.data(), s.L_effective * D);
        buffer<bf16> norm_valid_ref = buffer<bf16>(norm_ref.data(), s.L_effective * D);
        print_error_metrics(get_error_metrics(norm_valid, norm_valid_ref), "Input LayerNorm Error: ");
    )

    PROF_TICK("cpu.layer");
    (tail_active ? attn_block_tail : attn_block)->forward(s, type,
        this->dequant_block->qkv_weights, this->dequant_block->o_weights,
        kv_cache, q_norm, k_norm, reference, bfp_layer, &proj_weights, acc16_layer);

    PROF_SKIP();
#if !defined(FLM_USE_HRX)
    auto* mlp_cur = (tail_active ? mlp_tail : mlp).get();
    if (fused_host && acc16_layer->has_half_pipe() && mlp_cur->sw_launch && mlp_cur->sw_launch->ready) {
        // 2-chunk overlapped MLP pipeline: hides h1 post_res_norm_pack behind FFN_h0 and h0 post_res_copy behind FFN_h1!
        const int H = s.L_padded_512 / 2;
        if (mlp_cur->sw_ffn_rls_rows != s.L_padded_512 || (int)mlp_cur->sw_ffn_h0_rls.size() < (int)desc->num_hidden_layers) {
            mlp_cur->sw_ffn_rls.clear();
            mlp_cur->sw_ffn_h0_rls.clear();
            mlp_cur->sw_ffn_h1_rls.clear();
            mlp_cur->sw_ffn_h0_rls.resize(desc->num_hidden_layers);
            mlp_cur->sw_ffn_h1_rls.resize(desc->num_hidden_layers);
            mlp_cur->sw_ffn_rls_rows = s.L_padded_512;
        }
        if (!mlp_cur->sw_ffn_h0_rls[layer_idx]) {
            auto r0 = std::make_unique<xrt::runlist>(mlp_cur->sw_mm_mgr->create_runlist());
            r0->add(mlp_cur->sw_launch->make_run("mm_then_mm_glu"));
            r0->add(acc16_layer->app(gemma4e_e4b_acc16::gemma4e_acc16_block::UG_H0, type).create_run(acc16_layer->x_hid, acc16_layer->x_hidden, proj_weights));
            r0->add(mlp_cur->sw_launch->make_run("mm_glu_then_mm"));
            r0->add(acc16_layer->app(gemma4e_e4b_acc16::gemma4e_acc16_block::DN_H0, type).create_run(bufs.hidden_state_buffer, acc16_layer->x_hid, proj_weights));
            mlp_cur->sw_ffn_h0_rls[layer_idx] = std::move(r0);

            auto r1 = std::make_unique<xrt::runlist>(mlp_cur->sw_mm_mgr->create_runlist());
            r1->add(mlp_cur->sw_launch->make_run("mm_then_mm_glu"));
            r1->add(acc16_layer->app(gemma4e_e4b_acc16::gemma4e_acc16_block::UG_H1, type).create_run(acc16_layer->x_hid, acc16_layer->x_hidden, proj_weights));
            r1->add(mlp_cur->sw_launch->make_run("mm_glu_then_mm"));
            r1->add(acc16_layer->app(gemma4e_e4b_acc16::gemma4e_acc16_block::DN_H1, type).create_run(bufs.hidden_state_buffer, acc16_layer->x_hid, proj_weights));
            mlp_cur->sw_ffn_h1_rls[layer_idx] = std::move(r1);
        }
        // 1. Pack h0 WHILE O_H1 runs on NPU (completely hides post_res_norm_pack(h0)!), then wait O_H1 -> launch FFN_h0!
        gemma4e_e4b_acc16::post_res_norm_pack_x_range_avx512(
            acc16_layer->x_hidden.data(),
            reinterpret_cast<uint16_t*>(bufs.residual_buffer.data()),
            reinterpret_cast<const uint16_t*>(bufs.hidden_state_buffer.data()),
            reinterpret_cast<const uint16_t*>(post_attention_layernorm_weight.data()),
            reinterpret_cast<const uint16_t*>(pre_feedforward_layernorm_weight.data()),
            0, H, s.L_offset, s.L_effective, D,
            &bufs.hidden_state_buffer, &acc16_layer->x_hidden);
        if (acc16_layer->has_pending_o_h1) {
            flm::npu::wait_for_completion(acc16_layer->pending_o_h1, "O_H1");
            acc16_layer->has_pending_o_h1 = false;
        }
        PROF_TICK("cpu.layer");
        mlp_cur->sw_ffn_h0_rls[layer_idx]->execute();
        // 2. While FFN_h0 runs on NPU (~4.2 ms), pack h1!
        gemma4e_e4b_acc16::post_res_norm_pack_x_range_avx512(
            acc16_layer->x_hidden.data(),
            reinterpret_cast<uint16_t*>(bufs.residual_buffer.data()),
            reinterpret_cast<const uint16_t*>(bufs.hidden_state_buffer.data()),
            reinterpret_cast<const uint16_t*>(post_attention_layernorm_weight.data()),
            reinterpret_cast<const uint16_t*>(pre_feedforward_layernorm_weight.data()),
            H, s.L_padded_512, s.L_offset, s.L_effective, D,
            &bufs.hidden_state_buffer, &acc16_layer->x_hidden);
        mlp_cur->sw_ffn_h0_rls[layer_idx]->wait();
        // 3. Launch FFN_h1 async -> while FFN_h1 runs (~4.2 ms), post_res_copy h0!
        mlp_cur->sw_ffn_h1_rls[layer_idx]->execute();
        const int h0_lo = std::min(s.L_offset, H);
        const int h0_hi = std::min(s.L_offset + s.L_effective, H);
        if (h0_hi > h0_lo) {
            gemma4e_e4b_acc16::post_res_copy_avx512(
                reinterpret_cast<uint16_t*>(bufs.hidden_state_buffer.data()),
                reinterpret_cast<uint16_t*>(bufs.residual_buffer.data()),
                reinterpret_cast<const uint16_t*>(post_feedforward_layernorm_weight.data()),
                h0_lo, h0_hi - h0_lo, D, &bufs.hidden_state_buffer);
        }
        mlp_cur->sw_ffn_h1_rls[layer_idx]->wait();
        PROF_TICK("mlp.up_gate+down.npu");
        // 4. post_res_copy h1
        const int h1_lo = std::max(s.L_offset, H);
        const int h1_hi = s.L_offset + s.L_effective;
        if (h1_hi > h1_lo) {
            gemma4e_e4b_acc16::post_res_copy_avx512(
                reinterpret_cast<uint16_t*>(bufs.hidden_state_buffer.data()),
                reinterpret_cast<uint16_t*>(bufs.residual_buffer.data()),
                reinterpret_cast<const uint16_t*>(post_feedforward_layernorm_weight.data()),
                h1_lo, h1_hi - h1_lo, D, &bufs.hidden_state_buffer);
        }
    } else
#endif
    {
        if (acc16_layer && acc16_layer->has_pending_o_h1) {
            flm::npu::wait_for_completion(acc16_layer->pending_o_h1, "O_H1");
            acc16_layer->has_pending_o_h1 = false;
        }
        if (fused_host) {
            gemma4e_e4b_acc16::post_res_norm_pack_x_avx512(
                acc16_layer->x_hidden.data(),
                reinterpret_cast<uint16_t*>(bufs.residual_buffer.data()),
                reinterpret_cast<const uint16_t*>(bufs.hidden_state_buffer.data()),
                reinterpret_cast<const uint16_t*>(post_attention_layernorm_weight.data()),
                reinterpret_cast<const uint16_t*>(pre_feedforward_layernorm_weight.data()),
                s.L_padded_512, s.L_offset, s.L_effective, D,
                &bufs.hidden_state_buffer, &acc16_layer->x_hidden);
            acc16_layer->x_hidden_ready = true;
        } else {
            gemma4e_cpu_func::_rms_norm_batch(bufs.hidden_state_buffer.data(), bufs.hidden_state_buffer.data(), post_attention_layernorm_weight.data(), D, D, s.L_effective, s.L_offset, s.L_offset);
            bufs.attn_out_buffer.sync_to_device();
            gemma4e_cpu_func::_residual_add_batch(bufs.residual_buffer.data(), bufs.hidden_state_buffer.data(), bufs.residual_buffer.data(), D, s.L_effective, s.L_offset, s.L_offset, s.L_offset);
            gemma4e_cpu_func::_rms_norm_batch(bufs.hidden_state_buffer.data(), bufs.residual_buffer.data(), pre_feedforward_layernorm_weight.data(), D, D, s.L_effective, s.L_offset, s.L_offset);
            bufs.hidden_state_buffer.sync_to_device();
        }

        PROF_TICK("cpu.layer");
        (tail_active ? mlp_tail : mlp)->forward(s, is_skip && desc->enable_double_wide_mlp,
            this->dequant_block->gate_weights, this->dequant_block->up_weights,
            this->dequant_block->down_weights, reference, type, bfp_layer, &proj_weights, acc16_layer, layer_idx);

        PROF_SKIP();
        if (fused_host) {
            gemma4e_e4b_acc16::post_res_copy_avx512(
                reinterpret_cast<uint16_t*>(bufs.hidden_state_buffer.data()),
                reinterpret_cast<uint16_t*>(bufs.residual_buffer.data()),
                reinterpret_cast<const uint16_t*>(post_feedforward_layernorm_weight.data()),
                s.L_offset, s.L_effective, D, &bufs.hidden_state_buffer);
        } else {
            gemma4e_cpu_func::_rms_norm_batch(bufs.hidden_state_buffer.data(), bufs.hidden_state_buffer.data(), post_feedforward_layernorm_weight.data(), D, D, s.L_effective, s.L_offset, s.L_offset);
            bufs.hidden_state_buffer.sync_to_device();
            gemma4e_cpu_func::_residual_add_batch(bufs.residual_buffer.data(), bufs.hidden_state_buffer.data(), bufs.residual_buffer.data(), D, s.L_effective, s.L_offset, s.L_offset, s.L_offset);
            memcpy(bufs.hidden_state_buffer.data() + (size_t)s.L_offset * D, bufs.residual_buffer.data() + (size_t)s.L_offset * D, (size_t)s.L_effective * D * sizeof(bf16));
            bufs.hidden_state_buffer.sync_to_device();
        }
    }

    PROF_TICK("cpu.layer");
    auto* pli_cur = (tail_active ? pli_tail : pli).get();
    pli_cur->layer_pass(s, layer_idx, pli_gate_up_weights, pli_final_norm);

    PROF_SKIP();
#if !defined(FLM_USE_HRX)
    if (pli_cur->sw_launch && pli_cur->sw_launch->ready && gemma4e_e4b_has_avx512()) {
        if (fused_host && next_in_norm != nullptr) {
            gemma4e_e4b_acc16::pli_norm_res_scale_and_next_pack_avx512(
                acc16_layer->x_hidden.data(),
                reinterpret_cast<uint16_t*>(bufs.residual_buffer.data()),
                reinterpret_cast<const uint16_t*>(bufs.hidden_state_buffer.data()),
                reinterpret_cast<const uint16_t*>(pli_final_norm.data()),
                layer_scale,
                reinterpret_cast<const uint16_t*>(next_in_norm),
                s.L_padded_512, s.L_offset, s.L_effective, D,
                &bufs.hidden_state_buffer, &acc16_layer->x_hidden);
            acc16_layer->x_hidden_ready = true;
        } else {
            gemma4e_e4b_acc16::parallel_sync_from_device(bufs.hidden_state_buffer, (size_t)s.L_padded_512 * D * sizeof(bf16));
            gemma4e_e4b_acc16::pli_norm_res_scale_avx512(
                reinterpret_cast<uint16_t*>(bufs.residual_buffer.data()),
                reinterpret_cast<const uint16_t*>(bufs.hidden_state_buffer.data()),
                reinterpret_cast<const uint16_t*>(pli_final_norm.data()),
                layer_scale, s.L_offset, s.L_effective, D);
        }
    } else
#endif
    {
        gemma4e_cpu_func::_residual_add_batch(bufs.residual_buffer.data(), bufs.hidden_state_buffer.data(), bufs.residual_buffer.data(), D, s.L_effective, s.L_offset, s.L_offset, s.L_offset);
        gemma4e_cpu_func::_elementwise_scale_batch(bufs.residual_buffer.data(), layer_scale, D, s.L_effective, s.L_offset);
    }

    DEBUG_BLOCK(2,
        buffer<bf16> output_ref;
        reference->load_weights(output_ref, "layer_" + std::to_string(layer_idx));
        buffer<bf16> output_valid = buffer<bf16>(bufs.residual_buffer.data(), s.L_effective * D);
        buffer<bf16> output_valid_ref = buffer<bf16>(output_ref.data(), s.L_effective * D);
        print_error_metrics(get_error_metrics(output_valid, output_valid_ref), "Main path Error: ");
    )
}

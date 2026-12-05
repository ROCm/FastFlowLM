// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include "models/qwen4_moe/qwen4_moe_npu.hpp"
#include "nlohmann/json.hpp"
#include "qwen4_moe_model_def.hpp"
#include "qwen4_moe_npu_sequence.hpp"
#include "qwen4_lm_head_q4k.hpp"
#include "qwen4_avx512_kernels.hpp"
#include "qwen4_moe_vnni.hpp"
#include "qwen4_moe_ops.hpp"

namespace {

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

std::vector<float> rand_vec(size_t n, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void test_ngram_hasher() {
    // 1a. Full Qwen4-35B-A3B config
    qwen4_cpu::NgramHasher hasher;
    hasher.init(248320, 3, 8, 10000000, 512, 0, 248044, 42);
    assert(hasher.ngram_heads == 16);
    assert(hasher.head_vocab_sizes[0] == 10000019);
    assert(hasher.head_vocab_sizes[1] == 10000079);
    assert(hasher.head_offsets[0] == 0);
    assert(hasher.head_offsets[1] == 10000019);
    assert(hasher.padded_vocab_size % 512 == 0);

    // 1b. Exact match against HF tiny_qwen4_moe multipliers & hashed IDs
    qwen4_cpu::NgramHasher tiny_hasher;
    tiny_hasher.init(256, 3, 2, 100, 16, 0, 2, 42);
    assert(tiny_hasher.ngram_heads == 4);
    assert(tiny_hasher.head_vocab_sizes == (std::vector<int64_t>{101, 103, 107, 109}));
    assert(tiny_hasher.head_offsets == (std::vector<int64_t>{0, 101, 204, 311}));
    assert(tiny_hasher.padded_vocab_size == 432);
    assert(tiny_hasher.layer_multipliers == (std::vector<int64_t>{
        26958270162658125LL, 10360346520797407LL, 16259569841195497LL
    }));

    std::vector<int64_t> ids_full, ctx_full;
    tiny_hasher.compute_ids(ids_full, {}, {10, 20, 2, 35, 47, 59}, &ctx_full);
    assert(ids_full.size() == 6 * 4);
    assert(ids_full[0] == 68 && ids_full[1] == 183 && ids_full[2] == 300 && ids_full[3] == 367);

    // Token-by-token streaming equivalence
    std::vector<int64_t> stream_ctx;
    std::vector<int64_t> prompt = {10, 20, 2, 35, 47, 59};
    for (size_t t = 0; t < prompt.size(); ++t) {
        std::vector<int64_t> step_ids, next_ctx;
        tiny_hasher.compute_ids(step_ids, stream_ctx, {prompt[t]}, &next_ctx);
        stream_ctx = next_ctx;
        for (int h = 0; h < 4; ++h) {
            assert(step_ids[h] == ids_full[t * 4 + h]);
        }
    }
    assert(stream_ctx == ctx_full);
    std::cout << "[PASS] test_ngram_hasher" << std::endl;
}

void test_rms_norm_and_hyper_connections() {
    const int D = 4, HC = 4, LR = 2;
    std::vector<float> hyper(HC * D, 2.0f);
    std::vector<float> norm_w(HC * D, 0.0f);
    std::vector<float> down_w(LR * HC * D, 0.0f);
    std::vector<float> up_w(HC * D * LR, 0.0f);
    std::vector<float> inject_w(HC * HC * D, 0.0f);
    std::vector<float> mixed(D, 0.0f);
    std::vector<float> inject(HC, 0.0f);

    qwen4_cpu::gated_residual_mix(
        mixed.data(), inject.data(), hyper.data(),
        norm_w.data(), down_w.data(), up_w.data(), inject_w.data(),
        1, D, HC, LR
    );
    for (int d = 0; d < D; ++d) assert(std::fabs(mixed[d] - 0.5f) < 1e-4f);
    for (int c = 0; c < HC; ++c) assert(std::fabs(inject[c] - 1.0f) < 1e-5f);

    qwen4_cpu::gated_residual_inject(hyper.data(), mixed.data(), inject.data(), 1, D, HC);
    for (float v : hyper) assert(std::fabs(v - 2.5f) < 1e-4f);

    // Test qwen4_rms_norm_gated (sigmoid vs silu)
    std::vector<float> gx = {1.0f, -1.0f, 1.0f, -1.0f};
    std::vector<float> gate = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> gw = {2.0f, 2.0f, 2.0f, 2.0f};
    std::vector<float> gout_sig(4), gout_silu(4);
    qwen4_cpu::qwen4_rms_norm_gated(gout_sig.data(), gx.data(), gate.data(), gw.data(), 1, 4, 1e-6f, true);
    qwen4_cpu::qwen4_rms_norm_gated(gout_silu.data(), gx.data(), gate.data(), gw.data(), 1, 4, 1e-6f, false);
    assert(std::fabs(gout_sig[0] - 1.0f) < 1e-4f);   // rms=1, w=2, sigmoid(0)=0.5 -> 1.0
    assert(std::fabs(gout_silu[0] - 0.0f) < 1e-6f);  // silu(0)=0.0
    std::cout << "[PASS] test_rms_norm_and_hyper_connections" << std::endl;
}

void test_mapped_ngram_table() {
    // Test GGML Q8_0 row decoding + mmap from file
    const int64_t rows = 4;
    const int head_dim = 32;
    const size_t row_bytes = 34;  // 2B fp16 scale + 32 int8
    std::vector<uint8_t> raw(rows * row_bytes, 0);
    for (int r = 0; r < rows; ++r) {
        uint8_t* p = raw.data() + r * row_bytes;
        uint16_t fp16_half = 0x3800u;  // 0.5 in IEEE fp16
        std::memcpy(p, &fp16_half, 2);
        for (int k = 0; k < 32; ++k) {
            p[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(r * 10 + k - 16));
        }
    }

    const std::string tmp_path = "/tmp/test_qwen4_ngram_q80.bin";
    {
        std::ofstream ofs(tmp_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }

    qwen4_cpu::MappedNgramTable tbl;
    bool ok = tbl.open_mapped(tmp_path, 0, raw.size(), rows, head_dim, qwen4_cpu::MappedNgramTable::RowFormat::GGML_Q8_0);
    assert(ok && tbl.is_mapped());
    std::vector<float> out(head_dim);
    tbl.lookup_row(2, out.data());
    for (int k = 0; k < 32; ++k) {
        float expected = 0.5f * static_cast<float>(20 + k - 16);
        assert(std::fabs(out[k] - expected) < 1e-5f);
    }
    std::filesystem::remove(tmp_path);
    std::cout << "[PASS] test_mapped_ngram_table" << std::endl;
}

void test_ple_prefill_vs_decode() {
    const int L = 11, D = 8, HC = 4, HC_H = HC * D, PLE_D = 16, K = 4, DIL = 3;
    auto hidden = rand_vec(L * HC_H, 101);
    auto ple_emb = rand_vec(L * PLE_D, 102);
    auto key_w = rand_vec(HC_H * PLE_D, 103);
    auto val_w = rand_vec(D * PLE_D, 104);
    auto nk_w = rand_vec(HC_H, 105);
    auto nq_w = rand_vec(HC_H, 106);
    auto nc_w = rand_vec(HC_H, 107);
    auto conv_w = rand_vec(HC_H * K, 108);

    std::vector<float> state_prefill((K - 1) * DIL * HC_H, 0.0f);
    std::vector<float> out_prefill(L * HC_H);
    qwen4_cpu::ple_layer_forward(
        out_prefill.data(), hidden.data(), ple_emb.data(),
        key_w.data(), val_w.data(), nk_w.data(), nq_w.data(), nc_w.data(), conv_w.data(),
        state_prefill.data(), L, D, HC, PLE_D, K, DIL
    );

    std::vector<float> state_decode((K - 1) * DIL * HC_H, 0.0f);
    std::vector<float> out_decode(L * HC_H);
    for (int t = 0; t < L; ++t) {
        qwen4_cpu::ple_layer_forward(
            out_decode.data() + t * HC_H,
            hidden.data() + t * HC_H,
            ple_emb.data() + t * PLE_D,
            key_w.data(), val_w.data(), nk_w.data(), nq_w.data(), nc_w.data(), conv_w.data(),
            state_decode.data(), 1, D, HC, PLE_D, K, DIL
        );
    }

    assert(max_abs_diff(out_prefill, out_decode) < 1e-5f);
    assert(max_abs_diff(state_prefill, state_decode) < 1e-6f);
    std::cout << "[PASS] test_ple_prefill_vs_decode" << std::endl;
}

void test_qsa_indexer_and_attention_prefill_vs_decode() {
    // Basic selection unit test
    std::vector<float> scores = {0.1f, 5.0f, 0.2f, 9.0f};
    auto selected = qwen4_cpu::qsa_select_kv_indices(scores.data(), 4, 17, 8, 4);
    assert(selected == (std::vector<int>{4, 5, 6, 7, 12, 13, 14, 15, 16, 17}));

    // Full QSA attention prefill vs step-by-step decode equivalence (crossing >budget groups!)
    const int L = 14, MAX_L = 32, D = 16, H = 2, KVH = 1, DH = 8, ROPE = 4;
    const int IH = 2, IHD = 8, BUDGET = 8, COMP = 4;
    auto x = rand_vec(L * D, 201);
    auto wq_f = rand_vec(2 * H * DH * D, 202);
    auto wk_f = rand_vec(KVH * DH * D, 203);
    auto wv_f = rand_vec(KVH * DH * D, 204);
    auto wo_f = rand_vec(D * H * DH, 205);
    auto qn = rand_vec(DH, 206);
    auto kn = rand_vec(DH, 207);
    auto iq = rand_vec(IH * IHD * D, 208);
    auto ik = rand_vec(IHD * D, 209);
    auto iqn = rand_vec(IHD, 210);
    auto ikn = rand_vec(IHD, 211);
    std::vector<float> inv_freq(ROPE / 2);
    for (int i = 0; i < ROPE / 2; ++i) inv_freq[i] = 1.0f / std::pow(10000.0f, float(2 * i) / ROPE);

    auto wq = qwen4_cpu::QuantLinearWeight::from_f32(wq_f.data(), 2 * H * DH, D);
    auto wk = qwen4_cpu::QuantLinearWeight::from_f32(wk_f.data(), KVH * DH, D);
    auto wv = qwen4_cpu::QuantLinearWeight::from_f32(wv_f.data(), KVH * DH, D);
    auto wo = qwen4_cpu::QuantLinearWeight::from_f32(wo_f.data(), D, H * DH);

    qwen4_cpu::QSAAttentionWeights aw;
    aw.q_proj = wq.slice_rows(0, H * DH);
    aw.gate_proj = wq.slice_rows(H * DH, H * DH);
    aw.k_proj = wk.view();
    aw.v_proj = wv.view();
    aw.o_proj = wo.view();
    aw.q_norm = qn.data();
    aw.k_norm = kn.data();
    aw.indexer_q_proj = iq.data();
    aw.indexer_k_proj = ik.data();
    aw.indexer_q_norm = iqn.data();
    aw.indexer_k_norm = ikn.data();

    std::vector<uint16_t> kc_p(MAX_L * KVH * DH, 0), vc_p(MAX_L * KVH * DH, 0);
    std::vector<uint16_t> kc_d(MAX_L * KVH * DH, 0), vc_d(MAX_L * KVH * DH, 0);
    qwen4_cpu::QSAIndexerState idx_p, idx_d;
    idx_p.init(IHD, COMP, ROPE);
    idx_d.init(IHD, COMP, ROPE);

    std::vector<float> out_p(L * D), out_d(L * D);
    qwen4_cpu::qsa_attention_prefill(
        out_p.data(), x.data(), kc_p.data(), vc_p.data(), idx_p, aw, inv_freq.data(),
        L, 0, MAX_L, D, H, KVH, DH, ROPE, IH, IHD, BUDGET, COMP
    );
    for (int t = 0; t < L; ++t) {
        qwen4_cpu::qsa_attention_step(
            out_d.data() + t * D, x.data() + t * D, kc_d.data(), vc_d.data(), idx_d, aw, inv_freq.data(),
            t, MAX_L, D, H, KVH, DH, ROPE, IH, IHD, BUDGET, COMP
        );
    }
    assert(max_abs_diff(out_p, out_d) < 1e-5f);
    assert(max_abs_diff(idx_p.compressed_k, idx_d.compressed_k) < 1e-6f);
    assert(idx_p.tail_len == idx_d.tail_len);
    std::cout << "[PASS] test_qsa_indexer_and_attention_prefill_vs_decode" << std::endl;
}

void test_deltanet_prefill_vs_decode() {
    const int L = 9, D = 16, HK = 2, HV = 4, DK = 8, DV = 8, K = 4;
    const int CONV_D = 2 * HK * DK + HV * DV;
    auto x = rand_vec(L * D, 301);
    auto wqkv_f = rand_vec(CONV_D * D, 302);
    auto wz_f = rand_vec(HV * DV * D, 303);
    auto wo_f = rand_vec(D * HV * DV, 304);
    auto wa = rand_vec(HV * D, 305);
    auto wb = rand_vec(HV * D, 306);
    auto wconv = rand_vec(CONV_D * K, 307);
    auto a_log = rand_vec(HV, 308);
    auto dt_b = rand_vec(HV, 309);
    auto norm_w = rand_vec(DV, 310);

    auto wqkv = qwen4_cpu::QuantLinearWeight::from_f32(wqkv_f.data(), CONV_D, D);
    auto wz = qwen4_cpu::QuantLinearWeight::from_f32(wz_f.data(), HV * DV, D);
    auto wo = qwen4_cpu::QuantLinearWeight::from_f32(wo_f.data(), D, HV * DV);

    qwen4_cpu::GatedDeltaNetWeights dw;
    dw.qkv_proj = wqkv.view();
    dw.z_proj = wz.view();
    dw.out_proj = wo.view();
    dw.alpha_proj = wa.data();
    dw.beta_proj = wb.data();
    dw.conv1d_w = wconv.data();
    dw.ssm_a = a_log.data();
    dw.dt_bias = dt_b.data();
    dw.ssm_norm = norm_w.data();
    dw.a_is_neg_exp = false;
    dw.use_sigmoid_gate = true;

    qwen4_cpu::GatedDeltaNetState st_p, st_d;
    st_p.init(K, CONV_D, HV, DK, DV);
    st_d.init(K, CONV_D, HV, DK, DV);

    std::vector<float> out_p(L * D), out_d(L * D);
    qwen4_cpu::gated_deltanet_prefill(out_p.data(), x.data(), st_p, dw, L, D, HK, HV, DK, DV, K);
    for (int t = 0; t < L; ++t) {
        qwen4_cpu::gated_deltanet_step(out_d.data() + t * D, x.data() + t * D, st_d, dw, D, HK, HV, DK, DV, K);
    }

    assert(max_abs_diff(out_p, out_d) < 1e-5f);
    assert(max_abs_diff(st_p.S, st_d.S) < 1e-6f);
    assert(max_abs_diff(st_p.conv_state, st_d.conv_state) < 1e-6f);
    std::cout << "[PASS] test_deltanet_prefill_vs_decode" << std::endl;
}

void test_quant_q4k_and_q80_blocks() {
    // Construct one 32x256 Q4_K block and one 32x256 Q8_0 block and verify linear_quant_f32 == dequant + dense matmul
    const int R = 32, C = 256;
    auto x = rand_vec(2 * C, 401);

    // Q4_K
    qwen4_cpu::QuantLinearWeight q4k;
    q4k.format = qwen4_cpu::WeightFormat::Q4_K;
    q4k.rows = R;
    q4k.cols = C;
    q4k.cols_padded = C;
    q4k.raw.assign(qwen4_cpu::Q4K_BLK_BYTES, 0);
    std::mt19937 rng(402);
    for (int i = 0; i < 256; ++i) q4k.raw[i] = static_cast<uint8_t>(rng() % 64);          // s8
    for (int i = 0; i < 256; ++i) q4k.raw[256 + i] = static_cast<uint8_t>(rng() % 64);    // m8
    for (int i = 0; i < 4096; ++i) q4k.raw[512 + i] = static_cast<uint8_t>(rng() & 0xFF); // qs
    uint16_t* S_u16 = reinterpret_cast<uint16_t*>(q4k.raw.data() + 4608);
    uint16_t* M_u16 = reinterpret_cast<uint16_t*>(q4k.raw.data() + 4672);
    for (int r = 0; r < 32; ++r) {
        S_u16[r] = qwen4_cpu::f32_to_bf16_bits(0.0005f * (r + 1));
        M_u16[r] = qwen4_cpu::f32_to_bf16_bits(-0.00025f * (r + 1));
    }

    std::vector<float> dense_q4k(R * C);
    qwen4_cpu::dequantize_to_f32(q4k.view(), dense_q4k.data());
    std::vector<float> y_dense(2 * R), y_quant(2 * R);
    qwen4_cpu::linear_f32(y_dense.data(), x.data(), dense_q4k.data(), 2, C, R);
    qwen4_cpu::linear_quant_f32(y_quant.data(), x.data(), q4k.view(), 2);
    assert(max_abs_diff(y_dense, y_quant) < 1e-4f);

    // Q8_0
    qwen4_cpu::QuantLinearWeight q80;
    q80.format = qwen4_cpu::WeightFormat::Q8_0;
    q80.rows = R;
    q80.cols = C;
    q80.cols_padded = C;
    q80.raw.assign(qwen4_cpu::Q80_BLK_BYTES, 0);
    uint16_t* sc_u16 = reinterpret_cast<uint16_t*>(q80.raw.data());
    for (int i = 0; i < 256; ++i) sc_u16[i] = qwen4_cpu::f32_to_bf16_bits(0.001f * ((i % 7) + 1));
    for (int i = 0; i < 8192; ++i) q80.raw[512 + i] = static_cast<uint8_t>(static_cast<int8_t>((rng() % 255) - 127));

    std::vector<float> dense_q80(R * C);
    qwen4_cpu::dequantize_to_f32(q80.view(), dense_q80.data());
    qwen4_cpu::linear_f32(y_dense.data(), x.data(), dense_q80.data(), 2, C, R);
    qwen4_cpu::linear_quant_f32(y_quant.data(), x.data(), q80.view(), 2);
    assert(max_abs_diff(y_dense, y_quant) < 1e-4f);

    std::cout << "[PASS] test_quant_q4k_and_q80_blocks" << std::endl;
}

void test_end_to_end_tiny_qwen4_parity() {
    const std::string dir = "/tmp/tiny_qwen4_test";
    const std::string cfg_path = dir + "/config.json";
    const std::string ref_path = dir + "/reference_logits.json";
    if (!std::filesystem::exists(cfg_path) || !std::filesystem::exists(dir + "/model.q4nx")) {
        std::cout << "[SKIP] /tmp/tiny_qwen4_test not present" << std::endl;
        return;
    }

    LM_Config cfg;
    cfg.model_path = dir;
    cfg.model_name = "tiny_qwen4_test";
    {
        std::ifstream ifs(cfg_path);
        ifs >> cfg._json_config;
    }

    nlohmann::json ref;
    {
        std::ifstream ifs(ref_path);
        ifs >> ref;
    }

    qwen4_moe_npu engine(cfg, nullptr, 64);
    Q4NX q4nx(dir);
    engine.load_weights(q4nx);

    // Verify flm_state_api symbol & lifecycle
    const flm_state_api* api = qwen4_moe_state_api(&engine);
    assert(api != nullptr && api->version == FLM_STATE_API_VERSION);

    std::vector<int> prompt = ref["prefill_and_decode"]["prompt_tokens"].get<std::vector<int>>();
    std::vector<int> expected_gen = ref["prefill_and_decode"]["generated_tokens"].get<std::vector<int>>();
    std::vector<float> ref_prefill_logits = ref["prefill_and_decode"]["prefill"]["last_token"]["logits"].get<std::vector<float>>();

    // 1. Prefill
    buffer<bf16> logits_pf = engine.prefill(prompt);
    assert(engine.get_current_context_length() == static_cast<int>(prompt.size()));
    std::vector<float> cpp_pf(logits_pf.size());
    for (size_t i = 0; i < logits_pf.size(); ++i) cpp_pf[i] = static_cast<float>(logits_pf[i]);

    int argmax_pf = static_cast<int>(std::max_element(cpp_pf.begin(), cpp_pf.end()) - cpp_pf.begin());
    double cos_pf = cosine_sim(cpp_pf, ref_prefill_logits);
    float mad_pf = max_abs_diff(cpp_pf, ref_prefill_logits);
    std::cout << "[INFO] Prefill parity vs HF PyTorch: argmax=" << argmax_pf
              << " (expected " << expected_gen[0] << "), cosine=" << cos_pf
              << ", max_abs_diff=" << mad_pf << std::endl;
    assert(argmax_pf == expected_gen[0]);
    assert(cos_pf > 0.999);

    // 2. Save state via flm_state_api + legacy checkpoint
    flm_state* saved = api->state_new(&engine);
    assert(saved != nullptr);
    int saved_len = api->state_read(&engine, saved, 0);
    assert(saved_len == static_cast<int>(prompt.size()));
    assert(engine.checkpoint() == static_cast<int>(prompt.size()));

    // 3. Autoregressive decode steps matching HF generated_tokens
    std::vector<int> cpp_gen = {argmax_pf};
    int next_tok = argmax_pf;
    const auto& decode_steps = ref["prefill_and_decode"]["decode_steps"];
    for (size_t step = 0; step < decode_steps.size(); ++step) {
        buffer<bf16> lg = engine.forward(next_tok);
        std::vector<float> cpp_lg(lg.size());
        for (size_t i = 0; i < lg.size(); ++i) cpp_lg[i] = static_cast<float>(lg[i]);
        std::vector<float> ref_lg = decode_steps[step]["logits"].get<std::vector<float>>();
        int pred = static_cast<int>(std::max_element(cpp_lg.begin(), cpp_lg.end()) - cpp_lg.begin());
        double cs = cosine_sim(cpp_lg, ref_lg);
        float mad = max_abs_diff(cpp_lg, ref_lg);
        std::cout << "[INFO] Decode step " << step << " parity: argmax=" << pred
                  << " (expected " << expected_gen[step + 1] << "), cosine=" << cs
                  << ", max_abs_diff=" << mad << std::endl;
        assert(pred == expected_gen[step + 1]);
        assert(cs > 0.999);
        cpp_gen.push_back(pred);
        next_tok = pred;
    }
    assert(cpp_gen == expected_gen);

    // 4. Test restore() -> replay decode step 0 -> must match bit-identically!
    assert(engine.restore() == static_cast<int>(prompt.size()));
    buffer<bf16> lg_after_restore = engine.forward(expected_gen[0]);
    int pred_after_restore = 0;
    for (size_t i = 1; i < lg_after_restore.size(); ++i) {
        if (static_cast<float>(lg_after_restore[i]) > static_cast<float>(lg_after_restore[pred_after_restore])) {
            pred_after_restore = static_cast<int>(i);
        }
    }
    assert(pred_after_restore == expected_gen[1]);

    // 5. Test clear_context() + flm_state_api write() -> replay decode step 0!
    engine.clear_context();
    assert(engine.get_current_context_length() == 0);
    assert(api->state_write(&engine, saved) == static_cast<int>(prompt.size()));
    buffer<bf16> lg_after_api_write = engine.forward(expected_gen[0]);
    for (size_t i = 0; i < lg_after_api_write.size(); ++i) {
        assert(std::fabs(static_cast<float>(lg_after_api_write[i]) - static_cast<float>(lg_after_restore[i])) < 1e-5f);
    }
    api->state_free(saved);

    // 6. Test token-by-token forward(prompt[0..N-1]) == prefill(prompt)
    engine.clear_context();
    buffer<bf16> lg_tok;
    for (int tid : prompt) {
        lg_tok = engine.forward(tid);
    }
    std::vector<float> cpp_tok(lg_tok.size());
    for (size_t i = 0; i < lg_tok.size(); ++i) cpp_tok[i] = static_cast<float>(lg_tok[i]);
    float pf_vs_tok = max_abs_diff(cpp_pf, cpp_tok);
    std::cout << "[INFO] Prefill vs token-by-token forward max_abs_diff=" << pf_vs_tok << std::endl;
    assert(pf_vs_tok < 1e-4f);

    // 7. Test get_k_cache / get_v_cache and update_max_length
    auto k0 = engine.get_k_cache(3, 0);
    auto v0 = engine.get_v_cache(3, 0);
    assert(k0.size() == 32 && v0.size() == 32);
    engine.update_max_length(128);
    auto k0_after = engine.get_k_cache(3, 0);
    for (size_t i = 0; i < k0.size(); ++i) {
        assert(static_cast<float>(k0[i]) == static_cast<float>(k0_after[i]));
    }

    // 8. Test qsa_pruning_trace (prompt > indexer_budget=8, exercising QSA top-k block pruning!)
    if (ref.contains("qsa_pruning_trace")) {
        engine.clear_context();
        const auto& qt = ref["qsa_pruning_trace"];
        std::vector<int> q_prompt = qt["prompt_tokens"].get<std::vector<int>>();
        std::vector<int> q_expected_gen = qt["generated_tokens"].get<std::vector<int>>();
        std::vector<float> q_ref_pf = qt["prefill"]["last_token"]["logits"].get<std::vector<float>>();

        buffer<bf16> qlg = engine.prefill(q_prompt);
        std::vector<float> q_cpp_pf(qlg.size());
        for (size_t i = 0; i < qlg.size(); ++i) q_cpp_pf[i] = static_cast<float>(qlg[i]);
        int q_argmax = static_cast<int>(std::max_element(q_cpp_pf.begin(), q_cpp_pf.end()) - q_cpp_pf.begin());
        double q_cos = cosine_sim(q_cpp_pf, q_ref_pf);
        float q_mad = max_abs_diff(q_cpp_pf, q_ref_pf);
        std::cout << "[INFO] QSA pruning prefill (len=" << q_prompt.size() << ") parity: argmax=" << q_argmax
                  << " (expected " << q_expected_gen[0] << "), cosine=" << q_cos
                  << ", max_abs_diff=" << q_mad << std::endl;
        assert(q_argmax == q_expected_gen[0]);
        assert(q_cos > 0.999);

        int tok = q_argmax;
        const auto& q_steps = qt["decode_steps"];
        for (size_t s = 0; s < q_steps.size(); ++s) {
            buffer<bf16> slg = engine.forward(tok);
            std::vector<float> q_cpp_s(slg.size());
            for (size_t i = 0; i < slg.size(); ++i) q_cpp_s[i] = static_cast<float>(slg[i]);
            std::vector<float> q_ref_s = q_steps[s]["logits"].get<std::vector<float>>();
            int pred = static_cast<int>(std::max_element(q_cpp_s.begin(), q_cpp_s.end()) - q_cpp_s.begin());
            double sc = cosine_sim(q_cpp_s, q_ref_s);
            float sm = max_abs_diff(q_cpp_s, q_ref_s);
            std::cout << "[INFO] QSA pruning decode step " << s << " parity: argmax=" << pred
                      << " (expected " << q_expected_gen[s + 1] << "), cosine=" << sc
                      << ", max_abs_diff=" << sm << std::endl;
            assert(pred == q_expected_gen[s + 1]);
            assert(sc > 0.999);
            tok = pred;
        }
    }

    std::cout << "[PASS] test_end_to_end_tiny_qwen4_parity" << std::endl;
}

void test_npu_layout_sequences_and_lm_head_neutralization() {
    // 1. Full Qwen4-35B-A3B layout descriptor verification
    LM_Config cfg;
    cfg._json_config = {
        {"num_hidden_layers", 40},
        {"hidden_size", 2048},
        {"head_dim", 256},
        {"num_attention_heads", 16},
        {"num_key_value_heads", 2},
        {"linear_key_head_dim", 128},
        {"linear_value_head_dim", 128},
        {"linear_num_key_heads", 16},
        {"linear_num_value_heads", 32},
        {"linear_conv_kernel_dim", 4},
        {"moe_intermediate_size", 512},
        {"shared_expert_intermediate_size", 512},
        {"partial_rotary_factor", 0.25},
        {"full_attention_interval", 4},
        {"num_experts", 256},
        {"num_experts_per_tok", 8},
        {"vocab_size", 248320},
        {"output_gate_type", "sigmoid"}
    };
    qwen4_moe_desc desc;
    desc.build(cfg);
    assert(desc.npu_layout_ready);
    assert(desc.attn_total_proj_weights_byte_size < 512ull * 1024 * 1024);
    assert(desc.linear_total_proj_weights_byte_size < 512ull * 1024 * 1024);
    assert(desc.get_shexp_score_offset() == 2ull * 2048 * sizeof(bf16));
    assert(desc.get_exp_score_offset() == 3ull * 2048 * sizeof(bf16));
    assert(desc.get_upgate_exp_offset() == 0);
    assert(desc.get_down_exp_offset(0) == 2ull * 256 * desc.size_per_expert);
    assert(desc.get_linear_ssm_norm_offset() == desc.get_conv_w_size());

    // 2. Verify all NPU sequence generators (prefill, lm_head, native Option B decode layer.xclbin)
    qwen4_moe_npu_sequence seq_gen(desc, 4096);
    npu_sequence seq(device_npu2);

    seq_gen.gen_lm_head_seq(&seq, static_cast<int>(desc.vocab_size_padded), static_cast<int>(desc.D));
    assert(seq.dump().second > 0);

    seq_gen.gen_dequant_mm_512(&seq, 512, desc.D, desc.Linear_DQKV, desc.get_linear_qkv_offset(), 3 * desc.Linear_DQKV, 0, flm_q4k);
    assert(seq.dump().second > 0);

    seq_gen.gen_dequant_mm_256(&seq, 256, desc.D, 2 * desc.intermediate_size, 0, 0, flm_q4k);
    assert(seq.dump().second > 0);

    seq_gen.gen_attn_seq(&seq, 0, 512);
    assert(seq.dump().second > 0);

    seq_gen.gen_conv1d_seq(&seq, 515, desc.Linear_DQKV, 512, 0);
    assert(seq.dump().second > 0);

    seq_gen.gen_deltanet_prefill_seq(&seq, 128, 512);
    assert(seq.dump().second > 0);

    seq_gen.gen_set_context(&seq, 16);
    assert(seq.dump().second > 0);

    seq_gen.gen_decode_linear_phase1(&seq);
    assert(seq.dump().second > 0);

    seq_gen.gen_decode_attn_phase1(&seq, 16);
    assert(seq.dump().second > 0);

    seq_gen.gen_decode_moe_phase2(&seq);
    assert(seq.dump().second > 0);

    // 3. Verify reorder_cpy (V=2, V=4) and reorder_cpy_lm_head (V=4) block placement
    {
        const size_t blk_sz = get_quantization_byte_size(32 * 256, flm_q4k);
        const int rows = 4, cols = 2;  // 128 x 512
        std::vector<u8> src(rows * cols * blk_sz);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                std::memset(src.data() + (r * cols + c) * blk_sz, static_cast<uint8_t>(r * 16 + c + 1), blk_sz);
            }
        }
        std::vector<u8> dst_v2(src.size(), 0);
        qwen4_moe_desc::reorder_cpy(dst_v2.data(), src.data(), src.size(), cols * 256, flm_q4k, 2);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const size_t idx = (static_cast<size_t>(r / 2) * cols + c) * 2 + (r % 2);
                assert(dst_v2[idx * blk_sz] == static_cast<uint8_t>(r * 16 + c + 1));
            }
        }
        std::vector<u8> dst_lm(src.size(), 0);
        qwen4_moe_desc::reorder_cpy_lm_head(dst_lm.data(), src.data(), src.size(), cols * 256, flm_q4k, 4);
        // Half 0 (rows 0,1) across cols 0..1, then half 1 (rows 2,3) across cols 0..1
        const uint8_t expected_tags[8] = {1, 17, 2, 18, 33, 49, 34, 50};
        for (int i = 0; i < 8; ++i) {
            assert(dst_lm[i * blk_sz] == expected_tags[i]);
        }
    }

    // 4. Verify lm_head RMSNorm neutralization math
    {
        const int D = 2048;
        auto h = rand_vec(D, 777, 1.5f);
        std::vector<float> h_bf16(D);
        double sum_sq = 0.0;
        for (int i = 0; i < D; ++i) {
            bf16 b = static_cast<bf16>(h[i]);
            h_bf16[i] = static_cast<float>(b);
            sum_sq += static_cast<double>(h_bf16[i]) * h_bf16[i];
        }
        const float r = std::sqrt(static_cast<float>(sum_sq / D) + 1e-6f);
        const bf16 r_bf16 = static_cast<bf16>(r);
        const float rescale = r / static_cast<float>(r_bf16);

        std::vector<float> recovered(D);
        for (int i = 0; i < D; ++i) {
            float aie_normed = (h_bf16[i] / r) * static_cast<float>(r_bf16);
            recovered[i] = aie_normed * rescale;
        }
        double cs = cosine_sim(h_bf16, recovered);
        assert(cs > 0.999999);
        assert(max_abs_diff(h_bf16, recovered) < 1e-5f);
    }

    std::cout << "[PASS] test_npu_layout_sequences_and_lm_head_neutralization" << std::endl;
}

void test_mapped_ngram_q5_0() {
    // 1 row of 128 elements = 4 GGML Q5_0 blocks (4 * 22 = 88 bytes)
    std::vector<uint8_t> raw(88, 0);
    for (int b = 0; b < 4; ++b) {
        uint8_t* blk = raw.data() + b * 22;
        // fp16 scale = 0.5 (0x3800)
        blk[0] = 0x00;
        blk[1] = 0x38;
        // qh: set bit 0, bit 5, bit 16, bit 31
        uint32_t qh = (1u << 0) | (1u << 5) | (1u << 16) | (1u << 31);
        std::memcpy(blk + 2, &qh, 4);
        for (int j = 0; j < 16; ++j) {
            uint8_t lo = static_cast<uint8_t>((j + b) & 0x0F);
            uint8_t hi = static_cast<uint8_t>((15 - j) & 0x0F);
            blk[6 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }

    qwen4_cpu::MappedNgramTable tbl;
    tbl.init_from_memory(raw.data(), raw.size(), 1, 128, qwen4_cpu::MappedNgramTable::RowFormat::GGML_Q5_0);
    std::vector<float> out(128, 0.0f);
    tbl.lookup_row(0, out.data());

    for (int b = 0; b < 4; ++b) {
        uint32_t qh = (1u << 0) | (1u << 5) | (1u << 16) | (1u << 31);
        for (int j = 0; j < 16; ++j) {
            int lo = ((j + b) & 0x0F) | (static_cast<int>((qh >> j) & 1u) << 4);
            int hi = ((15 - j) & 0x0F) | (static_cast<int>((qh >> (j + 16)) & 1u) << 4);
            float e0 = static_cast<float>(lo - 16) * 0.5f;
            float e1 = static_cast<float>(hi - 16) * 0.5f;
            assert(std::abs(out[b * 32 + j] - e0) < 1e-6f);
            assert(std::abs(out[b * 32 + j + 16] - e1) < 1e-6f);
        }
    }
    std::cout << "[PASS] test_mapped_ngram_q5_0" << std::endl;
}

void test_lm_head_q80_to_q4k_and_hc_q4() {
    // 1. Verify q80_to_q4k block conversion parity against Q8_0 dequantization
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    constexpr int R = 32, C = 256;
    std::vector<uint8_t> q80_blk(qwen4_lm_head_q4k::Q80_BLOCK, 0);
    uint16_t* s8 = reinterpret_cast<uint16_t*>(q80_blk.data());
    int8_t* q8 = reinterpret_cast<int8_t*>(q80_blk.data() + 2 * R * (C / 32));
    std::vector<float> orig(R * C);
    for (int r = 0; r < R; ++r) {
        for (int g = 0; g < C / 32; ++g) {
            float vals[32];
            float mx = 0.0f;
            for (int i = 0; i < 32; ++i) {
                vals[i] = dist(rng);
                mx = std::max(mx, std::fabs(vals[i]));
            }
            float sc = mx / 127.0f;
            uint16_t sc_bf = qwen4_lm_head_q4k::f2bf(sc);
            float sc_eff = qwen4_lm_head_q4k::bf2f(sc_bf);
            s8[g * R + r] = sc_bf;
            for (int i = 0; i < 32; ++i) {
                int c = g * 32 + i;
                int qi = std::clamp(static_cast<int>(std::lrintf(vals[i] / sc_eff)), -127, 127);
                q8[c * R + r] = static_cast<int8_t>(qi);
                orig[r * C + c] = sc_eff * static_cast<float>(qi);
            }
        }
    }

    std::vector<uint8_t> q4k_blk(qwen4_lm_head_q4k::Q4K_BLOCK, 0);
    qwen4_lm_head_q4k::q80_to_q4k(q80_blk.data(), q4k_blk.data());

    qwen4_cpu::QuantLinearView qv;
    qv.data = q4k_blk.data();
    qv.format = qwen4_cpu::WeightFormat::Q4_K;
    qv.rows = R;
    qv.cols = C;
    qv.cols_padded = C;
    std::vector<float> deq(R * C, 0.0f);
    qwen4_cpu::dequantize_to_f32(qv, deq.data());
    double cs_lm = cosine_sim(orig, deq);
    assert(cs_lm > 0.994);

    // 2. Verify Q4Block32Matrix HC mixer parity against BF16 reference (seq_len=1 and seq_len=3)
    constexpr int D = 64, HC = 4, HCH = D * HC, LR = 64;
    std::vector<float> norm_w(HCH), down_f(LR * HCH), up_f(HCH * LR), inj_f(HC * HCH);
    for (auto& v : norm_w) v = dist(rng) * 0.2f;
    for (auto& v : down_f) v = dist(rng);
    for (auto& v : up_f) v = dist(rng);
    for (auto& v : inj_f) v = dist(rng);
    std::vector<uint16_t> down_b(LR * HCH), up_b(HCH * LR), inj_b(HC * HCH);
    qwen4_avx512::convert_f32_to_bf16(down_b.data(), down_f.data(), down_f.size());
    qwen4_avx512::convert_f32_to_bf16(up_b.data(), up_f.data(), up_f.size());
    qwen4_avx512::convert_f32_to_bf16(inj_b.data(), inj_f.data(), inj_f.size());
    auto down_q4 = qwen4_avx512::Q4Block32Matrix::from_bf16(down_b.data(), LR, HCH);
    auto up_q4 = qwen4_avx512::Q4Block32Matrix::from_bf16(up_b.data(), HCH, LR);
    qwen4_avx512::GatedResidualScratch scratch;

    for (int sl : {1, 3}) {
        std::vector<float> x(sl * HCH);
        for (auto& v : x) v = dist(rng);
        std::vector<float> m_bf(sl * D), i_bf(sl * HC), m_q4(sl * D), i_q4(sl * HC);
        qwen4_avx512::qwen4_gated_residual_mix_avx512(m_bf.data(), i_bf.data(), x.data(), norm_w.data(), down_b.data(), up_b.data(), inj_b.data(), sl, D, HC, LR, scratch, 1e-6f);
        qwen4_avx512::qwen4_gated_residual_mix_q4_avx512(m_q4.data(), i_q4.data(), x.data(), norm_w.data(), down_q4, up_q4, inj_b.data(), sl, D, HC, LR, scratch, 1e-6f);
        double cs_m = cosine_sim(m_bf, m_q4);
        double cs_i = cosine_sim(i_bf, i_q4);
        assert(cs_m > 0.985);
        assert(cs_i > 0.9999);
    }

    std::cout << "[PASS] test_lm_head_q80_to_q4k_and_hc_q4 (lm_cos=" << cs_lm << ")" << std::endl;
}

void test_q3_a64_vnni_and_q4k_conversion() {
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    // 1. Build a synthetic 32x256 FLM Q4_K block via q80_to_q4k (same layout as model.q4nx)
    constexpr int R = 32, C = 256;
    std::vector<float> orig(R * C);
    for (float& v : orig) v = dist(rng);

    std::vector<uint8_t> q80_blk(8704, 0);
    for (int g = 0; g < 8; ++g) {
        for (int r = 0; r < R; ++r) {
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(orig[r * C + g * 32 + k]));
            float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
            uint16_t sc_b = qwen4_avx512::f32_to_bf16_rne(sc);
            float sc_q = qwen4_avx512::bf16_to_f32(sc_b);
            float inv = sc_q > 0.0f ? 1.0f / sc_q : 0.0f;
            std::memcpy(q80_blk.data() + (g * R + r) * 2, &sc_b, 2);
            for (int k = 0; k < 32; ++k) {
                int qi = static_cast<int>(std::lrintf(orig[r * C + g * 32 + k] * inv));
                qi = std::max(-127, std::min(127, qi));
                q80_blk[512 + (g * 32 + k) * R + r] = static_cast<uint8_t>(static_cast<int8_t>(qi));
            }
        }
    }
    std::vector<uint8_t> q4k_blk(qwen4_lm_head_q4k::Q4K_BLOCK, 0);
    qwen4_lm_head_q4k::q80_to_q4k(q80_blk.data(), q4k_blk.data());

    // 2. Convert FLM Q4_K -> Q3_A64 (3.50 bpw asymmetric group-64)
    std::vector<qwen4_vnni::Q3A64Group> q3_rows(R * (C / 64));
    qwen4_vnni::convert_flm_q4k_to_q3_a64(q3_rows.data(), q4k_blk.data(), R, C);

    // 3. Evaluate M_TOK = 3 tokens with AVX512-VNNI and compare vs FP32 reference!
    constexpr int T = 3;
    std::vector<float> X(T * C);
    for (float& v : X) v = dist(rng);
    qwen4_vnni::QuantXGroup64I8 xq[T];
    const qwen4_vnni::QuantXGroup64I8* xptrs[T];
    for (int t = 0; t < T; ++t) {
        xq[t].quantize(X.data() + t * C, C);
        xptrs[t] = &xq[t];
    }

    std::vector<float> ref(T * R, 0.0f), got(T * R, 0.0f);
    for (int r = 0; r < R; ++r) {
        float out_m[T];
        qwen4_vnni::eval_q3_a64_row_vnni<T>(out_m, q3_rows.data() + r * (C / 64), xptrs, C);
        for (int t = 0; t < T; ++t) {
            got[t * R + r] = out_m[t];
            float s = 0.0f;
            for (int c = 0; c < C; ++c) s += orig[r * C + c] * X[t * C + c];
            ref[t * R + r] = s;
        }
    }
    const double cs = cosine_sim(ref, got);
    assert(cs > 0.980);
    std::cout << "[PASS] test_q3_a64_vnni_and_q4k_conversion (cos=" << cs << ")" << std::endl;
}

void test_q2_a32_vnni_and_q4k_conversion() {
    std::mt19937 rng(9876);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    // 1. Build a synthetic 32x256 FLM Q4_K block via q80_to_q4k (same layout as model.q4nx)
    constexpr int R = 32, C = 256;
    std::vector<float> orig(R * C);
    for (float& v : orig) v = dist(rng);

    std::vector<uint8_t> q80_blk(8704, 0);
    for (int g = 0; g < 8; ++g) {
        for (int r = 0; r < R; ++r) {
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(orig[r * C + g * 32 + k]));
            float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
            uint16_t sc_b = qwen4_avx512::f32_to_bf16_rne(sc);
            float sc_q = qwen4_avx512::bf16_to_f32(sc_b);
            float inv = sc_q > 0.0f ? 1.0f / sc_q : 0.0f;
            std::memcpy(q80_blk.data() + (g * R + r) * 2, &sc_b, 2);
            for (int k = 0; k < 32; ++k) {
                int qi = static_cast<int>(std::lrintf(orig[r * C + g * 32 + k] * inv));
                qi = std::max(-127, std::min(127, qi));
                q80_blk[512 + (g * 32 + k) * R + r] = static_cast<uint8_t>(static_cast<int8_t>(qi));
            }
        }
    }
    std::vector<uint8_t> q4k_blk(qwen4_lm_head_q4k::Q4K_BLOCK, 0);
    qwen4_lm_head_q4k::q80_to_q4k(q80_blk.data(), q4k_blk.data());

    // 2. Convert FLM Q4_K -> Q2_A32_256 (2.625 bpw, MSE-ALS clipped asymmetric group-32)
    std::vector<qwen4_vnni::Q2A32SuperBlock> q2_rows(R * (C / 256));
    qwen4_vnni::convert_flm_q4k_to_q2_a32(q2_rows.data(), q4k_blk.data(), R, C);

    // 3. Evaluate M_TOK = 3 tokens with AVX512-VNNI and compare vs FP32 reference!
    constexpr int T = 3;
    std::vector<float> X(T * C);
    for (float& v : X) v = dist(rng);
    qwen4_vnni::QuantXGroup64I8 xq[T];
    const qwen4_vnni::QuantXGroup64I8* xptrs[T];
    for (int t = 0; t < T; ++t) {
        xq[t].quantize(X.data() + t * C, C);
        xptrs[t] = &xq[t];
    }

    std::vector<float> ref(T * R, 0.0f), got(T * R, 0.0f);
    for (int r = 0; r < R; ++r) {
        float out_m[T];
        qwen4_vnni::eval_q2_a32_row_vnni<T>(out_m, q2_rows.data() + r * (C / 256), xptrs, C);
        for (int t = 0; t < T; ++t) {
            got[t * R + r] = out_m[t];
            float s = 0.0f;
            for (int c = 0; c < C; ++c) s += orig[r * C + c] * X[t * C + c];
            ref[t * R + r] = s;
        }
    }
    const double cs = cosine_sim(ref, got);
    assert(cs > 0.935);
    std::cout << "[PASS] test_q2_a32_vnni_and_q4k_conversion (cos=" << cs << ")" << std::endl;
}

}  // namespace

int main() {
    test_ngram_hasher();
    test_rms_norm_and_hyper_connections();
    test_mapped_ngram_table();
    test_mapped_ngram_q5_0();
    test_ple_prefill_vs_decode();
    test_qsa_indexer_and_attention_prefill_vs_decode();
    test_deltanet_prefill_vs_decode();
    test_quant_q4k_and_q80_blocks();
    test_end_to_end_tiny_qwen4_parity();
    test_npu_layout_sequences_and_lm_head_neutralization();
    test_lm_head_q80_to_q4k_and_hc_q4();
    test_q3_a64_vnni_and_q4k_conversion();
    test_q2_a32_vnni_and_q4k_conversion();
    std::cout << "[ALL PASS] qwen4_moe_npu ops & end-to-end tests passed!" << std::endl;
    return 0;
}

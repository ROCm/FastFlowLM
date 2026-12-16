#pragma once
template <bool Masked>
void _attn_qk_bfp16(bf16 *__restrict pS, bf16 *__restrict mx, const bfp16ebs8 *__restrict pQ, const bfp16ebs8 *__restrict pK,
                    int k0, int L_valid) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sQ(pQ);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sK(pK);

    ACC C00(aie::zeros<bf16, 64>());
    ACC C01(aie::zeros<bf16, 64>());
    ACC C10(aie::zeros<bf16, 64>());
    ACC C11(aie::zeros<bf16, 64>());

    // two k steps per iteration, then the odd last one
    for (unsigned i = 0; i < dhb - 1; i += 2)
    chess_prepare_for_pipelining chess_loop_range(dhb / 2, dhb / 2) {
        aie::block_vector<bfp16ebs8, 64> Q0a = sQ.pop();
        aie::block_vector<bfp16ebs8, 64> Q1a = sQ.pop();
        aie::block_vector<bfp16ebs8, 64> K0a = sK.pop();
        aie::block_vector<bfp16ebs8, 64> K1a = sK.pop();
        aie::block_vector<bfp16ebs8, 64> Q0b = sQ.pop();
        aie::block_vector<bfp16ebs8, 64> Q1b = sQ.pop();
        aie::block_vector<bfp16ebs8, 64> K0b = sK.pop();
        aie::block_vector<bfp16ebs8, 64> K1b = sK.pop();

        C00 = mac_8x8_8x8T(Q0a, K0a, C00);
        C01 = mac_8x8_8x8T(Q0a, K1a, C01);
        C10 = mac_8x8_8x8T(Q1a, K0a, C10);
        C11 = mac_8x8_8x8T(Q1a, K1a, C11);
        C00 = mac_8x8_8x8T(Q0b, K0b, C00);
        C01 = mac_8x8_8x8T(Q0b, K1b, C01);
        C10 = mac_8x8_8x8T(Q1b, K0b, C10);
        C11 = mac_8x8_8x8T(Q1b, K1b, C11);
    }
    {
        aie::block_vector<bfp16ebs8, 64> Q0 = sQ.pop();
        aie::block_vector<bfp16ebs8, 64> Q1 = sQ.pop();
        aie::block_vector<bfp16ebs8, 64> K0 = sK.pop();
        aie::block_vector<bfp16ebs8, 64> K1 = sK.pop();
        C00 = mac_8x8_8x8T(Q0, K0, C00);
        C01 = mac_8x8_8x8T(Q0, K1, C01);
        C10 = mac_8x8_8x8T(Q1, K0, C10);
        C11 = mac_8x8_8x8T(Q1, K1, C11);
    }
    aie::vector<bf16, 64> s00 = C00.template to_vector<bf16>();
    aie::vector<bf16, 64> s01 = C01.template to_vector<bf16>();
    aie::vector<bf16, 64> s10 = C10.template to_vector<bf16>();
    aie::vector<bf16, 64> s11 = C11.template to_vector<bf16>();
    if constexpr (Masked) {
        const aie::vector<int16, 64> lane = aie::load_v<64>(key_lane);
        const aie::mask<64> keep0 = aie::lt(aie::add(lane, (int16)k0), (int16)L_valid);
        const aie::mask<64> keep1 = aie::lt(aie::add(lane, (int16)(k0 + 8)), (int16)L_valid);
        const bf16 ninf = (bf16)-0x1.FEp127f;
        s00 = aie::select(ninf, s00, keep0);
        s10 = aie::select(ninf, s10, keep0);
        s01 = aie::select(ninf, s01, keep1);
        s11 = aie::select(ninf, s11, keep1);
    }
    aie::store_v(pS, s00);
    aie::store_v(pS + 64, s01);
    aie::store_v(pS + 128, s10);
    aie::store_v(pS + 192, s11);
    aie::store_v(mx, aie::max(aie::load_v<64>(mx), aie::max(s00, s01)));
    aie::store_v(mx + 64, aie::max(aie::load_v<64>(mx + 64), aie::max(s10, s11)));
}
void _attn_pv_block_old(float *__restrict y, const bfp16ebs8 *__restrict pb, const bfp16ebs8 *__restrict v) {
    using ACC = aie::accum<accfloat, 64>;
    constexpr unsigned size_C = 64;
    constexpr int pair_bytes = nkt * 4 * bfp16_tile_bytes;
    constexpr int half_p_bytes = nkt * 4 * bfp16_tile_bytes;
    for (int hh = 0; hh < halves; hh++){
        const uint8_t *p_h = (const uint8_t*)pb + hh * half_p_bytes;
        for (int dp = 0; dp < dhb / 2; dp++){
            float *__restrict pY1 = y + hh * lq * dh + dp * 2 * size_C;
            float *__restrict pY2 = pY1 + dhb * size_C;
            ACC Y00(aie::load_v<size_C>(pY1));
            ACC Y01(aie::load_v<size_C>(pY1 + size_C));
            ACC Y10(aie::load_v<size_C>(pY2));
            ACC Y11(aie::load_v<size_C>(pY2 + size_C));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sV((const bfp16ebs8*)((const uint8_t*)v + dp * pair_bytes));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sP((const bfp16ebs8*)p_h);
            for (int kt = 0; kt < nkt; kt++)
            chess_prepare_for_pipelining chess_loop_range(nkt, nkt) {
                aie::block_vector<bfp16ebs8, 64> V00 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> V01 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> V10 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> V11 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> P0 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P1 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P2 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P3 = sP.pop();

                Y00 = mac_8x8_8x8T(P0, V00, Y00);
                Y01 = mac_8x8_8x8T(P0, V10, Y01);
                Y10 = mac_8x8_8x8T(P2, V00, Y10);
                Y11 = mac_8x8_8x8T(P2, V10, Y11);

                Y00 = mac_8x8_8x8T(P1, V01, Y00);
                Y01 = mac_8x8_8x8T(P1, V11, Y01);
                Y10 = mac_8x8_8x8T(P3, V01, Y10);
                Y11 = mac_8x8_8x8T(P3, V11, Y11);
            }
            aie::store_v(pY1, Y00.template to_vector<float>());
            aie::store_v(pY1 + size_C, Y01.template to_vector<float>());
            aie::store_v(pY2, Y10.template to_vector<float>());
            aie::store_v(pY2 + size_C, Y11.template to_vector<float>());
        }
        {
            // the odd last dh block
            float *__restrict pY1 = y + hh * lq * dh + (dhb - 1) * size_C;
            float *__restrict pY2 = pY1 + dhb * size_C;
            ACC Y00(aie::load_v<size_C>(pY1));
            ACC Y10(aie::load_v<size_C>(pY2));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sV((const bfp16ebs8*)((const uint8_t*)v + (dhb / 2) * pair_bytes));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sP((const bfp16ebs8*)p_h);
            for (int kt = 0; kt < nkt; kt++)
            chess_prepare_for_pipelining chess_loop_range(nkt, nkt) {
                aie::block_vector<bfp16ebs8, 64> V00 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> V01 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> P0 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P1 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P2 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P3 = sP.pop();
                Y00 = mac_8x8_8x8T(P0, V00, Y00);
                Y10 = mac_8x8_8x8T(P2, V00, Y10);
                Y00 = mac_8x8_8x8T(P1, V01, Y00);
                Y10 = mac_8x8_8x8T(P3, V01, Y10);
            }
            aie::store_v(pY1, Y00.template to_vector<float>());
            aie::store_v(pY2, Y10.template to_vector<float>());
        }
    }
}

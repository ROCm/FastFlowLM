// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include "lut_based_ops.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"


inline aie::vector<bf16, 16> update(bf16* m, float* c, aie::vector<bf16, 16>& out, aie::mask<16>& mask, bool& is_first);
template <unsigned colQ, unsigned r, unsigned s, unsigned t>
void _attn_qk(bf16 *__restrict pQ, bf16 *__restrict pQb, bf16 *__restrict pK, bf16 *__restrict pY, bf16 *__restrict m, float *__restrict c, aie::mask<16>& mask, aie::mask<16>& mask_b, bool& is_first);



constexpr int q_prod_lock = 0;
constexpr int q_cons_lock = 1;
constexpr int k_prod_lock = 2;
constexpr int k_cons_lock = 3;
constexpr int s_prod_lock = 4;
constexpr int s_cons_lock = 5;
// constexpr int l_prod_lock = 6;
constexpr int l_cons_lock = 7;

// Query rows scored per streamed KV chunk (top-level Makefile). The score
// buffer holds the group's rows back to back; one row is the padded heads' 16
// scores each plus the 8-float softmax correction. 192 keeps every row 384 B
// aligned. ATTN_G = 1 keeps the original packed layout. Same in attn_kv.cc and
// iron/attn.py's attn_cu.
#ifndef ATTN_G
#define ATTN_G 1
#endif
static_assert(L_TOKENS % ATTN_G == 0, "ATTN_G must divide L_TOKENS");
// Tokens per 8-row score mmul (iron/constants.py). 2: rows 0-3 are token a's
// four real q heads, rows 4-7 token b's -- the padding rows do work instead.
#ifndef ATTN_PACK
#define ATTN_PACK 1
#endif
#define ATTN_NY (ATTN_G / ATTN_PACK)
static_assert(ATTN_PACK == 1 || (ATTN_PACK == 2 && Q_HEADS_PER_CU == 4 && ATTN_G % 2 == 0),
              "ATTN_PACK = 2 needs 4 q heads per kv head");
#if ATTN_G == 1
constexpr int S_TOKEN_STRIDE = Q_HEADS_PADDED_PER_CU * 16 + 16;
#else
constexpr int S_TOKEN_STRIDE = 192;
static_assert(Q_HEADS_PADDED_PER_CU * 16 + 16 <= S_TOKEN_STRIDE);
#endif

extern "C"{

///@brief q . k^T for one kv head, one query row per invocation.
///@param q_0..q_7 the pass's q rows, one per token -- see the deadlock note in
///       iron/attn.py's qk_tile. Indexed by the token counter, not ping-ponged.
///@param k_ping,k_pong the context, one L_CHUNK of keys at a time
///@param s_ping,s_pong the score buffers, which live in the kv core to the south
///@param L one packed int: bits 0..23 are the pass's largest key count in the
///       streamed window, bits 24..31 the sliding-window front allowance. Token
///       t's own count, its front mask and the chunk count all come from it.
void attn_qk(
    bf16 *__restrict q_0,
    bf16 *__restrict q_1,
    bf16 *__restrict q_2,
    bf16 *__restrict q_3,
    bf16 *__restrict q_4,
    bf16 *__restrict q_5,
    bf16 *__restrict q_6,
    bf16 *__restrict q_7,
    bf16 *__restrict k_ping,
    bf16 *__restrict k_pong,
    bf16 *__restrict s_ping,
    bf16 *__restrict s_pong,
    int* L
)
{
    static_assert(L_TOKENS == 8, "the q buffer list is unrolled to L_TOKENS = 8");
    bf16 *const q_bufs[8] = {q_0, q_1, q_2, q_3, q_4, q_5, q_6, q_7};

    // Peano's CDO loader does not zero .bss; keep ping/pong selectors in .data.
    AIE_PERSIST_ZERO static bool is_ksc_ping = false;
    alignas(aie::vector_decl_align) static  bf16 m[16 * ATTN_NY] = {};
    alignas(aie::vector_decl_align) static float c_local[8 * ATTN_NY] = {};
#if defined(__chess__)
    static const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
    static const aie::vector<int, 16> idx = aie::vector<int, 16>(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
#else
    // Peano: build these at runtime. A function-local `static const` with a
    // non-trivial constructor needs a guard variable in .bss, and Peano's CDO
    // loader does not zero .bss, so the guard can already be set on entry and
    // the constructor never runs, leaving both vectors undefined.
    const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
    const aie::vector<int, 16> idx = aie::vector<int, 16>(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
#endif

    // Which query row this invocation is working on. It picks the q buffer and
    // it is the causal mask: token t attends to ctx + t + 1 keys. The counter
    // walks the tokens in the order they arrive and wraps, so the next pass
    // starts from token 0 again.
    // With ATTN_G > 1 it is the group's first row, and the invocation scores
    // rows token .. token + ATTN_G - 1 against each chunk as it lands.
    AIE_PERSIST_ZERO static int token = 0;

    bf16 *qg[ATTN_G];
    for (int g = 0; g < ATTN_G; g++) {
        _lock_acquire(q_cons_lock);
        qg[g] = q_bufs[token + g];
    }
    for (int g = 0; g < ATTN_NY; g++)
        aie::store_v(m + 16 * g, neg_inf);
    // **Every token of a pass gets the same number of chunks, so every token
    // has to consume the same number.** The host streams the context as one BD
    // whose iteration dimension carries the token repeat, so the arriving count
    // is uniform: ceil(L_max / L_CHUNK), sized to the longest token. Stopping
    // early at this token's own ceil(keys / L_CHUNK) leaves the surplus chunks
    // queued in the memtile, and the *next* token consumes them in place of the
    // chunks it wanted. That fires whenever ctx % L_CHUNK >= L_CHUNK - L_TOKENS
    // + 1 -- 7 cursors in 16 -- and is invisible to a prefill, which only ever
    // dispatches at ctx % 16 in {0, 8}. So walk the pass count and let the mask
    // kill the keys past this token's own count.
    //
    // Both counts come from the one RTP word. The host's L_max is
    // ctx + L_TOKENS, the last token's key count, so token t's is
    // L_max - (L_TOKENS - 1) + t -- the per-token array this used to be sent as
    // was all derivable from its own last entry.
    //
    // Sliding window. The word is packed: bits 0..23 are L_max and bits 24..31
    // are `a`, how many rows of this pass may still see stream key 0. The host
    // streams the cache from s0 = max(0, P - (WINDOW - 1)) for a sliding-window
    // layer (P = cached keys before the pass), and row t must not see the keys
    // that fell out of its own window: stream keys j < front = max(0, t - a).
    // a = min(L_TOKENS, max(0, WINDOW - 1 - P)), and a = L_TOKENS for a global
    // layer, so a global layer (and any pass that has not filled the window)
    // masks nothing at the front. front <= L_TOKENS - 1 < 16, so only chunk 0
    // is ever touched.
    const int l_max = L[0] & 0xFFFFFF;
    const int front_allow = (int)((unsigned)L[0] >> 24);
    const int keys = l_max - (L_TOKENS - 1) + token;
    const int n_chunks = (l_max + 15) >> 4;
    const int token_first = token;
    token = (token + ATTN_G == L_TOKENS) ? 0 : token + ATTN_G;
    _lock_release(l_cons_lock);
    int i = keys;
    for (AIE_LOCK_LOOP_CTR j = 0; j < n_chunks; j++)
    chess_loop_range(1, ) {
        _lock_acquire(k_cons_lock);
        _lock_acquire(s_prod_lock);
        is_ksc_ping = !is_ksc_ping;
        bf16 *k = is_ksc_ping ? k_ping : k_pong;
        bf16 *s_base = is_ksc_ping ? s_ping : s_pong;
        bool is_first = (j == 0);
        for (int g = 0; g < ATTN_NY; g++) {
            bf16 *s = s_base + g * S_TOKEN_STRIDE;
            float *c = (float *)(s + Q_HEADS_PADDED_PER_CU * 16);
            // 0 for a chunk entirely past this token's keys: aie::le against idx
            // 1..16 turns every lane off, and update() is then a no-op -- the
            // running max survives max(-inf, *m), the exponentials are zeroed by
            // the same mask, and correct = *m - vmax = 0 rescales y by exp(0) = 1.
            // Chunk 0 is never fully masked; keys >= 1 always. Row g of the
            // group has one key more than row g - 1.
            const int ig = i + g * ATTN_PACK;
            const int valid = (ig > 16) ? 16 : ((ig > 0) ? ig : 0);
            aie::mask<16> mask = aie::le(idx, valid);
            if (j == 0) {
                // Front mask: lane k (idx k + 1) is kept only if k >= front,
                // i.e. idx > front.
                const int tf = token_first + g * ATTN_PACK - front_allow;
                const int front = tf > 0 ? tf : 0;
                mask = mask & aie::gt(idx, front);
            }
#if ATTN_PACK == 2
            // the packed second token has one key more
            const int valid_b = (ig + 1 > 16) ? 16 : ((ig + 1 > 0) ? ig + 1 : 0);
            aie::mask<16> mask_b = aie::le(idx, valid_b);
            bf16 *q_b = qg[2 * g + 1];
            bf16 *q_a = qg[2 * g];
#else
            aie::mask<16> mask_b = mask;
            bf16 *q_b = qg[g];
            bf16 *q_a = qg[g];
#endif
#if !defined(SKIP_ATTN)  // timing experiment: locks only
            _attn_qk<DH / 8, GQA_R, GQA_S, GQA_T>(q_a, q_b, k, s, m + 16 * g, c_local + 8 * g, mask, mask_b, is_first);
#else
            (void)mask; (void)mask_b; (void)is_first; (void)q_a; (void)q_b;
#endif
            aie::vector<float, 8> c_vec = aie::load_v<8>(c_local + 8 * g);
            aie::store_v(c, c_vec);
        }
		_lock_release(k_prod_lock);
		_lock_release(s_cons_lock);
        i -= 16;
    }
    for (int g = 0; g < ATTN_G; g++)
	    _lock_release(q_prod_lock);
}

}


inline aie::vector<bf16, 16> update(bf16* m, float* c, aie::vector<bf16, 16>& out, aie::mask<16>& mask, bool& is_first){
    aie::vector<bf16, 16> masked_vm = aie::select((bf16)(-0x1.FEp127f), out, mask);
    bf16 vm = aie::reduce_max(masked_vm);
    bf16 vmax = aie::max(vm, (bf16) *m);
    aie::vector<bf16, 16> Vecsub = aie::sub(out, vmax);

    constexpr int min_clamp = -87.0f;
    constexpr int max_clamp = 88.0f;
    aie::vector<bf16, 16> min_value = aie::broadcast<bf16, 16>(min_clamp);
    aie::vector<bf16, 16> max_value = aie::broadcast<bf16, 16>(max_clamp);

    aie::vector<bf16, 16> Vec = aie::clamp(Vecsub, min_value, max_value);
    aie::accum<accfloat, 16> Outvec = getExpBf16(Vec);
    Vec = Outvec.template to_vector<bf16>(0);
    Vec = aie::select((bf16)0, Vec, mask);

    bf16 correct = aie::sub((bf16) *m, vmax);
    aie::vector<bf16, 16> correct_vec = aie::broadcast<bf16, 16>(correct);
    correct_vec = aie::clamp(correct_vec, min_value, max_value);
    aie::accum<accfloat, 16> correct_acc = getExpBf16(correct_vec);
    aie::vector<float, 16> correct_float = correct_acc.template to_vector<float>();

    *m = (float)vmax;
    *c = (float)correct_float.get(0);
    return Vec;
}

template <unsigned colQ, unsigned r, unsigned s, unsigned t>
void _attn_qk(bf16 *__restrict pQ, bf16 *__restrict pQb, bf16 *__restrict pK, bfloat16 *__restrict pY, bf16 *__restrict m, float *__restrict c, aie::mask<16>& mask, aie::mask<16>& mask_b, bool& is_first) {

    using MMUL = aie::mmul<r, s, t, bf16, bf16, accfloat>;

    bfloat16 *__restrict pY1 = pY;
    // g times K
    bf16 *__restrict pK1 = pK; 
    bf16 *__restrict pK2 = pK + 1 * MMUL::size_B;
    {
        bf16 *__restrict pQ1 = pQ;
#if ATTN_PACK == 2
        // q buffers are [dim block][4 real heads][8 dims] (attn.py holds only
        // the real heads): the A tile is token a's 4 heads over token b's
        bf16 *__restrict pQ2 = pQb;
        aie::vector<bf16, MMUL::size_A> A0 = aie::concat(aie::load_v<MMUL::size_A / 2>(pQ1),
                                                         aie::load_v<MMUL::size_A / 2>(pQ2));
        pQ2 += MMUL::size_A / ATTN_PACK;
#else
        (void)pQb;
        aie::vector<bf16, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pQ1);
#endif
        pQ1 += MMUL::size_A / ATTN_PACK;
        aie::vector<bf16, MMUL::size_B> B00 = aie::load_v<MMUL::size_B>(pK1);
        aie::vector<bf16, MMUL::size_B> B0 = aie::transpose(B00, 8, 8);
        pK1 += MMUL::size_B * 2;
        aie::vector<bf16, MMUL::size_B> B01 = aie::load_v<MMUL::size_B>(pK2);
        aie::vector<bf16, MMUL::size_B> B1 = aie::transpose(B01, 8, 8);
        pK2 += MMUL::size_B * 2;

        aie::vector<bf16, MMUL::size_C> acc_C00 = aie::zeros<bf16, MMUL::size_C>(); 
        aie::vector<bf16, MMUL::size_C> acc_C01 = aie::zeros<bf16, MMUL::size_C>(); 

        MMUL C00(acc_C00);
        MMUL C01(acc_C01);

        C00.mac(A0, B0);
        C01.mac(A0, B1);

        for (unsigned i = 1; i < colQ; ++i)
        chess_prepare_for_pipelining chess_loop_range(7, ) {
#if ATTN_PACK == 2
            A0 = aie::concat(aie::load_v<MMUL::size_A / 2>(pQ1), aie::load_v<MMUL::size_A / 2>(pQ2));
            pQ2 += MMUL::size_A / ATTN_PACK;
#else
            A0 = aie::load_v<MMUL::size_A>(pQ1);
#endif
            pQ1 += MMUL::size_A / ATTN_PACK;

            B00 = aie::load_v<MMUL::size_B>(pK1);
            B0 = aie::transpose(B00, 8, 8);
            pK1 += MMUL::size_B * 2;
            B01 = aie::load_v<MMUL::size_B>(pK2);
            B1 = aie::transpose(B01, 8, 8);
            pK2 += MMUL::size_B * 2;

            C00.mac(A0, B0);
            C01.mac(A0, B1);
        }
        auto mout0 = aie::interleave_zip(C00.template to_vector<bf16>(), C01.template to_vector<bf16>(), 8);

        aie::vector<bf16, 64> mout2 = aie::mul(mout0.first, (bf16)ATTN_SCALE).template to_vector<bf16>(0);
        aie::vector<bf16, 64> mout3 = aie::mul(mout0.second, (bf16)ATTN_SCALE).template to_vector<bf16>(0);

        aie::vector<bf16, 16> out[8];

        out[0] = mout2.extract<16>(0);
        out[1] = mout2.extract<16>(1);
        out[2] = mout2.extract<16>(2);
        out[3] = mout2.extract<16>(3);
        out[4] = mout3.extract<16>(0);
        out[5] = mout3.extract<16>(1);
        out[6] = mout3.extract<16>(2);
        out[7] = mout3.extract<16>(3);

#if ATTN_PACK == 2
        for (int h = 0; h < 8; h++) {
            aie::vector<bf16, 16> vec = update(m + h, c + h, out[h], h < 4 ? mask : mask_b, is_first);
            aie::store_v(pY1, vec);
            pY1 += 16;
        }
#else
        (void)mask_b;
        for (int h = 0; h < Q_HEADS_PER_CU; h++) {
            aie::vector<bf16, 16> vec = update(m + h, c + h, out[h], mask, is_first);
            aie::store_v(pY1, vec);
            pY1 += 16;
        }
        pY1 += ATTN_GROUPS_PADDING * 16;
#endif
    }
    
}



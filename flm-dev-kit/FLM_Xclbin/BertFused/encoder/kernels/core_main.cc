// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Lock-control wrappers for the fused BERT encoder cores (compiled at -O1 so Peano
// keeps every lock acquire/release strictly inside its loop).
#include "aie_kernel_utils.h"
#include <stdint.h>
#define BERT_DEFINE_GELU_LUT
#include "gelu_lut.h"

static constexpr int kLockAProd = 0;
static constexpr int kLockACons = 1;
static constexpr int kLockBProd = 2;
static constexpr int kLockBCons = 3;
static constexpr int kLockOProd = 4;
static constexpr int kLockOCons = 5;

extern "C" {

#if defined(BERT_VARIANT_384_256)
void bf_pre(const uint8_t *a, const uint8_t *b, float *x, bfloat16 *bias, int32_t *st, int core);
void bf_step(const uint8_t *a, const uint8_t *b, float *x, bfloat16 *q, float *w, float *ml,
             const bfloat16 *bias, int8_t *aq, int32_t *pat, uint8_t *kv, int32_t *st);
void bf_out(const float *x, uint8_t *e, int half);

void bf_core_main(
    uint8_t *a_0, uint8_t *a_1,
    uint8_t *b_0, uint8_t *b_1,
    uint8_t *o_buf,
    float *xv, bfloat16 *q, float *par, int8_t *aq, int32_t *pat,
    float *ml, bfloat16 *bias, int32_t *st, int32_t *rtp
) {
    static constexpr int kPreamble = 26;
    static constexpr int kKvSteps  = 50;
    static constexpr int kSteps    = 338;

    const int core  = st[8];

    for (AIE_LOCK_LOOP_CTR i = 0; i < kPreamble; ++i) {
        bf_lock_acquire(kLockACons);
        bf_lock_acquire(kLockBCons);
        const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
        const uint8_t *b = st[7] ? b_1 : b_0; st[7] ^= 1;
        bf_pre(a, b, xv, bias, st, core);
        bf_lock_release(kLockAProd);
        bf_lock_release(kLockBProd);
    }

    const int depth = ((const volatile int32_t *)rtp)[0];

    for (AIE_LOCK_LOOP_CTR layer = 0; layer < depth; ++layer) {
        bf_lock_acquire(kLockOProd);
        for (AIE_LOCK_LOOP_CTR s = 0; s < kKvSteps; ++s) {
            bf_lock_acquire(kLockACons);
            bf_lock_acquire(kLockBCons);
            const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
            const uint8_t *b = st[7] ? b_1 : b_0; st[7] ^= 1;
            bf_step(a, b, xv, q, par, ml, bias, aq, pat, o_buf, st);
            bf_lock_release(kLockAProd);
            bf_lock_release(kLockBProd);
        }
        bf_lock_release(kLockOCons);

        for (AIE_LOCK_LOOP_CTR s = 0; s < kSteps - kKvSteps; ++s) {
            bf_lock_acquire(kLockACons);
            bf_lock_acquire(kLockBCons);
            const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
            const uint8_t *b = st[7] ? b_1 : b_0; st[7] ^= 1;
            bf_step(a, b, xv, q, par, ml, bias, aq, pat, o_buf, st);
            bf_lock_release(kLockAProd);
            bf_lock_release(kLockBProd);
        }
    }

    bf_lock_acquire(kLockOProd);
    bf_out(xv, o_buf, 0);
    bf_lock_release(kLockOCons);

    bf_lock_acquire(kLockOProd);
    bf_out(xv, o_buf, 1);
    bf_lock_release(kLockOCons);
}
#endif // BERT_VARIANT_384_256

#if defined(BERT_VARIANT_384_512)
void bs_load(const uint8_t *a, float *x, int32_t *seg, int32_t *st, int core);
void bs_step(const uint8_t *a, const uint8_t *b, float *x, bfloat16 *q, float *w, float *ml,
             const int32_t *seg, bfloat16 *bt, int8_t *aq, int32_t *pat, uint8_t *kv, int32_t *st, int tag);
void bs_out(const float *x, uint8_t *e, int half);

void bs_core_main(
    uint8_t *a_0, uint8_t *a_1,
    uint8_t *b_0, uint8_t *b_1,
    uint8_t *o_buf,
    float *xv, bfloat16 *q, float *par, int8_t *aq, int32_t *pat,
    float *ml, int32_t *seg, bfloat16 *bt, int32_t *st, int32_t *rtp
) {
    static constexpr int kSlots  = 2;
    static constexpr int kLoad   = 50;
    static constexpr int kSteps0 = 48;
    static constexpr int kSteps1 = 338;

    const int core = st[8];
    int depth = 1;

    for (AIE_LOCK_LOOP_CTR layer = 0; layer < depth; ++layer) {
        for (AIE_LOCK_LOOP_CTR slot = 0; slot < kSlots; ++slot) {
            for (AIE_LOCK_LOOP_CTR i = 0; i < kLoad; ++i) {
                bf_lock_acquire(kLockACons);
                if (layer == 0 && slot == 0 && i == 0) {
                    depth = ((const volatile int32_t *)rtp)[0];
                }
                const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
                bs_load(a, xv, seg, st, core);
                bf_lock_release(kLockAProd);
            }
            bf_lock_acquire(kLockOProd);
            for (AIE_LOCK_LOOP_CTR s = 0; s < kSteps0; ++s) {
                bf_lock_acquire(kLockACons);
                bf_lock_acquire(kLockBCons);
                const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
                const uint8_t *b = st[7] ? b_1 : b_0; st[7] ^= 1;
                bs_step(a, b, xv, q, par, ml, seg, bt, aq, pat, o_buf, st, 2 * core);
                bf_lock_release(kLockAProd);
                bf_lock_release(kLockBProd);
            }
            bf_lock_release(kLockOCons);
        }
        for (AIE_LOCK_LOOP_CTR slot = 0; slot < kSlots; ++slot) {
            for (AIE_LOCK_LOOP_CTR i = 0; i < kLoad; ++i) {
                bf_lock_acquire(kLockACons);
                const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
                bs_load(a, xv, seg, st, core);
                bf_lock_release(kLockAProd);
            }
            bf_lock_acquire(kLockOProd);
            for (AIE_LOCK_LOOP_CTR s = 0; s < kSteps1; ++s) {
                bf_lock_acquire(kLockACons);
                bf_lock_acquire(kLockBCons);
                const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
                const uint8_t *b = st[7] ? b_1 : b_0; st[7] ^= 1;
                bs_step(a, b, xv, q, par, ml, seg, bt, aq, pat, o_buf, st, 2 * core + 1);
                bf_lock_release(kLockAProd);
                bf_lock_release(kLockBProd);
            }
            bs_out(xv, o_buf, 0);
            bf_lock_release(kLockOCons);

            bf_lock_acquire(kLockOProd);
            bs_out(xv, o_buf, 1);
            bf_lock_release(kLockOCons);
        }
    }
}
#endif // BERT_VARIANT_384_512

#if defined(BERT_VARIANT_768_128)
void bw_pre(const uint8_t *a, const uint8_t *b, float *x, bfloat16 *bias, int32_t *st, uint8_t *aux, int core);
void bw_step(const uint8_t *a, const uint8_t *b, float *x, bfloat16 *q, float *w, float *ml,
             const bfloat16 *bias, int8_t *aq, int32_t *pat, uint8_t *kv, int32_t *st, uint8_t *pc);
void bw_out(const float *x, uint8_t *e, int half);

void bw_core_main(
    uint8_t *a_0, uint8_t *a_1,
    uint8_t *b_0, uint8_t *b_1,
    uint8_t *o_buf,
    float *xv, bfloat16 *q, float *par, int8_t *aq, int32_t *pat,
    float *ml, bfloat16 *bias, int32_t *st, uint8_t *pc, int32_t *rtp
) {
    static constexpr int kPreamble = 26;
    static constexpr int kKvSteps  = 194;
    static constexpr int kSteps    = 1202;

    const int core  = st[8];

    for (AIE_LOCK_LOOP_CTR i = 0; i < kPreamble; ++i) {
        bf_lock_acquire(kLockACons);
        bf_lock_acquire(kLockBCons);
        const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
        const uint8_t *b = st[7] ? b_1 : b_0; st[7] ^= 1;
        bw_pre(a, b, xv, bias, st, pc, core);
        bf_lock_release(kLockAProd);
        bf_lock_release(kLockBProd);
    }

    const int depth = ((const volatile int32_t *)rtp)[0];

    for (AIE_LOCK_LOOP_CTR layer = 0; layer < depth; ++layer) {
        bf_lock_acquire(kLockOProd);
        for (AIE_LOCK_LOOP_CTR s = 0; s < kKvSteps; ++s) {
            bf_lock_acquire(kLockACons);
            bf_lock_acquire(kLockBCons);
            const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
            const uint8_t *b = st[7] ? b_1 : b_0; st[7] ^= 1;
            bw_step(a, b, xv, q, par, ml, bias, aq, pat, o_buf, st, pc);
            bf_lock_release(kLockAProd);
            bf_lock_release(kLockBProd);
        }
        bf_lock_release(kLockOCons);

        for (AIE_LOCK_LOOP_CTR s = 0; s < kSteps - kKvSteps; ++s) {
            bf_lock_acquire(kLockACons);
            bf_lock_acquire(kLockBCons);
            const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
            const uint8_t *b = st[7] ? b_1 : b_0; st[7] ^= 1;
            bw_step(a, b, xv, q, par, ml, bias, aq, pat, o_buf, st, pc);
            bf_lock_release(kLockAProd);
            bf_lock_release(kLockBProd);
        }
    }

    bf_lock_acquire(kLockOProd);
    bw_out(xv, o_buf, 0);
    bf_lock_release(kLockOCons);

    bf_lock_acquire(kLockOProd);
    bw_out(xv, o_buf, 1);
    bf_lock_release(kLockOCons);
}
#endif // BERT_VARIANT_768_128

#if defined(BERT_VARIANT_768_512)
void bws_load(const uint8_t *a, float *x, int32_t *seg, int32_t *st, uint8_t *aux, int core);
void bws_step(const uint8_t *a, const uint8_t *b, float *x, bfloat16 *q, float *w, float *ml,
              const int32_t *seg, bfloat16 *bt, int8_t *aq, int32_t *pat, uint8_t *kv, int32_t *st, uint8_t *pc, int tag);
void bws_out(const float *x, uint8_t *e, int half);

void bws_core_main(
    uint8_t *a_0, uint8_t *a_1,
    uint8_t *b_0, uint8_t *b_1,
    uint8_t *o_buf,
    float *xv, bfloat16 *q, float *par, int8_t *aq, int32_t *pat,
    float *ml, int32_t *seg, bfloat16 *bt, int32_t *st, uint8_t *pc, int32_t *rtp
) {
    static constexpr int kSlots  = 4;
    static constexpr int kLoad   = 50;
    static constexpr int kSteps0 = 193;
    static constexpr int kSteps1 = 1155;

    const int core = st[8];
    int depth = 1;

    for (AIE_LOCK_LOOP_CTR layer = 0; layer < depth; ++layer) {
        for (AIE_LOCK_LOOP_CTR slot = 0; slot < kSlots; ++slot) {
            for (AIE_LOCK_LOOP_CTR i = 0; i < kLoad; ++i) {
                bf_lock_acquire(kLockACons);
                if (layer == 0 && slot == 0 && i == 0) {
                    depth = ((const volatile int32_t *)rtp)[0];
                }
                const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
                bws_load(a, xv, seg, st, pc, core);
                bf_lock_release(kLockAProd);
            }
            bf_lock_acquire(kLockOProd);
            for (AIE_LOCK_LOOP_CTR s = 0; s < kSteps0; ++s) {
                bf_lock_acquire(kLockACons);
                bf_lock_acquire(kLockBCons);
                const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
                const uint8_t *b = st[7] ? b_1 : b_0; st[7] ^= 1;
                bws_step(a, b, xv, q, par, ml, seg, bt, aq, pat, o_buf, st, pc, 2 * core);
                bf_lock_release(kLockAProd);
                bf_lock_release(kLockBProd);
            }
            bf_lock_release(kLockOCons);
        }
        for (AIE_LOCK_LOOP_CTR slot = 0; slot < kSlots; ++slot) {
            for (AIE_LOCK_LOOP_CTR i = 0; i < kLoad; ++i) {
                bf_lock_acquire(kLockACons);
                const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
                bws_load(a, xv, seg, st, pc, core);
                bf_lock_release(kLockAProd);
            }
            bf_lock_acquire(kLockOProd);
            for (AIE_LOCK_LOOP_CTR s = 0; s < kSteps1; ++s) {
                bf_lock_acquire(kLockACons);
                bf_lock_acquire(kLockBCons);
                const uint8_t *a = st[6] ? a_1 : a_0; st[6] ^= 1;
                const uint8_t *b = st[7] ? b_1 : b_0; st[7] ^= 1;
                bws_step(a, b, xv, q, par, ml, seg, bt, aq, pat, o_buf, st, pc, 2 * core + 1);
                bf_lock_release(kLockAProd);
                bf_lock_release(kLockBProd);
            }
            bws_out(xv, o_buf, 0);
            bf_lock_release(kLockOCons);

            bf_lock_acquire(kLockOProd);
            bws_out(xv, o_buf, 1);
            bf_lock_release(kLockOCons);
        }
    }
}
#endif // BERT_VARIANT_768_512

} // extern "C"

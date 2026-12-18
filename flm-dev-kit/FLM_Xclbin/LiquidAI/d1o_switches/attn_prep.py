# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# attn_prep.py <VisionAttention copy> : the d1-omni-600M changes to build.sh's copy of the attention unit (the unit
# itself and the other models' attention builds are unchanged):
#   - the kernel source gets ATTN_EXP2_MCORR and ATTN_ROUND_EVEN (see build.sh);
#   - core_attention_flow_no_q_repeat takes its softmax from d1o_softmax.h (log2 units, see there);
#   - K and V come in bfp16, packed by the host (d1o_bfpkv.h): the products run on them natively, so the cores' K/V
#     chunks and the memtiles' K/V buffers hold 9/16 of the bf16 bytes, and the memtiles write them as they come;
#   - with one K chunk per block (this build's tiling), the softmax and P V of a block are d1o_block's fused step.
# Each edit must match exactly once, so a change to the unit fails the build here instead of building something else.
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1])
att = root / "kernel/attention"
src = att / "attention_8_8_8/attention_32_512_32_32_mm_8_8_8_DH_64_LOW_PRECISION.cc"
core = att / "attention_core.h"

src.write_text("#define ATTN_EXP2_MCORR\n#define ATTN_ROUND_EVEN\n" + src.read_text())
# the d1-omni-600M tiling (build.sh's make vars): 64 query rows per core against 64-key chunks, one chunk per K/V block,
# so each streamed key meets twice the rows and the memtile's K/V block is one K chunk then one V^T chunk
TILE64 = [
    ("        constexpr int LQ_internal = 32;\n", "        constexpr int LQ_internal = 64;\n"),
    ("        constexpr int LK_V_internal = 32;\n", "        constexpr int LK_V_internal = 64;\n"),
    ("        constexpr int LQ = 32;\n", "        constexpr int LQ = 64;\n"),
    ("        constexpr int LK = 512;\n", "        constexpr int LK = 64;\n"),
]
text = src.read_text()
for old, new in TILE64:
    if text.count(old) != 1:
        sys.exit(f"attn_prep.py: {src}: expected 1 match:\n{old}")
    text = text.replace(old, new)
(src.parent / "attention_64_64_64_64_mm_8_8_8_DH_64_LOW_PRECISION.cc").write_text(text)
shutil.copy(HERE / "d1o_softmax.h", att / "d1o_softmax.h")
shutil.copy(HERE / "d1o_bfpkv.h", att / "d1o_bfpkv.h")
iron = root / "hostAttention_whoel_array/iron"

EDITS = [
    ('#include "attention_common.h"\n',
     '#include "attention_common.h"\n#include "d1o_softmax.h"\n#include "d1o_bfpkv.h"\n'),
    # the q block's acquire tied to q_buffer: with the plain one the compiler put q's first load in the next bundle, which
    # read the buffer before the DMA's data when the core was there first (the first q block of each call)
    ("""        _lock_acquire(lq_internal_con_lock, 1);

        // NOTE: s is zero out""",
     """        acquire_greater_equal(q_buffer, lq_internal_con_lock + 48, 1);
        __builtin_aie2p_sched_barrier();

        // NOTE: s is zero out"""),
    # the second q scaling (the first is in core_attention_flow)
    ("""        mul_scalar<LQ_internal, DH>(
            q_buffer,
            attention_scale);
        event1();""",
     """        d1o_q_scale<LQ_internal, DH>(q_buffer, attention_scale_fp32);
        alignas(64) static uint8_t d1o_qb[LQ_internal * DH * 9 / 8];
        d1o_q_to_bfp<LQ_internal, DH>(q_buffer, d1o_qb);
        alignas(64) static float d1o_lsum[LQ_internal * 8];
        if constexpr (LK == LK_V_internal)
            for (int l = 0; l < LQ_internal * 8; l += 16) aie::store_v(d1o_lsum + l, aie::zeros<float, 16>());
        event1();"""),
    ("""            matmul_q_k_transpose_mmul_modify_buffer<bfloat16, bfloat16,
                                                    LQ_internal, DH, LK, r, s, t, LK_V_internal>(
                q_buffer,
                k_v_buffer_ping,
                k_v_buffer_pong,
                S_pij_buffer,
                k_ping_pong_flag_ptr,
                lk_lv_internal_prod_lock,
                lk_lv_internal_con_lock);
            event1();

            if(S_seq_mod_LK > 0""",
     """            d1o_qk_bfp<LQ_internal, DH, LK, LK_V_internal>(d1o_qb, k_v_buffer_ping, k_v_buffer_pong, S_pij_buffer,
                k_ping_pong_flag_ptr, lk_lv_internal_prod_lock, lk_lv_internal_con_lock);
            event1();

            if(S_seq_mod_LK > 0"""),
    # one K chunk per block: S in pair order (d1o_bfpkv.h), so its own mask
    ("""                //last block with padding
                apply_padding_mask<LQ_internal, LK, r, t>(
                    S_pij_buffer,
                    S_seq_mod_LK);
            }""",
     """                //last block with padding
                if constexpr (LK == LK_V_internal) d1o_mask<LQ_internal, LK>(S_pij_buffer, S_seq_mod_LK);
                else apply_padding_mask<LQ_internal, LK, r, t>(S_pij_buffer, S_seq_mod_LK);
            }"""),
    ("""            matmul_pij_vmmul_generic<bfloat16, float, LQ_internal, LK, DH, r, s, t, LK_V_internal/t>(
                S_pij_buffer,
                k_v_buffer_ping,
                k_v_buffer_pong,
                O_buffer,
                k_ping_pong_flag_ptr,
                lk_lv_internal_prod_lock,
                lk_lv_internal_con_lock);
    \n            event1();

            // now, update for next iteration""",
     """            d1o_pv_bfp<LQ_internal, DH, LK, LK_V_internal>(S_pij_buffer, k_v_buffer_ping, k_v_buffer_pong, O_buffer,
                k_ping_pong_flag_ptr, lk_lv_internal_prod_lock, lk_lv_internal_con_lock);
            event1();

            // now, update for next iteration"""),
    ("""            calculate_exp_difference<LQ_internal>(
                m_i,
                m_i_new,
                exp_old_vec);
            event1();

            // update l_i""",
     """            d1o_exp_diff<LQ_internal>(m_i, m_i_new, exp_old_vec);
            event1();

            // update l_i"""),
    ("""            if constexpr(LOW_PRECISION) {
                calculate_Pij_unnormalize_and_sum_pij_low_precision<LQ_internal, LK, r, t>(
                    S_pij_buffer,
                    m_i_new,
                    l_i);
            } else {
                calculate_Pij_unnormalize_and_sum_pij<LQ_internal, LK, r, t>(
                    S_pij_buffer,
                    m_i_new,
                    l_i);
            }
            event1();

            static_assert(s == t);""",
     """            d1o_pij<LQ_internal, LK, r, t>(S_pij_buffer, S_pij_buffer, m_i_new, l_i);
            event1();

            static_assert(s == t);"""),
    # one K chunk per block (the d1-omni-600M tiling): the fused step of d1o_bfpkv.h, l from its lane sums at the end
    ("""            find_m_new_using_gt_and_reduce_max<LQ_internal, LK, r, t>(
                S_pij_buffer,
                m_i,
                m_i_new);
            event1();
            event0();
            d1o_exp_diff""",
     """            if constexpr (LK == LK_V_internal) {
            d1o_block<LQ_internal, DH, LK>(S_pij_buffer, k_v_buffer_ping, k_v_buffer_pong, O_buffer, d1o_lsum, j == 0,
                k_ping_pong_flag_ptr, lk_lv_internal_prod_lock, lk_lv_internal_con_lock);
            event1();
            } else {
            find_m_new_using_gt_and_reduce_max<LQ_internal, LK, r, t>(
                S_pij_buffer,
                m_i,
                m_i_new);
            event1();
            event0();
            d1o_exp_diff"""),
    ("""                m_i_new);

        }
        _lock_release(lq_internal_prod_lock, 1); // release early for next iteration
        event1();
""",
     """                m_i_new);
            }

        }
        _lock_release(lq_internal_prod_lock, 1); // release early for next iteration
        event1();
        if constexpr (LK == LK_V_internal) d1o_l_from_lsum<LQ_internal>(d1o_lsum, l_i);
"""),
]
# the design: K/V lengths in bfp16 bytes (as bf16 elements: 9 B per 8 values is 9/16 of their bf16 bytes), no reorder
IRON_EDITS = {
    "attention_bf16_aie.py": [
        ("        CT_lk_lv_internal_len = lk_lv_internal*DH\n", "        CT_lk_lv_internal_len = lk_lv_internal*DH*9//16\n"),
        ("        MT_k_len = LK_per_CT*DH\n", "        MT_k_len = LK_per_CT*DH*9//16\n"),
        # the 64-row flow's frames reach 3.9 KB; the cores' RTP follows the stack (d1o_attn.cpp CT_RTP_ADDR)
        ("        stack_size = 4096\n", "        stack_size = 6144\n"),
    ],
    "attention_MT.py": [
        ("""    shm_to_mt_k_v_reorder = [
        ((LK*2)//s  ,s*DH),  # times two because of k, v buffer
        (s,t),
        (DH//t, s*t),
        (t,1)
    ]
""", "    shm_to_mt_k_v_reorder = None   # bfp16 K/V chunks, already in order\n"),
    ],
}


def apply(path, edits):
    text = path.read_text()
    for old, new in edits:
        n = text.count(old)
        if n != 1:
            sys.exit(f"attn_prep.py: {path}: expected 1 match, found {n}:\n{old}")
        text = text.replace(old, new)
    path.write_text(text)


apply(core, EDITS)
for name, edits in IRON_EDITS.items():
    apply(iron / name, edits)
# the flat group loops of d1o_bfpkv.h pipeline only if the post-RA pipeliner may go above its default II cap
# The upstream mlir-aie port appends ${NO_ADF_FLAGS} ${PEANO_SECTION_FLAGS} to this line
# (07-porting-guide.md step 3), so the anchor has to carry them or it matches nothing.
apply(root / "makefiles/common.mk", [
    ("--target=aie2p-none-unknown-elf ${WARNING_FLAGS} -DNDEBUG -I ${AIEOPT_DIR}/include  -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 ${NO_ADF_FLAGS} ${PEANO_SECTION_FLAGS}\n",
     "--target=aie2p-none-unknown-elf ${WARNING_FLAGS} -DNDEBUG -I ${AIEOPT_DIR}/include  -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 ${NO_ADF_FLAGS} ${PEANO_SECTION_FLAGS}"
     " -mllvm -aie-postpipeliner-maxii=140\n"),
])

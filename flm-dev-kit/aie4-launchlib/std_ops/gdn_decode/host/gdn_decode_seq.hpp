//===- gdn_decode_seq.hpp - the runtime sequence of gdn_decode -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The middle of a linear-attention layer for one decode token on all 12 cores
// (iron/gdn_decode_design.py). The numbers come from gdn_decode_params.hpp.
//   qkvz       [Z_OFFSET + V_HEADS DV] bf16: the row of the qkv projection (q | k | v),
//              then z at Z_OFFSET (the engine arena layout: one shim BD reads v and z)
//   conv_w     [TAPS][ROW_LEN] bf16 (w[TAPS - 1] takes the newest row)
//   conv_state [STATE_ROWS][ROW_LEN] bf16, changed in place (the last
//              STATE_ROWS rows of [state; qkv row])
//   x          [D] bf16: the input norm of the layer (alpha / beta projection)
//   ab_w       [V_HEADS][ABW_WORDS] words, pack_ab_w(): alpha | beta bf16 [D], A, dt_bias
//              (the gdn_decode record: gdn_prefill reads the same buffer)
//   S          [V_HEADS][HEAD_SLABS][DK k][LANES v] fp32, read and written in place
//   ssm_norm   [DV] bf16
//   y          [V_HEADS DV] bf16 = rmsnorm(o) ssm_norm silu(z), o the output of
//              the gated delta rule
// All offsets and sizes below count elements of the Dtype of the transfer.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "gdn_decode_params.hpp"

#include <cstring>

namespace gdn_decode
{

	using npu_utils::dma_dir;

	/// bf16 of q (or k) in a qkv row.
	constexpr uint32_t QK_LEN = QK_HEADS * DK;
	/// bf16 of a qkv row: q | k | v.
	constexpr uint32_t ROW_LEN = 2 * QK_LEN + V_HEADS * DV;
	static_assert(Z_OFFSET >= ROW_LEN, "z comes after the qkv row");
	/// fp32 of the state of a head.
	constexpr uint32_t HEAD_LEN = DK * DV;
	/// fp32 of one d0 run of S: a shim d0 size has 12 bits (a slab is 2 runs).
	constexpr uint32_t S_RUN_LEN = 2048;
	constexpr uint32_t S_RUNS = HEAD_LEN / S_RUN_LEN;
	static_assert(HEAD_LEN % S_RUN_LEN == 0);

	/// ab_w for one layer, from q4nx's ssm_alpha_proj / ssm_beta_proj (bf16
	/// [D k][V_HEADS h]), A and dt_bias ([V_HEADS] f32). gdn_prefill reads the same records.
	inline void pack_ab_w(uint32_t *dst, const uint16_t *alpha, const uint16_t *beta, const float *A,
						  const float *dt_bias)
	{
		std::memset(dst, 0, (size_t)V_HEADS * ABW_WORDS * 4);
		for (int h = 0; h < V_HEADS; h++)
		{
			uint32_t *rec = dst + (size_t)h * ABW_WORDS;
			uint16_t *w = (uint16_t *)rec;
			for (int k = 0; k < D; k++)
			{
				w[k] = alpha[(size_t)k * V_HEADS + h];
				w[D + k] = beta[(size_t)k * V_HEADS + h];
			}
			std::memcpy(rec + ABW_A, A + h, 4);
			std::memcpy(rec + ABW_DT, dt_bias + h, 4);
		}
	}

	/// The middle of the layer for one decode token:
	/// conv1d + SiLU, the conv state shift, decay / beta, the gated delta rule,
	/// the gated norm.
	inline void sequence_fused(npu_utils::npu_sequence &seq, Bind qkvz, Bind conv_w, Bind conv_state, Bind x,
							   Bind ab_w, Bind S, Bind ssm_norm, Bind y)
	{
		constexpr Dtype bf16 = Dtype::bf16, f32 = Dtype::f32, word = Dtype::word;
		constexpr uint32_t HS = HEAD_STRIDE, QK_STEP = HEAD_STRIDE / QK_REP * DK, Q = CORES / QK_REP;
		// Each action goes to the uC of its column (uC 2c): the tokens of shim c go to the controller
		// of column c (iron/gdn_decode_design.py).
		seq.uc(cert::UcSplit::per_column);
		// One BD a part for all rounds of the column (nh rounds, round i is the heads HS i + hc ..).
		// Shim BD ids (SHIM_BD_*; spec 7.4.4, p.336: MM2S 0, 1 and S2MM 0 use BDs 0..15, MM2S 2, 3 and
		// S2MM 1 use BDs 16..31):
		//   MM2S 0   0 q|k raw, 1 q|k state, 2 q|k w, 3 ab of core 0, 4 S of core 0
		//   MM2S 1   5 v raw | z, 6 v state, 7 v w, 8 ab of core 1, 9 S of core 1
		//   MM2S 2   16 ab of core 2, 17 S of core 2
		//   MM2S 3   18 x, 19 ssm_norm, 20 A | dt_bias, 21 ab of core 3, 22 S of core 3
		//   S2MM 0   10 S', 11 y, 12 q|k state, 13 v state (pair 0); 14 q|k state of core 1 (QK_REP 1)
		//   S2MM 1   23 S', 24 y, 25 q|k state, 26 v state (pair 1); 27 q|k state of core 3 (QK_REP 1)
		for (int c = 0; c < COLS; ++c)
		{
			const uint32_t nh = COL_NH[c], hc = COL_H0[c], qk = hc / QK_REP * DK, v = 2 * QK_LEN + hc * DV;
			const int *b = SHIM_BD_IN;
			const npu_utils::shim_channel m[4] = {
				{c, dma_dir::mm2s, 0}, {c, dma_dir::mm2s, 1}, {c, dma_dir::mm2s, 2}, {c, dma_dir::mm2s, SHIM_MM2S_X}};
			// ab of core r, words [round][AB_WORDS] (alpha | beta, no A, dt_bias), then its S, fp32
			// [round][HEAD_LEN] (S_RUNS runs a head): BDs bd and bd + 1
			auto ab_S = [&](int r, uint32_t bd)
			{
				shim_copy(seq, m[r], bd, word, ab_w, (hc + r) * ABW_WORDS, {1, 1, nh, AB_WORDS}, {0, 0, HS * ABW_WORDS, 1});
				shim_copy(seq, m[r], bd + 1, f32, S, (hc + r) * HEAD_LEN, {1, nh, S_RUNS, S_RUN_LEN},
						  {0, HS * HEAD_LEN, S_RUN_LEN, 1});
			};
			// MM2S 0: bf16 q|k rows of the column: [round][q | k][Q DK] of qkvz, then of conv_state
			// [round][STATE_ROWS][q | k][Q DK] and conv_w [round][TAPS][q | k][Q DK]; then ab, S of core 0
			shim_copy(seq, m[0], b[0], bf16, qkvz, qk, {1, nh, 2, Q * DK}, {0, QK_STEP, QK_LEN, 1});
			shim_copy(seq, m[0], b[0] + 1, bf16, conv_state, qk, {nh, STATE_ROWS, 2, Q * DK},
					  {QK_STEP, ROW_LEN, QK_LEN, 1});
			shim_copy(seq, m[0], b[0] + 2, bf16, conv_w, qk, {nh, TAPS, 2, Q * DK}, {QK_STEP, ROW_LEN, QK_LEN, 1});
			ab_S(0, b[0] + 3);
			// MM2S 1: bf16 v rows of the column: [v raw | z][round][CORES DV], then conv_state
			// [round][STATE_ROWS][CORES DV] and conv_w [round][TAPS][CORES DV]; then ab, S of core 1
			shim_copy(seq, m[1], b[1], bf16, qkvz, v, {1, 2, nh, CORES * DV}, {0, Z_OFFSET - 2 * QK_LEN, HS * DV, 1});
			shim_copy(seq, m[1], b[1] + 1, bf16, conv_state, v, {1, nh, STATE_ROWS, CORES * DV},
					  {0, HS * DV, ROW_LEN, 1});
			shim_copy(seq, m[1], b[1] + 2, bf16, conv_w, v, {1, nh, TAPS, CORES * DV}, {0, HS * DV, ROW_LEN, 1});
			ab_S(1, b[1] + 3);
			// MM2S 2: ab and S of core 2
			ab_S(2, b[2]);
			// MM2S 3: stage 0: x bf16 [D]; ssm_norm bf16 [DV]; A [V_HEADS] then dt_bias [V_HEADS]: fp32
			// words ABW_A, ABW_DT of each ab_w record; then ab and S of core 3
			shim_linear(seq, m[3], b[3], bf16, x, 0, D);
			shim_linear(seq, m[3], b[3] + 1, bf16, ssm_norm, 0, DV);
			shim_copy(seq, m[3], b[3] + 2, f32, ab_w, ABW_A, {1, 2, V_HEADS, 1}, {0, ABW_DT - ABW_A, ABW_WORDS, 1});
			ab_S(3, b[3] + 3);
			// Pair p (cores 2p, 2p + 1) has the heads h, h + 1 of each round and the q|k heads h / QK_REP,
			// (h + 1) / QK_REP. Its shim S2MM channel gets: S' of the 2 heads of each round (128 KB in a row),
			// y, the q|k state of the even core (at QK_REP 1 then of the odd core), the v state of its 2
			// cores (one BD a part, for all rounds), in the order the mem tile sends. Token on the last.
			for (int p = 0; p < 2; ++p)
			{
				const npu_utils::shim_channel ch{c, dma_dir::s2mm, SHIM_S2MM_OUT[p]};
				const uint32_t bd = SHIM_BD_OUT[p], h = hc + 2 * p;
				shim_copy(seq, ch, bd, f32, S, h * HEAD_LEN, {1, nh, 2 * S_RUNS, S_RUN_LEN},
						  {0, HS * HEAD_LEN, S_RUN_LEN, 1});
				shim_copy(seq, ch, bd + 1, bf16, y, h * DV, {1, 1, nh, 2 * DV}, {0, 0, HS * DV, 1});
				shim_copy(seq, ch, bd + 2, bf16, conv_state, h / QK_REP * DK, {nh, STATE_ROWS, 2, DK},
						  {QK_STEP, ROW_LEN, QK_LEN, 1});
				if constexpr (QK_REP == 1)
					shim_copy(seq, ch, SHIM_BD_QK1[p], bf16, conv_state, (h + 1) * DK, {nh, STATE_ROWS, 2, DK},
							  {QK_STEP, ROW_LEN, QK_LEN, 1});
				shim_copy(seq, ch, bd + 3, bf16, conv_state, 2 * QK_LEN + h * DV, {nh, 2, STATE_ROWS, DV},
						  {HS * DV, DV, ROW_LEN, 1}, true);
			}
		}
		// Wait for the outputs: the cores have used all inputs then, and the BD ids are free.
		for (int c = 0; c < COLS; ++c)
			for (int p = 0; p < 2; ++p)
				seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT[p]});
		seq.uc(cert::UcSplit::uc_0);
	}

	/// sequence_fused as an app's op (program gdn_decode/gdn_decode).
	struct metadata : npu_utils::npu_metadata
	{
		metadata(Bind qkvz, Bind conv_w, Bind conv_state, Bind x, Bind ab_w, Bind S, Bind ssm_norm, Bind y)
			: npu_metadata("gdn_decode/gdn_decode", seq_gen), qkvz(qkvz), conv_w(conv_w),
			  conv_state(conv_state), x(x), ab_w(ab_w), S(S), ssm_norm(ssm_norm), y(y) {}
		Bind qkvz, conv_w, conv_state, x, ab_w, S, ssm_norm, y;
		static void seq_gen(npu_utils::npu_sequence &seq, void *meta)
		{
			const metadata &op = npu_utils::metadata_cast<metadata>(meta);
			sequence_fused(seq, op.qkvz, op.conv_w, op.conv_state, op.x, op.ab_w, op.S, op.ssm_norm, op.y);
		}
	};

} // namespace gdn_decode

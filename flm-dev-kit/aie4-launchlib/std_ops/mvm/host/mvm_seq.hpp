//===- mvm_seq.hpp - the runtime sequence of mvm ----------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y[M] = W[M x K] x[K] on all the cores (mvm/iron/mvm_design.py): M /
// PANEL_ROWS panels in rounds of ROWS. Round g goes to column g % COLS. W is [panel][K / CHUNK_K chunk][CHUNK_WORDS int32]; x and y
// are bf16.
// sequence_norm: the cores make x = rmsnorm(h + add) gamma (rms_add, L = 1, bit
// for bit), and write [x | h + add] as rms_add writes it. With glu (program
// mvm_glu), a panel of W is [32 gate | 32 up] rows and y gets M / 2 values
// h = act(gate) up.
// act (ACT_NONE, ACT_GELU, ACT_SILU: 0, 1, 2 as in mm, common/act_codes.py) is one value for the whole call (all segments): y = act(y), or
// with glu h = act(gate) up. It goes in the RTP word.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "mvm_glu_params.hpp"
#include "mvm_params.hpp"

#include <format>
#include <string>
#include <vector>

namespace mvm
{

        // mvm and mvm_glu write the same codes (both designs take them from common/act_codes.py)
        static_assert(ACT_NONE == mvm_glu::ACT_NONE && ACT_GELU == mvm_glu::ACT_GELU && ACT_SILU == mvm_glu::ACT_SILU);

        using npu_utils::dma_dir;

        inline constexpr int ROUND_ROWS = PANEL_ROWS * ROWS; // rows of y in a round

	/// One matrix of a call: y[M] = W[M x K] x.
	struct Segment
	{
		Bind w, y;
		int M;
	};

	inline void check(int M, int K)
	{
		if (M <= 0 || M % ROUND_ROWS || K <= 0 || K % CHUNK_K || K > X_K)
			throw std::invalid_argument(std::format("mvm: M {} must be a multiple of {}, K {} a multiple of {} and at most {}",
													M, ROUND_ROWS, K, CHUNK_K, X_K));
	}

	/// The other inputs and the output of norm mode: h' = h + add,
	/// x = rmsnorm(h') gamma; xh = [x | h'].
	/// add: the output of the previous block. gamma: the RMSNorm weight (not W).
	struct Norm
	{
		Bind add, gamma, xh;
	};

	/// All segments against the same x, in one call. The rounds of the segments
	/// are one list; round g goes to column g % COLS. Column c runs on uC 2c.
	/// With `norm`, x is h and the cores make x (K = D). `glu`: the program is
	/// mvm_glu, and the y of a segment has M / 2 values. `act`: ACT_NONE, ACT_GELU or ACT_SILU.
	inline void sequence(npu_utils::npu_sequence &seq, int K, Bind x, const std::vector<Segment> &segs,
						 const Norm *norm = nullptr, bool glu = false, int act = ACT_NONE)
	{
		if (norm && K != D)
			throw std::invalid_argument(std::format("mvm: norm mode takes K = {}", D));
		if (act != ACT_NONE && act != ACT_GELU && act != ACT_SILU)
			throw std::invalid_argument(std::format("mvm: act {} must be {} (none), {} (gelu) or {} (silu)", act, ACT_NONE,
													ACT_GELU, ACT_SILU));
		int total_rounds = 0;
		for (const Segment &s : segs)
		{
			check(s.M, K);
			total_rounds += s.M / ROUND_ROWS;
		}
		const uint32_t chunks = K / CHUNK_K;
		const uint32_t w_len = chunks * CHUNK_WORDS;                 // int32 words of one panel of W
		const uint32_t y_len = ROWS * (glu ? mvm_glu::Y_LEN : Y_LEN); // bf16 values of y in one round
		const int array_rounds = (total_rounds + COLS - 1) / COLS;  // rounds of the whole array
		// Round g goes to column g % COLS: column c gets col_rounds(c) rounds. A column with
		// no round gets no RTP write and no x BD: its cores stay at the x lock (column 0 always works).
		auto col_rounds = [&](int c) { return (total_rounds - c + COLS - 1) / COLS; };

		// All actions run on uC 0: the tokens of all shims go to the controller of column 0 (mvm_design.py).

		// The x slot (X_LEN = max(3 D, X_K) bf16) goes to all cores of a column as one packet
		// stream (PKT_X), and must be filled whole. Norm: h, add, gamma, then X_LEN - 3 D values of
		// padding when X_K > 3 D. Plain: x `reps` times, then pad_len values (the core reads only the first K).
		const uint32_t reps = X_LEN / K, pad_len = X_LEN % K;
		for (int c = 0; c < COLS; c++)
		{
			if (col_rounds(c) == 0)
				continue;
			// One packed RTP word a core, before x: a core reads it when x is there (no RTP lock).
			// Core 0_0 sends [x | h'] at the end of its launch (norm mode only).
			const uint32_t word = chunks | col_rounds(c) << RTP_PANELS_OFFSET | (uint32_t)act << RTP_ACT_OFFSET |
								  (norm ? 1u : 0u) << RTP_NORM_OFFSET;
			for (int r = 0; r < ROWS; r++)
				seq.npu_rtp_write(std::format("{}_{}_{}", RTP_BUF_NAME, c, r), RTP_IDX_PARAMS,
								  word | (norm && c == 0 && r == 0 ? 1u : 0u) << RTP_XH_OFFSET);
			const npu_utils::shim_channel ch{c, dma_dir::mm2s, SHIM_X};
			if (norm)
			{
				shim_linear(seq, ch, SHIM_BD_X, Dtype::bf16, x, 0, K, false, PKT_X);
				shim_linear(seq, ch, SHIM_BD_X + 1, Dtype::bf16, norm->add, 0, K, false, PKT_X);
				shim_linear(seq, ch, SHIM_BD_X + 2, Dtype::bf16, norm->gamma, 0, K, false, PKT_X);
				if (X_LEN > 3 * (uint32_t)K) // the rest of the slot (not read): h again
					shim_linear(seq, ch, SHIM_BD_X + 3, Dtype::bf16, x, 0, X_LEN - 3 * K, false, PKT_X);
			}
			else
			{
				shim_copy(seq, ch, SHIM_BD_X, Dtype::bf16, x, 0, {1, 1, reps, (uint32_t)K}, {0, 0, 0, 1}, false, PKT_X);
				if (pad_len)
					shim_linear(seq, ch, SHIM_BD_X + 1, Dtype::bf16, x, 0, pad_len, false, PKT_X);
			}
		}
		if (norm)
			shim_linear(seq, {0, dma_dir::s2mm, SHIM_XH}, SHIM_BD_XH, Dtype::bf16, norm->xh, 0, XH_LEN, true);

		// The y BDs in flight on each column (at most SHIM_BD_DEPTH), and the next
		// ping-pong BD slot of each channel. Only y has a token: the y of round g - SHIM_BD_DEPTH
		// is done before round g is pushed, so the W BD slots of that round are free.
		std::vector<int> y_col_queue(COLS);
		std::vector<int> y_bd_ping_pong(COLS);
		std::vector<int> w_bd_ping_pong(COLS * ROWS);

		size_t segment_index = 0;
		int segment_round = 0; // rounds of segs[segment_index] handed out so far
		for (int array_round = 0; array_round < array_rounds; array_round++)
		{
			for (int c = 0; c < COLS; c++)
			{
				if (segment_index < segs.size() && segment_round * ROUND_ROWS == segs[segment_index].M)
				{
					segment_index++;
					segment_round = 0;
				}
				if (segment_index == segs.size())
					continue;
				const Segment &seg = segs[segment_index];

				// A full queue: wait for the oldest y BD.
				const npu_utils::shim_channel y_ch{c, dma_dir::s2mm, SHIM_Y};
				if (y_col_queue[c] == SHIM_BD_DEPTH)
				{
					seq.npu_dma_wait(y_ch);
					y_col_queue[c]--;
				}
				// W first: the cores wait for it. The y BD of the round comes after (y is ready much later).
				for (int r = 0; r < ROWS; r++)
				{
					const int q = c * ROWS + r;
					const npu_utils::shim_channel w_ch{c, dma_dir::mm2s, r};
					// One panel to the mem tile, which sends it on to core r. No token. Row SHIM_X: one packet
					// PKT_W[r] (W follows x on that channel). Each other row is a circuit (mvm_design.py).
					shim_copy(seq, w_ch, SHIM_BD_W[r] + w_bd_ping_pong[q], Dtype::i32, seg.w,
							  (segment_round * ROWS + r) * w_len, {1, 1, 1, w_len}, {0, 0, 0, 1}, false,
							  r == SHIM_X ? PKT_W[r] : -1);
					w_bd_ping_pong[q] = (w_bd_ping_pong[q] + 1) % SHIM_BD_DEPTH;
				}
				// Receive this round of y (ROWS panels of y values).
				shim_copy(seq, y_ch, SHIM_BD_Y + y_bd_ping_pong[c], Dtype::bf16, seg.y, segment_round * y_len,
						  {1, 1, 1, y_len}, {0, 0, 0, 1}, true);
				y_col_queue[c]++;
				y_bd_ping_pong[c] = (y_bd_ping_pong[c] + 1) % SHIM_BD_DEPTH;
				segment_round++;
			}
		}

		// Take the tokens of the BDs still in flight.
		for (int c = 0; c < COLS; c++)
			for (; y_col_queue[c] > 0; y_col_queue[c]--)
				seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
		if (norm)
			seq.npu_dma_wait({0, dma_dir::s2mm, SHIM_XH});
	}

	/// h' = h + add, x = rmsnorm(h') gamma; xh_out = [x | h'] (rms_add, L = 1);
	/// then the segments against x. K = D. glu: program mvm_glu. act: see sequence().
	inline void sequence_norm(npu_utils::npu_sequence &seq, int K, Bind h, Bind add, Bind gamma, Bind xh_out,
							  const std::vector<Segment> &segs, bool glu = false, int act = ACT_NONE)
	{
		const Norm norm{add, gamma, xh_out};
		sequence(seq, K, h, segs, &norm, glu, act);
	}

	/// sequence (all segments against x) as an op of an app (program mvm/mvm).
	struct metadata : npu_utils::npu_metadata
	{
		metadata(int K, Bind x, std::vector<Segment> segs, int act = ACT_NONE)
			: npu_metadata("mvm/mvm", seq_gen), K(K), x(x), segs(std::move(segs)), act(act) {}
		int K;
		Bind x;
		std::vector<Segment> segs;
		int act;
		static void seq_gen(npu_utils::npu_sequence &seq, void *meta)
		{
			const metadata &op = npu_utils::metadata_cast<metadata>(meta);
			sequence(seq, op.K, op.x, op.segs, nullptr, false, op.act);
		}
	};

	/// sequence_norm as an op of an app (program mvm/mvm; glu: mvm/mvm_glu).
	struct norm_metadata : npu_utils::npu_metadata
	{
		norm_metadata(int K, Bind h, Bind add, Bind gamma, Bind xh_out, std::vector<Segment> segs, bool glu = false,
					  int act = ACT_NONE)
			: npu_metadata(glu ? "mvm/mvm_glu" : "mvm/mvm", seq_gen), K(K), h(h), add(add), gamma(gamma), xh_out(xh_out),
			  segs(std::move(segs)), glu(glu), act(act) {}
		int K;
		Bind h, add, gamma, xh_out;
		std::vector<Segment> segs;
		bool glu;
		int act;
		static void seq_gen(npu_utils::npu_sequence &seq, void *meta)
		{
			const norm_metadata &op = npu_utils::metadata_cast<norm_metadata>(meta);
			sequence_norm(seq, op.K, op.h, op.add, op.gamma, op.xh_out, op.segs, op.glu, op.act);
		}
	};

} // namespace mvm

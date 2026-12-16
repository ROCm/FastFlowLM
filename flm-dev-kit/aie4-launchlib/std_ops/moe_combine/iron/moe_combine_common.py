#
# moe_combine/iron/moe_combine_common.py -- shared parameterized IRON design for moe_combine (bf16 & mxint8, modes 0..3).
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
import argparse, os, sys
import numpy as np
from aie.dialects.aie import AIEDevice, DMAChannelDir, WireBundle, buffer, core, device, external_func, lock, mem, memtile_dma, packetflow, tile
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

CONFIG = {
    "D": (int, "Hidden size: elements in a row of y, sy, acc, and out."),
    "TOPK": (int, "Experts of a token (maximum steered rows of a token in a round)."),
}

FIRST_ROW = 2
CT_S2MM_Y, CT_S2MM_C, CT_MM2S = 0, 1, 0
MT_S2MM_START, MT_S2MM_TAB, MT_S2MM_Y = 0, 1, 4
MT_S2MM_OUT = (2, 3, 6, 7)
MT_MM2S_C, MT_MM2S_Y, MT_MM2S_OUT = 0, 4, 8
(LOCK_Y_PROD, LOCK_Y_CONS, LOCK_TAB_PROD, LOCK_TAB_CONS, LOCK_S_PROD, LOCK_S_CONS,
 LOCK_OUT_FREE, LOCK_OUT_READY, LOCK_SEND, LOCK_A, LOCK_CTRL_FREE, LOCK_RTP) = range(12)

def make_numbers(config, prog_name: str, source: str, is_mx, mode_bits: int):
    fmt = "mx33" if is_mx is True else ("bf16" if is_mx is False else str(is_mx))
    is_mx_flag = (fmt == "mx33")
    is_q8_flag = (fmt == "q8_1")
    n = Numbers(prog_name, source)
    n.load_config(config, CONFIG)
    assert n.TOPK == 8, "a set of shim BDs is 8 (two sets fill the 16 BDs of a bank)"
    if is_q8_flag:
        if n.D % 1024:
            sys.exit(f"{prog_name}: D = {n.D} is not a multiple of 1024 (QD must be a multiple of 256 for Q8_1)")
    elif n.D % 512:
        sys.exit(f"{prog_name}: D = {n.D} is not a multiple of 512")
    n.add("IS_MX", 1 if is_mx_flag else 0, "1 for MX33 y/sy, 0 otherwise.")
    n.add("IS_Q8", 1 if is_q8_flag else 0, "1 for Q8_1 y/sy, 0 otherwise.")
    n.add("COMBINE_MODE", mode_bits, "Compile-time mode bits (MODE_SHARED | MODE_BF16) in 0..3.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores of a column: core k sums elements [k QD, (k + 1) QD) of every row.")
    n.add("QD", n.D // n.CORES, "Elements of a core slice.")
    n.add("ROW_WORDS", n.D // 2, "32-bit words in a bf16 row.")
    y_row_bytes = (n.D // 32 * 33) if is_mx_flag else ((n.D // 256 * 288) if is_q8_flag else (n.D * 2))
    n.add("Y_ROW_BYTES", y_row_bytes, "Bytes in a y (and shared sy) row.")
    n.add("Y_ROW_WORDS", y_row_bytes // 4, "32-bit words in a y (and shared sy) row.")
    n.add("Y_PART_BYTES", y_row_bytes // n.CORES, "Bytes of a core 1/4 slice of a y row.")
    n.add("Y_PART_WORDS", (y_row_bytes // 4) // n.CORES, "32-bit words of a core 1/4 slice of a y row.")
    n.add("START_WORDS", n.D, "32-bit words in an fp32 acc row.")
    n.add("OUT_WORDS", n.D, "Maximum 32-bit words in an out row (scratch allocation unit).")
    n.add("Q_WORDS", n.D // n.CORES, "32-bit words of a core fp32 slice.")
    s_row_words = n.Y_ROW_WORDS if (mode_bits & 1) else n.D
    o_row_words = n.ROW_WORDS if (mode_bits & 2) else n.D
    n.add("S_ROW_WORDS", s_row_words, "Exact 32-bit words per start row in this mode.")
    n.add("S_PART_WORDS", s_row_words // n.CORES, "Exact 32-bit words per core start slice in this mode.")
    n.add("O_ROW_WORDS", o_row_words, "Exact 32-bit words per out row in this mode.")
    n.add("O_PART_WORDS", o_row_words // n.CORES, "Exact 32-bit words per core out slice in this mode.")
    if is_mx_flag:
        n.add("ID_BYTES", 32 * 132, "Bytes of the 64x64 MXINT8 identity matrix.")
    n.add("RING", 16, "Steered y rows in the MemTile and Core ring.")
    n.add("PP_IDX_Y", 0, "Persistent ping-pong word: y ring cursor.")
    n.add("PP_IDX_TS", 1, "Persistent ping-pong word: tab/start slot.")
    n.add("PP_IDX_OUT", 2, "Persistent ping-pong word: out ring slot.")
    n.add("PP_LEN", 4, "int32 words in per-core persistent ping-pong state.")
    n.add("TAB_WORDS", 32, "int32 words of a token table row.")
    n.add("TAB_IDX_ROW", 0, "Index in a table row: pool rows of the token n rows.")
    n.add("TAB_IDX_W", 8, "Index: their weights (fp32).")
    n.add("TAB_IDX_SW", 16, "Index: shared expert weight (fp32 of bf16; MODE_SHARED).")
    n.add("TAB_IDX_N", 17, "Index: n, the token rows in this round (0 .. TOPK).")
    n.add("MODE_SHARED", 1, "Mode bit: start = bf16(sw * sy) (else fp32 acc).")
    n.add("MODE_BF16", 2, "Mode bit: out = bf16 moe_out (else fp32 acc).")
    n.add("MODE_SW_DEV", 4, "Mode bit (sequence only, with MODE_SHARED): sw[t] from device buffer.")
    n.add("Y_BD0", 16, "First steered shim BD (bank 16..31).")
    n.add("CTRL_ID", 16, "Packet id of core-0 control packets to shim TileControl.")
    n.add("DATA_ID", 17, "Packet id of core-0 out slices to MemTile S2MM.")
    n.add("BD_PACKET_WORDS", 7, "Words in a BD control packet: header + BD words 0..5.")
    n.add("CTRL_PUSH_WORDS", 2, "Words in a queue push control packet: header + queue word.")
    n.add("RTP_IDX_TOKENS", 0, "Tokens assigned to this column.")
    n.add("RTP_IDX_BASE_LO", 1, "Patched DDR address of BD Y_BD0 (y row 0), low word.")
    n.add("RTP_IDX_BASE_HI", 2, "Patched DDR address of BD Y_BD0 (y row 0), high word.")
    n.add("RTP_IDX_BD_REG", 3, "Shim-local byte offset of word 0 of BD Y_BD0.")
    n.add("RTP_IDX_BD_STRIDE", 4, "Bytes between consecutive shim BDs.")
    n.add("RTP_IDX_QUEUE_REG", 5, "Shim-local byte offset of SHIM_MM2S_Y queue register.")
    n.add("RTP_IDX_BD_WORDS", 6, "Words 2..5 of BD Y_BD0 (4 int32).")
    n.add("RTP_LEN", 10, "int32 words in per-core RTP buffer.")
    n.add("RTP_BUF_NAME", "mc_rtp", "RTP buffer symbol prefix: mc_rtp_<c>_<k>.")
    n.add("RTP_LOCK_NAME", "mc_rtp_lock", "RTP lock symbol prefix: mc_rtp_lock_<c>_<k>.")
    n.add("SHIM_MM2S_START", 0, "Shim MM2S channel for start rows.")
    n.add("SHIM_MM2S_TAB", 1, "Shim MM2S channel for table rows.")
    n.add("SHIM_MM2S_Y", 2, "Shim MM2S channel for steered y rows.")
    n.add("SHIM_S2MM_OUT", 0, "Shim S2MM channel for output rows.")
    n.add("SHIM_MM2S_SW", 3, "MODE_SW_DEV: shim MM2S channel reading sw words.")
    n.add("SHIM_S2MM_SW", 1, "MODE_SW_DEV: shim S2MM channel writing sw into table.")
    return n

def design(n, prog_name: str):
    is_mx = bool(n.IS_MX)
    ring_ty = vector(n.RING * n.Y_PART_WORDS, np.int32)
    tab_ty = vector(n.TAB_WORDS, np.int32)
    sp_ty = vector(n.S_PART_WORDS, np.int32)
    oring_ty = vector(2 * n.O_PART_WORDS, np.int32)
    cw_ty = vector(n.BD_PACKET_WORDS, np.int32)
    cp_ty = vector(n.CTRL_PUSH_WORDS, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    id_ty = vector(n.ID_BYTES // 4, np.int32) if is_mx else None
    mt_s_ty = vector(n.S_ROW_WORDS, np.int32)
    mt_y_ty = vector(n.Y_ROW_WORDS, np.int32)
    mt_o_ty = vector(n.O_ROW_WORDS, np.int32)

    def core_tile(ct, c, k, init_fn, run_fn):
        tag = f"{c}_{k}"
        ring = buffer(ct, ring_ty, name=f"mc_ring_{tag}", address=2048)
        ident = buffer(ct, id_ty, name=f"mc_id_{tag}", address=20480) if is_mx else None
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k), address=28672)
        pp = buffer(ct, pp_ty, name=f"mc_pp_{tag}", address=28800)
        tb0 = buffer(ct, tab_ty, name=f"mc_tb0_{tag}", address=32768)
        sb0 = buffer(ct, sp_ty, name=f"mc_sb0_{tag}", address=33024)
        cw = [buffer(ct, cw_ty, name=f"mc_cw{s}_{tag}", address=40960 + s * 128) for s in range(n.TOPK)]
        cp = buffer(ct, cp_ty, name=f"mc_cp_{tag}", address=42240)
        tb1 = buffer(ct, tab_ty, name=f"mc_tb1_{tag}", address=65536)
        sb1 = buffer(ct, sp_ty, name=f"mc_sb1_{tag}", address=65792)
        out_ring = buffer(ct, oring_ty, name=f"mc_out_{tag}", address=98304)
        y_prod, y_cons = lock(ct, lock_id=LOCK_Y_PROD, init=n.RING), lock(ct, lock_id=LOCK_Y_CONS, init=0)
        tab_prod, tab_cons = lock(ct, lock_id=LOCK_TAB_PROD, init=2), lock(ct, lock_id=LOCK_TAB_CONS, init=0)
        s_prod, s_cons = lock(ct, lock_id=LOCK_S_PROD, init=2), lock(ct, lock_id=LOCK_S_CONS, init=0)
        out_free, out_ready = lock(ct, lock_id=LOCK_OUT_FREE, init=2), lock(ct, lock_id=LOCK_OUT_READY, init=0)
        send, a = lock(ct, lock_id=LOCK_SEND, init=0), lock(ct, lock_id=LOCK_A, init=0)
        ctrl_free = lock(ct, lock_id=LOCK_CTRL_FREE, init=1)
        rtp_lock = lock(ct, lock_id=LOCK_RTP, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, k))
        @core(ct, stack_size=2048)
        def _():
            if is_mx:
                init_fn(pp, ident)
            else:
                init_fn(pp)
            for _ in range_(sys.maxsize):
                acquire(rtp_lock)
                run_fn(ring, tb0, tb1, sb0, sb1, out_ring, *cw, cp, rtp, pp, *[constant(CORE_LOCK_BASE + i) for i in range(LOCK_RTP)], constant(k))
        @mem(ct)
        def _(block):
            if k == 0:
                mm2s = [Bd(cw[0], send, a, packet=(0, n.CTRL_ID))] + [Bd(cw[s], None, None, packet=(0, n.CTRL_ID)) for s in range(1, n.TOPK)] + [Bd(cp, a, ctrl_free, packet=(0, n.CTRL_ID)), Bd(out_ring, out_ready, out_free, length=n.O_PART_WORDS, packet=(0, n.DATA_ID), iteration=(2, n.O_PART_WORDS, 0))]
            else:
                mm2s = [Bd(out_ring, out_ready, out_free, length=n.O_PART_WORDS, iteration=(2, n.O_PART_WORDS, 0))]
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_Y, [Bd(ring, y_prod, y_cons, length=n.Y_PART_WORDS, iteration=(n.RING, n.Y_PART_WORDS, 0))]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_C, [Bd(tb0, tab_prod, tab_cons), Bd(sb0, s_prod, s_cons), Bd(tb1, tab_prod, tab_cons), Bd(sb1, s_prod, s_cons)]),
                Chain(DMAChannelDir.MM2S, CT_MM2S, mm2s),
            ])

    def mem_tile(mt, c):
        s_slot_bytes = max(32768, ((n.S_ROW_WORDS * 4 + 4095) // 4096) * 4096)
        o_slot_bytes = max(32768, ((n.O_ROW_WORDS * 4 + 4095) // 4096) * 4096)
        y_slot_bytes = max(8192, ((n.Y_ROW_WORDS * 4 + 4095) // 4096) * 4096) + 192
        mt_start = [buffer(mt, mt_s_ty, name=f"mc_mt_start{i}_{c}", address=i * 131072 + i * 192) for i in range(2)]
        mt_tab = [buffer(mt, tab_ty, name=f"mc_mt_tab{i}_{c}", address=i * 131072 + s_slot_bytes + (i + 2) * 192) for i in range(2)]
        mt_out = [buffer(mt, mt_o_ty, name=f"mc_mt_out{i}_{c}", address=(2 + i) * 131072 + (i + 4) * 192) for i in range(2)]
        mt_y = [buffer(mt, mt_y_ty, name=f"mc_mt_y{s}_{c}",
                       address=(4 + (s % 4)) * 131072 + (s // 4) * y_slot_bytes + (s % 4) * 192) for s in range(n.RING)]
        s_free, s_full = [lock(mt, init=n.CORES) for _ in range(2)], [lock(mt, init=0) for _ in range(2)]
        t_free, t_full = [lock(mt, init=n.CORES) for _ in range(2)], [lock(mt, init=0) for _ in range(2)]
        y_free, y_full = [lock(mt, init=n.CORES) for _ in range(n.RING)], [lock(mt, init=0) for _ in range(n.RING)]
        o_free = [[lock(mt, init=1) for _ in range(n.CORES)] for _ in range(2)]
        o_full = [[lock(mt, init=0) for _ in range(n.CORES)] for _ in range(2)]
        @memtile_dma(mt)
        def _(block):
            chains = [
                Chain(DMAChannelDir.S2MM, MT_S2MM_START, [Bd(mt_start[i], s_free[i], s_full[i], acquire_count=n.CORES, release_count=n.CORES) for i in range(2)]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_TAB, [Bd(mt_tab[i], t_free[i], t_full[i], acquire_count=n.CORES, release_count=n.CORES) for i in range(2)]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_Y, [Bd(mt_y[s], y_free[s], y_full[s], acquire_count=n.CORES, release_count=n.CORES) for s in range(n.RING)]),
                Chain(DMAChannelDir.MM2S, MT_MM2S_OUT, [Bd(mt_out[i], o_full[i][k], o_free[i][k], offset=k * n.O_PART_WORDS, length=n.O_PART_WORDS) for i in range(2) for k in range(n.CORES)]),
            ]
            for k in range(n.CORES):
                chains += [
                    Chain(DMAChannelDir.MM2S, MT_MM2S_C + k, [Bd(mt_tab[0], t_full[0], t_free[0]), Bd(mt_start[0], s_full[0], s_free[0], offset=k * n.S_PART_WORDS, length=n.S_PART_WORDS), Bd(mt_tab[1], t_full[1], t_free[1]), Bd(mt_start[1], s_full[1], s_free[1], offset=k * n.S_PART_WORDS, length=n.S_PART_WORDS)]),
                    Chain(DMAChannelDir.MM2S, MT_MM2S_Y + k, [Bd(mt_y[s], y_full[s], y_free[s], offset=k * n.Y_PART_WORDS, length=n.Y_PART_WORDS) for s in range(n.RING)]),
                    Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[k], [Bd(mt_out[i], o_free[i][k], o_full[i][k], offset=k * n.O_PART_WORDS, length=n.O_PART_WORDS) for i in range(2)]),
                ]
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{prog_name}.o"
        init_fn = external_func(f"{prog_name}_init", inputs=[pp_ty, id_ty] if is_mx else [pp_ty], link_with=obj)
        run_fn = external_func(f"{prog_name}_tokens", inputs=[ring_ty, tab_ty, tab_ty, sp_ty, sp_ty, oring_ty] + [cw_ty] * n.TOPK + [cp_ty, rtp_ty, pp_ty] + [np.int32] * (LOCK_RTP + 1), link_with=obj)
        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(n.CORES)] for c in range(n.COLS)]
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel, [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        for c in range(n.COLS):
            launch_routes(shims[c], mems[c], cores[c], c)
        for c in range(n.COLS):
            mem_tile(mems[c], c)
            dma_flow(shims[c], n.SHIM_MM2S_START, mems[c], MT_S2MM_START)
            dma_flow(shims[c], n.SHIM_MM2S_TAB, mems[c], MT_S2MM_TAB)
            dma_flow(shims[c], n.SHIM_MM2S_Y, mems[c], MT_S2MM_Y)
            dma_flow(mems[c], MT_MM2S_OUT, shims[c], n.SHIM_S2MM_OUT)
            dma_flow(shims[c], n.SHIM_MM2S_SW, shims[c], n.SHIM_S2MM_SW)
            for k in range(n.CORES):
                ct = cores[c][k]
                core_tile(ct, c, k, init_fn, run_fn)
                dma_flow(mems[c], MT_MM2S_C + k, ct, CT_S2MM_C)
                dma_flow(mems[c], MT_MM2S_Y + k, ct, CT_S2MM_Y)
                if k > 0:
                    dma_flow(ct, CT_MM2S, mems[c], MT_S2MM_OUT[k])
            ct0 = cores[c][0]
            packetflow(n.CTRL_ID, ct0, WireBundle.DMA, CT_MM2S, [{"dest": shims[c], "port": WireBundle.TileControl, "channel": 0}], keep_pkt_header=False)
            packetflow(n.DATA_ID, ct0, WireBundle.DMA, CT_MM2S, [{"dest": mems[c], "port": WireBundle.DMA, "channel": MT_S2MM_OUT[0]}], keep_pkt_header=False)
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass

def run_cli(prog_name: str, source: str, is_mx, mode_bits: int):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", metavar="PATH", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH")
    args = ap.parse_args()
    numbers = make_numbers(args.config, prog_name, source, is_mx, mode_bits)
    if args.header:
        numbers.write_header(args.header)
    else:
        with mlir_mod_ctx() as ctx:
            design(numbers, prog_name)
            res = ctx.module.operation.verify()
            if res is not True:
                sys.exit(f"verify: {res}")
            print(ctx.module)

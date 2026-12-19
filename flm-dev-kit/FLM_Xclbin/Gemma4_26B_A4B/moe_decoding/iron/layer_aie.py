# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import numpy as np
import sys
import os

# Add the parent directory to the path so we can import iron as a package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iron.model_config import get_model_config
from iron.models import *

from constants import *

import aie.dialects.aie as aie
from aie.dialects.aie import WireBundle, packetflow
from aie.extras.context import mlir_mod_ctx

from utils import generate_tile_map, mlir_context, connect_port, ENABLE_CHESSCC
from proj_tile import q4_proj_engine
from rms_residual import rms_residual_tile
from linear_aux_tile import linear_aux_memtile
from aux_memtile import aux_memtile
from glu import glu_tile
from RoPE import RoPE, SWA_RoPE
from attn import attn_column
from kv_memtile import kv_memtile
from swa_attn import SWA_attn_column
from router_tile import Router_tile
from router_helper import router_helper

# One Gemma 4 26B-A4B decoder layer for one token: sliding or global attention,
# then the dense MLP and the routed MoE (both on the proj engine).
#
#        col 0  col 1  col 2          col 3        col 4          col 5          col 6  col 7
# row 5  proj   proj   attn kv (CU1)  swa RoPE     swa kv (CU1)   GLU            proj   proj
# row 4  proj   proj   attn qk (CU1)  RoPE         swa qk (CU1)   router         proj   proj
# row 3  proj   proj   attn kv (CU0)  -            swa kv (CU0)   router helper  proj   proj
# row 2  proj   proj   attn qk (CU0)  rms          swa qk (CU0)   -              proj   proj
# MT     gather proj   global KV      linear aux   sliding KV     aux (GLU in)   gather proj w
# IT     w      w      KV out, in     x/norms/rope sliding KV in  router w       w      w
#
# Each attention layer streams its K/V on four shim channels, IT2 and IT4 MM2S 0 (K) and 1 (V):
# one K and one V stream per CU, each into the memtile above its shim (MT2: global CU0 and
# sliding CU1, MT4: sliding CU0 and global CU1), which feeds the CU's cores.

def flow_arch(model_type: str):
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    # control packet ids the router uses to patch the expert weight BDs of
    # shim 0, 1, 6, 7 (one per proj column), and to read shim 6 back
    IT_CONTROL_packet_list = [29, 25, -1, -1, -1, -1, 22, 31]
    IT_CONTROL_response_list = [-1, -1, -1, -1, -1, -1, 30, -1]
    model_config = get_model_config(model_type)
    print(f"// model_config: {model_config}")
    with mlir_mod_ctx() as mctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            ctx = mlir_context()
            ctx.data_ty('RTP_ty', (16,), np.dtype[np.int32]) # for all RTP requests
            ctx.parameter('router_weight_row_block', 32)
            ctx.parameter("router_weight_col_block", value = 256)

            CT_from_shimtile_control_bd_port = 1
            CT_to_shimtile_control_bd_port = 1
            ctx.parameter("CT_from_shimtile_control_bd_port", CT_from_shimtile_control_bd_port)
            ctx.parameter("CT_to_shimtile_control_bd_port", CT_to_shimtile_control_bd_port)

            # Instantiate IPs with single CT/MT
            rms_core = rms_residual_tile(CT[0][3], ctx, model_config, stack_size = 1024 * 4, link_with = model_config.rms_residual_link_with)
            rope_core = RoPE(CT[2][3], ctx, model_config, stack_size = 1024 * 4, link_with = model_config.rope_link_with)
            swa_rope_core = SWA_RoPE(CT[3][3], ctx, model_config, stack_size = 1024 * 4, link_with = model_config.swa_rope_link_with)
            linear_aux_mt = linear_aux_memtile(MT[3], ctx, model_config)

            glu = glu_tile(CT[3][5], ctx, model_config, stack_size = 20 * 1024, link_with = model_config.glu_link_with)
            router = Router_tile(
                CT[2][5],
                ctx = ctx, model_config = model_config, stack_size = 12 * 1024,
                up_neighbor_top_k_expert_score_buffer_ty = glu.top_k_expert_score_ty,
                up_neighbor_top_k_expert_index_buffer_ty = glu.top_k_expert_index_ty,
                up_neighbor_top_k_expert_score_buffer = glu.top_k_expert_score_buffer,
                up_neighbor_top_k_expert_index_buffer = glu.top_k_expert_index_buffer,
                up_neighbor_hidden_state_in_buffer = glu.D_in_buffer,
                up_neighbor_hidden_state_in_buffer_ty = glu.hidden_state_ty,
                up_neighbor_share_expert_output_buffer = glu.shared_expert_output_buffer,
                up_neighbor_share_expert_output_buffer_ty = glu.shared_expert_output_ty,
                link_with = "router.o"
            )
            # works in the router's memory, so it must sit right below the router
            router_helper_core = router_helper(CT[1][5], ctx, model_config, router, stack_size = 1024 * 14, link_with = "router_helper.o")
            aux_mt = aux_memtile(MT[5], ctx, model_config)

            # Instantiate IPs with multiple CTs/MTs
            proj_cores = []
            proj_assemble_mts = []
            proj_shim_tiles = []
            for col in [0, 1, 6, 7]:
                proj_cores.append([CT[row][col] for row in range(0, 4)])
                proj_assemble_mts.append(MT[col])
                proj_shim_tiles.append(IT[col])
            # Q4_K proj core (from Hy-Memory): chess frames are 0 bytes, Peano's
            # deepest chain is 4480 B; the rest of bank 0 holds the weight ring
            proj_stack = 4 * 1024 if ENABLE_CHESSCC else 6 * 1024
            proj_engine = q4_proj_engine(proj_cores, proj_assemble_mts, proj_shim_tiles, proj_stack, ["proj_main.o", "proj.o"], ctx, model_config)

            # K/V memtiles: each takes the CUs its column's shim streams (see kv_memtile)
            kv_mt2 = kv_memtile(MT[2])
            kv_mt4 = kv_memtile(MT[4])

            # global attention: one KV head per CU
            _attn_column = attn_column(
                attn_qk_tiles = [CT[0][2], CT[2][2]],
                attn_kv_tiles = [CT[1][2], CT[3][2]],
                memtiles = [kv_mt2, kv_mt4],
                shim_tile = IT[2],
                shim_tile_1 = IT[4],
                model_config = model_config,
                ctx = ctx,
                qk_stack_size = 1024,
                kv_stack_size = 1024,
                qk_link_with = model_config.attn_qk_link_with,
                kv_link_with = model_config.attn_kv_link_with
            )

            _swa_attn_column = SWA_attn_column(
                attn_qk_tiles = [CT[0][4], CT[2][4]],
                attn_kv_tiles = [CT[1][4], CT[3][4]],
                memtiles = [kv_mt4, kv_mt2],
                shim_tile = IT[4],
                shim_tile_1 = IT[2],
                model_config = model_config,
                ctx = ctx,
                qk_stack_size = 1024,
                # swa_attn_kv's Peano frames total 3264 B.
                kv_stack_size = 1024 if ENABLE_CHESSCC else 4 * 1024,
                swa_qk_link_with = model_config.swa_attn_qk_link_with,
                swa_kv_link_with = model_config.swa_attn_kv_link_with
            )

            kv_mt2.finalize()
            kv_mt4.finalize()

            # Connect all DMAs, the order of connection matters.
            # Long connection has higher priority in routing.
            connect_port(IT[3].MM2S[0], rms_core.X_in, pkt_id = it1_pkt_id.to_rms, keep_pkt_header = False)
            connect_port(IT[3].MM2S[1], rms_core.W_in, pkt_id = it1_pkt_id.to_rms, keep_pkt_header = False)
            connect_port(IT[3].MM2S[0], rope_core.ROPE_in, pkt_id = it1_pkt_id.to_rope, keep_pkt_header = False)
            connect_port(IT[3].MM2S[1], swa_rope_core.ROPE_in, pkt_id = it1_pkt_id.to_rope, keep_pkt_header = False)

            connect_port(rms_core.Y_out, proj_engine.X_in, pkt_id = rms_pkt_id.to_proj, keep_pkt_header = False)
            # GLU -> proj, one id: dense h, routed up/gate x and the 4 routed
            # experts' h (each column keeps its own slices)
            connect_port(glu.Intermediate_out, proj_engine.X_in, pkt_id = to_proj_x_in_pkt_id.from_glu, keep_pkt_header = False)

            # control packets: router -> shim tile control ports, and the read-back
            for idx, val in enumerate(IT_CONTROL_packet_list):
                if val != -1:
                    # Upstream mlir-aie's aie.packetflow takes one `dests` list
                    # of dicts in place of the old dest / dest_port /
                    # dest_channel positional arguments.
                    packetflow(
                        val,
                        router.ct, WireBundle.DMA, CT_to_shimtile_control_bd_port,
                        [{"dest": IT[idx].st, "port": WireBundle.TileControl, "channel": 0}]
                    )
            for idx, val in enumerate(IT_CONTROL_response_list):
                if val != -1:
                    packetflow(
                        val,
                        IT[idx].st, WireBundle.TileControl, 0,
                        [{"dest": router.ct, "port": WireBundle.DMA, "channel": CT_from_shimtile_control_bd_port}]
                    )

            proj_engine.route()

            connect_port(proj_engine.Y_out, aux_mt.GLU_IN, pkt_id = proj_pkt_id.to_glu, keep_pkt_header = False)
            connect_port(aux_mt.GLU_out, glu.Up_Gate_in)
            connect_port(proj_engine.Y_out, rms_core.X_in, pkt_id = proj_pkt_id.to_rms, keep_pkt_header = False)
            connect_port(proj_engine.Y_out, rope_core.QKV_in, pkt_id = proj_pkt_id.to_rope, keep_pkt_header = False)
            connect_port(proj_engine.Y_out, swa_rope_core.QKV_in, pkt_id = proj_pkt_id.to_swa_rope, keep_pkt_header = False)

            connect_port(rope_core.Q_out, linear_aux_mt.q_in)
            connect_port(swa_rope_core.Q_out, linear_aux_mt.SWA_q_in)

            connect_port(linear_aux_mt.SWA_q_out0, _swa_attn_column.SWA_Q_in0)
            connect_port(linear_aux_mt.SWA_q_out1, _swa_attn_column.SWA_Q_in1)

            connect_port(linear_aux_mt.q_out0, _attn_column.Q0_in)
            connect_port(linear_aux_mt.q_out1, _attn_column.Q1_in)

            connect_port(rope_core.KV_out, IT[2].S2MM[0])
            connect_port(swa_rope_core.KV_out, IT[2].S2MM[1])

            connect_port(linear_aux_mt.o_out, proj_engine.X_in, pkt_id = to_proj_x_in_pkt_id.from_attn, keep_pkt_header = False)
            connect_port(linear_aux_mt.SWA_o_out, proj_engine.X_in, pkt_id = to_proj_x_in_pkt_id.from_swa_attn, keep_pkt_header = False)
            connect_port(_swa_attn_column.SWA_O_out0, linear_aux_mt.SWA_o_in0)
            connect_port(_swa_attn_column.SWA_O_out1, linear_aux_mt.SWA_o_in1)
            connect_port(_attn_column.O0_out, linear_aux_mt.o_in0)
            connect_port(_attn_column.O1_out, linear_aux_mt.o_in1)

            # MoE input (pre_feedforward_layernorm_2(h1)) -> GLU, read there by the router too
            connect_port(rms_core.Y_out, glu.D_in, pkt_id = rms_pkt_id.to_glu, keep_pkt_header = False)
            # MoE output -> rms
            connect_port(glu.D_out, rms_core.X_in, pkt_id = rms_pkt_id.from_glu, keep_pkt_header = False)

            # router weights: experts 0..63 -> router, 64..127 -> router helper
            connect_port(IT[5].MM2S[0], router.router_w_in)
            connect_port(IT[5].MM2S[1], router_helper_core.w_in)

            _attn_column.route()
            _swa_attn_column.route()

            # layer output back to the host
            connect_port(rms_core.Y_out, IT[3].S2MM[0], pkt_id = rms_pkt_id.to_st, keep_pkt_header = False)

        print(mctx.module)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python layer_aie.py <model_type>, Options: GEMMA4_26B_A4B")
        sys.exit(1)
    flow_arch(sys.argv[1])

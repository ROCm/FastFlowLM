// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "typedef.hpp"
#include "buffer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/vm_args.hpp"
#include "utils/utils.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

static constexpr int COLS = 8;
static constexpr int CORES_PER_COL = 4;
static constexpr int RB = 32;
static constexpr int CB = 256;
static constexpr int BLOCK_BYTES = RB * CB + CB * 2;
static constexpr int M_PER_ROUND = RB * COLS * CORES_PER_COL;

static void generate_seq(npu_sequence* seq, int L, int rounds, int K);
static void reorder_cpy_q80(u8* dst, const std::vector<u8>& src, int K, int row_blocks);

static std::vector<u8> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return std::vector<u8>(std::istreambuf_iterator<char>(f), {});
}

int main(int argc, char* argv[]) {
    arg_utils::po::options_description desc("Allowed options");
    arg_utils::po::variables_map vm;
    arg_utils::add_default_options(desc);
    desc.add_options()
        ("xclbin", arg_utils::po::value<std::string>()->required(), "xclbin")
        ("L", arg_utils::po::value<int>()->required(), "rows per dispatch (1 or 9)")
        ("K", arg_utils::po::value<int>()->required(), "columns")
        ("w", arg_utils::po::value<std::string>()->required(), "packed Q8_0 weights [row_block][k_block][8704]")
        ("x", arg_utils::po::value<std::string>()->required(), "activations, bf16 [rows][K]")
        ("out", arg_utils::po::value<std::string>()->default_value(""), "output, bf16 [rows][M]")
        ("reps", arg_utils::po::value<int>()->default_value(20), "timed dispatches");
    arg_utils::parse_options(argc, argv, desc, vm);

    const int L = vm["L"].as<int>();
    const int K = vm["K"].as<int>();
    const int reps = vm["reps"].as<int>();

    std::vector<u8> w_src = read_file(vm["w"].as<std::string>());
    std::vector<u8> x_src = read_file(vm["x"].as<std::string>());
    const int k_blocks = K / CB;
    const int row_blocks = (int)(w_src.size() / BLOCK_BYTES / k_blocks);
    const int M = row_blocks * RB;
    if (M % M_PER_ROUND != 0) {
        header_print("error", "rows must be a multiple of " + std::to_string(M_PER_ROUND));
        return 1;
    }
    const int rounds = M / M_PER_ROUND;
    const int n_rows = (int)(x_src.size() / 2 / K);
    if (n_rows % L != 0) {
        header_print("error", "x rows must be a multiple of L");
        return 1;
    }
    const bf16* x_rows = reinterpret_cast<const bf16*>(x_src.data());
    header_print("info", "M " + std::to_string(M) + " K " + std::to_string(K) + " rounds " + std::to_string(rounds)
                 + " L " + std::to_string(L) + " x rows " + std::to_string(n_rows));

    xrt::device npu_inst = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_inst, false);
    npu_app_manager* app_mgr = xclbin_mgr.register_xclbin(vm["xclbin"].as<std::string>());
    npu_app app = app_mgr->create_app();

    buffer<u8> w_bo = app.create_bo_buffer<u8>(w_src.size());
    buffer<bf16> y_bo = app.create_bo_buffer<bf16>((size_t)L * M);
    buffer<bf16> x_bo = app.create_bo_buffer<bf16>((size_t)L * K);
    reorder_cpy_q80(w_bo.data(), w_src, K, row_blocks);
    w_bo.sync_to_device();
    y_bo.memset((bf16)0.0f);
    y_bo.sync_to_device();

    generate_seq(app.seq(), L, rounds, K);
    app_mgr->get_ready();
    app_mgr->ready();

    auto upload_x = [&](int first_row) {
        for (int k = 0; k < k_blocks; k++)
            for (int t = 0; t < L; t++)
                std::copy_n(x_rows + (size_t)(first_row + t) * K + (size_t)k * CB, CB,
                            x_bo.data() + ((size_t)k * L + t) * CB);
        x_bo.sync_to_device();
    };
    auto dispatch = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        ert_cmd_state st = app(y_bo, w_bo, x_bo);
        auto t1 = std::chrono::steady_clock::now();
        if (st != ERT_CMD_STATE_COMPLETED) {
            header_print("error", "dispatch state = " + std::to_string((int)st));
            std::exit(2);
        }
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    std::vector<bf16> y_all((size_t)n_rows * M);
    for (int first = 0; first < n_rows; first += L) {
        upload_x(first);
        dispatch();
        y_bo.sync_from_device();
        const bf16* src = y_bo.data();
        for (int r = 0; r < rounds; r++)
            for (int blk = 0; blk < COLS * CORES_PER_COL; blk++)
                for (int t = 0; t < L; t++)
                    std::copy_n(src + (((size_t)r * COLS * CORES_PER_COL + blk) * L + t) * RB, RB,
                                y_all.data() + (size_t)(first + t) * M + (size_t)r * M_PER_ROUND + blk * RB);
    }
    const std::string out = vm["out"].as<std::string>();
    if (!out.empty()) {
        std::ofstream f(out, std::ios::binary);
        f.write(reinterpret_cast<const char*>(y_all.data()), y_all.size() * sizeof(bf16));
    }

    upload_x(0);
    std::vector<double> us;
    for (int i = 0; i < reps; i++) us.push_back(dispatch());
    std::sort(us.begin(), us.end());
    if (reps > 0) {
        const double med = us[us.size() / 2];
        const double gbs = (double)w_src.size() / (med * 1e3);
        std::printf("TIMING L=%d K=%d M=%d bytes=%zu reps=%d min_us=%.1f med_us=%.1f max_us=%.1f med_GBps=%.2f\n",
                    L, K, M, w_src.size(), reps, us.front(), med, us.back(), gbs);
    }
    return 0;
}

static void generate_seq(npu_sequence* seq, int L, int rounds, int K) {
    static constexpr int y_arg_id = 0;
    static constexpr int w_arg_id = 1;
    static constexpr int x_arg_id = 2;
    static constexpr int M_PER_COL = RB * CORES_PER_COL;
    static npu_tiles ITs[] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr int W_PKT_ID = 1;
    static constexpr int NO_PKT = -1;
    static constexpr int LOOKAHEAD = 2;
    const size_t W_PER_COL = (size_t)M_PER_COL * K * 17 / 16 / sizeof(bf16);
    const size_t W_PER_ROUND = W_PER_COL * COLS;
    const size_t W_PER_STREAM = W_PER_COL / 2;

    seq->clear_cmds();
    for (int r = 0; r < rounds; r++) {
        int bd_offset = (r % (LOOKAHEAD + 1)) * 4;
        npu_bd_id bd_x  = npu_bd_id(bd_0 + bd_offset);
        npu_bd_id bd_y  = npu_bd_id(bd_1 + bd_offset);
        npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
        npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);
        for (size_t col = 0; col < std::size(ITs); col++) {
            seq->npu_dma_memcpy_nd(sizeof(bf16), x_arg_id, MM2S, ITs[col], bd_x, it_channel_1,
                                   {0, 0, 0, 0}, {1, 1, 1, (uint32_t)((size_t)L * K)}, {0, 0, 0, 1},
                                   NO_PKT, 0, false, aggressive_cache);
            size_t w_col_offset = r * W_PER_ROUND + col * W_PER_COL;
            uint32_t y_offset = (uint32_t)((size_t)L * (r * M_PER_ROUND + col * M_PER_COL));
            seq->npu_dma_memcpy_nd(sizeof(bf16), y_arg_id, S2MM, ITs[col], bd_y, it_channel_0,
                                   {0, 0, 0, y_offset}, {1, 1, 1, (uint32_t)((size_t)L * M_PER_COL)}, {0, 0, 0, 1},
                                   -1, 0, true, aggressive_cache);
            seq->npu_dma_memcpy_nd(sizeof(bf16), w_arg_id, MM2S, ITs[col], bd_wa, it_channel_1,
                                   {0, 0, 0, (uint32_t)w_col_offset}, {1, 1, 1, (uint32_t)W_PER_STREAM}, {0, 0, 0, 1},
                                   NO_PKT, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(sizeof(bf16), w_arg_id, MM2S, ITs[col], bd_wb, it_channel_0,
                                   {0, 0, 0, (uint32_t)(w_col_offset + W_PER_STREAM)}, {1, 1, 1, (uint32_t)W_PER_STREAM},
                                   {0, 0, 0, 1}, col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache);
            if (r > LOOKAHEAD - 1) seq->npu_dma_wait(ITs[col], S2MM, it_channel_0);
        }
    }
    for (size_t col = 0; col < std::size(ITs); col++)
        for (int i = 0; i < std::min(LOOKAHEAD, rounds); i++) seq->npu_dma_wait(ITs[col], S2MM, it_channel_0);
    seq->cmds2seq();
}

static void reorder_cpy_q80(u8* dst, const std::vector<u8>& src, int K, int row_blocks) {
    const int blocks_per_row = K / CB;
    const int rows_per_stream = CORES_PER_COL / 2;
    u8* dst_ptr = dst;
    for (int r = 0; r < row_blocks; r += CORES_PER_COL)
        for (int half = 0; half < 2; half++)
            for (int c = 0; c < blocks_per_row; c++)
                for (int i = 0; i < rows_per_stream; i++) {
                    const int row = r + half * rows_per_stream + i;
                    std::memcpy(dst_ptr, src.data() + ((size_t)row * blocks_per_row + c) * BLOCK_BYTES, BLOCK_BYTES);
                    dst_ptr += BLOCK_BYTES;
                }
}

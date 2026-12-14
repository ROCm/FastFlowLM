// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file dspark_matmul.hpp
/// \brief DSpark projections through the Inkling2 DFlash2 overlay.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>

class npu_xclbin_manager;

namespace lfm3_dspark {

class dspark_matmul {
public:
    struct part { const uint8_t* data; int rows; };

    dspark_matmul(npu_xclbin_manager& npu, const std::string& xclbin);
    ~dspark_matmul();

    int add(std::span<const part> parts, int cols, bool q4k);
    void upload();
    void run(int id, const float* x, int rows, float* y);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lfm3_dspark

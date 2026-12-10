// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file lora_types.hpp
/// \brief Shared LoRA metadata types exposed across engine and application layers.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

struct lora_adapter_info {
    std::string id;
    int rank = 0;
    float alpha = 0.0f;
    bool use_rslora = false;
    std::vector<std::string> components;
};

struct resident_lora_info {
    std::string id;                ///< Request-facing alias, independent of the manifest ID.
    lora_adapter_info adapter;
    std::size_t device_bytes = 0;  ///< Device BO footprint of this resident adapter.
};

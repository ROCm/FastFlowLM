/// \file local_model_adaptive.hpp
/// \brief Reserve the adaptive MoE manifest even when no reader is available.
#pragma once
#include "AutoModel/local_model_entry.hpp"

namespace flm::catalog {

inline const bool kAdaptiveMoePackageRegistered = register_local_package_format(
    {"Adaptive MoE package", "adaptive_moe.json", "", "", nullptr});

}  // namespace flm::catalog

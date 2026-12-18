// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file engine_swap_pending.hpp
/// \brief The flm factory of an engine whose library is pending its dev-kit swap
/// \note A pull request that adds an NPU engine has no library for it until its swap commit
///       (flm-dev-kit/AGENTS.md, "Prebuilt binaries"). On such a pull request CMakeLists.txt
///       force-includes FLM_ENGINE_SWAP_PENDING(<engine>) into builtin_backends.cpp for each
///       engine pending its swap. The family is still registered by the product's own line;
///       only its factory, which test_builtin_backends never calls, is this one, and it names
///       none of the engine's symbols, so the test links without the library.
/// \note This factory does not instantiate FlmBackend<Engine>, whose compile checked that the
///       engine fits the flm backend. FLM_ENGINE_SWAP_PENDING checks that instead
///       (FlmBackendEngine), so an engine the product could not compile still fails here.
#pragma once

#include "AutoModel/flm_backend.hpp"

#include <concepts>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace flm::backend {

/// \brief what FlmBackend<Engine> (flm_backend.hpp) asks of Engine: it hands Engine out as
///        a causal_lm, builds it from *context.config, context.npu and the context length as
///        an int, owns it in a std::unique_ptr, and loads its weights and clears its context
/// \note Unevaluated, so it names none of Engine's symbols. A requirement FlmBackend gains
///       belongs here too; until it is added, only the product builds check a pending
///       engine for it.
template <class Engine>
concept FlmBackendEngine =
    std::derived_from<Engine, causal_lm> &&
    std::is_constructible_v<Engine, const LM_Config&, npu_xclbin_manager* const&, int> &&
    std::is_destructible_v<Engine> &&
    requires(Engine& engine, Q4NX& q4nx) {
        engine.load_weights(q4nx);
        engine.clear_context();
    };

}  // namespace flm::backend

/// \brief check that Engine fits FlmBackend<Engine>, then specialize flm_factory<Engine> to
///        a factory that throws instead of building Engine
/// \note Expanded at global scope, after Engine is defined and before builtin_backends.cpp
///       instantiates flm_factory<Engine>. Engine is looked up from flm::backend, as
///       RegisterFlm<Engine> looks it up there.
#define FLM_ENGINE_SWAP_PENDING(Engine)                                                       \
    namespace flm::backend {                                                                   \
    static_assert(FlmBackendEngine<Engine>,                                                    \
                  "FlmBackend<" #Engine "> would not compile (flm_backend.hpp)");              \
    template <>                                                                                \
    inline BackendFactory flm_factory<Engine>() {                                              \
        return [](const BackendContext&) -> std::unique_ptr<ModelBackend> {                    \
            throw std::runtime_error(#Engine " is not linked: its library is pending the "     \
                                     "dev-kit swap");                                          \
        };                                                                                     \
    }                                                                                          \
    }

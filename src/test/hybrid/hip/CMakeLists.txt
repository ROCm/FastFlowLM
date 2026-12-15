# Standalone h1/v1 suite. No HIP discovery in the default host build.
if(MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra)
endif()
set(provider "${CMAKE_CURRENT_SOURCE_DIR}/../../../hybrid/hip")
add_library(hybrid_hip STATIC "${provider}/hip_provider.cpp")
target_include_directories(hybrid_hip PUBLIC "${provider}")
target_link_libraries(hybrid_hip PUBLIC hybrid_core)
add_executable(test_hybrid_hip eligibility.cpp)
target_link_libraries(test_hybrid_hip PRIVATE hybrid_hip)
add_test(NAME hybrid.hip.eligibility COMMAND test_hybrid_hip)

option(FLM_HYBRID_HIP_DEVICE "Build and run the Windows gfx1151 MoE device checks" OFF)
if(FLM_HYBRID_HIP_DEVICE)
  if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "The HIP device checks require a Windows x64 MSVC build")
  endif()
  set(HYBRID_HIP_ROOT "$ENV{HIP_PATH}" CACHE PATH "Windows HIP SDK 7.2")
  find_program(hip_clang clang++ PATHS "${HYBRID_HIP_ROOT}/bin" NO_DEFAULT_PATH REQUIRED)
  find_library(hip_runtime amdhip64 PATHS "${HYBRID_HIP_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  # Keep the SDK compiler local to the kernel TU; the parent uses CXX only.
  set(kernels "${CMAKE_CURRENT_BINARY_DIR}/moe-$<CONFIG>.obj")
  add_custom_command(OUTPUT "${kernels}"
    COMMAND "${hip_clang}" -x hip -std=c++17 -O2 -Wall -Wextra -fno-fast-math -ffp-contract=off
            --offload-arch=gfx1151 "--rocm-path=${HYBRID_HIP_ROOT}" "--hip-path=${HYBRID_HIP_ROOT}"
            -isystem "${HYBRID_HIP_ROOT}/include" "-fms-runtime-lib=$<IF:$<CONFIG:Debug>,dll_dbg,dll>"
            -c "${provider}/moe.hip" -o "${kernels}"
    DEPENDS "${provider}/moe.hip" "${provider}/dispatch.hpp" "${provider}/packed.hpp" VERBATIM)
  target_sources(hybrid_hip PRIVATE "${provider}/device.cpp" "${kernels}")
  target_include_directories(hybrid_hip SYSTEM PRIVATE "${HYBRID_HIP_ROOT}/include")
  target_compile_definitions(hybrid_hip PRIVATE __HIP_PLATFORM_AMD__ NOMINMAX PUBLIC FLM_HYBRID_HIP_DEVICE=1)
  target_link_libraries(hybrid_hip PRIVATE "${hip_runtime}")
  add_executable(test_hybrid_hip_device device.cpp)
  target_link_libraries(test_hybrid_hip_device PRIVATE hybrid_hip)
  foreach(case shared_read routes control)
    add_test(NAME hybrid.hip.${case} COMMAND test_hybrid_hip_device ${case})
    set_tests_properties(hybrid.hip.${case} PROPERTIES RUN_SERIAL TRUE LABELS "gpu"
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${HYBRID_HIP_ROOT}/bin")
  endforeach()
endif()

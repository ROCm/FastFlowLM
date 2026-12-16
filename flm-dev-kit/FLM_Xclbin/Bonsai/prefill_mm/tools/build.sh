#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# build the host test (q1_test) against the design's host headers and ../host_common
#   HC=<host_common dir>  NLOH=<dir that holds nlohmann/json.hpp>   override the defaults
cd "$(dirname "$0")/.."
HC=${HC:-../../host_common}
NLOH=${NLOH:-/usr/include}
for t in ${TOOLS:-q1_test}; do
  g++-13 -std=c++23 -fPIC -O2 -march=native -fopenmp \
    -Ihost -I"$HC" -I"$NLOH" -I/usr/include/xrt -I/usr/include tools/$t.cpp -o tools/$t \
    -L"$HC" -L"$HC/../../../src/lib/xrt" -L/usr/lib/x86_64-linux-gnu -lxrt_coreutil -laiebu -lboost_program_options -lboost_filesystem -fopenmp || exit 1
done

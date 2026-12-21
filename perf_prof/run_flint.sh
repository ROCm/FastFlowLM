#!/usr/bin/env bash
# Run the flint prefill bench against the task worktree's engine build.
#   run_flint.sh <bench.json> <logfile>
# Tracing / timing are opt-in through the environment of the caller:
#   FLINT_TRACE=<path>  FLINT_TIME_HOST=1  FLINT_SEQ_PROBE=1  FLINT_BATCH_GROUPS=N
set -euo pipefail

WT=/home/nod/avarma_repro/worktree_for_flint_prefill_perf
# The SHIPPED runtime (FastFlow-SDK's hrx-install), which is what every number in
# task.md was measured against. Point HRX_HOME at a locally built hrx-install to
# measure an HRX change -- and check it actually initialises first, because a build
# with the amdgpu HAL driver compiled in fails hrx_gpu_initialize on this box.
export HRX_HOME=${HRX_HOME:-/home/nod/avarma_repro/FastFlow-SDK/build/hrx-install}
export FLM_HRX_LIBDIR="$HRX_HOME/lib"
export FLM_ENGINE_LIBDIR="$WT/FastFlowLM/src/lib/hrx"
export FLM_CONFIG_PATH="$WT/FastFlowLM/src/model_list.json"
export FLM_XCLBIN_PATH="$WT/FastFlowLM/src/xclbins"
export LD_LIBRARY_PATH="$FLM_HRX_LIBDIR:$FLM_ENGINE_LIBDIR:${LD_LIBRARY_PATH:-}"
export FLM_PUREHRX_PROFILE=1
export FLINT_DUMP_LOGITS_HASH=1

bench=${1:-$WT/FastFlowLM/perf_prof/bench_flint_1k_dev.json}
log=${2:-/tmp/flint_run.log}
timeout 1800 "$WT/FastFlowLM/src/build-hrx/flm" bench flint1.1:40b-a2.5b -i "$bench" >"$log" 2>&1
echo "rc=$? log=$log"
grep -E "TTFT|flint hash" "$log" | tail -8

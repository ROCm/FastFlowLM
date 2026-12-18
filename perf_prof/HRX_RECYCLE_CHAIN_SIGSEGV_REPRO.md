# HRX amdxdna recycle-chain SIGSEGV — root cause + minimal repro (for the HRX-fix agent)

**One-line:** FastFlowLM `main` + source HRX `1cd2913922` segfaults on the **2nd** `flm bench`
iteration for several models, inside the HRX amdxdna **chain-command recycle** path
(`iree_hal_amdxdna_native_command_prepare_chain`, `native_linux_kmq.cc:1346`), dereferencing a
dangling `commands[i]->kernel`. This is an **HRX-side** fault (reproduces with a completely
uninstrumented, unmodified upstream-`main` `flm`), not a FastFlowLM app/engine bug per se — but it
is only triggered by FastFlowLM `main`, which was never paired with this HRX commit.

---

## Environment

- **NPU:** AMD XDNA2 (Strix, `aie2p`), `/dev/accel/accel1`, `amdxdna` kernel driver loaded.
- **HRX (source, crashing):** `ROCm/hrx-system` branch `users/jtuyls/amdxdna-hal-native-rel`,
  commit **`1cd2913922`** — *"amdxdna: resubmit prepared AIE4 runlists; recycle chain commands"*.
  Built for the NPU with `IREE_HAL_DRIVER_AMDXDNA=ON` (see `knowledge` / FastFlow-SDK
  `build_tools/dev/runtime_build.py:cmd_build_hrx`). Install: `hrx-system/build/hrx-install`.
- **FastFlowLM (crashing):** `ROCm/FastFlowLM` `main`, commit **`89b91b6b4`**.
- **Known-good pairing:** the shipped SDK `flm` uses FastFlowLM commit **`07defcb8`** (what
  `FastFlow-SDK` pins) against the **same** HRX `1cd2913922` and runs these models clean. Also,
  FastFlowLM `main`'s `hrx-integration/hrx-release.env` pins HRX release
  **`fastflow-sdk-v0.1.0.dev202611100004`**, i.e. `main` expects an *older* HRX than `1cd2913922`.

## Symptom

```
[FLM]  Starting benchmark for 1k and iteration 1...
[FLM]      TTFT: 1.19s, Prefill 68 tok/s, Decoding 11.75 tok/s     # iter 1 OK
[FLM]  Starting benchmark for 1k and iteration 2...
Segmentation fault (core dumped)                                   # dies entering iter 2
```
`hy-memory:30b-a3b` surfaces the same underlying fault as an explicit device error instead of a
segfault:
```
Error: MLIR_AIE npu_app::operator() failed: ERT command ended in state 5 (error):
  .../amdxdna/native_linux_kmq.cc:1509: DEADLINE_EXCEEDED; amdxdna dispatch timed out:
  ert state 8 ...; recreated 1 hardware contexts
```

## Backtrace (SIGSEGV, `llama3.1:8b`, iteration 2)

```
#0 iree_hal_amdxdna_native_command_prepare_chain (commands=0x..., command_count=24)
     native_linux_kmq.cc:1346            <-- commands[i]->kernel->get_exec_buf_bo(); kernel dangling/NULL
#1 iree_hal_amdxdna_native_command_c_prepare_chain          native_linux_kmq.cc:2105
#2 iree_hal_amdxdna_prepare_chain (recycle_cache=0x0, begin=0, end=24)  direct_command_buffer.c:1920
#3 iree_hal_amdxdna_direct_command_buffer_submit_uncached_parent_chains direct_command_buffer.c:2045
#4 iree_hal_amdxdna_direct_command_buffer_flush_chains                  direct_command_buffer.c:3198
#5 iree_hal_amdxdna_direct_command_buffer_end                           direct_command_buffer.c:4246
#6 iree_hal_amdxdna_command_buffer_replay                               command_buffer.c:744
#7 iree_hal_amdxdna_command_buffer_apply                                command_buffer.c:725
#8 iree_hal_amdxdna_queue_execute_apply                                 device.c:648
#9 iree_hal_amdxdna_queue_execute_op_fn / _issue_ready                  device.c:712/725
#11 iree_hal_amdxdna_device_queue_execute                               device.c:778
#12 hrx_stream_flush                                                    stream.c:141
#13 hrx::runlist::execute()            (libllama_npu.so)
#14 llama_npu::Impl::forward(int)      (libllama_npu.so)
...  AutoModel::_shared_generate -> Llama3::generate -> benchmarking::run_benchmarks
```
The faulting access is the child-command loop in `prepare_chain`:
```c
// native_linux_kmq.cc ~1345-1350
for (iree_host_size_t i = 0; i < command_count; ++i) {
  shim_xdna::bo* child_bo = commands[i]->kernel->get_exec_buf_bo();   // <-- :1346 crash
  ...child_bo->sync(host2device)...
  chain_data->data[i] = child_bo->get_drm_bo_handle();
}
```
On the 2nd submission a recycled/retained chain references a child command whose `kernel` was freed
or never (re)populated. Relevant machinery: the retained **chain-command cache**
(`iree_hal_amdxdna_device_chain_command_cache_t`, `direct_command_buffer.c`; create at
`device.c:2104` sized by `native_caps.max_cached_chain_child_commands`) plus the commit's
"resubmit prepared runlists / recycle chain commands" change. There is **no env toggle** to disable
the cache (it is a device capability).

## Proof it is HRX × `main` (not the FastFlowLM instrumentation or engines)

Each row is `flm bench llama3.1:8b -i bench_1k_20.json`:

| flm | engine | libhrx | result |
|---|---|---|---|
| shipped SDK flm (FLM `07defcb8`) | SDK prebuilt | SDK amdxdna (1cd2913922) | **clean 20/20** |
| worktree instrumented flm | instrumented | source amdxdna (1cd2913922) | SIGSEGV iter 2 |
| worktree instrumented flm | instrumented | **SDK patched** amdxdna (1cd2913922) | SIGSEGV iter 2 |
| worktree flm | **un**instrumented rebuild | SDK amdxdna | SIGSEGV iter 2 |
| worktree flm | **primary prebuilt** llama | source amdxdna | SIGSEGV iter 2 |
| **clean unmodified `main` flm (no instrumentation)** | primary prebuilt | source amdxdna | **SIGSEGV iter 2** |

→ Fault is invariant to instrumentation and to which engine binary is used; it flips only with the
**FastFlowLM version** (SDK-pinned `07defcb8` clean vs `main` `89b91b6b4` crash), on the same HRX.

## Affected models (8)
`bonsai:8b`, `llama3.1:8b`, `qwen3:8b`, `qwen3.5:9b`, `gemma4-it:26b-a4b`, `gemma4-it:e4b`,
`gemma4e-flash:e4b`, `hy-memory:30b-a3b`. (Many small/other models and the big MoEs
`gpt-oss:20b`, `qwen3.6-moe:35b-a3b`, `qwen3.8-mtp:27b`, `flint1.1:40b`, `qwen4:35b` run clean.)

## Minimal repro

```bash
# 0) NPU idle (no flm running; /dev/accel/accel1 present). One flm at a time.
WT=~/avarma_repro/worktree_for_new_total_perf_improve
SRC_HRX=$WT/hrx-system/build/hrx-install          # amdxdna build of hrx-system @ 1cd2913922

# 1) clean, UNMODIFIED FastFlowLM main flm (no instrumentation) is enough to crash:
cd $WT/FastFlowLM/src
cmake --preset linux-default -DFLM_USE_HRX=ON -DCMAKE_PREFIX_PATH=$SRC_HRX -B build-hrx-clean
cmake --build build-hrx-clean -j"$(nproc)"

# 2) run a bench that does >=2 iterations (bench_1k_20.json = 20 iters; it lives in
#    the parent worktree, not inside the FastFlowLM repo):
cd $WT/FastFlowLM
FLM_CONFIG_PATH=$PWD/src/model_list.json FLM_XCLBIN_PATH=$PWD/src/xclbins \
  LD_LIBRARY_PATH=$SRC_HRX/lib:$PWD/src/lib/hrx \
  ./src/build-hrx-clean/flm bench llama3.1:8b -i $WT/perf_prof/bench_1k_20.json
# -> "Starting benchmark ... iteration 2..." then Segmentation fault (core dumped)

# backtrace:
#   gdb -q -batch -ex run -ex bt --args ./src/build-hrx-clean/flm bench llama3.1:8b -i $WT/perf_prof/bench_1k_20.json
```
Control (should stay clean), same HRX, SDK-pinned FastFlowLM:
```bash
~/avarma_repro/FastFlow-SDK/build/FastFlowLM-install/bin/flm bench llama3.1:8b \
  -i $WT/perf_prof/bench_1k_20.json        # runs 20/20 clean
```

## Suggested investigation for the HRX fix
1. In the recycle/"resubmit prepared runlist" path, audit the lifetime of child `commands[i]->kernel`
   across a 2nd submission — a retained parent chain appears to outlive (or not re-bind) its child
   command kernels. Check `prepare_chain` (`direct_command_buffer.c:1920`,
   `submit_uncached_parent_chains:2045`) and the chain-command cache
   (`iree_hal_amdxdna_chain_command_cache_*`, `device.c:2104`).
2. Confirm whether FastFlowLM `main` submits runlists in a shape (e.g. 24-child chains, or re-used
   command buffers across generate() calls) that the recycle path assumes is stable but `07defcb8`
   did not produce.
3. Add a guard/NULL-check at `native_linux_kmq.cc:1346` to turn the crash into a diagnosable status,
   and a device-capability / env to disable chain-command recycling for bisection.

## Side issues observed (not this bug)
- `d1:2b`, `d1:3b` are **decision** models — `flm bench` prints *"is a decision model: serve with
  `flm serve --decision`"* and exits; exclude from text benching.
- `gemma4-mtp:e4b`, `gemma4e-mtp-flash:e4b` (MTP speculative) hang right after "Speculative decoding
  enabled"; `qwen3.8-mtp:27b` (also MTP) is clean — separate from the recycle-chain SIGSEGV.
- Device-busy instrumentation did not hook `inkling-2:mini` (all phases) and `lfm3:1.7b` (prefill);
  those engines dispatch outside the `run`/`runlist` shim path (`npu_busy=0`). Minor; unrelated.

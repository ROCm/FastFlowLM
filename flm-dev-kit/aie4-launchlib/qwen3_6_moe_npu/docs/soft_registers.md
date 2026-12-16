<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->
# Soft registers on the npu3 Qwen3.6-35B-A3B engine

This page is for applications that load the FastFlowLM Qwen3.6-35B-A3B engine on npu3 (aie4) NPUs and
want soft registers. A soft register is a bf16 vector you supply in place of a token embedding. It runs causally
through the whole model. You read back its final hidden state, and then remove it from the context as if it
never ran.

What the engine gives you:

- **Your rows as input.** Your own bf16 vectors (hidden size 2048) replace token embeddings.
  You can pass rows directly, or map a range of token ids to a table of rows.
- **Final hidden states out.** Each register row comes back as a bf16 row, taken *before* the final RMSNorm.
- **No lm_head, no sampling.** No logits are computed and no token is appended.
- **Exact discard.** The context goes back, bit for bit, to where it was before the registers.

Normal FastFlowLM use of the engine (`flm run`, `flm serve`) is unaffected. None of this is active until your
application calls it.

## Files

| File | What |
|---|---|
| `libqwen3_6_moe_npu_aie4.so` / `qwen3_6_moe_npu_aie4.dll` | The engine (`make all` / `CMakeLists.txt` in this folder) |
| `aie4-launchlib/include/models/qwen3_6_moe/flm/aie4/qwen3_6_moe_registers.h` | The API: plain C, one function `qwen3_6_moe_register_api()` returning a table of calls |

## 1. Load the engine

Load the engine the way `flm` does: `src/common/AutoModel/flm_backend.cpp` `create_next_engine()` in FastFlowLM.

```cpp
#include "models/qwen3_6_moe/flm/aie4/qwen3_6_moe_npu.hpp"   // FastFlowLM headers: causal_lm, LM_Config, Q4NX
#include "qwen3_6_moe_registers.h"
#include <dlfcn.h>

using CreateFn = causal_lm *(*)(const LM_Config *, xrt::device *, int, const flm_state_api **);
void *lib = dlopen("libqwen3_6_moe_npu_aie4.so", RTLD_NOW | RTLD_LOCAL);
auto create = reinterpret_cast<CreateFn>(dlsym(lib, "flm_engine_create"));
auto get_api = reinterpret_cast<const qwen3_6_moe_register_table *(*)(void *)>(dlsym(lib, "qwen3_6_moe_register_api"));

xrt::device device(0);
LM_Config config;                         // config.json of the model folder, as flm reads it
const flm_state_api *state_api = nullptr;
causal_lm *engine = create(&config, &device, /*max context*/ 8192, &state_api);
{ Q4NX q4nx(model_dir); engine->load_weights(q4nx); }   // ~1 min: weights and the NPU programs
engine->clear_context();

const qwen3_6_moe_register_table *reg = get_api(engine);  // NULL if `engine` is not this engine
void *e = engine;                                         // every call takes the engine
```

- Check `reg->version` and `reg->struct_size` (`>= sizeof(qwen3_6_moe_register_table)`) before calling. A newer
  library only adds calls at the end of the table.
- After `load_weights`, `engine->prefill(ids, payload)` and `engine->forward(id)` work as in FLM.
  Prompt prefill, images, generation and the prefix-cache `state_api` are all unchanged.
- Rows are bf16 stored as `uint16_t`, row-major `[rows][2048]`.
- Every call returns a negative value on an error and prints the reason. Calls never throw.

## 2. The calls

| Call | What it does |
|---|---|
| `int hidden_size(e)` | 2048 |
| `int final_norm_weight(e, out[2048])` | The final RMSNorm weight, to apply the norm yourself (eps 1e-6) |
| `int embed_row(e, id, out[2048])` | Token `id`'s embedding row, e.g. to initialize registers |
| `double forward_rows(e, rows, n, path, hidden)` | **The main call.** Runs `rows[n][2048]` at the end of the context through all 40 layers, with no lm_head and no sampling. Writes their pre-norm hidden states to `hidden[n][2048]`. The context grows by n. Returns ms, or < 0 on an error. |
| `int reg_snapshot(e)` | Saves the context (DeltaNet state, length, M-RoPE offset). Returns the length saved. |
| `int reg_rewind(e)` | Restores the snapshot exactly: DeltaNet state, length and offset, and zeroes the K/V rows written since. The snapshot is kept, so you can rewind again after the next pass. |
| `int logits_from_hidden(e, row[2048], logits[248320])` | Runs the final norm and lm_head on one hidden row. Use it for checks. |
| `int set_register_table(e, rows, n, base_id)` | Optional. Token ids `[base_id, base_id+n)` in `prefill()` / `forward()` then use these rows instead of the embedding. `base_id + n <= 248320`; ids 248070 and up are unused by the tokenizer. `n = 0` clears the table. |
| `int set_hidden_capture(e, last_n, skip_lm_head)` | Optional. `prefill()` keeps the hidden states of its last `last_n` rows. With `skip_lm_head`, it returns no logits. |
| `int set_decode_capture(e, on, skip_lm_head)` | Optional. `forward()` appends each token's hidden state. With `skip_lm_head`, it runs no lm_head and returns no logits. |
| `int captured_hidden(e, out, max_rows)` | Copies the rows captured by the two calls above. Returns the row count. |

You don't need the optional calls when you use `forward_rows`. They exist for code written against the
aie2p patch (the id-table style).

## 3. One agent step

```cpp
// the conversation so far, with the screenshot (normal FLM calls)
buffer<bf16> logits = engine->prefill(prompt_ids, &image_payload);

reg->reg_snapshot(e);                                       // ~20-35 ms (once per agent step)
std::vector<uint16_t> hidden(16 * 2048);
double ms = reg->forward_rows(e, registers.data(), 16, QWEN3_6_MOE_PATH_PREFILL, hidden.data());
reg->reg_rewind(e);                                         // the registers leave no trace

// hidden: 16 rows of pre-final-norm states -> your action / coordinate heads on the GPU.
// Then continue as usual: the next prefill() or forward() sees the context as it was.
```

You can pass registers right after image tokens: the call continues the M-RoPE positions the image left.

Python (ctypes):

```python
import ctypes, numpy as np
class Table(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("struct_size", ctypes.c_uint32),
                ("hidden_size", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)),
                ("final_norm_weight", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)),
                ("embed_row", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)),
                ("forward_rows", ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                                  ctypes.c_int, ctypes.c_void_p)),
                ("set_register_table", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int)),
                ("set_hidden_capture", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int)),
                ("set_decode_capture", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int)),
                ("captured_hidden", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)),
                ("reg_snapshot", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)),
                ("reg_rewind", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)),
                ("logits_from_hidden", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p))]
lib = ctypes.CDLL("libqwen3_6_moe_npu_aie4.so")
lib.qwen3_6_moe_register_api.restype = ctypes.POINTER(Table)
reg = lib.qwen3_6_moe_register_api(engine_ptr).contents   # engine_ptr: the causal_lm * from your loader
rows = np.ascontiguousarray(registers_bf16.view(np.uint16))  # [n, 2048]
hidden = np.empty_like(rows)
reg.reg_snapshot(engine_ptr)
ms = reg.forward_rows(engine_ptr, rows.ctypes.data, rows.shape[0], 1, hidden.ctypes.data)
reg.reg_rewind(engine_ptr)
```

## 4. Hidden state, paths and numerics

- **What you get.** The hidden state is h' = bf16(h + moe_out) after the last layer, *before* the final norm.
  It is exactly the row the engine's final RMSNorm reads. To get the input of lm_head, apply
  `x = rmsnorm(h') * final_norm_weight` (fp32 sum of squares, eps 1e-6).
- **Paths.** The `path` argument decides how the rows run:
  - `QWEN3_6_MOE_PATH_PREFILL` (1): prefill chunks (8/16/32/128/... rows, padded). If n < 3, the rows are decoded.
  - `QWEN3_6_MOE_PATH_DECODE` (2): one decode step per row.
  - `QWEN3_6_MOE_PATH_AUTO` (0): the engine's fastest mix of the two, which depends on n.
- **Pin one path for training.** The two paths compute the same function with different kernels (prefill:
  matrix-matrix; decode: matrix-vector), so their outputs differ slightly. See the cosine in §5.
  For a given path and the same inputs, results are deterministic, bit for bit.
- **Registers = token embeddings.** Rows equal to real token embeddings give bit-identical hidden states to
  prefilling those tokens on the same path.
- **Decode-path setup cost.** The first call that can decode a row (paths 0 or 2, or n < 3) builds the decode
  program without lm_head. That happens once, takes a few seconds, and keeps the context.

## 5. Performance (measured)

These are from one Linux test machine, NPU power mode `balanced`. Performance mode is about 15% faster.
The prompt was 300 tokens plus a 320-token image, and the times are `forward_rows` ms:

| Registers n | path PREFILL | path DECODE | path AUTO |
|---|---|---|---|
| 1 | 19 (decoded: n < 3) | 19 | 19 |
| 4 | 108 | 75 | 76 |
| 16 | 141 | 293 | 144 |
| 64 | 236 | 1171 | 236 |

- `reg_snapshot` takes 18–34 ms; `reg_rewind` takes 4–6 ms.
- The first call that can decode a row costs 3–4 s once, to build the decode program without lm_head.
- Cosine between the PREFILL and DECODE paths on the same rows: 0.9992–0.9997.

The acceptance checks all passed, bit-exact, with text-only prompts and with registers right after image tokens:

- Rows equal to token embeddings give the tokens' hidden states (AUTO, DECODE, id table; n = 1, 4, 16, 64).
- `logits_from_hidden(captured row)` equals the engine's logits, for both prefill and decode.
- 48 greedy tokens after a 16-register pass and a rewind are identical to the run without it, on both paths.

## 6. Rules and limits

- **One thread at a time.** The engine is single-threaded: do not call it from two threads, and do not mix a
  register pass with a running `flm serve` request on the same engine.
- **Context.** `forward_rows` needs `context length + n <= max context` (the `max_length` you created the engine
  with, rounded to a power of 2 from 4096).
- **Snapshot use.** `reg_snapshot` / `reg_rewind` use their own saved state. FLM's `checkpoint()`/`restore()` and
  the prefix-cache states are not touched. Take a new snapshot after you change the context on purpose (a new
  prompt or generated tokens), because a rewind goes back to the last snapshot.
- **Platforms.** Linux x86-64 and Windows: the DLL exports the same symbol.

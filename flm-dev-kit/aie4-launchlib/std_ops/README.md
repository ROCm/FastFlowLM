# std_ops: model-independent aie_next ops

Ops here serve every model: all their sizes are run-time values (RTP words or
the runtime sequence), so one package works for any engine. Every engine uses
them as they are; nobody tunes them for one model.

| op | what | usage page (for engines) |
|---|---|---|
| `q4k_dequant` | Q4_K chunks (decode layout) -> bf16 W, column-major; M, K from RTP | `workflow/std_ops/b/ops/q4k_dequant.md` |
| `gemm` | y[M x N] = x[M x K] W[K x N], W column-major; K from RTP, M, N in the sequence | `workflow/std_ops/b/ops/gemm.md` |

A prefill projection is the pair: `q4k_dequant` then `gemm` (recipe:
`workflow/std_ops/README.md`).

`makefiles/`, `common/` and `include/` are copies of `qwen3_6_moe_launch`'s
(2026-11-06): an op tree needs its own (op.mk finds the tree from its own
path). Ops are built and tested like every op: `make -C std_ops/<op> test`.

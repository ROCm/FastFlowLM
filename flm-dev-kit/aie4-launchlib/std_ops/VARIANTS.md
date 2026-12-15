<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# VARIANTS.md: op, tag, program, image, combo

This file holds the rules for op variants in `std_ops`. Goal (user, 2026-11-27): the optimization of an op is
not limited to one input/output type set. A tuned design for one (types, mode) combination can live next to
the general design.

## 1. Words

| Word | Meaning |
|---|---|
| op | A kernel family, for example `dqmm`. One folder `<op>/`. |
| tag | One full design of an op: kernel, dataflow, sequence, `plan()`, test. One folder `<op>/<tag>/`. |
| package | The build name. `<op>` for the tag `bf16`, else `<op>_<tag>`. `tools/op_dir.sh NAME` gives the folder. |
| program | One PDI (one `PROGRAMS` entry of the Makefile). |
| image | One build of a program with a set of config numbers (cores, passes, group size). `plan()` picks it. |
| mode | A run-time choice (an RTP or a metadata bit, for example `y_bf16=1`), or the image that `plan()` selects from the call sizes. |
| combo | One (operand types, mode) pair that a tag supports. One `[[combo]]` in `variant.toml`. |

## 2. When a new tag is necessary

Make a new tag only when the change needs one of these:
- a new `iron/*_design.py` (a new dataflow),
- a new `host/*_seq.hpp` (a new runtime sequence),
- a new kernel loop structure or new asm leaves.

Otherwise, add an image (a config number in `plan()`) or a mode (an RTP). Do not copy a folder for a
different number.

## 3. Tag names

- Keep `bf16` and `mxint8`. A tuned tag has a short name `[a-z][a-z0-9]*`, for example `ybf`, `k8`.
- The package `<op>_<tag>` must not be the name of another op folder (for example `moe/combine` gives
  `moe_combine`, which is an op). `tools/op_dir.sh`, `makefiles/variants.mk` and `tools/gen_formats.py` stop on it.

## 4. variant.toml

```
[variant]
op = "dqmm"
tag = "mxint8"
package = "dqmm_mxint8"
[io]
in  = { x = "mx33", w = "q4k" }          # operand = "fmt|fmt": all the formats the tag accepts
out = { y = "mx33|bf16" }
notes = "..."
[[combo]]                                 # one for each (types, mode)
name = "default"                          # unique in the tag
types = { x = "mx33", w = "q4k", y = "mx33" }   # one io format for each operand, "-" = absent
mode = "y_bf16=0"                         # the run-time choice; "" when none
program = "dqmm_mx dqmm_mxs"              # PROGRAMS that serve it
api = "linear_metadata"                   # the host struct or call
test = "--combo default"                  # optional: test arguments
exe = "test_dqmm_mxint8"                  # optional: host/<exe>.cpp
status = "general"                        # or "tuned YYYY-MM-DD <why>"
```

`tools/gen_formats.py --check` checks: the keys; the types keys equal the io operands; each value is an io
format or "-"; (types, mode) is unique; each program is in `PROGRAMS`; each exe has `host/<exe>.cpp`; the
status form; each io format is in at least one combo. It writes the combos table into `FORMATS.md`.

## 5. Fork a tag

1. Gate: take a trace, find the bound, and predict a gain above 10 % on one combo. Write it in `NOTES.md`.
2. `skel/new_op.sh <op> <tag> --from <op>/<srctag>`. It copies the folder and renames the package
   (whole words only; other packages, for example `moe_combine`, keep their names). It writes a lineage line in
   `NOTES.md` and sets `status = "tuned <date> fork of ...: not measured"`.
3. Remove the combos that the new tag does not tune, and the `[io]` types that no combo uses (`--check` refuses them). Change the design.
4. `make -C <op>/<tag> test`. Then `tools/compare_designs.sh <op> <combo>`.

The fork renames the package name in comments and NOTES.md too. Format names and `cpux::` names keep their names.
`--check` refuses a combo with `not measured`: measure it, then write its status.

## 6. Keep and retire

- Keep rule (user, 2026-11-27): the new tag is more than 10 % faster on its combo AND the engine is not slower
  (the eval bench, section 7).
- Retire rule: remove a tag that fails the keep rule. Git keeps the history. Record the result in `PROGRAMS.md`.
- The engine picks the tag in its `config/<op>.toml`. Only a tag that the engine uses is in its build.

## 7. TIME line

`tools/run_all_tests.sh` writes `$LOGDIR/time.txt`: one line for each PASS/FAIL line of a test that has a time
(`us/call`, `ms`), with `TIME op=<op> tag=<tag> pkg=<package> |` in front. The tests keep their own print form.
`ROUNDS=3 tools/compare_designs.sh <op> <combo>` runs each tag that has a combo of that name (its `exe` and
`test` fields), interleaved, and prints the TIME lines side by side. The engine half of the keep rule is the
eval bench of the engine (`eval_mxint8/RUNBOOK.md`): build the engine once with each tag and compare.

## 8. Not done yet (deferred until the first tuned tag exists)

- Same API for each combo: `--check` only checks that each combo names its `api`. A compile test that one call
  site builds against every tag of a combo is deferred.
- Engine alias: the engines include `<pkg>_seq.hpp` and use `"<pkg>/"` program names directly. When a tuned tag
  replaces a package in an engine, add a generated alias header from `config/*.toml`. Not before (flat code rule).

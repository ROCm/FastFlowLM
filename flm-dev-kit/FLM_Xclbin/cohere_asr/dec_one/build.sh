#!/usr/bin/env bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# dec_one.xclbin: ../gemm_bf16 on the columns 0-3 and ../dec_rows on the columns 4-7 (iron/dec_one_aie.py).
#   build.sh [out dir]    out (default build/xclbins): dec_one.xclbin (= cohere_dec.xclbin, with an empty
#                         cohere_dec.switches: the engine's names), rtp_addresses.txt
# Outside the aie-build image, the script runs itself in it (AIE_IMAGE, default aie-build:flm) with FLM_Xclbin mounted.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
U=$(cd "$HERE/.." && pwd)                  # cohere_asr
ROOT=$(cd "$U/.." && pwd)                  # FLM_Xclbin
mkdir -p "${1:-$HERE/build/xclbins}"
OUT=$(cd "${1:-$HERE/build/xclbins}" && pwd)
if ! command -v aiecc.py > /dev/null; then
    exec docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT:/src" -w "/src/${HERE#"$ROOT"/}" \
        "${AIE_IMAGE:-aie-build:flm}" bash build.sh "/src/${OUT#"$ROOT"/}"
fi
WORK=$HERE/build/work
rm -rf "$WORK" && mkdir -p "$WORK"
make -C "$U/gemm_bf16" kernel
make -C "$U/dec_rows" kernel
python3 "$HERE/iron/dec_one_aie.py" ${DEC_ONE_VARIANT:-} > "$WORK/design.mlir"   # DEC_ONE_VARIANT=single: see the script
cp "$U"/gemm_bf16/build/kernel/*.o "$U"/dec_rows/build/kernel/*.o "$WORK/"
(cd "$WORK" && aiecc.py --aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge --alloc-scheme=basic-sequential \
    --aie-generate-xclbin --xclbin-name=dec_one.xclbin --aie-generate-txn --txn-name=dec_one_txn.mlir design.mlir)
# the host programs gemm_bf16's memtile weight path on descriptors / locks its design leaves free: checked on its columns
# (the script looks at all 8; the dec_rows columns use theirs differently)
if python3 "$U/gemm_bf16/check_memtile_bds.py" "$WORK" | grep -E "memtile col [0-3][ :]"; then exit 1; fi
cp "$WORK/dec_one.xclbin" "$OUT/"
# the engine's names (cohere_asr_dec_chain): the context's xclbin and its switches file, which has none
cp "$WORK/dec_one.xclbin" "$OUT/cohere_dec.xclbin"
printf 'R2SW1\nEND\n' > "$OUT/cohere_dec.switches"
cat "$WORK"/*/input_with_addresses.mlir | grep "%rtp_" | grep "aie.buffer" | awk '{print $1, $6}' | sed 's/%//g' | sort > "$OUT/rtp_addresses.txt"
grep "_2_0\|_2_4" "$OUT/rtp_addresses.txt"
ls -l "$OUT"

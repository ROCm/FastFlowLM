#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of r2t2 (see ../../FLM_DLL/detail/qwen3_asr_npu/prefill/qwen3_asr_launch.hpp): the
# prompt prefill's mm kernel and the prefill attention kernel, built as aie2p-launchlib packages, and from them one
# warm switch per ordered pair (instruction stream + control packets), packed into one file, r2t2.switches.
#
#   build.sh <out dir>        out/: r2t2.switches, r2t2_switches_base.xclbin (the mm build's xclbin)
#
# Every app is built as its own unit builds it (the unit's `make kernel`, its IRON design, aiecc with the unit's
# bitstream.mk flags) plus --get-txn; the toolchain is the one on PATH (the aie-build image, or the
# environment of FLM_Xclbin/README.md). The mm app is dequant_mm_mix_bfp16 (prefill.xclbin): the switches load it
# cold (cold_mm), so the engine's base hardware context only has to be that unit's xclbin, which has the same
# partition.
#
# Ported to upstream Xilinx/mlir-aie. Six toolchain changes, nothing else:
#   1. aiecc.py -> aiecc                        upstream ships a C++ binary, no .py
#   2. --aie-generate-xclbin -> --get-xclbin, --aie-generate-txn -> --get-txn
#      (--xclbin-name= and --txn-name= are unchanged)
#   3. --aie-generate-cdo / --no-compile-host / --no-xchesscc / --no-xbridge are gone.
#      The CDO is an inner step of the xclbin, host building is opt-in, Peano is the default.
#   4. --get-input-with-addresses is now needed, and the file lands beside the xclbin
#      instead of inside design.mlir.prj/, so the RTP checks below read it from there.
#   5. --alloc-scheme=basic-sequential is gone with no replacement. This script never
#      passed it, but upstream's allocator searches differently all the same, so both
#      apps now pin their RTPs in their own IRON and the checks below prove it.
#   6. The core ELF symlink loop is gone: upstream writes elfs_main_core_C_R/elfs_main_core_C_R.elf,
#      and make_package.py now looks for that name itself.
#
# Peano: both leaves build with the Peano upstream main pins, which is what this was built with.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$HERE/build/work
FLAGS="--no-progress --get-input-with-addresses"
# The two apps' RTP addresses, which the qwen3_asr engine compiles in.
#   mm   dequant_mm_mix_bfp16: host/seq_gen.hpp:13-16 and
#        FLM_DLL/detail/qwen3_asr_npu/prefill/qwen3_asr_prefill_seq.hpp:133-138.
#        Rows 2 and 4 take the even pair, rows 3 and 5 the odd pair.
#   attn generic_prefill_attention/attention_DH_128_GQA_1_2: its host/seq_gen.hpp and
#        FLM_DLL/detail/mha/mha_detail.hpp, case mha_d128_q2.
MM_K_DIV_K_EVEN=53760; MM_RTP_ACT_EVEN=53824
MM_K_DIV_K_ODD=61952;  MM_RTP_ACT_ODD=62016
ATTN_L_BEGIN=15360; ATTN_L_END=25088; ATTN_WINDOW=36992

# build_one APP UNIT IRON_SCRIPT EXTRA_AIECC_FLAGS
build_one() {
    local app=$1 unit=$X/$2 script=$3 extra=${4:-}
    local out=$WORK/$app
    echo "== $app ($2)"
    (cd "$unit" && rm -rf build && make kernel)
    mkdir -p "$out"
    python3 "$unit/iron/$script" > "$out/design.mlir"
    cp "$unit"/build/*/kernel/*.o "$out/" 2>/dev/null || cp "$unit"/build/kernel/*.o "$out/"
    (cd "$out" && aiecc $FLAGS $extra --get-xclbin --xclbin-name="$app.xclbin" \
        --get-txn --txn-name="${app}_txn.mlir" design.mlir)
}

# check_rtp APP FAMILY EVEN_ROW_ADDRESS [ODD_ROW_ADDRESS]
# Reads the addresses the build really chose for one buffer family and fails if any is not where the
# engine writes. With one address every core row must use it; with two, even rows take the first and
# odd rows the second. The "n == 0" leg matters: a grep that matches nothing would otherwise pass
# while checking nothing, which is how a silent check looks (07-porting-guide.md steps 16 and 22).
check_rtp() {
    local app=$1 family=$2 even=$3 odd=${4:-$3}
    # "|| true" keeps a no-match grep from tripping pipefail before awk can say WHY it found nothing.
    { grep -hoE "address = [0-9]+ : i32(, [a-z_]+ = [^,]+)*, sym_name = \"${family}_[0-9]+_[0-9]+\"" \
        "$WORK/$app/input_with_addresses.mlir" || true; } |
        sed -E 's/address = ([0-9]+) .*sym_name = "([^"]*)"/\1 \2/' |
        awk -v app="$app" -v family="$family" -v even="$even" -v odd="$odd" '
            { n = split($2, part, "_"); row = part[n - 1]
              want = (row % 2) ? odd : even
              if ($1 != want) { printf "error: %s is at %s, the engine expects %s\n", $2, $1, want; bad = 1 }
              seen++ }
            END { if (seen == 0) { printf "error: no %s buffer found in the %s app\n", family, app; exit 1 }
                  printf "check_rtp: %s %s, %d buffers at the engine addresses\n", app, family, seen
                  exit bad ? 1 : 0 }'
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mm   dequant_mm_mix_bfp16 dequant_mm_aie.py
check_rtp mm K_div_k $MM_K_DIV_K_EVEN $MM_K_DIV_K_ODD
check_rtp mm rtp_act $MM_RTP_ACT_EVEN $MM_RTP_ACT_ODD
build_one attn generic_prefill_attention/attention_DH_128_GQA_1_2 attn_aie.py
check_rtp attn L_begin_attn_core    $ATTN_L_BEGIN
check_rtp attn L_end_attn_core      $ATTN_L_END
check_rtp attn window_size_attn_core $ATTN_WINDOW

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" attn="$WORK/attn"

# The switch generator needs no NPU and no XRT.
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn

# The base xclbin the switches were built against (the engine's mm context is this unit's xclbin).
cp "$WORK/mm/mm.xclbin" "$OUT/r2t2_switches_base.xclbin"
ls -l "$OUT"

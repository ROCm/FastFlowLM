#!/usr/bin/env bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Cohere ASR package, encoder and decoder in one hardware context: the apps of
# apps.txt (../gemm_bf16, ../rowops, ../attention, ../subsample, ../bnorm, ../align, ../melfe, ../dec_rows) built as
# aie2p-launchlib packages, and from them a cold start of every app and a warm switch for every ordered pair of apps,
# packed into one file, cohere_enc.switches (format: switch_files.cpp). See README.md.
#
#   build.sh [out dir]    out (default build/xclbins): cohere_enc.switches, cohere_enc.xclbin (the gemm app's xclbin:
#                         the hardware context the switches run in), rtp_addresses.txt (app.buffer address),
#                         cohere_enc.rtp (app address; the engine has the shipped package's built in)
#   APPS=file             the app table (default apps.txt: `name unit iron-script [aiecc flags] [objs=u,v] [bds=c-d]` per
#                         line; objs: the units whose kernel objects the app links (default its own), bds: the array
#                         columns whose memtiles must leave gemm_bf16's weight path to the host (default: gemm_bf16's own
#                         design, all of them; other apps none))
#   ONLY=a,b              rebuild only these apps; the others come from the last build's work dir
#
# Every app is built as its unit builds it (the unit's `make kernel`, its IRON design, aiecc with the unit's flags) plus
# --aie-generate-txn. Outside the aie-build image, the script runs itself in it (AIE_IMAGE, default aie-build:flm) with
# flm-dev-kit mounted, since the package tools live in ../../../aie2p-launchlib.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
U=$(cd "$HERE/.." && pwd)                  # cohere_asr
KIT=$(cd "$U/../.." && pwd)                # flm-dev-kit
LL=$KIT/aie2p-launchlib/launchlib
mkdir -p "${1:-$HERE/build/xclbins}"
OUT=$(cd "${1:-$HERE/build/xclbins}" && pwd)

if ! command -v aiecc.py > /dev/null; then
    [[ "$OUT" == "$KIT"/* ]] || { echo "build.sh: the out dir must be under $KIT" >&2; exit 2; }
    exec docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$KIT:/kit" -w "/kit/${HERE#"$KIT"/}" \
        -e APPS="${APPS:+/kit/${APPS#"$KIT"/}}" -e ONLY="${ONLY:-}" "${AIE_IMAGE:-aie-build:flm}" bash build.sh "/kit/${OUT#"$KIT"/}"
fi
TABLE=${APPS:-$HERE/apps.txt}
[[ -f "$TABLE" ]] || { echo "build.sh: no app table $TABLE" >&2; exit 2; }

WORK=$HERE/build/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"

# build_one APP UNIT IRON_SCRIPT [EXTRA_AIECC_FLAGS] [OBJ_UNITS]
build_one() {
    local app=$1 unit=$U/$2 script=$3 extra=${4:-} objs=${5:-$2}
    local out=$WORK/$app
    echo "== $app ($2)"
    mkdir -p "$out"
    for o in ${objs//,/ }; do
        make -C "$U/$o" kernel
        cp "$U/$o"/build/kernel/*.o "$out/"
    done
    python3 "$unit/iron/$script" > "$out/design.mlir"
    (cd "$out" && aiecc.py $FLAGS $extra --aie-generate-xclbin --xclbin-name="$app.xclbin" \
        --aie-generate-txn --txn-name="${app}_txn.mlir" design.mlir)
    # aiecc names the ELFs main_core_C_R.elf; make_package.py wants core_C_R.elf
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

# the table's apps, in order; with ONLY, the others as the last build left them
NAMES=() PKG=()
[[ -n "${ONLY:-}" ]] || rm -rf "$WORK"
mkdir -p "$WORK"
while read -r app unit script rest; do
    [[ -z "$app" || "$app" == \#* ]] && continue
    extra="" objs="" bds=""
    for t in $rest; do
        case "$t" in
            objs=*) objs=${t#objs=} ;;
            bds=*) bds=${t#bds=} ;;
            *) extra="$extra $t" ;;
        esac
    done
    NAMES+=("$app")
    PKG+=("$app=$WORK/$app")
    if [[ -z "${ONLY:-}" || ",$ONLY," == *",$app,"* ]]; then
        rm -rf "${WORK:?}/$app"
        build_one "$app" "$unit" "$script" "$extra" "$objs"
        # gemm_bf16 pins its buffers (iron/gemm_tile.py): basic-sequential allocation keeps them, as its bitstream.mk; the
        # host programs its memtile weight path, which the design must leave free on its columns
        if [[ -n "$bds" ]]; then
            if python3 "$U/gemm_bf16/check_memtile_bds.py" "$WORK/$app" | grep -E "memtile col [${bds}][ :]"; then exit 1; fi
        elif [[ "$unit" == gemm_bf16 ]]; then
            python3 "$U/gemm_bf16/check_memtile_bds.py" "$WORK/$app"
        fi
    else
        [[ -d "$WORK/$app/design.mlir.prj" ]] || { echo "build.sh: ONLY=$ONLY, but $app has no earlier build" >&2; exit 2; }
    fi
done < "$TABLE"
APPS_CSV=$(IFS=,; echo "${NAMES[*]}")

rm -rf "$WORK/pkg"
python3 "$LL/tools/make_package.py" -o "$WORK/pkg" "${PKG[@]}"

# The switch generator needs no NPU and no XRT.
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$KIT/FLM_DLL/include" "$HERE/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT/cohere_enc.switches" --apps "$APPS_CSV"

# the hardware context's xclbin (any app's would do: cold_<app> loads that app whatever the array holds)
cp "$WORK/gemm/gemm.xclbin" "$OUT/cohere_enc.xclbin"
# RTP buffers of the apps as "app.buffer address" (the hosts' runtime sequences write them)
for app in "${NAMES[@]}"; do
    awk -v a=$app '$1 == "buffer" && $2 ~ /rtp|^L_/ {print a "." $2, $5}' "$WORK/pkg/$app/manifest.txt"
done | sort > "$OUT/rtp_addresses.txt"
# cohere_enc.rtp, beside the switches: "app address" (every core of an app has its RTP buffer there); the engine reads it
# when present, else its own table of the shipped package's (cohere_asr_chain.cpp package_rtp(), locked by
# FLM_Xclbin/rtp_addresses.lock.txt).
# An app made of two units (dec_one: gemm_bf16's cores and dec_rows') has a line per buffer family instead, "app.family
# address" (the buffer's name less its _col_row), e.g. dec.rtp_dec_rows
awk '{split($1, p, "."); f = p[2]; sub(/_[0-9]+_[0-9]+$/, "", f); k = p[1] "." f
      if (k in a && a[k] != $2) {print "build.sh: " k "'"'"'s RTP buffers differ" > "/dev/stderr"; exit 1}
      a[k] = $2; if (index(" " fam[p[1]] " ", " " k " ") == 0) fam[p[1]] = fam[p[1]] (fam[p[1]] == "" ? "" : " ") k}
     END {for (k in a) {split(k, q, "."); print (split(fam[q[1]], x, " ") > 1 ? k : q[1]), a[k]}}' "$OUT/rtp_addresses.txt" | sort > "$OUT/cohere_enc.rtp"
ls -l "$OUT"

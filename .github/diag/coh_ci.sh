#!/bin/bash
# Output-BO coherence diagnostic (temporary branch diag/coh-rig, never merged): runs the d1-omni:600m engine rig
# with the two coherence workarounds on and off, in fresh processes and in one long process, and prints the
# score hashes. A run whose hash differs from the workaround-on hash lost NPU output lines.
set +e -uo pipefail
out="$1"; mkdir -p "${out}"
here="$(pwd)"
tar xzf .github/diag/coh.tgz -C "${out}"
R="${out}/coh"
X="${here}/src/xclbins/D1-Omni-600M-NPU2"
M="${out}/model"; mkdir -p "${M}"
for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  curl -fsSL --retry 3 -o "${M}/${f}" "https://huggingface.co/FastFlowLM/D1-Omni-600M-NPU2/resolve/main/${f}" || exit 1
done
{
  echo "runner ${RUNNER_NAME:-?}"; grep -m1 "model name" /proc/cpuinfo; nproc; grep MemTotal /proc/meminfo
  uname -r; cat /sys/module/amdxdna/version 2>/dev/null; cat /sys/class/accel/accel*/device/fw_version 2>/dev/null
  ls -la /usr/lib/x86_64-linux-gnu/libxrt_driver_xdna.so* /opt/xilinx/xrt/lib/libxrt_driver_xdna.so* 2>&1; ulimit -l
  grep -E "Swap|Huge" /proc/meminfo; cat /proc/swaps; grep -E "pgmigrate|compact_(migrate|stall|success)|thp_" /proc/vmstat
  cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/shmem_enabled 2>/dev/null
  ls /sys/module/amdxdna/parameters 2>/dev/null && grep . /sys/module/amdxdna/parameters/* 2>/dev/null
} 2>&1 | tee "${out}/machine.txt"
# run <tag> <procs> <iters> [env...]
run() {
  local tag=$1 n=$2 it=$3; shift 3
  for i in $(seq "${n}"); do
    env ITERS="${it}" LD_LIBRARY_PATH="${LIBS}" "$@" timeout 600 "${R}/rig" "${M}" "${X}" > "${out}/${tag}.${i}.log" 2>&1
    rc=$?
    [ ${rc} -eq 0 ] || { echo "${tag} run ${i} rc=${rc}"; tail -5 "${out}/${tag}.${i}.log"; return 1; }
  done
  echo "== ${tag}: ${n} procs x ${it} iters"
  grep -h "\[rig\]" "${out}/${tag}".*.log | sed 's/^/   /' | sort | uniq -c
}
OFF="D1O_NO_FLUSH_OUT=1 D1O_QROW0=0"
variants="x225"
[ -e /usr/lib/x86_64-linux-gnu/libxrt_driver_xdna.so.2 ] && variants="sys x225"
for v in ${variants}; do
  if [ "${v}" = sys ]; then LIBS="${R}"; else LIBS="${R}/xrt225/usr/lib/x86_64-linux-gnu:${R}"; fi
  run "${v}-on" 3 1 || exit 1
  run "${v}-off" 20 1 ${OFF} || exit 1
  run "${v}-off30" 1 30 ${OFF} || exit 1
  run "${v}-unfused" 10 3 ${OFF} D1O_NO_FUSE=1 D1O_HOST_GLU=1 || exit 1
done
grep -E "pgmigrate|compact_(migrate|stall|success)|thp_" /proc/vmstat | tee "${out}/vmstat_after.txt"
exit 0

# syntax=docker/dockerfile:1
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# aie-build: the dev kit's kernel (xclbin) build environment. In it,
# "make bitstream [MODEL_TYPE=...]" in any flm-dev-kit/FLM_Xclbin build unit
# works with no setup.sh: the environment below is what setup.sh sets up.
#
#   /opt/mlir-aie/ironenv   the venv, and in its site-packages the prebuilt
#                           mlir_aie wheel: bin/aiecc, bin/aie-opt, include/,
#                           lib/ and python/aie/ -- the whole toolchain
#   /opt/mlir-aie/utils     upstream's scripts, kept so env_setup.sh can still
#                           be sourced by hand
#   /opt/peano-main/llvm-aie  Peano, the version upstream main pins: the DEFAULT
#   /opt/peano-flm/llvm-aie   Peano, the version the FastFlowLM kernels were
#                           developed with: still REQUIRED by two builds
#   /usr/bin/xclbinutil     XRT's, which aiecc runs to package the xclbin
#
# This image used to build a FORK of mlir-aie from source, which took about an
# hour. It now installs upstream's prebuilt mlir_aie wheel, which takes about
# a minute, because upstream publishes the whole install tree in the wheel and
# there is nothing left to compile. See flm-dev-kit/FLM_Xclbin/UPSTREAM_PORT.md.
#
# Every version that reaches the kernels comes from
# flm-dev-kit/FLM_Xclbin/toolchain.lock, passed as build args (each ARG below
# without a default is a key there; the build stops if one is missing).
# .github/workflows/devkit-aie-image.yml builds and publishes it as
# ghcr.io/rocm/fastflowlm/aie-build. Locally, from the repo root:
#
#   docker build -f docker/aie-build.Dockerfile -t aie-build \
#     $(grep -E '^[A-Z0-9_]+=' flm-dev-kit/FLM_Xclbin/toolchain.lock | sed 's/^/--build-arg /') docker
#
# The build context is docker/: nothing from the repository goes into the
# image. No Chess (Vitis AIE Essentials is licensed): ENABLE_CHESSCC=1 builds
# stop in common.mk's AIETOOLS_CHECK.
#
# TWO PEANOS, on purpose. The default is the one upstream main pins. The older
# FastFlowLM one is kept because dequant_mm_bfp16_acc16_512x1024 MODEL_TYPE
# TEXT and SHARE cannot be built without it -- their core tile is 100% full
# and main's Peano needs 256 more stack bytes than exist. toolchain.lock
# writes out the arithmetic. To use it for a build:
#
#   PEANO_INSTALL_DIR=/opt/peano-flm/llvm-aie make bitstream MODEL_TYPE=SHARE
#
# $FLM_PEANO_INSTALL_DIR holds that path, so a script need not hard-code it.
#
# apt: python3.12 and xclbinutil (libxrt-utils, libxrt2) are pinned to exact
# versions from the lock; the rest (build-essential, git, curl, make, zstd and
# the other dependencies) resolve to the current Ubuntu 24.04 archive when the
# image builds. Ubuntu keeps only the newest version of a package in
# noble-updates, so after an update the build stops at the pin until the lock
# is bumped. The image's xclbinutil can package what aiecc makes, but there is
# no libxrt-dev and no XILINX_XRT: "make bitstream", "make kernel" and
# "make link" work, the host programs (run.exe, "make host", plain "make")
# do not.

ARG UBUNTU_IMAGE

# ---------------------------------------------------------------------------
# Peano, main's pin: the wheel unpacked to /opt/peano-main, as
# pip --no-deps --target does, from its URL and checked against its sha256.
FROM ${UBUNTU_IMAGE} AS peano-main

ARG LLVM_AIE_VERSION
ARG LLVM_AIE_WHEEL_URL
ARG LLVM_AIE_WHEEL_SHA256

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

RUN for v in LLVM_AIE_VERSION LLVM_AIE_WHEEL_URL LLVM_AIE_WHEEL_SHA256; do \
        [[ -n "${!v:-}" ]] || { echo "build arg $v is not set: pass flm-dev-kit/FLM_Xclbin/toolchain.lock" >&2; exit 1; }; \
    done \
    && [[ "$LLVM_AIE_WHEEL_URL" == *"llvm_aie-${LLVM_AIE_VERSION//+/%2B}-"* \
       || "$LLVM_AIE_WHEEL_URL" == *"llvm_aie-${LLVM_AIE_VERSION}-"* ]] \
    && apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip \
    && rm -rf /var/lib/apt/lists/* \
    && whl="/tmp/peano.whl" \
    && curl -fsSL --retry 5 --retry-all-errors -o "$whl" "$LLVM_AIE_WHEEL_URL" \
    && echo "${LLVM_AIE_WHEEL_SHA256}  ${whl}" | sha256sum -c - \
    && unzip -q "$whl" -d /opt/peano-main \
    && rm "$whl" \
    && test -x /opt/peano-main/llvm-aie/bin/clang++

# ---------------------------------------------------------------------------
# Peano, the FastFlowLM pin, the same way. Kept because two builds need it;
# see the header and toolchain.lock.
FROM ${UBUNTU_IMAGE} AS peano-flm

ARG LLVM_AIE_FLM_VERSION
ARG LLVM_AIE_FLM_WHEEL_URL
ARG LLVM_AIE_FLM_WHEEL_SHA256

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

RUN for v in LLVM_AIE_FLM_VERSION LLVM_AIE_FLM_WHEEL_URL LLVM_AIE_FLM_WHEEL_SHA256; do \
        [[ -n "${!v:-}" ]] || { echo "build arg $v is not set: pass flm-dev-kit/FLM_Xclbin/toolchain.lock" >&2; exit 1; }; \
    done \
    && [[ "$LLVM_AIE_FLM_WHEEL_URL" == *"llvm_aie-${LLVM_AIE_FLM_VERSION//+/%2B}-"* \
       || "$LLVM_AIE_FLM_WHEEL_URL" == *"llvm_aie-${LLVM_AIE_FLM_VERSION}-"* ]] \
    && apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip \
    && rm -rf /var/lib/apt/lists/* \
    && whl="/tmp/peano.whl" \
    && curl -fsSL --retry 5 --retry-all-errors -o "$whl" "$LLVM_AIE_FLM_WHEEL_URL" \
    && echo "${LLVM_AIE_FLM_WHEEL_SHA256}  ${whl}" | sha256sum -c - \
    && unzip -q "$whl" -d /opt/peano-flm \
    && rm "$whl" \
    && test -x /opt/peano-flm/llvm-aie/bin/clang++

# ---------------------------------------------------------------------------
# mlir-aie: the prebuilt upstream wheel in a venv. This is what upstream's
# utils/env_install.sh does, with the wheel fetched by URL and checked against
# its sha256 instead of resolved from the release page.
FROM ${UBUNTU_IMAGE} AS mlir-aie

ARG MLIR_AIE_REPO
ARG MLIR_AIE_REF
ARG MLIR_AIE_SHA
ARG MLIR_AIE_WHEEL_VERSION
ARG MLIR_AIE_WHEEL_URL
ARG MLIR_AIE_WHEEL_SHA256
ARG PYTHON312_VERSION
ARG PIP_VERSION

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN for v in MLIR_AIE_REPO MLIR_AIE_REF MLIR_AIE_SHA MLIR_AIE_WHEEL_VERSION MLIR_AIE_WHEEL_URL \
             MLIR_AIE_WHEEL_SHA256 PYTHON312_VERSION PIP_VERSION; do \
        [[ -n "${!v:-}" ]] || { echo "build arg $v is not set: pass flm-dev-kit/FLM_Xclbin/toolchain.lock" >&2; exit 1; }; \
    done

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl git unzip \
        "python3.12=${PYTHON312_VERSION}" "python3.12-venv=${PYTHON312_VERSION}" \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/mlir-aie

# The checkout is for utils/ only: env_setup.sh, peano-requirements.txt and
# the other scripts, so they can still be read and sourced inside the image.
# No submodules and no blobs beyond this commit: nothing here is compiled.
# The commit must still be on MLIR_AIE_REF. Upstream does not rewrite main, so
# a failure here means the pin is wrong and is worth a look.
RUN git init -q . \
    && git remote add origin "$MLIR_AIE_REPO" \
    && git fetch -q --depth 1 origin "$MLIR_AIE_SHA" \
    && git checkout -q --detach FETCH_HEAD \
    && [[ "$(git rev-parse HEAD)" == "$MLIR_AIE_SHA" ]] \
    && git fetch -q --filter=blob:none origin "refs/heads/${MLIR_AIE_REF}:refs/remotes/origin/${MLIR_AIE_REF}" \
    && git merge-base --is-ancestor "$MLIR_AIE_SHA" "origin/${MLIR_AIE_REF}" \
    && test -f utils/env_setup.sh

# ironenv: the venv, and the mlir_aie wheel in it. The wheel's own metadata
# pulls numpy, ml_dtypes and cloudpickle, and it vendors aie/extras, so
# python/requirements.txt is not installed separately. (Upstream's
# requirements_extras.txt, which the fork build needed, no longer exists.)
# pip only accepts a wheel whose file name is the real one: five parts,
# name-version-pythontag-abitag-platform.whl. Saving it as mlir_aie.whl
# makes pip refuse it with "Invalid wheel filename (wrong number of
# parts)". So keep the name from the URL, turning the escaped %2B back
# into the + that the version needs.
RUN whl="/tmp/$(basename "$MLIR_AIE_WHEEL_URL" | sed 's/%2[Bb]/+/g')" \
    && [[ "$(basename "$whl")" == "mlir_aie-${MLIR_AIE_WHEEL_VERSION}-"*.whl ]] \
    && curl -fsSL --retry 5 --retry-all-errors -o "$whl" "$MLIR_AIE_WHEEL_URL" \
    && echo "${MLIR_AIE_WHEEL_SHA256}  ${whl}" | sha256sum -c - \
    && python3.12 -m venv ironenv \
    && source ironenv/bin/activate \
    && python3 -m pip install -q "pip==${PIP_VERSION}" \
    && python3 -m pip install -q "$whl" \
    && [[ "$(python3 -m pip show mlir_aie | sed -n 's/^Version: //p')" == "$MLIR_AIE_WHEEL_VERSION" ]] \
    && rm "$whl" \
    && site="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
    && test -x "$site/mlir_aie/bin/aiecc" \
    && test -x "$site/mlir_aie/bin/aie-opt" \
    && echo "$site/mlir_aie" > /opt/mlir-aie/install-dir \
    && find /opt/mlir-aie -maxdepth 1 -mindepth 1 \
            ! -name ironenv ! -name utils ! -name install-dir -exec rm -rf {} +

# ---------------------------------------------------------------------------
# The image: the trees above, xclbinutil, and what the kernel Makefiles run
# for "make bitstream", "make kernel" and "make link" (make, python3,
# grep/sed/awk). g++ and cmake are there for scripts that expect them; the
# host programs (run.exe) do not build here (no libxrt-dev, no XILINX_XRT,
# and host.mk compiles with -march=native).
FROM ${UBUNTU_IMAGE}

ARG MLIR_AIE_REPO
ARG MLIR_AIE_SHA
ARG MLIR_AIE_WHEEL_VERSION
ARG LLVM_AIE_VERSION
ARG LLVM_AIE_FLM_VERSION
ARG XRT_PPA
ARG XRT_UTILS_VERSION
ARG PYTHON312_VERSION

LABEL org.opencontainers.image.description="FastFlowLM dev kit: NPU kernel (xclbin) build environment (upstream mlir-aie, two Peanos, xclbinutil)"
LABEL org.opencontainers.image.source="https://github.com/ROCm/FastFlowLM"
LABEL com.amd.flm.mlir-aie.repo="${MLIR_AIE_REPO}" \
      com.amd.flm.mlir-aie.sha="${MLIR_AIE_SHA}" \
      com.amd.flm.mlir-aie.wheel="${MLIR_AIE_WHEEL_VERSION}" \
      com.amd.flm.llvm-aie.version="${LLVM_AIE_VERSION}" \
      com.amd.flm.llvm-aie.flm-version="${LLVM_AIE_FLM_VERSION}" \
      com.amd.flm.xrt-utils.version="${XRT_UTILS_VERSION}"

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

# xclbinutil comes with libxrt-utils from the PPA, with the libxrt2 of the
# same build; software-properties-common is only needed to add it. Python is
# the version ironenv (copied below) was made with.
RUN for v in MLIR_AIE_SHA LLVM_AIE_VERSION LLVM_AIE_FLM_VERSION XRT_PPA XRT_UTILS_VERSION PYTHON312_VERSION; do \
        [[ -n "${!v:-}" ]] || { echo "build arg $v is not set: pass flm-dev-kit/FLM_Xclbin/toolchain.lock" >&2; exit 1; }; \
    done \
    && apt-get update \
    && apt-get install -y --no-install-recommends software-properties-common \
        "python3.12=${PYTHON312_VERSION}" \
    && add-apt-repository -y "$XRT_PPA" \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git make zstd \
        "python3.12=${PYTHON312_VERSION}" \
        "libxrt-utils=${XRT_UTILS_VERSION}" "libxrt2=${XRT_UTILS_VERSION}" \
    && apt-get purge -y --auto-remove software-properties-common \
    && rm -rf /var/lib/apt/lists/* \
    && [[ "$(dpkg-query -W -f='${Version}' python3.12)" == "$PYTHON312_VERSION" ]] \
    && command -v xclbinutil

COPY --from=peano-main /opt/peano-main /opt/peano-main
COPY --from=peano-flm /opt/peano-flm /opt/peano-flm
COPY --from=mlir-aie /opt/mlir-aie /opt/mlir-aie

# What setup.sh leaves behind, set directly rather than by sourcing upstream's
# utils/env_setup.sh.
#
# That script is deliberately NOT sourced here, and sourcing it by hand inside
# this image is a trap: it hunts for pyxrt and, if it finds one in
# /usr/lib/python3/dist-packages, PREPENDS that whole directory to PYTHONPATH.
# That directory also carries the distribution's older numpy, which then
# shadows the venv's and makes every "import aie.*" fail with a NumPy C-API
# error. If you do source it, drop that entry from PYTHONPATH afterwards.
#
# Peano stays off PATH on purpose, as env_setup.sh keeps it; the Makefiles
# call ${PEANO_INSTALL_DIR}/bin/clang++. PEANO_INSTALL_DIR defaults to main's.
# Override it per build to get the FastFlowLM one:
#   PEANO_INSTALL_DIR=$FLM_PEANO_INSTALL_DIR make bitstream MODEL_TYPE=SHARE
ENV MLIR_AIE_DIR=/opt/mlir-aie/ironenv/lib/python3.12/site-packages/mlir_aie \
    MLIR_AIE_INSTALL_DIR=/opt/mlir-aie/ironenv/lib/python3.12/site-packages/mlir_aie \
    MLIR_AIE_SRC_DIR=/opt/mlir-aie \
    PEANO_INSTALL_DIR=/opt/peano-main/llvm-aie \
    FLM_PEANO_INSTALL_DIR=/opt/peano-flm/llvm-aie \
    VIRTUAL_ENV=/opt/mlir-aie/ironenv \
    PATH=/opt/mlir-aie/ironenv/lib/python3.12/site-packages/mlir_aie/bin:/opt/mlir-aie/ironenv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONPATH=/opt/mlir-aie/ironenv/lib/python3.12/site-packages/mlir_aie/python \
    LD_LIBRARY_PATH=/opt/mlir-aie/ironenv/lib/python3.12/site-packages/mlir_aie/lib \
    AIE_XCLBINUTIL=/usr/bin/xclbinutil

# The toolchain works and is the pinned one.
#  - the venv's python3 is the one on PATH, and its numpy is the wheel's, not
#    a distribution one (the PYTHONPATH trap above)
#  - the IRON modules the dev kit imports all resolve, including the two that
#    moved upstream (aie.helpers.dialects.scf, aie.utils.trace.events)
#  - aiecc is the C++ driver; there is no aiecc.py to fall back to
#  - each Peano targets aie2p and its banner names its pinned commit (parsed
#    from the banner line, not grepped from the whole output, whose
#    InstalledDir would match anything)
RUN [[ "$(command -v python3)" == /opt/mlir-aie/ironenv/bin/python3 ]] \
    && python3 -c "import numpy, sys; assert numpy.__version__.split('.')[0] >= '2', numpy.__file__; assert 'ironenv' in numpy.__file__, numpy.__file__" \
    && python3 -c "import aie.extras.context, aie.extras.types, aie.dialects.aie, aie.dialects.aiex" \
    && python3 -c "from aie.helpers.dialects.scf import _for" \
    && python3 -c "from aie.utils.trace.events import CoreEvent, MemEvent, ShimTileEvent, MemTileEvent, PortEvent" \
    && python3 -c "from aie.helpers.util import np_ndarray_type_to_memref_type" \
    && { ! command -v aiecc.py; } \
    && aiecc --help > /dev/null \
    && aie-opt --version \
    && xclbinutil --version | head -n 3 \
    && for p in "/opt/peano-main/llvm-aie:${LLVM_AIE_VERSION}" "/opt/peano-flm/llvm-aie:${LLVM_AIE_FLM_VERSION}"; do \
           dir="${p%%:*}"; want="${p#*:}"; \
           "$dir/bin/clang++" --target=aie2p-none-unknown-elf -E -x c++ /dev/null > /dev/null; \
           got="$("$dir/bin/clang++" --version 2>&1 \
                  | sed -nE 's#.*github\.com/Xilinx/llvm-aie ([0-9a-f]+).*#\1#p' | head -n 1)"; \
           [[ -n "$got" && "$got" == "${want##*+}"* ]] \
               || { echo "Peano in $dir is '${got:-unknown}', toolchain.lock pins ${want}" >&2; exit 1; }; \
       done

# Run as an unprivileged user by default; nothing in a kernel build needs root.
# A GitHub Actions job that uses this image as its container needs root for
# the runner's workspace mounts: give that job "options: --user root".
# aie-build-check.sh runs it with the caller's uid (docker run -u).
RUN useradd --create-home --uid 1001 --shell /bin/bash aie \
    && mkdir -p /workspace && chown aie:aie /workspace

WORKDIR /workspace
USER aie

CMD ["/bin/bash"]

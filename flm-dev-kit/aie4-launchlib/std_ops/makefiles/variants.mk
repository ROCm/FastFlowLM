# makefiles/variants.mk -- package -> op folder / design / config resolution.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

define _STD_OPS_NL


endef

RESOLVE_OP_PY := ${HOME_DIR}/tools/resolve_op.py
$(eval $(subst @@,${_STD_OPS_NL},$(shell python3 ${RESOLVE_OP_PY} --vars-mk --sep "@@")))
$(if ${VARIANT_PKGS},,$(error makefiles/variants.mk: tools/resolve_op.py returned no packages))

VARIANT_DIRS := $(sort $(foreach p,${VARIANT_PKGS},${HOME_DIR}/${PKG_REL_$(p)}))
op_dir = $(if ${PKG_REL_$(1)},${HOME_DIR}/${PKG_REL_$(1)},$(error $(1): unknown std_ops package))
pkg_default_cfg = $(if ${PKG_CFG_$(1)},${PKG_CFG_$(1)},$(call op_dir,$(1))/config.toml)
pkg_default_bld = $(if ${PKG_BLD_$(1)},${PKG_BLD_$(1)},$(call op_dir,$(1))/build)
pkg_of = $(foreach v,$(patsubst ${HOME_DIR}/%,%,$(1)),$(patsubst %/,%,$(dir $(v)))$(if $(filter bf16,$(notdir $(v))),,_$(notdir $(v))))

# makefiles/variants.mk -- the variant folders of the ops (std_ops, op.mk, the engines).
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Needs HOME_DIR (std_ops). tools/op_dir.sh is the same rule for shell scripts.
# Variant folders (user, 2026-11-26): an op is <op>/<tag>/, one full design for each I/O type set
# (variant.toml: [io]). The package name (OP) is <op> for the tag bf16, else <op>_<tag>.
# $(call op_dir,NAME): the folder of package NAME.
VARIANT_DIRS := $(patsubst %/variant.toml,%,$(wildcard ${HOME_DIR}/*/*/variant.toml))
pkg_of = $(foreach v,$(patsubst ${HOME_DIR}/%,%,$(1)),$(patsubst %/,%,$(dir $(v)))$(if $(filter bf16,$(notdir $(v))),,_$(notdir $(v))))
VARIANT_PKGS := $(foreach d,${VARIANT_DIRS},$(call pkg_of,$(d)))
# Stop when two variant.toml files give the same package name (the folder rule or the package line).
VARIANT_DUP_PKGS := $(sort $(foreach p,${VARIANT_PKGS},$(if $(word 2,$(filter $(p),${VARIANT_PKGS})),$(p))))
VARIANT_DUP_DECL := $(shell cd ${HOME_DIR} && awk -F'"' '/^package *=/ {n[$$2]++; f[$$2] = f[$$2] " " FILENAME} \
  END {for (p in n) if (n[p] > 1) printf "%s (%s );", p, f[p]}' */*/variant.toml)
$(if ${VARIANT_DUP_PKGS},$(error makefiles/variants.mk: package name $(VARIANT_DUP_PKGS) comes from more than one variant folder. Rename one))
$(if ${VARIANT_DUP_DECL},$(error makefiles/variants.mk: package declared by more than one variant.toml: $(VARIANT_DUP_DECL) Rename one))
op_dir = $(or $(firstword $(foreach d,${VARIANT_DIRS},$(if $(filter $(1),$(call pkg_of,$(d))),$(d)))),$(error $(1): no folder <op>/<tag>/ with a variant.toml for this package name))


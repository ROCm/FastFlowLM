#!/bin/bash
# op_dir.sh NAME: the variant folder <op>/<tag> (relative to std_ops) of package NAME. Exit 1 when no folder matches.
# op_dir.sh --list: all package names, sorted, one per line.
# The rule of makefiles/variants.mk: package <op> is <op>/bf16, package <op>_<tag> is <op>/<tag>.
# Each variant folder has a variant.toml. Exit 2 when two variant.toml files give the same package name,
# when a tag is not [a-z][a-z0-9]*, when <op>_<tag> is also an op folder,
# or when the package line of a variant.toml is not the name that its folder gives.
Q=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
declare -A seen seen_decl
for v in "$Q"/*/*/variant.toml; do
  d=${v%/variant.toml}; d=${d#$Q/}; op=${d%/*}; tag=${d#*/}
  if [ "$tag" = bf16 ]; then p=$op; else p=${op}_$tag; fi
  if ! [[ $tag =~ ^[a-z][a-z0-9]*$ ]]; then
    echo "op_dir.sh: $d: tag $tag is not [a-z][a-z0-9]* (VARIANTS.md)" >&2; exit 2
  fi
  if [ "$tag" != bf16 ] && compgen -G "$Q/$p/*/variant.toml" >/dev/null; then
    echo "op_dir.sh: $d: package $p is also the op folder $p/. Rename the tag (VARIANTS.md)" >&2; exit 2
  fi
  decl=$(sed -n 's/^package *= *"\([^"]*\)".*/\1/p' "$v")
  if [ -n "$decl" ] && [ -n "${seen_decl[$decl]}" ]; then
    echo "op_dir.sh: package $decl is declared by two variant.toml files: ${seen_decl[$decl]}/variant.toml and $d/variant.toml. Rename one." >&2; exit 2
  fi
  seen_decl[$decl]=$d
  if [ "$decl" != "$p" ]; then
    echo "op_dir.sh: $d/variant.toml: package = \"$decl\", but the folder gives the package name $p" >&2; exit 2
  fi
  if [ -n "${seen[$p]}" ]; then
    echo "op_dir.sh: package $p is declared by two variant.toml files: ${seen[$p]}/variant.toml and $d/variant.toml. Rename one." >&2; exit 2
  fi
  seen[$p]=$d
done
if [ "$1" = --list ]; then printf '%s\n' "${!seen[@]}" | LC_ALL=C sort; exit 0; fi
[ -n "${seen[$1]}" ] && { echo "${seen[$1]}"; exit 0; }
echo "op_dir.sh: $1: no variant folder" >&2; exit 1

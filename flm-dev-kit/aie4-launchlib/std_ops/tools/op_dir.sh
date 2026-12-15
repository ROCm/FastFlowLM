#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
Q=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ "$1" = --list ]; then
  exec python3 "$Q/tools/resolve_op.py" --list-pkgs
fi
[ -n "$1" ] || { echo "usage: op_dir.sh (--list | NAME)" >&2; exit 2; }
exec python3 "$Q/tools/resolve_op.py" --pkg-dir "$1"

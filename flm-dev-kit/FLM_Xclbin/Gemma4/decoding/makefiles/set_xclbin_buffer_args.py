#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""Ensure an xclbin declares at least N host BO arguments (bo0..bo{N-1}) across metadata and connectivity sections."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def _find_xclbinutil() -> str:
    found = shutil.which("xclbinutil")
    if found:
        return found
    fallback = Path("/opt/xilinx/xrt/bin/xclbinutil")
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("xclbinutil not found in PATH or /opt/xilinx/xrt/bin")


def set_buffer_args(xclbin_path: Path, num_buffers: int) -> None:
    xclbinutil = _find_xclbinutil()
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = Path(tmp) / "embedded_metadata.xml"
        conn_path = Path(tmp) / "connectivity.json"
        gconn_path = Path(tmp) / "group_connectivity.json"
        out_path = Path(tmp) / "patched.xclbin"
        subprocess.run(
            [
                xclbinutil,
                "--dump-section",
                f"EMBEDDED_METADATA:RAW:{xml_path}",
                "--dump-section",
                f"CONNECTIVITY:JSON:{conn_path}",
                "--dump-section",
                f"GROUP_CONNECTIVITY:JSON:{gconn_path}",
                "--force",
                "--input",
                str(xclbin_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )

        tree = ET.parse(xml_path)
        kernel = tree.getroot().find(".//kernel")
        if kernel is None:
            raise RuntimeError(f"No <kernel> element found in {xclbin_path}")

        existing_bo = [a for a in kernel.findall("arg") if a.attrib.get("name", "").startswith("bo")]
        if len(existing_bo) >= num_buffers:
            return

        instance = kernel.find("instance")
        insert_idx = list(kernel).index(instance) if instance is not None else len(list(kernel))

        last_arg = existing_bo[-1]
        next_id = int(last_arg.attrib["id"]) + 1
        next_offset = int(last_arg.attrib["offset"], 16) + int(last_arg.attrib["size"], 16)

        conn_data = json.loads(conn_path.read_text(encoding="utf-8"))
        conns = conn_data["connectivity"]["m_connection"]
        existing_conn_ids = {int(c["arg_index"]) for c in conns}

        gconn_data = json.loads(gconn_path.read_text(encoding="utf-8"))
        gconns = gconn_data["group_connectivity"]["m_connection"]
        gconn_copies = max(1, len(gconns) // max(1, len(conns)))

        for idx in range(len(existing_bo), num_buffers):
            elem = ET.Element(
                "arg",
                {
                    "name": f"bo{idx}",
                    "addressQualifier": "1",
                    "id": str(next_id),
                    "size": "0x8",
                    "offset": hex(next_offset),
                    "hostOffset": "0x0",
                    "hostSize": "0x8",
                    "type": "void*",
                },
            )
            kernel.insert(insert_idx, elem)
            insert_idx += 1
            if next_id not in existing_conn_ids:
                entry = {
                    "arg_index": str(next_id),
                    "m_ip_layout_index": "0",
                    "mem_data_index": "0",
                }
                conns.append(entry)
                for _ in range(gconn_copies):
                    gconns.append(dict(entry))
            next_id += 1
            next_offset += 8

        conn_data["connectivity"]["m_count"] = str(len(conns))
        conn_path.write_text(json.dumps(conn_data, indent=4) + "\n", encoding="utf-8")
        gconn_data["group_connectivity"]["m_count"] = str(len(gconns))
        gconn_path.write_text(json.dumps(gconn_data, indent=4) + "\n", encoding="utf-8")

        ET.indent(tree, space="  ")
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)

        subprocess.run(
            [
                xclbinutil,
                "--replace-section",
                f"EMBEDDED_METADATA:RAW:{xml_path}",
                "--replace-section",
                f"CONNECTIVITY:JSON:{conn_path}",
                "--replace-section",
                f"GROUP_CONNECTIVITY:JSON:{gconn_path}",
                "--input",
                str(xclbin_path),
                "--output",
                str(out_path),
                "--force",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        shutil.move(str(out_path), str(xclbin_path))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(f"Usage: {sys.argv[0]} <xclbin_path> <num_buffer_args>")
    set_buffer_args(Path(sys.argv[1]), int(sys.argv[2]))

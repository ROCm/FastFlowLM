//===- cert.hpp - the CERT control program of one kernel --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// PURPOSE
//   This library builds the control program of one kernel in memory.
//   The uC runs the program when the host starts the kernel.
//   elf.hpp writes the pages and the ELF (byte for byte the ELF of aiebu).
//   asm.hpp prints the program as aiebu assembly text (for a check or a dump).
//
// FILES  (include cert.hpp to get the model and the builder)
//   ops.hpp       The ops: Opcode, op_size, Write32 .. RemoteBarrier, Op.
//                 BD format, patch.
//   program.hpp   The model: Bundle, Job, Program, ProgramSet. Page layout,
//                 page split (append, job_budget).
//   writer.hpp    The builder: Writer (one uC), Writers (all uCs).
//   verify.hpp    Checks V1..V8 of a program before the ELF is written.
//   elf.hpp       The ELF (no aiebu library).
//   asm.hpp       Assembly text (asm_text).
//
// GLOSSARY
//   uC       Microcontroller in the shim tile of column 0.
//   core     Part of the uC that runs the ops, one at a time.
//   DMA      Part of the uC that copies words. It runs without the core.
//   op       One instruction of the core.
//   job      The ops from START_JOB to END_JOB.
//   page     A part of the ELF that the uC reads in one piece. Maximum 8192 B.
//   text     The ops of a page.
//   data     The BDs and the blocks of a page.
//   BD       Buffer descriptor. 16 B. It tells the DMA to copy one block.
//   chain    A list of BDs. The DMA runs a chain as one task.
//   block    The words that one BD copies.
//   word     4 B.
//   patch    Write the address of a kernel argument into a block when the
//            kernel starts.
//
// ROLES  (AIE4 spec 8.2, 10.1.6)
//   The core writes one register with WRITE_32 or MASK_WRITE_32.
//   The core gives a chain to the DMA. The DMA copies each block to the
//   destination of its BD. The DMA holds up to 16 BDs at one time (8.2.5).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/ops.hpp"
#include "launch/cert/program.hpp"
#include "launch/cert/writer.hpp"
#include "launch/cert/concat.hpp"

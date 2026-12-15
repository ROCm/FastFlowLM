//===- transport/strategy.hpp - the interface of a transport ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// A transport is the way that the uC puts the state of an app into the array
// (config.hpp `Transport`). Only what differs between the transports is here.
//
// The pipeline (kernel/pipeline.hpp, Template Method) says WHICH steps a kernel has
// and in which order. The strategy says HOW each step is written:
//
//   step            when                      what
//   load            after the reset part      load the app: BDs, locks, DM,
//                                             and PM if `k.load_pm`; then
//                                             start it: the start queues of
//                                             the DMA channels, then the cores
//                                             (Core_Control = 1)
//   write_next_pm   before the sequence       start the PM write of the next
//                                             app (`k.next`) into its bank
//   wait_next_pm    after the sequence        wait for that write (default:
//                                             nothing)
//   reserved_arg    -                         the kernel argument of the
//                                             transport's own buffer; no
//                                             runtime sequence may use it
//                                             (nothing for ucdma)
//   packet_buffer   after all kernels         the host buffer of the transport;
//                                             it goes in `reserved_arg`
//                                             (nothing for ucdma)
//
// For one kernel the pipeline calls: load, write_next_pm, (sequence),
// wait_next_pm. It calls the next_pm steps only after load of the same kernel
// (`recipe` checks it) and only if `k.has_next_pm()`. A strategy may keep
// state from `load` to the next_pm steps; `load` resets it.
//
// The reset part (kernel/reset.hpp) and the runtime sequence (kernel/pipeline.hpp) are not
// here: they are the same for every transport. The reset part writes the routes
// and Core_Processor_Bus before `load`: the packets transport needs them.
//
// The implementations: ucdma_strategy.hpp, packets_strategy.hpp. A new
// transport is a new subclass and one new case in `make_transport()` (launch.hpp).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/kernel/context.hpp"

#include <optional>
#include <vector>

namespace launch::detail {

class TransportStrategy {
public:
  virtual ~TransportStrategy() = default;

  /// Load the app, then start it. A tile starts only after its own state is
  /// written.
  virtual void load(KernelContext &k) = 0;

  /// Write the PM of the next app into its bank. The ops go before the runtime
  /// sequence, so the write runs at the same time as the data.
  virtual void write_next_pm(KernelContext &k) = 0;

  /// Wait for the write of `write_next_pm`. The ops go after the runtime
  /// sequence.
  virtual void wait_next_pm(KernelContext &) {}

  /// The kernel argument that the transport keeps for its own buffer. No
  /// runtime sequence may use it. Nothing for a transport without one.
  virtual std::optional<unsigned> reserved_arg() const { return std::nullopt; }

  /// The bytes of the host buffer; it goes in kernel argument `reserved_arg()`.
  /// Nothing for a transport without one (then `reserved_arg()` is nothing too).
  virtual std::optional<std::vector<char>> packet_buffer() const { return std::nullopt; }
};

} // namespace launch::detail

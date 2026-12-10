//===- elf.hpp - the control ELF, written directly ----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// The ELF of the control programs. One kernel `main` has many instances (one
// for each configuration). The host launches `main:<instance>`.
//
// write_elf encodes the pages and writes the ELF32 file itself. It needs no
// library (no aiebu, no ELFIO, no zstd). The output is byte for byte the output
// of libaiebu.a (`aiebu-asm -t aie4_config`, option `disabledump`) for the
// text of asm.hpp. tests/test_elf_ref.cpp compares the two when libaiebu.a is
// there. The rules below come from the aiebu source and were checked with cmp.
//
// PAGE  (one job, see program.hpp)
//   header 16 B   FF FF, page u16, 0 u32, len u16, next_len u16, 1 u32.
//                 page counts from 0 in each uC. len = the bytes of the page,
//                 up to 4-byte. next_len = len of the next page of this uC, 0
//                 for the last page.
//   text          START_JOB id, tsize; the ops; END_JOB; EOF. tsize = the
//                 bytes from START_JOB to END_JOB. Job ids count from 1 over all
//                 uCs of the instance.
//   fill          0xA5 bytes to a 16-byte boundary (only if there is data).
//   data          The chains (16 B each BD), then the blocks (4 B each word).
//                 Order: as the ops find them. A patched block comes before
//                 the chain of its DesSync. Positions count from the byte
//                 after the header.
//   The data section is padded with 0 to 8192 B - text. It is not written if
//   the text is 8192 B.
//
// ELF
//   NULL .shstrtab .strtab .symtab, then for each instance (name order):
//   .ctrltext.<uC>.<page>.<i> and .ctrldata.<uC>.<page>.<i>, then .group.<i>.
//   .dynstr .dynsym .rela.dyn .dynamic come after the pages of the first
//   instance with a patch. Last: .note.xrt.configuration, .note.xrt.UID (MD5
//   of the page sections). One PT_LOAD for each page section.
//   `load_segments = false` leaves the PT_LOAD headers out (only PT_PHDR
//   stays). XRT finds the pages by section name, so it runs the same. Its
//   reader (ELFIO) checks every segment against every section, so a large ELF
//   parses about 9x faster without them (34 MB: 3.1 s -> 0.34 s).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "launch/cert/cert.hpp"
#include "launch/cert/verify.hpp"
#include "launch/hw/hw_gen.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <format>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cert {

namespace detail {

using Bytes = std::vector<uint8_t>;

/// Append the `n` low bytes of `v`, little-endian.
inline void put(Bytes &b, uint64_t v, unsigned n) {
  for (unsigned i = 0; i < n; ++i)
    b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

/// MD5 (RFC 1321) of `m`. The UID note of XRT is the MD5 of the page sections.
inline std::array<uint8_t, 16> md5(Bytes m) {
  static constexpr uint32_t K[64] = {
      0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
      0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
      0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
      0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
      0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
      0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
      0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
      0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391};
  static constexpr unsigned R[16] = {7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21};
  const uint64_t bits = uint64_t(m.size()) * 8;
  m.push_back(0x80);
  while (m.size() % 64 != 56)
    m.push_back(0);
  put(m, bits, 8);
  uint32_t h[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
  for (size_t off = 0; off < m.size(); off += 64) {
    uint32_t w[16];
    for (unsigned i = 0; i < 16; ++i)
      w[i] = m[off + 4 * i] | m[off + 4 * i + 1] << 8 | m[off + 4 * i + 2] << 16 | uint32_t(m[off + 4 * i + 3]) << 24;
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    for (unsigned i = 0; i < 64; ++i) {
      uint32_t f, g;
      if (i < 16)      f = (b & c) | (~b & d), g = i;
      else if (i < 32) f = (d & b) | (~d & c), g = (5 * i + 1) % 16;
      else if (i < 48) f = b ^ c ^ d, g = (3 * i + 5) % 16;
      else             f = c ^ (b | ~d), g = (7 * i) % 16;
      const uint32_t x = a + f + K[i] + w[g];
      const unsigned r = R[(i / 16) * 4 + i % 4];
      a = d, d = c, c = b, b = b + ((x << r) | (x >> (32 - r)));
    }
    h[0] += a, h[1] += b, h[2] += c, h[3] += d;
  }
  std::array<uint8_t, 16> out{};
  for (unsigned i = 0; i < 16; ++i)
    out[i] = static_cast<uint8_t>(h[i / 4] >> (8 * (i % 4)));
  return out;
}

/// One encoded page: `text` (header .. fill) and `data` (not padded). `patch`
/// holds (block position, argument) for each APPLY_OFFSET_57, in text order.
struct Page {
  Bytes text, data;
  std::vector<std::pair<uint32_t, uint32_t>> patch;
};

/// Encode one job as a page. The header has len; next_len is set later.
inline Page encode_page(const Job &job, unsigned job_id, unsigned page_num) {
  // Text size, and the labels of the data in the order of aiebu.
  size_t tsize = op_size(Opcode::start_job) + op_size(Opcode::end_job);
  std::vector<const DesSync *> chains;
  std::vector<const UcDmaBd *> blocks;
  const auto add_block = [&](const UcDmaBd *bd) {
    if (std::find(blocks.begin(), blocks.end(), bd) == blocks.end())
      blocks.push_back(bd);
  };
  for (const Bundle &b : job.bundles)
    for (const Op &op : b.ops) {
      const auto *ds = std::get_if<DesSync>(&op);
      if (!ds) {
        tsize += bytes(op);
        continue;
      }
      tsize += op_size(Opcode::uc_dma_write_des_sync);
      for (const UcDmaBd &bd : ds->bds)
        if (bd.patch_arg) {
          tsize += op_size(Opcode::apply_offset_57);
          add_block(&bd);
        }
      chains.push_back(ds);
      for (const UcDmaBd &bd : ds->bds) {
        if (bd.words.empty())
          throw std::runtime_error("elf: a uC-DMA BD has no words");
        add_block(&bd);
      }
    }

  // Positions of the data, from the byte after the header.
  size_t dsize = 0;
  for (const DesSync *ds : chains)
    dsize += UcDmaBd::kSize * ds->bds.size();
  for (const UcDmaBd *bd : blocks)
    dsize += sizeof(uint32_t) * bd->words.size();
  const size_t eof_end = tsize + op_size(Opcode::eof);
  const size_t fill = dsize ? (kAlign - eof_end % kAlign) % kAlign : 0;
  std::unordered_map<const void *, uint32_t> pos;
  size_t p = eof_end + fill;
  for (const DesSync *ds : chains)
    pos[ds] = static_cast<uint32_t>(p), p += UcDmaBd::kSize * ds->bds.size();
  for (const UcDmaBd *bd : blocks)
    pos[bd] = static_cast<uint32_t>(p), p += sizeof(uint32_t) * bd->words.size();
  const size_t len = (kPageHeaderSize + p + 3) & ~size_t(3);
  if (len > kPageSize)
    throw std::runtime_error(std::format("elf: page size {} > pagesize({})", len, kPageSize));

  Page pg;
  Bytes &t = pg.text;
  t.reserve(kPageHeaderSize + eof_end + fill);
  put(t, 0xffff, 2), put(t, page_num, 2), put(t, 0, 4), put(t, len, 2), put(t, 0, 2), put(t, 1, 4);
  put(t, 0, 2), put(t, job_id, 2), put(t, tsize, 2), put(t, 0, 2); // START_JOB
  const auto enc = Overload{
      [&](const Write32 &o) { put(t, 0x05, 4), put(t, o.addr, 4), put(t, o.value, 4); },
      [&](const MaskWrite32 &o) { put(t, 0x03, 4), put(t, o.addr, 4), put(t, o.mask, 4), put(t, o.value, 4); },
      [&](const WaitTcts &o) {
        put(t, 0x06, 2), put(t, o.tile, 2), put(t, o.actor, 1), put(t, 0, 1), put(t, o.count, 1), put(t, 0, 1);
      },
      [&](const DesSync &o) {
        for (const UcDmaBd &bd : o.bds)
          if (bd.patch_arg) {
            put(t, 0x0e, 2), put(t, pos[&bd], 2), put(t, 1, 2), put(t, *bd.patch_arg * 2, 2);
            pg.patch.emplace_back(pos[&bd], *bd.patch_arg);
          }
        put(t, 0x09, 2), put(t, pos[&o], 2);
      },
      [&](const RemoteBarrier &o) { put(t, 0x12, 2), put(t, o.id + 1, 1), put(t, 0, 1), put(t, o.mask, 4); },
      [&](const Read32 &o) { put(t, 0x0c, 2), put(t, o.reg, 1), put(t, 0, 1), put(t, o.addr, 4); },
      [&](const Write32D &o) { put(t, 0x0b, 2), put(t, Write32D::kFlags, 1), put(t, 0, 1), put(t, o.addr, 4), put(t, o.reg, 4); },
      [&](const MaskPoll32 &o) { put(t, 0x14, 4), put(t, o.addr, 4), put(t, o.mask, 4), put(t, o.value, 4); },
      [&](const Nop &) { put(t, 0x16, 4); },
  };
  for (const Bundle &b : job.bundles)
    for (const Op &op : b.ops)
      std::visit(enc, op);
  put(t, 0x07, 4), put(t, 0xff, 4); // END_JOB, EOF
  t.insert(t.end(), fill, 0xa5);

  Bytes &d = pg.data;
  d.reserve(dsize);
  for (const DesSync *ds : chains)
    for (size_t i = 0; i < ds->bds.size(); ++i) {
      const UcDmaBd &bd = ds->bds[i];
      const uint32_t here = pos[ds] + static_cast<uint32_t>(UcDmaBd::kSize * i);
      put(d, bd.words.size() & 0x7fff, 2), put(d, 4 | (i + 1 < ds->bds.size() ? 1 : 0), 1), put(d, 0, 1);
      put(d, pos[&bd] - here, 4), put(d, bd.dst, 4), put(d, 0, 4);
    }
  for (const UcDmaBd *bd : blocks)
    for (uint32_t w : bd->words)
      put(d, w, 4);
  return pg;
}

} // namespace detail

/// Build the ELF. `kernel` is `main`; `arg_count` its arguments (all `char *`).
/// Each instance is checked first (verify.hpp). Throws std::invalid_argument
/// for a bad list and std::runtime_error for a failed check or a page larger
/// than 8192 B.
inline std::vector<char> write_elf(const std::vector<NamedProgram> &instances, unsigned arg_count,
                                   const std::string &kernel = "main", bool load_segments = true) {
  using detail::Bytes;
  using detail::put;
  if (instances.empty())
    throw std::invalid_argument("elf: no instances");
  const auto name_ok = [](const std::string &s) {
    if (s.empty())
      return false;
    for (char c : s)
      if (!(('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || ('0' <= c && c <= '9') || c == '_' ||
            c == '-' || c == '.'))
        return false;
    return true;
  };
  if (!name_ok(kernel))
    throw std::invalid_argument("elf: kernel name '" + kernel + "' is not [A-Za-z0-9_.-]+");
  std::map<std::string, const ProgramSet *> sorted; // aiebu writes the instances in name order
  for (const NamedProgram &np : instances) {
    if (!name_ok(np.name))
      throw std::invalid_argument("elf: instance name '" + np.name + "' is not [A-Za-z0-9_.-]+");
    if (!sorted.emplace(np.name, &np.prog).second)
      throw std::invalid_argument("elf: duplicate instance name " + np.name);
    verify(np.prog);
  }

  struct Sec {
    std::string name;
    uint32_t type = 0, flags = 0, addr = 0, off = 0, link = 0, info = 0, align = 0, es = 0;
    Bytes data = {};
    uint32_t seg = 0; // PT_LOAD flags; 0 = not in a segment
  };
  std::vector<Sec> s(1);
  s.push_back({.name = ".shstrtab", .type = 3, .align = 1});
  s.push_back({.name = ".strtab", .type = 3});
  s.push_back({.name = ".symtab", .type = 2, .link = 2, .info = 1, .align = 4, .es = 16});
  constexpr size_t strtab = 2, symtab = 3; // indices: `s` grows, so no references
  const auto add_sym = [](Bytes &tab, Bytes &str, const std::string &name, uint8_t info, uint16_t shndx) {
    if (str.empty())
      str.push_back(0);
    if (tab.empty())
      tab.resize(16);
    put(tab, str.size(), 4), put(tab, 0, 4), put(tab, 0, 4), put(tab, info, 1), put(tab, 0, 1), put(tab, shndx, 2);
    str.insert(str.end(), name.begin(), name.end());
    str.push_back(0);
  };
  std::string mangled = std::format("_Z{}{}", kernel.size(), kernel);
  for (unsigned i = 0; i < arg_count; ++i)
    mangled += "Pc";
  add_sym(s[symtab].data, s[strtab].data, mangled, 0x22, 0); // STB_WEAK, STT_FUNC
  size_t dynstr = 0, dynsym = 0, rela = 0, dynamic = 0; // 0 = not made yet
  std::map<std::pair<size_t, uint32_t>, uint32_t> dyn_index; // (text section, arg) -> .dynsym index
  uint32_t addr = 0;

  unsigned inst = 0;
  for (const auto &[name, set] : sorted) {
    add_sym(s[symtab].data, s[strtab].data, name, 0x21, 1); // STB_WEAK, STT_OBJECT, shndx = the kernel
    std::vector<std::pair<size_t, detail::Page>> pages; // (text section, page)
    Bytes group;
    put(group, 1, 4); // GRP_COMDAT
    unsigned job_id = 0;
    for (unsigned g = 0; g < kUcCount; ++g) {
      const std::vector<Job> &jobs = set->uc[g].jobs;
      std::vector<detail::Page> uc_pages;
      for (unsigned j = 0; j < jobs.size(); ++j)
        uc_pages.push_back(detail::encode_page(jobs[j], ++job_id, j));
      for (unsigned j = 0; j + 1 < uc_pages.size(); ++j) { // next_len = len of the next page
        uc_pages[j].text[10] = uc_pages[j + 1].text[8];
        uc_pages[j].text[11] = uc_pages[j + 1].text[9];
      }
      for (unsigned j = 0; j < uc_pages.size(); ++j) {
        detail::Page &pg = uc_pages[j];
        const size_t text_size = pg.text.size();
        pg.data.resize(kPageSize - text_size, 0);
        for (int k = 0; k < 2; ++k) {
          Sec x{.name = std::format(".ctrl{}.{}.{}.{}", k ? "data" : "text", g, j, inst), .type = 1,
                .flags = k ? 3u : 6u, .align = 16, .seg = k ? 6u : 5u};
          x.data = std::move(k ? pg.data : pg.text);
          if (x.data.empty())
            continue;
          x.addr = addr;
          addr = (addr + static_cast<uint32_t>(x.data.size()) + 15) & ~15u;
          if (!k)
            pages.emplace_back(s.size(), detail::Page{{}, {}, std::move(pg.patch)});
          put(group, s.size(), 4);
          s.push_back(std::move(x));
        }
      }
    }
    for (auto &[text_sec, pg] : pages) {
      if (pg.patch.empty())
        continue;
      if (!dynstr) {
        dynstr = s.size();
        s.push_back({.name = ".dynstr", .type = 3});
        s.push_back({.name = ".dynsym", .type = 11, .link = uint32_t(dynstr), .info = 1, .align = 8, .es = 16});
        s.push_back({.name = ".rela.dyn", .type = 4, .link = uint32_t(dynstr + 1), .align = 8, .es = 12});
        s.push_back({.name = ".dynamic", .type = 6, .link = uint32_t(dynstr), .align = 8, .es = 8});
        dynsym = dynstr + 1, rela = dynstr + 2, dynamic = dynstr + 3;
      }
      for (const auto &[at, arg] : pg.patch) {
        auto it = dyn_index.find({text_sec, arg});
        if (it == dyn_index.end()) {
          add_sym(s[dynsym].data, s[dynstr].data, std::to_string(arg), 0x11, uint16_t(text_sec)); // GLOBAL OBJECT
          it = dyn_index.emplace(std::pair{text_sec, arg}, uint32_t(s[dynsym].data.size() / 16 - 1)).first;
        }
        put(s[rela].data, at, 4), put(s[rela].data, it->second << 8 | 6, 4), put(s[rela].data, 0, 4);
      }
    }
    s.push_back({.name = std::format(".group.{}", inst), .type = 17, .link = 3,
                 .info = static_cast<uint32_t>(s[symtab].data.size() / 16 - 1), .align = 16, .es = 4});
    s.back().data = std::move(group);
    ++inst;
  }
  if (dynamic)
    put(s[dynamic].data, 7, 4), put(s[dynamic].data, rela, 4), put(s[dynamic].data, 8, 4),
        put(s[dynamic].data, s[rela].data.size(), 4); // DT_RELA, DT_RELASZ

  // Notes: partition size (NT 6) and UID (NT 4, MD5 of the page sections).
  Bytes all;
  for (const Sec &x : s)
    if (x.seg)
      all.insert(all.end(), x.data.begin(), x.data.end());
  const auto md5 = detail::md5(std::move(all));
  Sec cfg{.name = ".note.xrt.configuration", .type = 7, .align = 1};
  put(cfg.data, 4, 4), put(cfg.data, 4, 4), put(cfg.data, 6, 4), put(cfg.data, 0x00545258, 4);
  put(cfg.data, launch::hw::kCols, 4);
  Sec uid{.name = ".note.xrt.UID", .type = 7, .align = 1};
  put(uid.data, 4, 4), put(uid.data, 16, 4), put(uid.data, 4, 4), put(uid.data, 0x00545258, 4);
  uid.data.insert(uid.data.end(), md5.begin(), md5.end());
  s.push_back(std::move(cfg));
  s.push_back(std::move(uid));

  // Section names, then the layout: phdrs, segment sections, the others, shdrs.
  Bytes &shstr = s[1].data;
  std::vector<uint32_t> name_off(s.size(), 0);
  shstr.push_back(0);
  for (size_t i = 1; i < s.size(); ++i) {
    name_off[i] = static_cast<uint32_t>(shstr.size());
    shstr.insert(shstr.end(), s[i].name.begin(), s[i].name.end());
    shstr.push_back(0);
  }
  size_t nseg = 0;
  for (const Sec &x : s)
    nseg += (load_segments && x.seg != 0) ? 1 : 0;
  const uint32_t phnum = static_cast<uint32_t>(nseg + 1);
  const uint32_t first = (52 + 32 * phnum + 15) & ~15u;
  uint32_t end = first;
  for (Sec &x : s)
    if (x.seg) {
      x.off = first + x.addr;
      end = x.off + static_cast<uint32_t>(x.data.size());
    }
  for (size_t i = 1; i < s.size(); ++i)
    if (!s[i].seg) {
      if (s[i].align > 1 && end % s[i].align)
        end += s[i].align - end % s[i].align;
      s[i].off = end;
      end += static_cast<uint32_t>(s[i].data.size());
    }
  const uint32_t shoff = end + 16 - end % 16;

  std::vector<char> out(shoff + 40 * s.size(), 0);
  Bytes h;
  h.reserve(52 + 32 * phnum);
  put(h, 0x464c457f, 4), put(h, 0x46010101, 4), put(h, 3, 8);         // e_ident (OSABI 0x46, ABI v3)
  put(h, 2, 2), put(h, 0x10d, 2), put(h, 1, 4), put(h, 0, 4), put(h, 52, 4), put(h, shoff, 4), put(h, 0, 4);
  put(h, 52, 2), put(h, 32, 2), put(h, phnum, 2), put(h, 40, 2), put(h, s.size(), 2), put(h, 1, 2);
  put(h, 6, 4), put(h, 52, 4), put(h, 0, 8), put(h, 32 * phnum, 4), put(h, 32 * phnum, 4), put(h, 4, 4), put(h, 0, 4);
  for (const Sec &x : s)
    if (load_segments && x.seg) {
      const size_t n = x.data.size();
      put(h, 1, 4), put(h, x.off, 4), put(h, x.addr, 4), put(h, 0, 4), put(h, n, 4), put(h, n, 4);
      put(h, x.seg, 4), put(h, 16, 4);
    }
  std::memcpy(out.data(), h.data(), h.size());
  Bytes sh;
  sh.reserve(40 * s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    const Sec &x = s[i];
    if (!x.data.empty())
      std::memcpy(out.data() + x.off, x.data.data(), x.data.size());
    put(sh, name_off[i], 4), put(sh, x.type, 4), put(sh, x.flags, 4), put(sh, x.addr, 4), put(sh, x.off, 4);
    put(sh, x.data.size(), 4), put(sh, x.link, 4), put(sh, x.info, 4), put(sh, x.align, 4), put(sh, x.es, 4);
  }
  std::memcpy(out.data() + shoff, sh.data(), sh.size());
  return out;
}

} // namespace cert

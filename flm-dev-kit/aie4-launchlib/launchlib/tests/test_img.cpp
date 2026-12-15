// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Test of the reader of the .img files (formats/image.hpp: parse_images). It needs no device.
//
//   test_img            the error messages of parse_images (files made here)
//   test_img FILE       print the blocks of FILE, one line for each:  pm|dm OFFSET NWORDS W0 W1 ...
//                       (tests/test_img.py compares this with what make_package.py wrote)

#include "launch/formats/image.hpp"
#include "launch/formats/package.hpp" // read_file
#include "check.hpp"

using namespace launch;

struct Img {
  std::vector<uint8_t> b;
  Img &u32(uint32_t v) {
    for (int i = 0; i < 4; ++i)
      b.push_back((uint8_t)(v >> (8 * i)));
    return *this;
  }
  Img &block(uint32_t space, uint32_t offset, std::vector<uint32_t> words, int declared = -1) {
    u32(space).u32(offset).u32(declared < 0 ? (uint32_t)words.size() : (uint32_t)declared);
    for (uint32_t w : words)
      u32(w);
    return *this;
  }
};

static Img head(uint32_t blocks, uint32_t magic = kImgMagic) { return Img().u32(magic).u32(blocks); }

static void fails(const char *what, const std::vector<uint8_t> &bytes, const char *want) {
  throws(what, [&] { parse_images(bytes, "x.img"); }, want);
}

int main(int argc, char **argv) {
  if (argc > 1) {
    for (const Image &im : parse_images(read_file(argv[1]), argv[1])) {
      std::printf("%s %u %zu", im.pm ? "pm" : "dm", im.offset, im.words.size());
      for (uint32_t w : im.words)
        std::printf(" %u", w);
      std::printf("\n");
    }
    return 0;
  }

  // A good file: two PM blocks, one DM block.
  {
    const auto im = parse_images(head(3).block(0, 0, {1, 2}).block(0, 64, {3}).block(1, 8, {4, 5, 6}).b, "ok.img");
    CHECK(im.size() == 3, "3 blocks, got %zu", im.size());
    CHECK(im[0].pm && im[0].offset == 0 && im[0].words == std::vector<uint32_t>({1, 2}), "block 0");
    CHECK(im[1].pm && im[1].offset == 64, "block 1");
    CHECK(!im[2].pm && im[2].offset == 8 && im[2].words.size() == 3, "block 2");
  }
  CHECK(parse_images(head(0).b, "empty.img").empty(), "no blocks");
  // The last word of the PM and of the DM are inside.
  CHECK(parse_images(head(1).block(0, kPmSize - 4, {1}).b, "pm_end.img").size() == 1, "last PM word");
  CHECK(parse_images(head(1).block(1, kDmSize - 4, {1}).b, "dm_end.img").size() == 1, "last DM word");

  fails("no magic", head(0, 0x12345678).b, "no 'AIMG'");
  fails("cut header", {1, 2, 3}, "cut file");
  fails("cut block header", head(1).u32(0).b, "cut file");
  fails("cut words", head(1).block(0, 0, {1, 2}, 3).b, "cut file");
  fails("bytes after", [] { Img i = head(0); i.u32(7); return i.b; }(), "bytes after the last block");
  fails("space 2", head(1).block(2, 0, {1}).b, "space 2");
  fails("misaligned", head(1).block(0, 2, {1}).b, "not a multiple of 4");
  fails("no words", head(1).block(0, 0, {}).b, "no words");
  fails("PM past the end", head(1).block(0, kPmSize - 4, {1, 2}).b, "passes the end of the PM");
  fails("DM past the end", head(1).block(1, kDmSize, {1}).b, "passes the end of the DM");
  fails("overlap", head(2).block(0, 0, {1, 2}).block(0, 4, {3}).b, "overlaps");
  fails("descending", head(2).block(0, 64, {1}).block(0, 0, {2}).b, "ascending");
  fails("DM before PM", head(2).block(1, 0, {1}).block(0, 0, {2}).b, "PM blocks come before DM");
  // The same offsets in the two spaces do not overlap.
  CHECK(parse_images(head(2).block(0, 0, {1}).block(1, 0, {2}).b, "two.img").size() == 2, "PM and DM at 0");

  return done("TEST_IMG");
}

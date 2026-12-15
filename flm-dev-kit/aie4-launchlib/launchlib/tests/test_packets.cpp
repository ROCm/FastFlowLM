// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Test of rt/packets.hpp: put_block, PacketStream and PacketBuf.
//
//   1. put_block cuts a block into packets of at most 16 words.
//   2. PacketStream makes the last packet a write with response (the id of the answer route) and changes
//      nothing else. It refuses no words, words that are not plain write packets, and routes that a
//      stream cannot use (not from a shim DMAControl, answer not to DMATrace:0 of the shim of the
//      column, an id of more than 5 bits).
//   3. PacketBuf stores a stream once, on a 64-byte boundary, after the answer words, and sets its offset.

#include "launch/rt/packets.hpp"
#include "check.hpp"

#include <cstring>

using namespace launch;

// The answer id of column `col` in the control plan (iron/launch_plan.py answer_id). The library has no
// such rule: the id comes from the routes of the package. The test needs some ids, and uses this rule.
static int answer_of(int col) { return 1 + 2 * col; }

// The two routes of core tile (0, 2): request id 27, answer id `answer_id`.
static const Route kRequest{{ShimTile(0), Bundle::dma_control, 0}, {CoreTile(0, 2), Bundle::tile_control, 0}, 27};
static Route answer_route(int answer_id) {
  return {{CoreTile(0, 2), Bundle::control32, 0}, {ShimTile(0), Bundle::dma_trace, 0}, answer_id};
}
static std::vector<uint32_t> words(size_t n, uint32_t seed) {
  std::vector<uint32_t> v(n);
  for (size_t i = 0; i < n; ++i)
    v[i] = seed + (uint32_t)i * 0x01010101u;
  return v;
}

/// The packets of one block.
static std::vector<uint32_t> block(uint32_t offset, const std::vector<uint32_t> &data) {
  std::vector<uint32_t> v;
  pkt::put_block(v, offset, data);
  return v;
}

/// A stream of one block of `n` words, answered with `answer_id`.
static pkt::PacketStream stream(int answer_id, size_t n = 1, uint32_t seed = 0) {
  return pkt::PacketStream(kRequest, answer_route(answer_id), block(0, words(n, seed)));
}

int main() {
  // 1. 20 words: a packet of 16 words, then one of 4 at 64 bytes further.
  {
    const std::vector<uint32_t> d = words(20, 7), v = block(0x100, d);
    CHECK(v.size() == 22 && v[0] == pkt::control_word(pkt::kOpWrite, 16, 0, 0x100) &&
              v[17] == pkt::control_word(pkt::kOpWrite, 4, 0, 0x140),
          "the packets of 20 words");
    CHECK(std::equal(d.begin(), d.begin() + 16, v.begin() + 1) && std::equal(d.begin() + 16, d.end(), v.begin() + 18),
          "the data of 20 words");
    CHECK(block(0, {}).empty(), "a block of no word makes no packet");
  }

  // 2. The answer: only the last control word changes.
  {
    const std::vector<uint32_t> before = block(0x100, words(20, 1)); // two packets: 16 and 4 words
    pkt::PacketStream s(kRequest, answer_route(answer_of(5)), before);
    CHECK((s.request() == kRequest && s.answer() == answer_route(11)), "the routes of the stream");
    CHECK(s.words().size() == before.size(), "the answer adds no word");
    size_t differ = 0;
    for (size_t i = 0; i < before.size(); ++i)
      differ += s.words()[i] != before[i];
    CHECK(differ == 1, "the answer changes exactly one word, not %zu", differ);
    const size_t last = 1 + 16; // the second packet starts after the first (1 control word + 16 data words)
    const uint32_t w = s.words()[last];
    CHECK(((w >> 25) & 3) == pkt::kOpWriteResp, "the last packet is a write with response");
    CHECK((w >> 27) == 11, "the answer id that was given (11, the one of column 5)");
    CHECK((w & 0x01ffffffu) == (before[last] & 0x01ffffffu), "the length and the address of the last packet stay");
    CHECK(((s.words()[0] >> 25) & 3) == pkt::kOpWrite, "the first packet stays a plain write");
  }
  {
    throws<std::invalid_argument>("no words", [&] { pkt::PacketStream(kRequest, answer_route(1), {}); }, "no packet");
    throws<std::invalid_argument>("a packet that is cut", [&] {
      std::vector<uint32_t> v = block(0, words(5, 0));
      v.pop_back();
      pkt::PacketStream(kRequest, answer_route(1), v);
    }, "runs past the end");
    throws<std::invalid_argument>("a packet that already answers", [&] {
      const pkt::PacketStream s = stream(1);
      pkt::PacketStream(kRequest, answer_route(1), s.words());
    }, "not the control word of a plain write");
    // A packet id has 5 bits: 31 fits and is kept, 32 would run out of the field and is refused.
    const pkt::PacketStream top = stream(31);
    CHECK((top.words()[0] >> 27) == 31, "answer id 31 fits");
    throws<std::invalid_argument>("answer id 32", [&] { stream(32); }, "does not fit in 5 bits");
    throws<std::invalid_argument>("answer id -1", [&] { stream(-1); }, "does not fit in 5 bits");
    throws<std::invalid_argument>("request id 32", [&] {
      Route r = kRequest;
      r.id = 32;
      pkt::PacketStream(r, answer_route(1), block(0, {1}));
    }, "does not fit in 5 bits");
    // The routes must be the ones of a stream.
    throws<std::invalid_argument>("request from a core tile", [&] {
      Route r = kRequest;
      r.src = {CoreTile(0, 3), Bundle::control32, 0};
      pkt::PacketStream(r, answer_route(1), block(0, {1}));
    }, "not at a shim DMAControl port");
    throws<std::invalid_argument>("answer to the uC", [&] {
      Route a = answer_route(1);
      a.dst = {ShimTile(0), Bundle::controller32, 0};
      pkt::PacketStream(kRequest, a, block(0, {1}));
    }, "not at the shim tile (column 0, row 0) DMATrace:0");
    throws<std::invalid_argument>("answer to another column", [&] {
      Route a = answer_route(1);
      a.dst = {ShimTile(1), Bundle::dma_trace, 0};
      pkt::PacketStream(kRequest, a, block(0, {1}));
    }, "not at the shim tile (column 0, row 0) DMATrace:0");
  }

  // 3. PacketBuf.
  {
    pkt::PacketBuf buf(64);
    CHECK(buf.answer_words() == 64, "the number of answer words");
    CHECK(buf.bytes().size() == 64 * 4, "a new buffer is the answer words");

    pkt::PacketStream x = stream(answer_of(0), 20, 1), y = stream(answer_of(0), 20, 2),
                      same_as_x = stream(answer_of(0), 20, 1);

    throws<std::logic_error>("offset before add", [&] { (void)x.offset(); }, "not in a packet buffer");
    const uint32_t ax = buf.add(x);
    const uint32_t ay = buf.add(y);
    CHECK(x.offset() == ax && y.offset() == ay, "add() sets the offset of the stream");
    CHECK(ax == 64, "the first stream starts after the answer area (word 64), not %u", ax);
    CHECK(ax % 16 == 0 && ay % 16 == 0, "streams start on a 64-byte boundary (16 words)");
    CHECK(ay >= ax + x.words().size(), "the second stream does not overlap the first");
    CHECK(buf.add(same_as_x) == ax && same_as_x.offset() == ax, "an equal stream is stored once");
    const size_t size_after = buf.bytes().size();
    buf.add(same_as_x);
    CHECK(buf.bytes().size() == size_after, "an equal stream adds no byte");

    std::vector<uint32_t> back(buf.bytes().size() / 4);
    const std::vector<char> bytes = buf.bytes();
    std::memcpy(back.data(), bytes.data(), bytes.size());
    CHECK(std::equal(x.words().begin(), x.words().end(), back.begin() + ax), "the stored words are the stream");
    bool answer_area_zero = true;
    for (uint32_t i = 0; i < 64; ++i)
      answer_area_zero = answer_area_zero && back[i] == 0;
    CHECK(answer_area_zero, "the answer area of the buffer is zero");
  }

  return done("TEST_PACKETS");
}

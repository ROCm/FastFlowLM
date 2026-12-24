/// \file prefix_slot_cache.cpp
/// \brief see prefix_slot_cache.hpp
#include "prefix_slot_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

#include "utils/debug_utils.hpp"

namespace {
/// defaults of --prefix-cache-mb and --prefix-slots
constexpr size_t kDefaultPrefixCacheMiB = 4096;
constexpr size_t kDefaultPrefixSlots = 8;

size_t lcp_len(const std::vector<int>& a, const std::vector<int>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}

bool has_prefix(const std::vector<int>& longer, const std::vector<int>& shorter) {
    return shorter.size() <= longer.size() && std::equal(shorter.begin(), shorter.end(), longer.begin());
}
} // namespace

uint64_t prefix_hash_bytes(const void* data, size_t bytes, uint64_t h) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    for (; i < bytes; i++) {
        h = (h ^ p[i]) * 0x100000001b3ull;
    }
    return h;
}

size_t PrefixSlotCache::budget_bytes() const {
    const size_t mib = cache_mb_ > 0 ? static_cast<size_t>(cache_mb_) : (default_mib > 0 ? default_mib : kDefaultPrefixCacheMiB);
    return mib << 20;
}

size_t PrefixSlotCache::bytes_used() const {
    size_t total = 0;
    for (const auto& slot : slots_table_) total += slot.state->estimate_bytes(static_cast<int>(slot.tokens.size()), slot.kv_from());
    return total;
}

prefix_cache_report_t PrefixSlotCache::report() const {
    prefix_cache_report_t r = report_;
    r.slots_used = static_cast<int>(slots_table_.size());
    r.slots_max = static_cast<int>(slot_limit());
    r.bytes_used = bytes_used();
    r.bytes_budget = budget_bytes();
    r.end_snapshots = !boundary_only;
    return r;
}

void PrefixSlotCache::clear_live(bool announce) {
    live_tokens_.clear();
    if (announce && enabled() && !slots_table_.empty()) {
        header_print("FLM", "Prefix cache: engine context cleared, " << slots_table_.size() << " saved snapshots kept");
    }
}

size_t PrefixSlotCache::slot_limit() const {
    if (slots_ == 0) return 0; // --prefix-slots 0: off
    const size_t requested = slots_ > 0 ? static_cast<size_t>(slots_) : (default_slots > 0 ? default_slots : kDefaultPrefixSlots);
    return std::min(requested, static_cast<size_t>(kMaxSlots));
}

size_t PrefixSlotCache::count_image_runs(const std::vector<int>& tokens, size_t len) const {
    if (image_token_id < 0) return 0;
    size_t runs = 0;
    for (size_t i = 0; i < len; i++) {
        if (tokens[i] == image_token_id && (i == 0 || tokens[i - 1] != image_token_id)) {
            runs++;
        }
    }
    return runs;
}

void PrefixSlotCache::attach(void* engine, const flm_state_api* api) {
    forget_all();
    engine_ = api ? engine : nullptr;
    api_ = api;
    announced_ = false;
    hinted_ = false;
}

void PrefixSlotCache::forget_all() {
    slots_table_.clear(); // the states are ours: their memory goes with them
    live_tokens_.clear();
    last_prompt_.clear();
}

bool PrefixSlotCache::forked(const std::vector<int>& tokens, size_t length) const {
    return length <= tokens.size() && last_prompt_.size() > length && lcp_len(last_prompt_, tokens) >= length &&
           !has_prefix(tokens, last_prompt_);
}

PrefixSlotCache::user_turns_t PrefixSlotCache::find_user_turns(const std::vector<int>& tokens, const std::vector<int>& marker) {
    user_turns_t turns;
    for (size_t i = 1; i + marker.size() <= tokens.size() && !marker.empty(); i++) {
        if (std::equal(marker.begin(), marker.end(), tokens.begin() + i)) {
            if (turns.first == 0) turns.first = i;
            turns.last = i;
        }
    }
    return turns;
}

PrefixSlotCache::heads_t PrefixSlotCache::plan_heads(const std::vector<int>& full_tokens, const user_turns_t& turns, size_t match_len, bool split) {
    heads_t heads;
    const size_t align = std::max<size_t>(head_align, 1);
    const size_t first = turns.first / align * align, last = turns.last / align * align;
    heads.boundary = first >= min_boundary ? first : 0;
    heads.history = last != first && last >= min_boundary ? last : 0;
    // A head is saved after a prefill pass of its own, which has a cost of its own whatever its length, so it is
    // saved only when its slot is kept.
    heads.save_boundary = split && heads.boundary > match_len && heads.boundary < full_tokens.size() && fits(heads.boundary);
    // The history is saved only when the prompt before this one shared it and went on with another last message, as
    // prompts with the same few-shot examples do. A chat turn only continues the turn before, and would pay for the
    // pass every turn. It also has to add enough over the boundary slot and over the slot this prompt resumed from to
    // be worth a slot.
    heads.save_history = split && heads.history > match_len && heads.history < full_tokens.size() && heads.history >= heads.boundary + min_end_gain &&
                         heads.history >= match_len + min_end_gain && forked(full_tokens, heads.history) && fits(heads.history);
    // A single-turn prompt (system + one user message) resumes only at its system head, or from a slot of a prompt it
    // continues, which another request never is. When it shares far more than that with a saved prompt, the shared
    // text is at the start of its user message and every request reads it again: say where it would be reused. A head
    // of one token is the BOS of a template that puts the system prompt in the first user turn (Gemma 3): nothing to move.
    const size_t shared = std::exchange(shared_len_, 0);
    if (turns.first > 1 && turns.first == turns.last && enabled() && shared < full_tokens.size() && shared >= min_boundary &&
        shared >= std::max({match_len, heads.boundary, turns.first}) + kDefaultMinEndGain) {
        std::ostringstream hint;
        hint << "the prompt shares " << shared << " tokens with a saved one, but only its system prompt and tools (" << turns.first
             << " tokens) can be saved as a shared start";
        if (heads.boundary == 0) hint << ", and only when at least " << min_boundary << " tokens long (--prefix-min-boundary)";
        hint << ". Put the text requests share in the system message";
        if (heads.boundary == 0) hint << ", or lower --prefix-min-boundary";
        report_.hint = hint.str();
        if (!hinted_) {
            hinted_ = true;
            header_print("FLM", "Prefix cache: " << report_.hint << " (logged once)");
        }
    }
    return heads;
}

bool PrefixSlotCache::fits(size_t length) {
    if (!engine_ || slot_limit() == 0 || length == 0) return false;
    flm_state* raw = api_->state_new(engine_);
    if (!raw) return false; // the engine cannot save its context
    const saved_state state(api_, raw);
    return within_budget(state.estimate_bytes(static_cast<int>(length), 0), length);
}

bool PrefixSlotCache::within_budget(size_t cost, size_t length) {
    const size_t budget = budget_bytes();
    if (cost <= budget) return true;
    // nothing this long would ever be reused, so it is said once
    if (!warned_too_big_) {
        warned_too_big_ = true;
        header_print("WARNING", "Prefix cache: a " << length << "-token prompt needs " << (cost >> 20) << " MiB, more than --prefix-cache-mb ("
                     << (budget >> 20) << " MiB); it is not saved. Raise --prefix-cache-mb to reuse prompts this long.");
    }
    return false;
}

int PrefixSlotCache::end_kv_from(const std::vector<int>& tokens, const heads_t& heads) const {
    for (const size_t head : {heads.history, heads.boundary}) {
        // resume() puts the rows before kv_from back from the engine's live context or from a self-contained slot
        // which starts with the same tokens, and matches both by tokens only. With pictures in the head the same
        // tokens can hold another picture's rows, so the end slot keeps the rows of such a head itself.
        if (head == 0 || count_image_runs(tokens, head) > 0) continue;
        for (const auto& slot : slots_table_) {
            if (slot.kv_from() == 0 && slot.tokens.size() == head && has_prefix(tokens, slot.tokens)) {
                return static_cast<int>(head);
            }
        }
    }
    return 0;
}

PrefixSlotCache::resume_t PrefixSlotCache::resume(const std::vector<int>& full_tokens, const std::vector<uint64_t>& image_hashes,
                                                  std::vector<int>& matched_tokens) {
    resume_t result;
    shared_len_ = 0;
    if (!engine_) return result;
    int best = -1;
    int best_ancestor = -1;  // slot that puts the head under `best` back, when the engine no longer holds it
    size_t match_len = 0;
    size_t best_lcp = 0;        // longest common prefix with any slot, for the miss reason and plan_heads()' hint
    bool same_prompt = false;   // a slot holds exactly this prompt (or more): nothing left to process
    bool images_differ = false;
    bool head_missing = false;
    report_.prompt_tokens = static_cast<int>(full_tokens.size());
    for (size_t i = 0; i < slots_table_.size(); i++) {
        const slot_t& slot = slots_table_[i];
        const size_t len = slot.tokens.size();
        best_lcp = std::max(best_lcp, lcp_len(full_tokens, slot.tokens));
        // strictly shorter than the prompt: at least one token must be processed to get logits
        if (len == 0 || len >= full_tokens.size() || len <= match_len) {
            if (len >= full_tokens.size() && has_prefix(slot.tokens, full_tokens)) same_prompt = true;
            continue;
        }
        if (!has_prefix(full_tokens, slot.tokens)) continue;
        // every picture the slot holds must be one of the prompt's: a picture saved without a hash could be any
        if (slot.image_hashes.size() < count_image_runs(slot.tokens, len) || slot.image_hashes.size() > image_hashes.size() ||
            !std::equal(slot.image_hashes.begin(), slot.image_hashes.end(), image_hashes.begin())) { images_differ = true; continue; }
        int ancestor = -1;
        const size_t head = static_cast<size_t>(slot.kv_from());
        if (head > 0 && lcp_len(live_tokens_, slot.tokens) < head) {
            // the rows before kv_from are not in the engine: a self-contained slot must supply them
            for (size_t j = 0; j < slots_table_.size(); j++) {
                const slot_t& other = slots_table_[j];
                if (other.kv_from() == 0 &&other.tokens.size() >= head &&
                    std::equal(slot.tokens.begin(), slot.tokens.begin() + head, other.tokens.begin())) {
                    ancestor = static_cast<int>(j);
                    break;
                }
            }
            if (ancestor < 0) { head_missing = true; continue; }
        }
        best = static_cast<int>(i);
        best_ancestor = ancestor;
        match_len = len;
    }
    shared_len_ = best_lcp;
    if (best < 0) {
        if (slots_table_.empty()) result.miss_reason = "no snapshots saved yet";
        else if (images_differ) result.miss_reason = "the images differ from the matching snapshot";
        else if (head_missing) result.miss_reason = "the snapshot's head rows are not available";
        else if (same_prompt) result.miss_reason = "the prompt is not longer than a saved one";
        else result.miss_reason = "no snapshot is a prefix of the prompt (longest common prefix " + std::to_string(best_lcp) + " tokens)";
        report_.hit = false;
        report_.miss_reason = result.miss_reason;
        return result;
    }
    slot_t& slot = slots_table_[best];
    bool restored = true;
    if (best_ancestor >= 0) {
        slot_t& anchor = slots_table_[best_ancestor];
        restored = api_->state_write_kv(engine_, anchor.state->get()) == static_cast<int>(anchor.tokens.size());
        anchor.last_used = ++clock_;
    }
    restored = restored && api_->state_write(engine_, slot.state->get()) == static_cast<int>(match_len);
    if (!restored) {
        header_print("WARNING", "Prefix snapshot of " << match_len << " tokens could not be restored, prefilling from scratch");
        forget_all();
        result.miss_reason = "the snapshot could not be restored";
        report_.miss_reason = result.miss_reason;
        return result;
    }
    slot.last_used = ++clock_;
    live_tokens_ = slot.tokens;
    matched_tokens = slot.tokens;
    header_print("FLM", "Prefix cache: resuming at " << match_len << " of " << full_tokens.size() << " tokens, from slot " << slot.id
                 << " (" << (slot.boundary ? "boundary" : "end") << ", " << slots_table_.size() << " saved)");
    report_.hit = true;
    report_.slot = slot.id;
    report_.slot_boundary = slot.boundary;
    report_.matched_tokens = static_cast<int>(match_len);
    result.resumed = true;
    result.match_len = match_len;
    return result;
}

void PrefixSlotCache::save(const std::vector<int>& tokens, const std::vector<uint64_t>& image_hashes, bool boundary, int kv_from) {
    if (!engine_ || tokens.empty() || slot_limit() == 0) {
        return;
    }
    const size_t runs = std::min(count_image_runs(tokens, tokens.size()), image_hashes.size());
    for (size_t i = 0; i < slots_table_.size(); i++) {
        slot_t& slot = slots_table_[i];
        if (slot.tokens != tokens) continue;
        if (std::equal(slot.image_hashes.begin(), slot.image_hashes.end(), image_hashes.begin(), image_hashes.begin() + runs)) {
            // same prompt, same pictures, same state: nothing to save
            slot.last_used = ++clock_;
            slot.boundary = slot.boundary || boundary;
            return;
        }
        // the same tokens with other pictures (another image of the same size): the engine now holds this one. A
        // self-contained slot also supplies the head rows of the end slots saved after it, which would get this
        // picture's rows under their own: they go too.
        boundary = boundary || slot.boundary;
        const bool parent = slot.kv_from() == 0;
        header_print("FLM", "Prefix cache: dropping slot " << slot.id << ", the same tokens with other pictures (" << tokens.size() << " tokens)");
        report_.dropped++;
        slots_table_.erase(slots_table_.begin() + static_cast<std::ptrdiff_t>(i));
        for (size_t j = 0; parent && j < slots_table_.size();) {
            const slot_t& other = slots_table_[j];
            if (static_cast<size_t>(other.kv_from()) == tokens.size() && has_prefix(other.tokens, tokens)) {
                header_print("FLM", "Prefix cache: dropping slot " << other.id << ", its head rows were in the replaced slot (" << other.tokens.size() << " tokens)");
                report_.dropped++;
                slots_table_.erase(slots_table_.begin() + static_cast<std::ptrdiff_t>(j));
            } else {
                j++;
            }
        }
        break;
    }
    if (!boundary) {
        // An end snapshot only a few tokens past a slot that already covers this prompt (a short side call on a
        // shared system prompt, the first turn of a chat) would save re-processing just those tokens, at the price
        // of a whole recurrent state, and could push out a snapshot that saves thousands. Resume from that slot.
        for (const auto& slot : slots_table_) {
            if (slot.tokens.size() < tokens.size() && tokens.size() - slot.tokens.size() < min_end_gain && has_prefix(tokens, slot.tokens) &&
                slot.image_hashes.size() <= image_hashes.size() &&
                std::equal(slot.image_hashes.begin(), slot.image_hashes.end(), image_hashes.begin())) {
                header_print("FLM", "Prefix cache: not saved, only " << tokens.size() - slot.tokens.size() << " tokens past slot " << slot.id
                             << " (needs " << min_end_gain << ", --prefix-min-gain)");
                return;
            }
        }
    }
    // an empty state of the engine's kind: it tells what a snapshot costs before the engine pays for the copy
    flm_state* raw = api_->state_new(engine_);
    if (!raw) {
        return; // the engine cannot save its context
    }
    auto state = std::make_unique<saved_state>(api_, raw);
    kv_from = std::clamp(kv_from, 0, static_cast<int>(tokens.size()));
    if (!announced_) {
        announced_ = true;
        const size_t fixed = state->estimate_bytes(0, 0);
        header_print("FLM", "Prefix cache: up to " << slot_limit() << " snapshots in " << (budget_bytes() >> 20)
                     << " MiB (a saved row costs " << (state->estimate_bytes(1, 0) - fixed) / 1024 << " KiB, a snapshot's state " << (fixed >> 20) << " MiB)");
    }
    const size_t budget = budget_bytes();
    const size_t limit = slot_limit();
    auto cost = [](const saved_state& s, size_t length, int from) { return s.estimate_bytes(static_cast<int>(length), from); };
    const size_t new_cost = cost(*state, tokens.size(), kv_from);
    if (!within_budget(new_cost, tokens.size())) {
        return;
    }

    // `e` keeps only the rows after kv_from; `b` is the self-contained slot that holds the ones before
    auto is_parent = [&](const slot_t& b, const slot_t& e) {
        return e.kv_from() > 0 && b.kv_from() == 0 && b.tokens.size() == static_cast<size_t>(e.kv_from()) && has_prefix(e.tokens, b.tokens);
    };
    // the slot that supplies the head rows of the slot being saved must survive the eviction below
    const saved_state* protected_state = nullptr;
    if (kv_from > 0) {
        for (const auto& slot : slots_table_) {
            if (slot.kv_from() == 0 && slot.tokens.size() == static_cast<size_t>(kv_from) && has_prefix(tokens, slot.tokens)) {
                protected_state = slot.state.get();
            }
        }
    }
    // `a` is superseded when a longer prompt of the same conversation was saved after it: that one can serve
    // every request `a` could except replaying `a`'s own prompt, so `a` is the cheapest thing to lose
    auto superseded_by = [&](const slot_t& a, const std::vector<int>& longer, int longer_kv_from, const std::vector<uint64_t>& longer_images) {
        return !a.boundary && longer.size() > a.tokens.size() && longer_kv_from <= a.kv_from() && has_prefix(longer, a.tokens) &&
               a.image_hashes.size() <= longer_images.size() && std::equal(a.image_hashes.begin(), a.image_hashes.end(), longer_images.begin());
    };

    // Make room, cheapest loss first:
    //   1. superseded snapshots (an older end snapshot whose newer, longer one exists), least recently used first;
    //   2. other end snapshots, least recently used first: they only hold the rows after their boundary snapshot,
    //      so losing one costs a conversation its latest history, not its whole system prompt;
    //   3. boundary snapshots, least recently used first. One is only reached once no end snapshot depends on it,
    //      so an end snapshot is never left without the boundary snapshot that holds its head rows.
    // The slot that supplies the head of the snapshot being saved is never chosen.
    auto evict_one = [&]() -> bool {
        auto drop_at = [&](size_t i, const char* why) {
            header_print("FLM", "Prefix cache: dropping slot " << slots_table_[i].id << ", " << why << " (" << slots_table_[i].tokens.size() << " tokens)");
            report_.dropped++;
            slots_table_.erase(slots_table_.begin() + i);
        };
        const size_t n = slots_table_.size();
        std::vector<bool> has_dependents(n, false);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < n; j++) {
                if (i != j && is_parent(slots_table_[i], slots_table_[j])) has_dependents[i] = true;
            }
        }
        int stale = -1, end_leaf = -1, boundary_leaf = -1;
        auto older = [&](int candidate, int current) { return current < 0 || slots_table_[candidate].last_used < slots_table_[current].last_used; };
        for (size_t i = 0; i < n; i++) {
            const auto& a = slots_table_[i];
            if (a.state.get() == protected_state || has_dependents[i]) continue;
            bool old = superseded_by(a, tokens, kv_from, image_hashes);
            for (size_t j = 0; j < n && !old; j++) {
                const auto& b = slots_table_[j];
                old = j != i && superseded_by(a, b.tokens, b.kv_from(), b.image_hashes);
            }
            if (old && older(static_cast<int>(i), stale)) stale = static_cast<int>(i);
            if (!a.boundary && older(static_cast<int>(i), end_leaf)) end_leaf = static_cast<int>(i);
            if (a.boundary && older(static_cast<int>(i), boundary_leaf)) boundary_leaf = static_cast<int>(i);
        }
        if (stale >= 0) {
            drop_at(static_cast<size_t>(stale), "a superseded snapshot");
        } else if (end_leaf >= 0) {
            drop_at(static_cast<size_t>(end_leaf), "the least recently used end snapshot");
        } else if (boundary_leaf >= 0) {
            drop_at(static_cast<size_t>(boundary_leaf), "the least recently used boundary snapshot");
        } else {
            return false;
        }
        return true;
    };
    auto total_cost = [&]() {
        size_t total = new_cost;
        for (const auto& slot : slots_table_) total += cost(*slot.state, slot.tokens.size(), slot.kv_from());
        return total;
    };
    while (!slots_table_.empty() && (total_cost() > budget || slots_table_.size() >= limit)) {
        if (!evict_one()) {
            return; // everything left is needed by this slot: do not save it
        }
    }
    if (slots_table_.size() >= limit) {
        return;
    }
    if (api_->state_read(engine_, state->get(), kv_from) != static_cast<int>(tokens.size())) {
        header_print("WARNING", "Prefix snapshot of " << tokens.size() << " tokens was read at an unexpected length, dropping it");
        return;
    }
    slot_t slot;
    slot.state = std::move(state);
    slot.tokens = tokens;
    slot.image_hashes.assign(image_hashes.begin(), image_hashes.begin() + runs);
    slot.last_used = ++clock_;
    slot.boundary = boundary;
    slot.id = next_id_++;
    header_print("FLM", "Prefix cache: saved slot " << slot.id << " (" << (boundary ? "boundary" : "end") << ", " << tokens.size() << " tokens, from row "
                 << kv_from << ", " << (new_cost >> 20) << " MiB)");
    report_.saved.push_back({slot.id, boundary, static_cast<int>(tokens.size()), kv_from, new_cost});
    slots_table_.push_back(std::move(slot));
}

// ---------------------------------------------------------------------------------------------------------------------
// spill files: the slots of an unloaded model on disk (serve --kv-spill-dir)
//
//   "FLMKVSP1", u32 format, identity, engine shape, u32 slots, then per slot:
//   u8 boundary, u64 last_used, tokens, image hashes, i32 kv_from, u64 n, n bytes of state_save, u64 hash of those bytes
//
// Values are in the host's byte order: a file is read back by the same server on the same machine.
// ---------------------------------------------------------------------------------------------------------------------
namespace {
constexpr char kSpillMagic[8] = {'F', 'L', 'M', 'K', 'V', 'S', 'P', '1'};
constexpr uint32_t kSpillFormat = 1;
/// a damaged length field must not make restore() allocate more than this for the tokens or image hashes of one slot
constexpr uint64_t kSpillMaxArray = uint64_t(1) << 26;

std::filesystem::path utf8_path(const std::string& s) { return std::filesystem::path(std::u8string(s.begin(), s.end())); }

/// \brief prefix_hash_bytes over a stream that comes in pieces of any size: the same bytes hash the same however they
///        were split (the engine's reads need not mirror its writes)
class stream_hash {
public:
    void add(const void* data, size_t bytes) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        while (bytes > 0 && fill_ > 0) {
            tail_[fill_++] = *p++;
            bytes--;
            if (fill_ == 8) { h_ = prefix_hash_bytes(tail_, 8, h_); fill_ = 0; }
        }
        const size_t whole = bytes / 8 * 8;  // full words straight from the caller's buffer
        h_ = prefix_hash_bytes(p, whole, h_);
        for (size_t i = whole; i < bytes; i++) tail_[fill_++] = p[i];
    }
    uint64_t done() const { return prefix_hash_bytes(tail_, fill_, h_); }

private:
    uint64_t h_ = 0xcbf29ce484222325ull;
    uint8_t tail_[8] = {};
    size_t fill_ = 0;
};

/// the flm_state_write_fn context of spill(): the file, and the hash and size of what the engine wrote
struct spill_sink {
    std::ofstream* out;
    stream_hash hash;
    uint64_t bytes = 0;
};
int spill_write(void* ctx, const void* data, size_t bytes) {
    auto* sink = static_cast<spill_sink*>(ctx);
    sink->hash.add(data, bytes);
    sink->bytes += bytes;
    sink->out->write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    return *sink->out ? 0 : -1;
}

/// the flm_state_read_fn context of restore(): one slot's bytes, read from the file and checked before the engine sees them
struct spill_source {
    const char* data;
    size_t left;
};
int spill_read(void* ctx, void* data, size_t bytes) {
    auto* src = static_cast<spill_source*>(ctx);
    if (bytes > src->left) return -1;
    std::memcpy(data, src->data, bytes);
    src->data += bytes;
    src->left -= bytes;
    return 0;
}

template <class T>
void put(std::ofstream& out, const T& v) { out.write(reinterpret_cast<const char*>(&v), sizeof(T)); }
template <class T>
void put_vec(std::ofstream& out, const std::vector<T>& v) {
    put(out, static_cast<uint64_t>(v.size()));
    out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
}
void put_str(std::ofstream& out, const std::string& s) { put_vec(out, std::vector<char>(s.begin(), s.end())); }

template <class T>
bool get(std::ifstream& in, T& v) { return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(T))); }
template <class T>
bool get_vec(std::ifstream& in, std::vector<T>& v) {
    uint64_t n = 0;
    if (!get(in, n) || n > kSpillMaxArray) return false;
    v.resize(static_cast<size_t>(n));
    return static_cast<bool>(in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T))));
}
bool get_str(std::ifstream& in, std::string& s) {
    std::vector<char> v;
    if (!get_vec(in, v)) return false;
    s.assign(v.begin(), v.end());
    return true;
}

/// \brief what the engine's states look like: a file of an engine with other layers or rows is not read back
std::string engine_shape(void* engine, const flm_state_api* api) {
    flm_state* raw = api->state_new(engine);
    if (!raw) return std::string();
    const saved_state probe(api, raw);
    const size_t fixed = probe.estimate_bytes(0, 0);
    std::ostringstream shape;
    shape << "api " << api->version << ", state " << fixed << " B, row " << probe.estimate_bytes(1, 0) - fixed << " B";
    return shape.str();
}
} // namespace

bool PrefixSlotCache::can_spill() const {
    return engine_ && api_ && api_->version >= 2 && api_->struct_size >= offsetof(flm_state_api, state_load) + sizeof(api_->state_load) &&
           api_->state_save && api_->state_load;
}

size_t PrefixSlotCache::max_spillable_tokens(size_t max_bytes) const {
    if (!enabled() || slots_table_.empty() || !can_spill()) return 0;
    std::vector<size_t> order(slots_table_.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const slot_t& x = slots_table_[a];
        const slot_t& y = slots_table_[b];
        if (x.boundary != y.boundary) return x.boundary;
        return x.last_used > y.last_used;
    });
    std::vector<size_t> chosen;
    size_t total = 0;
    size_t best_tokens = 0;
    for (const size_t i : order) {
        const slot_t& slot = slots_table_[i];
        const size_t cost = slot.state->estimate_bytes(static_cast<int>(slot.tokens.size()), slot.kv_from());
        bool head_kept = slot.kv_from() == 0;
        for (const size_t j : chosen) {
            const slot_t& head = slots_table_[j];
            head_kept = head_kept || (head.kv_from() == 0 && head.tokens.size() == static_cast<size_t>(slot.kv_from()) && has_prefix(slot.tokens, head.tokens));
        }
        if (!head_kept || total + cost > max_bytes) continue;
        chosen.push_back(i);
        total += cost;
        if (slot.tokens.size() > best_tokens) best_tokens = slot.tokens.size();
    }
    return best_tokens;
}

PrefixSlotCache::spill_t PrefixSlotCache::spill(const std::string& path, const std::string& identity, size_t max_bytes) const {
    spill_t result;
    if (!enabled() || slots_table_.empty()) return result;  // nothing to keep
    if (!can_spill()) { result.error = "the engine library cannot write its states (flm_state_api version 2)"; return result; }
    const std::string shape = engine_shape(engine_, api_);
    if (shape.empty()) { result.error = "the engine has no state"; return result; }

    // the shared heads first (most recently used first), then the end snapshots; an end snapshot that keeps only the rows
    // after its head goes only with the slot holding that head
    std::vector<size_t> order(slots_table_.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const slot_t& x = slots_table_[a];
        const slot_t& y = slots_table_[b];
        if (x.boundary != y.boundary) return x.boundary;
        return x.last_used > y.last_used;
    });
    std::vector<size_t> chosen;
    size_t total = 0;
    for (const size_t i : order) {
        const slot_t& slot = slots_table_[i];
        const size_t cost = slot.state->estimate_bytes(static_cast<int>(slot.tokens.size()), slot.kv_from());
        bool head_kept = slot.kv_from() == 0;
        for (const size_t j : chosen) {
            const slot_t& head = slots_table_[j];
            head_kept = head_kept || (head.kv_from() == 0 && head.tokens.size() == static_cast<size_t>(slot.kv_from()) && has_prefix(slot.tokens, head.tokens));
        }
        if (!head_kept || total + cost > max_bytes) { result.skipped++; continue; }
        chosen.push_back(i);
        total += cost;
    }
    if (chosen.empty()) { result.error = "no snapshot fits in the spill budget"; return result; }

    namespace fs = std::filesystem;
    const fs::path final_path = utf8_path(path);
    const fs::path tmp_path = utf8_path(path + ".tmp");
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) { result.error = "cannot create " + path + ".tmp"; return result; }
    out.write(kSpillMagic, sizeof(kSpillMagic));
    put(out, kSpillFormat);
    put_str(out, identity);
    put_str(out, shape);
    put(out, static_cast<uint32_t>(chosen.size()));
    for (const size_t i : chosen) {
        const slot_t& slot = slots_table_[i];
        put(out, static_cast<uint8_t>(slot.boundary ? 1 : 0));
        put(out, slot.last_used);
        put_vec(out, slot.tokens);
        put_vec(out, slot.image_hashes);
        put(out, static_cast<int32_t>(slot.kv_from()));
        // the engine's bytes go straight to the file; their count is written in front of them once known
        const auto size_at = out.tellp();
        put(out, uint64_t(0));
        spill_sink sink{&out, stream_hash(), 0};
        if (api_->state_save(slot.state->get(), spill_write, &sink) != 0 || !out) {
            result.error = out ? "the engine could not write slot " + std::to_string(slot.id) : "write failed (disk full?)";
            break;
        }
        const auto end_at = out.tellp();
        out.seekp(size_at);
        put(out, sink.bytes);
        out.seekp(end_at);
        put(out, sink.hash.done());
        result.slots++;
        result.bytes += sink.bytes;
    }
    out.close();
    std::error_code ec;
    if (result.error.empty() && !out) result.error = "write failed (disk full?)";
    if (result.error.empty()) {
        fs::rename(tmp_path, final_path, ec);
        if (ec) result.error = "cannot rename " + path + ".tmp: " + ec.message();
    }
    if (!result.error.empty()) {
        fs::remove(tmp_path, ec);
        result.skipped += result.slots;
        result.slots = 0;
        result.bytes = 0;
    }
    return result;
}

PrefixSlotCache::spill_t PrefixSlotCache::restore(const std::string& path, const std::string& identity) {
    spill_t result;
    namespace fs = std::filesystem;
    const fs::path file = utf8_path(path);
    std::error_code ec;
    if (!fs::exists(file, ec)) return result;  // nothing was spilled
    // read once: whatever happens below, the file is not used again
    struct remove_at_exit {
        fs::path p;
        ~remove_at_exit() { std::error_code e; fs::remove(p, e); }
    } cleanup{file};
    if (!can_spill() || slot_limit() == 0) { result.error = "the engine library cannot read states back, or the cache is off"; return result; }

    const uintmax_t file_bytes = fs::file_size(file, ec);
    std::ifstream in(file, std::ios::binary);
    if (ec || !in) { result.error = "cannot read " + path; return result; }
    char magic[sizeof(kSpillMagic)] = {};
    uint32_t format = 0, count = 0;
    std::string file_identity, file_shape;
    if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, kSpillMagic, sizeof(magic)) != 0 || !get(in, format) || format != kSpillFormat ||
        !get_str(in, file_identity) || !get_str(in, file_shape) || !get(in, count)) {
        result.error = "not a spill file of this FLM version";
        return result;
    }
    if (file_identity != identity) { result.error = "written for another model or settings (" + file_identity + ")"; return result; }
    if (file_shape != engine_shape(engine_, api_)) { result.error = "written by an engine with other states (" + file_shape + ")"; return result; }

    struct restored_t {
        slot_t slot;
        uint64_t used;
    };
    std::vector<restored_t> restored;
    size_t total = bytes_used();
    for (uint32_t k = 0; k < count; k++) {
        uint8_t boundary = 0;
        uint64_t used = 0, bytes = 0, hash = 0;
        int32_t kv_from = 0;
        std::vector<int> tokens;
        std::vector<uint64_t> image_hashes;
        if (!get(in, boundary) || !get(in, used) || !get_vec(in, tokens) || !get_vec(in, image_hashes) || !get(in, kv_from) || !get(in, bytes)) {
            result.error = "the file ends early";
            break;
        }
        // an end snapshot that keeps only the rows after its head is of use only next to that head
        bool head_kept = kv_from == 0;
        for (const auto& r : restored) {
            head_kept = head_kept || (r.slot.kv_from() == 0 && r.slot.tokens.size() == static_cast<size_t>(kv_from) && has_prefix(tokens, r.slot.tokens));
        }
        flm_state* raw = api_->state_new(engine_);
        if (!raw) { result.error = "the engine has no state"; break; }
        auto state = std::make_unique<saved_state>(api_, raw);
        const size_t cost = state->estimate_bytes(static_cast<int>(tokens.size()), kv_from);
        const bool room = head_kept && !tokens.empty() && slots_table_.size() + restored.size() < slot_limit() && total + cost <= budget_bytes();
        const auto at = in.tellg();
        if (at < 0 || bytes > file_bytes - static_cast<uintmax_t>(at)) { result.error = "the file ends early"; break; }
        // the bytes are checked against their hash before the engine reads them: it never parses a damaged stream
        std::vector<char> payload;
        if (room) {
            payload.resize(static_cast<size_t>(bytes));
            in.read(payload.data(), static_cast<std::streamsize>(bytes));
        } else {
            in.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
        }
        if (!in || !get(in, hash)) { result.error = "the file ends early"; break; }
        if (!room) { result.skipped++; continue; }
        bool good = prefix_hash_bytes(payload.data(), payload.size(), 0xcbf29ce484222325ull) == hash;
        if (good) {
            spill_source src{payload.data(), payload.size()};
            good = api_->state_load(raw, spill_read, &src) == static_cast<int>(tokens.size()) && src.left == 0 && state->kv_from() == kv_from;
        }
        if (!good) {
            header_print("WARNING", "Prefix cache: spilled slot of " << tokens.size() << " tokens is damaged or refused by the engine, skipped");
            result.skipped++;
            continue;
        }
        slot_t slot;
        slot.state = std::move(state);
        slot.tokens = std::move(tokens);
        slot.image_hashes = std::move(image_hashes);
        slot.boundary = boundary != 0;
        restored.push_back({std::move(slot), used});
        total += cost;
        result.bytes += bytes;
    }
    // the slots keep the order in which they were last used
    std::stable_sort(restored.begin(), restored.end(), [](const restored_t& a, const restored_t& b) { return a.used < b.used; });
    for (auto& r : restored) {
        r.slot.last_used = ++clock_;
        r.slot.id = next_id_++;
        slots_table_.push_back(std::move(r.slot));
        result.slots++;
    }
    return result;
}

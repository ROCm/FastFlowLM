/// \file prefix_slot_cache.cpp
/// \brief see prefix_slot_cache.hpp
#include "prefix_slot_cache.hpp"

#include <algorithm>
#include <cstring>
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

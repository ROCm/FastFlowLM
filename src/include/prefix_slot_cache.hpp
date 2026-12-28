/// \file prefix_slot_cache.hpp
/// \brief Token-level prefix cache over a few saved engine states, shared by every model family that can save one
/// \note The cache owns the snapshots ("slots"): each one is an opaque flm_state (what the engine cannot rewind, plus the
///       attention K/V rows after a chosen position) read out of the engine with flm_state_api::state_read. It remembers
///       which tokens each was saved after, resumes a new prompt from the longest one that is a prefix of it
///       (flm_state_api::state_write), and decides what to throw away when memory or slots run out. The engine only ever
///       holds the context it is running: it has no slot numbers, no slot count and no cache policy.
///       It does not know any model: the model wrapper hands it tokens and image hashes, and the engine.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "flm_state_api.h"

/// \brief one saved engine context: owns an opaque flm_state, freed through the engine library that made it
class saved_state {
public:
    saved_state(const flm_state_api* api, flm_state* state) : api_(api), state_(state) {}
    saved_state(saved_state&& o) noexcept : api_(o.api_), state_(o.state_) { o.state_ = nullptr; }
    saved_state(const saved_state&) = delete;
    saved_state& operator=(const saved_state&) = delete;
    ~saved_state() { if (state_) api_->state_free(state_); }
    flm_state* get() const { return state_; }
    int context_length() const { return api_->state_context_length(state_); }
    int kv_from() const { return api_->state_kv_from(state_); }
    size_t estimate_bytes(int length, int from) const { return api_->state_estimate_bytes(state_, length, from); }
private:
    const flm_state_api* api_;
    flm_state* state_;
};

/// \brief 64-bit content hash of a byte range, continuing from `seed`
uint64_t prefix_hash_bytes(const void* data, size_t bytes, uint64_t seed);

/// \brief content hash of each image of a payload, in order, so a snapshot is only reused for the same pictures
/// \note Works with any vision payload that has `images[i].grid_h / grid_w` and the concatenated pixel buffer
///       `_data__processed` (patch * patch * 3 * temporal values per grid cell).
template <class Payload>
std::vector<uint64_t> prefix_image_hashes(const Payload& payload, size_t patch, size_t temporal) {
    std::vector<uint64_t> hashes;
    const auto& pixels = payload._data__processed;
    size_t offset = 0;
    for (const auto& img : payload.images) {
        const size_t count = static_cast<size_t>(img.grid_h) * patch * static_cast<size_t>(img.grid_w) * patch * 3u * temporal;
        uint64_t h = 0xcbf29ce484222325ull ^ (static_cast<uint64_t>(img.grid_h) << 32 | static_cast<uint64_t>(img.grid_w));
        if (offset + count <= pixels.size()) {
            h = prefix_hash_bytes(pixels.data() + offset, count * sizeof(pixels[0]), h);
        }
        hashes.push_back(h);
        offset += count;
    }
    return hashes;
}

/// \brief what the prefix cache did for one request: logged, and reported to the client in `usage.flm_prefix_cache`
struct prefix_cache_report_t {
    bool valid = false;           ///< the model has a slot cache and this request went through it
    bool hit = false;             ///< the request resumed from a slot
    std::string miss_reason;      ///< why not, when it did not
    int slot = -1;                ///< id of the slot resumed from (ids are never reused)
    bool slot_boundary = false;   ///< that slot is a boundary slot (a shared head) rather than an end slot
    int matched_tokens = 0;       ///< tokens of the prompt it covered
    int prompt_tokens = 0;        ///< tokens the cache considered (the prompt without its generation prompt)
    struct saved_t {
        int slot = 0;
        bool boundary = false;
        int tokens = 0;           ///< prompt length the slot was saved after
        int kv_from = 0;          ///< first position whose K/V rows it holds
        size_t bytes = 0;
    };
    std::vector<saved_t> saved;   ///< snapshots this request added
    int dropped = 0;              ///< snapshots this request evicted
    int slots_used = 0;           ///< after the request
    int slots_max = 0;
    size_t bytes_used = 0;
    size_t bytes_budget = 0;
    std::string hint;             ///< how to make the cache serve requests like this one, when plan_heads() sees one
    bool end_snapshots = true;    ///< false: the model saves shared heads only (PrefixSlotCache::boundary_only)
};

class PrefixSlotCache {
public:
    /// \brief most snapshots --prefix-slots may ask for
    static constexpr int kMaxSlots = 32;

    /// \brief the placeholder token id of images; slots count the image runs they contain
    int image_token_id = -1;
    /// \brief a shared head shorter than this is not worth a slot: re-processing it is cheap (--prefix-min-boundary)
    static constexpr size_t kDefaultMinBoundary = 512;
    size_t min_boundary = kDefaultMinBoundary;
    /// \brief the shared heads (boundary, history) start a multiple of this many tokens in: set by a model whose prefill
    ///        computes a row the same way only when its pass starts on such a row (qwen4: 64), so a prompt resumed from a
    ///        head gives the same output as the prompt prefilled in one pass
    size_t head_align = 1;
    /// \brief an end snapshot must add at least this many tokens over a saved slot that covers its prompt (--prefix-min-gain)
    /// \note Larger: fewer snapshots saved and evicted, but a resume may re-read up to this many tokens more. Measured on 6
    ///       interleaved agents, 16 slots: 64 -> 128 -> 256 -> 512 costs +0.6% / +1.9% / +7% turn time over 64 and saves 18% /
    ///       28% / 44% fewer snapshots. 0 saves every end snapshot.
    static constexpr size_t kDefaultMinEndGain = 128;
    size_t min_end_gain = kDefaultMinEndGain;
    /// \brief save the shared heads only (the system + tools head, and the history before the last user turn), no
    ///        end-of-prompt snapshots
    /// \note For a model whose snapshot is too big to keep one per conversation turn (qwen3.8-mtp: ~160 MB of recurrent state
    ///       and 64 KB per token): it keeps its own checkpoint for a conversation that continues and uses a head slot
    ///       when another conversation ran in between.
    bool boundary_only = false;
    /// \brief the next request (one _prefix_insert) saves no end-of-prompt snapshot: set by a model for a request it knows will not be
    ///        continued; cleared when read
    bool skip_end_once = false;
    /// \brief limits while --prefix-cache-mb / --prefix-slots stay at their defaults (0 = the global defaults)
    size_t default_mib = 0;
    size_t default_slots = 0;

    /// \brief --prefix-cache-mb / --prefix-slots / --prefix-min-gain / --prefix-min-boundary (-1 = default; 0 slots = off;
    ///        min_gain 0 = no minimum; min_boundary 0 = a head of any length)
    void configure(int cache_mb, int slots, int min_gain = -1, int min_boundary_tokens = -1) {
        cache_mb_ = cache_mb;
        slots_ = slots;
        min_end_gain = min_gain >= 0 ? static_cast<size_t>(min_gain) : kDefaultMinEndGain;
        min_boundary = min_boundary_tokens >= 0 ? static_cast<size_t>(min_boundary_tokens) : kDefaultMinBoundary;
    }
    /// \brief attach the engine and the state table its library exports (nullptr api detaches); slots of a former engine are forgotten
    /// \note The engine's library exports a flm_state_api (see flm_state_api.h); without one nothing is saved.
    void attach(void* engine, const flm_state_api* api);
    bool enabled() const { return engine_ != nullptr && api_ != nullptr && slots_ != 0; }

    /// \brief result of resume()
    struct resume_t {
        bool resumed = false;      ///< the engine now holds a slot's state
        size_t match_len = 0;      ///< tokens of the prompt it covers
        std::string miss_reason;   ///< when not resumed: why no slot could serve the prompt
    };
    /// \brief resume from the longest saved prefix of `full_tokens` and write that state back into the engine
    /// \param full_tokens what the prompt leaves in the engine
    /// \param image_hashes content hash of each image of the prompt, in order
    /// \param matched_tokens set to the tokens of the slot used (what the engine now holds)
    /// \note Only slots strictly shorter than the prompt count: one token must still be processed to get logits.
    /// \note On a restore failure every slot is forgotten and resumed is false.
    resume_t resume(const std::vector<int>& full_tokens, const std::vector<uint64_t>& image_hashes, std::vector<int>& matched_tokens);

    /// \brief where the user turns of a prompt start: the first and the last marker at position 1 or later (0 = none)
    struct user_turns_t {
        size_t first = 0;
        size_t last = 0;
    };
    /// \param marker the tokens which open a user turn
    static user_turns_t find_user_turns(const std::vector<int>& tokens, const std::vector<int>& marker);

    /// \brief the shared heads of a prompt, and which of them to save in prefill passes of their own (plan_heads)
    struct heads_t {
        size_t boundary = 0;          ///< end of system + tools (the first user turn), 0 when it is before min_boundary
        size_t history = 0;           ///< start of the last user turn, 0 when it is the first one or before min_boundary
        bool save_boundary = false;   ///< prefill up to boundary first and save a boundary slot there
        bool save_history = false;    ///< prefill up to history next and save a boundary slot there too
    };
    /// \brief find the heads of a prompt and decide which of them to save while prefilling it
    /// \param turns where its user turns start (find_user_turns)
    /// \param match_len length of the slot the prompt resumed from (0 = none)
    /// \param split whether the prompt may be prefilled in parts (false while it has pictures still to read)
    /// \note A head is saved only when the prompt still has to read it and fits() says its slot is kept. The history is
    ///       saved only when the prompt before forked there (forked()) and it is at least min_end_gain tokens past the
    ///       boundary and past match_len.
    /// \note A single-turn prompt which shares much more with a saved one than its system head (shared text at the start
    ///       of the user message) gets a hint in the report, logged once: only a head can serve such prompts.
    heads_t plan_heads(const std::vector<int>& full_tokens, const user_turns_t& turns, size_t match_len, bool split);

    /// \brief whether save() keeps a self-contained slot of the given number of tokens
    /// \note save() evicts any other slot to make room for one, so it refuses one only when the cache is off or the slot
    ///       alone is bigger than --prefix-cache-mb, which is logged once.
    bool fits(size_t length);

    /// \brief read the engine's current context into a new slot; `tokens` is what the engine holds
    /// \param boundary true for a shared head: the end of system + tools, or the history before the last user turn (kv_from 0,
    ///        evicted last)
    /// \param kv_from first position whose K/V rows the slot saves (0 = self-contained)
    void save(const std::vector<int>& tokens, const std::vector<uint64_t>& image_hashes, bool boundary, int kv_from);

    /// \brief the kv_from an end-of-prompt slot should use: the longer of the prompt's heads which a self-contained slot
    ///        holds with no pictures in it, else 0
    int end_kv_from(const std::vector<int>& tokens, const heads_t& heads) const;

    /// \brief tokens whose K/V rows the engine's cache holds now (what the last request left in it)
    void set_live(const std::vector<int>& tokens) { live_tokens_ = tokens; }
    /// \brief remember the whole prompt of a request, for forked()
    void set_last_prompt(const std::vector<int>& tokens) { last_prompt_ = tokens; }
    /// \brief whether the prompt before this one holds the first length tokens of tokens and more, and tokens is not that
    ///        prompt again nor a continuation of it
    /// \note The next turn of a chat continues the prompt before, so it is no fork. An earlier turn sent again ends inside
    ///       the prompt before, so it is one: the conversation branches there.
    /// \note It only decides whether a head is worth a prefill pass of its own, never which rows a prompt reuses.
    bool forked(const std::vector<int>& tokens, size_t length) const;
    /// \param announce log that the engine's context was dropped while the slots were kept (a clear or a cancel, not a cold start)
    void clear_live(bool announce = false);

    /// \brief what the cache did since begin_report(): the lookup, the snapshots added and dropped, and how full it is
    void begin_report() { report_ = prefix_cache_report_t(); report_.valid = true; }
    prefix_cache_report_t report() const;

    /// \brief forget every slot (and the live tokens)
    void forget_all();

    size_t slot_count() const { return slots_table_.size(); }

    /// \brief largest token count held in the live context or any saved snapshot slot
    size_t max_cached_tokens() const {
        size_t best = live_tokens_.size();
        for (const auto& s : slots_table_) {
            if (s.tokens.size() > best) best = s.tokens.size();
        }
        return best;
    }

    /// \brief whether spill() can write this engine's slots: its library has state_save / state_load (flm_state_api version 2)
    bool can_spill() const;
    /// \brief longest saved snapshot token count that spill() would actually keep within max_bytes (0 if none)
    size_t max_spillable_tokens(size_t max_bytes) const;
    /// \brief result of spill() / restore()
    struct spill_t {
        int slots = 0;      ///< slots written / read back
        int skipped = 0;    ///< slots left out (over max_bytes, damaged, refused by the engine, over the cache's limits)
        size_t bytes = 0;   ///< file bytes written / read
        std::string error;  ///< what went wrong; empty with 0 slots when there was nothing to do
    };
    /// \brief write the slots to one file at `path` (written to path + ".tmp" and renamed), for a later restore()
    /// \param identity what the file is for (model, backend, settings): restore() reads it back only for the same one
    /// \param max_bytes the file holds no more than this many bytes of snapshots: the shared heads first, then the most
    ///        recently used end snapshots; an end snapshot whose head rows are in another slot goes only with that slot
    /// \note The slots stay in the cache: the caller drops the cache (with its engine) afterwards.
    spill_t spill(const std::string& path, const std::string& identity, size_t max_bytes) const;
    /// \brief read back the slots spill() wrote at `path` into this (empty) cache, then delete the file
    /// \note A file of another identity or engine shape is not read; a slot whose bytes do not hash to what spill()
    ///       recorded, or which the engine refuses, is skipped. The slots keep their order of use and their kind.
    spill_t restore(const std::string& path, const std::string& identity);

private:
    struct slot_t {
        std::unique_ptr<saved_state> state;  // what the engine held after `tokens`, with its length and kv_from
        std::vector<int> tokens;             // what the slot was saved after
        std::vector<uint64_t> image_hashes;  // content of the images inside `tokens`
        uint64_t last_used = 0;
        int id = 0;                          // told apart in logs and usage; never reused
        bool boundary = false;               // a shared head; evicted last
        /// first position whose K/V rows the slot holds
        int kv_from() const { return state->kv_from(); }
    };

    size_t bytes_used() const;
    size_t budget_bytes() const;
    size_t slot_limit() const;
    size_t count_image_runs(const std::vector<int>& tokens, size_t len) const;
    /// \brief whether a slot of the given cost in bytes fits --prefix-cache-mb; warns once when it does not
    bool within_budget(size_t cost, size_t length);

    void* engine_ = nullptr;           // the engine (causal_lm*), opaque to the cache
    const flm_state_api* api_ = nullptr;
    std::vector<slot_t> slots_table_;
    std::vector<int> live_tokens_;
    std::vector<int> last_prompt_;
    uint64_t clock_ = 0;
    int cache_mb_ = -1;
    int slots_ = -1;
    bool announced_ = false;
    bool warned_too_big_ = false;
    bool hinted_ = false;              // the plan_heads() hint was logged
    size_t shared_len_ = 0;            // longest prefix the last resume() found in common with a saved slot
    int next_id_ = 1;
    prefix_cache_report_t report_;
};

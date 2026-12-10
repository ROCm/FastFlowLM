/// \file corelib_model.cpp
#include "core/corelib_model.hpp"

#include "core/corelib_object.hpp"
#include "core/host_ops.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace flm::core {

using corelib::CorelibApi;
using corelib::CorelibRuntime;
using corelib::UniqueModel;
using corelib::UniqueModelSession;
using corelib::UniqueModelSnapshot;

struct CorelibModel::Impl {
    Impl(ModelSpec model_spec, const std::vector<std::filesystem::path>& files,
         std::shared_ptr<CorelibRuntime> owner, std::uint32_t maximum, KvCache layout)
        : spec(std::move(model_spec)),
          runtime(std::move(owner)),
          api(runtime ? runtime->api() : nullptr),
          kv_cache(layout),
          max_length(maximum) {
        if (spec.rewind != Rewind::kSeek && spec.continuation != Continuation::kAnywhere)
            throw std::invalid_argument(spec.display_name +
                                        ": a model that cannot seek has to take a pass anywhere");
        if (files.empty() || std::any_of(files.begin(), files.end(),
                                         [](const auto& file) { return file.empty(); }))
            throw std::invalid_argument(spec.display_name + " weights path is empty");
        if (!runtime || !api) throw std::invalid_argument("corelib runtime is null");
        if (!maximum || maximum > spec.context_limit)
            throw std::invalid_argument(spec.display_name + " maximum length must be in 1.." +
                                        std::to_string(spec.context_limit));

        std::cout << "[FLM] Loading " << spec.display_name << " from "
                  << files.front().filename().string() << std::endl;
        auto lease = runtime->AcquireExecution();
        std::vector<std::string> paths;
        paths.reserve(files.size());
        for (const auto& file : files) paths.push_back(file.string());
        std::vector<const char*> c_paths;
        c_paths.reserve(paths.size());
        for (const auto& path : paths) c_paths.push_back(path.c_str());
        void* raw = nullptr;
        // NULL options: the defaults (no npu_verify)
        api->Check(api->functions().create_model_from_paths(spec.corelib_name.c_str(),
                                                            c_paths.data(), c_paths.size(),
                                                            nullptr, &raw),
                   "ryzenai_corelib_create_model_from_paths");
        model = UniqueModel(api, raw);
        Recreate(maximum);
    }

    struct Saved {
        std::vector<int> history;
        /// \brief empty unless Rewind::kSnapshot
        UniqueModelSnapshot snapshot;
    };

    ModelSpec spec;
    std::shared_ptr<CorelibRuntime> runtime;
    std::shared_ptr<const CorelibApi> api;
    KvCache kv_cache;
    UniqueModel model;
    UniqueModelSession session;
    std::uint32_t capacity = 0;
    std::uint32_t max_length = 0;
    std::size_t vocab = 0;
    /// \brief every token the model holds, in order; its size is the position
    std::vector<int> history;
    std::optional<Saved> saved;
    std::vector<float> logits;
    bool poisoned = false;

    int Position() const { return static_cast<int>(history.size()); }

    void Usable() const {
        if (poisoned) throw std::runtime_error(spec.display_name + " corelib engine is poisoned");
    }

    buffer<bf16> Prefill(const std::vector<int>& ids, void* payload) {
        Usable();
        if (payload)
            throw std::invalid_argument(spec.display_name + " core does not run a vision payload");
        if (ids.empty())
            throw std::invalid_argument(spec.display_name + " request contains no token IDs");
        CheckIds(ids);
        auto lease = runtime->AcquireExecution();
        Advance(ids, true);
        return Logits();
    }

    buffer<bf16> Forward(int id) {
        Usable();
        CheckIds(std::span<const int>(&id, 1));
        auto lease = runtime->AcquireExecution();
        Advance(std::span<const int>(&id, 1), true);
        return Logits();
    }

    // Not named Rewind: inside Impl that would hide the enum of the same name.
    void RewindTo(int to) {
        Usable();
        if (to < 0 || static_cast<std::uint32_t>(to) > max_length)
            throw std::out_of_range(spec.display_name + " context length is out of range");
        if (to > Position())
            throw std::runtime_error(spec.display_name + " cannot rewind past the tokens it has run");
        if (to == Position()) return;
        auto lease = runtime->AcquireExecution();
        GoTo(std::vector<int>(history.begin(), history.begin() + to));
    }

    int Checkpoint() {
        Usable();
        if (saved && saved->history == history) return Position();
        auto lease = runtime->AcquireExecution();
        Saved next{history, {}};
        if (spec.rewind == Rewind::kSnapshot) next.snapshot = Save();
        saved = std::move(next);
        return Position();
    }

    int Restore() {
        Usable();
        if (!saved) return -1;
        if (saved->history == history) return Position();
        auto lease = runtime->AcquireExecution();
        GoTo(saved->history);
        return Position();
    }

    void Clear() {
        Usable();
        // A seekable model never reads its cache past the position, so nothing needs clearing.
        if (spec.rewind == Rewind::kSeek) {
            history.clear();
        } else {
            auto lease = runtime->AcquireExecution();
            ResetModel();
        }
        saved.reset();
    }

    void UpdateMaxLength(std::uint32_t n) {
        Usable();
        if (!n || n > spec.context_limit || n < static_cast<std::uint32_t>(Position()))
            throw std::out_of_range(spec.display_name + " maximum length is invalid");
        if (n > capacity) Grow(n);
        if (saved && n < saved->history.size()) saved.reset();
        max_length = n;
    }

private:
    void CheckIds(std::span<const int> ids) const {
        for (const int id : ids)
            if (id < 0 || static_cast<std::size_t>(id) >= vocab)
                throw std::out_of_range(spec.display_name + " token " + std::to_string(id) +
                                        " is outside the vocabulary of " + std::to_string(vocab));
    }

    /// \brief run `fresh` after every token the model holds, and keep it
    void Advance(std::span<const int> fresh, bool want_logits) {
        const auto at = history.size();
        if (at + fresh.size() > max_length)
            throw std::out_of_range(spec.display_name +
                                    " request exceeds configured context capacity");
        const auto from = PassStart(at, fresh.size());
        std::vector<std::int32_t> rows(history.begin() + static_cast<std::ptrdiff_t>(from),
                                       history.end());
        rows.insert(rows.end(), fresh.begin(), fresh.end());
        try {
            Dispatch(rows, from, want_logits);
        } catch (const corelib::CorelibError&) {
            RunAgainFromStart(fresh, want_logits);
            return;
        } catch (...) {
            Poison();
            throw;
        }
        history.insert(history.end(), fresh.begin(), fresh.end());
    }

    /// \brief after a failed pass, reset and run everything the model held plus
    ///        `fresh` again from position 0, once
    /// \note corelib fails only the call that failed, and some failures are
    ///       intermittent (PAGED_PREFILL_PREEMPTION_TIMEOUT in corelib's
    ///       docs/known-problems.md); a second failure poisons the engine.
    void RunAgainFromStart(std::span<const int> fresh, bool want_logits) {
        std::vector<std::int32_t> all(history.begin(), history.end());
        all.insert(all.end(), fresh.begin(), fresh.end());
        std::cout << "[FLM] " << spec.display_name << ": a corelib call failed; running the "
                  << all.size() << " tokens again from the start" << std::endl;
        try {
            api->Check(api->functions().model_reset(session.get()), "ryzenai_corelib_model_reset");
            history.clear();
            Dispatch(all, 0, want_logits);
        } catch (...) {
            Poison();
            throw;
        }
        history.assign(all.begin(), all.end());
    }

    /// \brief where a pass adding `rows` tokens at position `at` has to start
    std::size_t PassStart(std::size_t at, std::size_t rows) const {
        if (at == 0 || rows == 1) return at;
        switch (spec.continuation) {
        case Continuation::kAnywhere:
            return at;
        case Continuation::kFromStart:
            return 0;
        case Continuation::kFromPage:
            return capacity > kPageRows ? at - at % kPageRows : 0;
        }
        return 0;
    }

    /// \note Without a position corelib continues at the session's own, which
    ///       is all a model that cannot seek accepts.
    void Dispatch(const std::vector<std::int32_t>& rows, std::size_t from, bool want_logits) {
        ryzenai_corelib_model_value inputs[2]{};
        std::size_t input_count = 0;
        auto& ids = inputs[input_count++];
        ids.size = sizeof(ids);
        ids.name = "input_ids";
        ids.data_type = ryzenai_corelib_data_type_int32;
        ids.rank = 1;
        ids.dims[0] = static_cast<std::int64_t>(rows.size());
        ids.data = const_cast<std::int32_t*>(rows.data());
        std::int64_t position = static_cast<std::int64_t>(from);
        if (spec.rewind == Rewind::kSeek) {
            auto& at = inputs[input_count++];
            at.size = sizeof(at);
            at.name = "position";
            at.data_type = ryzenai_corelib_data_type_int64;
            at.rank = 0;
            at.data = &position;
        }
        ryzenai_corelib_model_value output{};
        output.size = sizeof(output);
        output.name = "logits";
        output.data_type = ryzenai_corelib_data_type_fp32;
        output.data = logits.data();
        output.capacity = logits.size() * sizeof(float);
        api->Check(api->functions().model_run(session.get(), "forward", inputs, input_count,
                                              want_logits ? &output : nullptr,
                                              want_logits ? 1 : 0, 0),
                   "ryzenai_corelib_model_run forward");
    }

    /// \brief make `target` the sequence the model holds, as cheaply as its state allows
    void GoTo(std::vector<int> target) {
        const bool prefix = target.size() <= history.size() &&
                            std::equal(target.begin(), target.end(), history.begin());
        if (spec.rewind == Rewind::kSeek && prefix) {
            history = std::move(target);
            return;
        }
        if (saved && saved->snapshot && saved->history == target) {
            Load(saved->snapshot);
            history = std::move(target);
            return;
        }
        ResetModel();
        if (!target.empty()) Advance(target, false);
    }

    /// \note The capacity is fixed for a session's life, so a larger one is a
    ///       new session of the same model.
    void Grow(std::uint32_t n) {
        auto lease = runtime->AcquireExecution();
        UniqueModelSnapshot current;
        if (spec.rewind == Rewind::kSnapshot && !history.empty()) current = Save();
        Recreate(n);
        if (current) {
            Load(current);
        } else if (!history.empty()) {
            auto replay = std::move(history);
            history.clear();
            Advance(replay, false);
        }
    }

    void Recreate(std::uint32_t n) {
        ryzenai_corelib_model_session_options options{};
        options.size = sizeof(options);
        options.max_sequence_length = static_cast<std::int64_t>(n);
        options.kv_cache_bits = kv_cache == KvCache::k8Bit ? 8 : 0;
        void* raw = nullptr;
        try {
            api->Check(api->functions().model_create_session(model.get(), &options, &raw),
                       "ryzenai_corelib_model_create_session");
        } catch (const std::exception& error) {
            if (kv_cache != KvCache::k8Bit) throw;
            throw std::runtime_error(spec.display_name + " has no 8-bit KV cache here (" +
                                     error.what() + "); run it with a 16-bit one");
        }
        UniqueModelSession created(api, raw);
        ryzenai_corelib_model_metadata info{};
        info.size = sizeof(info);
        api->Check(api->functions().model_get_metadata(created.get(), &info),
                   "ryzenai_corelib_model_get_metadata");
        if (info.vocab_size <= 0 || info.context_length < static_cast<std::int64_t>(n))
            throw std::runtime_error(spec.display_name + " model_metadata is vocab " +
                                     std::to_string(info.vocab_size) + " context " +
                                     std::to_string(info.context_length) +
                                     "; this engine needs vocab > 0 and context >= " +
                                     std::to_string(n));
        session = std::move(created);
        capacity = static_cast<std::uint32_t>(info.context_length);
        vocab = static_cast<std::size_t>(info.vocab_size);
        logits.resize(vocab);
    }

    UniqueModelSnapshot Save() {
        void* raw = nullptr;
        api->Check(api->functions().model_state_save(session.get(), &raw),
                   "ryzenai_corelib_model_state_save");
        return UniqueModelSnapshot(api, raw);
    }

    /// \note corelib leaves the session reset when a restore fails partway, which
    ///       no history here describes.
    void Load(const UniqueModelSnapshot& snapshot) {
        try {
            api->Check(api->functions().model_state_restore(session.get(), snapshot.get()),
                       "ryzenai_corelib_model_state_restore");
        } catch (...) {
            Poison();
            throw;
        }
    }

    void ResetModel() {
        try {
            api->Check(api->functions().model_reset(session.get()), "ryzenai_corelib_model_reset");
        } catch (...) {
            Poison();
            throw;
        }
        history.clear();
    }

    void Poison() {
        poisoned = true;
        history.clear();
        saved.reset();
    }

    buffer<bf16> Logits() const {
        buffer<bf16> out(vocab);
        F32ToBf16(logits,
                  std::span<std::uint16_t>(reinterpret_cast<std::uint16_t*>(out.data()), vocab));
        return out;
    }
};

CorelibModel::CorelibModel(ModelSpec spec, std::vector<std::filesystem::path> weights,
                           std::shared_ptr<corelib::CorelibRuntime> runtime,
                           std::uint32_t max_length, KvCache kv_cache)
    : impl_(std::make_unique<Impl>(std::move(spec), weights, std::move(runtime), max_length,
                                   kv_cache)) {}

CorelibModel::~CorelibModel() = default;

buffer<bf16> CorelibModel::forward(int id) { return impl_->Forward(id); }

buffer<bf16> CorelibModel::prefill(std::vector<int>& ids, void* payload) {
    return impl_->Prefill(ids, payload);
}

void CorelibModel::set_context_length(int length) { impl_->RewindTo(length); }

// An ABI shim, not a capability: load_weights is pure virtual in the frozen
// causal_lm.hpp, and corelib packs this engine's weights from the file itself.
void CorelibModel::load_weights(Q4NX&) {
    impl_->Usable();
    throw std::runtime_error(impl_->spec.display_name + " core weights are loaded by corelib");
}

void CorelibModel::update_max_length(std::uint32_t max_length) {
    impl_->UpdateMaxLength(max_length);
}

void CorelibModel::clear_context() { impl_->Clear(); }

buffer<bf16> CorelibModel::get_k_cache(int, int) {
    throw std::runtime_error(impl_->spec.display_name + " core does not expose the KV cache");
}

buffer<bf16> CorelibModel::get_v_cache(int, int) {
    throw std::runtime_error(impl_->spec.display_name + " core does not expose the KV cache");
}

int CorelibModel::get_current_context_length() {
    impl_->Usable();
    return impl_->Position();
}

int CorelibModel::checkpoint() { return impl_->Checkpoint(); }

int CorelibModel::restore() { return impl_->Restore(); }

bool CorelibModel::poisoned() const noexcept { return impl_ && impl_->poisoned; }

}  // namespace flm::core

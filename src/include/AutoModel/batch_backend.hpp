/// \file batch_backend.hpp
/// \brief What a backend registered with BackendFeature::kChatBatch implements besides ModelBackend
/// \note Kept apart from ModelBackend on purpose. ModelBackend's defaults describe the
///       FastFlowLM NPU engines, which run one conversation at a time, so a batch is
///       not a rule for driving every engine: it is an interface of its own, which a
///       backend that runs batches derives from as well. A frontend finds it with
///       dynamic_cast, and a backend without it has nothing of a batch in it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace flm::backend {

/// \brief one conversation of a batch (BatchBackend::run_batch)
struct BatchRow {
    /// \brief its whole prompt
    std::vector<int> tokens;
    /// \brief what the engine's prefill() takes with these tokens, or null
    void* payload = nullptr;
};

/// \brief chooses the token a row of a batch goes on with
/// \param row its index in the batch
/// \param logits the logits after the row's last token, valid during the call
/// \param count how many there are: the engine's vocabulary
/// \return the token, or nothing to end the row, which is then asked no more
using BatchPick = std::function<std::optional<int>(std::size_t row, const float* logits, std::size_t count)>;

/// \brief what a batch took, in nanoseconds
struct BatchTimes {
    /// \brief the prompts of every row
    std::uint64_t prefill = 0;
    /// \brief everything after the prompts
    std::uint64_t decode = 0;
};

/// \brief the engine side of a batch of conversations
class BatchBackend {
public:
    virtual ~BatchBackend() = default;

    /// \brief the most conversations run_batch() takes as the rows of one batch; 0 when
    ///        what is installed cannot run one after all
    virtual std::size_t batch_rows() const = 0;

    /// \brief Run prompts of one length together, each row to the end `pick` gives it
    /// \note The batch is its own: it leaves the conversation the engine holds as it is.
    virtual BatchTimes run_batch(const std::vector<BatchRow>& rows, const BatchPick& pick) = 0;
};

}  // namespace flm::backend

/// \file script.hpp
/// \brief First caller: a serially driven, deterministic fork/join, not a production scheduler.
#pragma once
#include "fake.hpp"

namespace fixture {
// All injected providers in this script drain at complete(). A busy or lost device
// needs a quarantine protocol and is deliberately not a successful test execution.
inline Outcome exercise(const Plan& p, const Opened& b, Providers providers, Invocation& call, bool reverse) {
    if (call.decision == Decision::cancelled) return {Error::cancelled};
    if (call.decision != Decision::open) return {Error::closed};
    struct Step {
        Provider& provider;
        Bytes lease;
        Submission submission{Error::declined};
        bool pending = false;
    };
    std::vector<Step> jobs;
    std::vector<Visibility> deps;
    auto launch = [&](size_t index) {
        auto& job = jobs.at(index);
        job.submission = job.provider.submit(job.lease, call.key, deps);
        job.pending = job.submission.error == Error::ok;
        if (job.pending && job.submission.ticket != Ticket{call.key, p.steps[index].op}) return Error::stale;
        return job.submission.error;
    };
    auto drain = [&](Step& job) {
        const auto err = job.provider.complete(job.submission.ticket);
        CHECK(err == Error::ok || err == Error::failed);
        job.pending = false;
        return err;
    };
    auto execute = [&]() -> Outcome {
        auto err = admit(p, b, providers);
        if (err != Error::ok) return {err};
        for (const auto& step : p.steps) {
            auto& provider = providers.for_op(step.op);
            const auto need = provider.probe(p, step, b.views);
            auto loan = provider.borrow(p, step, b.views);
            if (loan.error != Error::ok) return {loan.error};
            jobs.push_back({provider, loan.lease});
            if (loan.extra > need.extra) return {Error::budget};
        }
        if (jobs.size() == 3) {
            for (auto i : {0, 1}) {
                if (call.decision == Decision::cancelled) return {Error::cancelled};
                err = launch(i);
                if (err != Error::ok) return {err};
            }
            for (auto i : {reverse ? 1 : 0, reverse ? 0 : 1}) {
                auto& job = jobs[i];
                err = drain(job);
                if (err != Error::ok) return {err};
                for (auto id : p.steps[i].outputs) {
                    auto receipt = job.provider.acquire(job.submission.ticket, get(b.views, id).bytes, Reader::join);
                    if (receipt.error != Error::ok) return {receipt.error};
                    deps.push_back(receipt);
                }
            }
        }
        if (call.decision == Decision::cancelled) return {Error::cancelled};
        err = launch(jobs.size() - 1);
        if (err != Error::ok) return {err};
        auto& last = jobs.back();
        err = drain(last);
        if (err != Error::ok) return {err};
        auto y = last.provider.acquire(last.submission.ticket, get(b.views, Id::y).bytes, Reader::host);
        if (y.error != Error::ok) return {y.error};
        if (y.ticket != last.submission.ticket || y.reader != Reader::host || y.bytes != get(b.views, Id::y).bytes)
            return {Error::invisible};
        auto result = std::make_shared<std::vector<float>>(Bytes{p.rows.valid} * p.shape.d);
        auto src = bytes(b, Id::y);
        const Bytes row = Bytes{p.shape.d} * 4;
        for (Count i = 0; i < p.rows.valid; ++i)
            std::memcpy(result->data() + Bytes{i} * p.shape.d, src.data() + i * get(b.views, Id::y).pitch, row);
        return {Error::ok, result};
    };
    auto out = execute();
    for (auto& j : jobs) if (j.pending) drain(j);
    for (auto it = jobs.rbegin(); it != jobs.rend(); ++it) CHECK(it->provider.release(it->lease) == Error::ok);
    if (!call.decide(out.error == Error::ok ? Decision::published : Decision::discarded)) return {Error::cancelled};
    return out;
}
inline Outcome scripted(const Plan& p, const Opened& b, Providers providers, Invocation& call) {
    return exercise(p, b, providers, call, false);
}

enum class CancelAt { before, submitted, joined };
struct Rig {
    Tensors data = tensors(2);
    Plan plan = recipe(data.shape, data.rows, budget);
    Opened bound = open_fixture(data.sources(), budget);
    Fake gpu{bound.memory, false, {1, Sync::coherent}};
    Fake other{bound.memory, true, {4, Sync::explicit_sync}};
    Invocation request{{1, 2, 1, 7}};
    Outcome output{Error::closed};
    bool reverse = false;

    Outcome run(bool solo = false) {
        output = exercise(plan, bound, {gpu, solo ? gpu : other}, request, reverse);
        return output;
    }
    void check_result() {
        CHECK(output.y && request.decision == Decision::published);
        compare(data, bound, *output.y, false);
    }
    void cancel(CancelAt when) {
        if (when == CancelAt::before) CHECK(request.decide(Decision::cancelled));
        if (when == CancelAt::submitted)
            gpu.on_submit = [&](Op) { CHECK(request.decide(Decision::cancelled)); };
        if (when == CancelAt::joined)
            gpu.on_finish = [&](Op op) { if (op == Op::combine) CHECK(request.decide(Decision::cancelled)); };
    }
};
} // namespace fixture

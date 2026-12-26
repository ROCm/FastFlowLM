/// \file script.hpp
/// \brief First caller: a serially driven, deterministic fork/join, not a production scheduler.
#pragma once
#include "fake.hpp"

namespace fixture {
// Only copy an acquired host interval, while its producer lease is still held.
inline Error snapshot(Provider& provider, Ticket t, const Opened& b, Id id, Snapshot& dest) {
    const auto& v = get(b.views, id);
    auto receipt = provider.acquire(t, v.bytes, Reader::host);
    if (receipt.error != Error::ok) return receipt.error;
    if (receipt.ticket != t || receipt.reader != Reader::host || receipt.bytes != v.bytes) return Error::invisible;
    auto result = std::make_shared<std::vector<float>>(Bytes{v.axes.x} * v.axes.y);
    auto src = bytes(b, id);
    for (Count i = 0; i < v.axes.y; ++i)
        std::memcpy(result->data() + Bytes{i} * v.axes.x, src.data() + i * v.pitch, Bytes{v.axes.x} * 4);
    dest = result;
    return Error::ok;
}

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
    auto drain = [](Step& job) {
        auto err = job.provider.complete(job.submission.ticket, Wait::poll);
        if (err == Error::busy) err = job.provider.complete(job.submission.ticket, Wait::drain);
        job.pending = err != Error::ok && err != Error::failed;
        return err;
    };
    auto execute = [&]() -> Outcome {
        auto err = admit(p, b, providers);
        if (err != Error::ok) return {err};
        Outcome result{Error::ok};
        jobs.reserve(p.steps.size());
        deps.reserve(3);
        for (const auto& step : p.steps) {
            auto& provider = providers.for_op(step.op);
            const auto need = provider.probe(p, step, b.views);
            if (need.error != Error::ok) return {need.error};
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
                if (call.decision == Decision::cancelled) return {Error::cancelled};
                for (auto id : p.steps[i].outputs) {
                    if (p.tap == Tap::branches) {
                        auto& dst = id == Id::s ? result.s : id == Id::g ? result.g : result.r;
                        err = snapshot(job.provider, job.submission.ticket, b, id, dst);
                        if (err != Error::ok) return {err};
                    }
                    auto receipt = job.provider.acquire(job.submission.ticket, get(b.views, id).bytes, Reader::join);
                    if (receipt.error != Error::ok) return {receipt.error};
                    if (receipt.ticket != job.submission.ticket || receipt.reader != Reader::join ||
                        receipt.bytes != get(b.views, id).bytes) return {Error::invisible};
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
        if (call.decision == Decision::cancelled) return {Error::cancelled};
        err = snapshot(last.provider, last.submission.ticket, b, Id::y, result.y);
        if (err != Error::ok) return {err};
        return result;
    };
    auto out = execute();
    // A cancellation suppresses publication, not the diagnosis of a drained fault.
    for (auto& job : jobs) {
        if (!job.pending) continue;
        auto err = drain(job);
        if (err != Error::ok) out = {err};
    }
    // A provider violating the blocking drain guarantee cannot be safely released.
    if (std::ranges::none_of(jobs, &Step::pending)) {
        for (auto it = jobs.rbegin(); it != jobs.rend(); ++it) {
            auto err = it->provider.release(it->lease);
            if (err != Error::ok) out = {err};
        }
    }
    if (out.error != Error::ok) call.decide(Decision::discarded);
    else if (!call.decide(Decision::published)) return {Error::cancelled};
    return out;
}
inline Outcome scripted(const Plan& p, const Opened& b, Providers providers, Invocation& call) {
    return exercise(p, b, providers, call, false);
}

// Verbatim child suite: providers and owner are supplied independently.
inline void conformance(OpenRegion& open, MakeGpu& gpu, MakeShared& shared, ExecuteH1& run) {
    for (bool dense : {false, true}) {
        for (auto rows : {1u, 2u, 3u, 4u, 5u, 65u, 512u}) {
            auto data = tensors(rows, dense);
            auto p = recipe(data.shape, data.rows, budget);
            if (!dense) p.tap = Tap::branches;
            auto bound = open(data.sources(), budget);
            CHECK(bound.error == Error::ok);
            auto a = gpu(bound.memory);
            auto b = shared(bound.memory, {4, Sync::explicit_sync});
            Invocation request{{1, 2, 1, 7}};
            auto out = run(p, bound, {*a, *b}, request);
            CHECK(out.error == Error::ok && out.y && request.decision == Decision::published);
            compare(data, out, !dense);
            CHECK(run(p, bound, {*a, *b}, request).error == Error::closed);
        }
    }
}

enum class CancelAt { before, first, submitted, joined };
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
        compare(data, output, plan.tap == Tap::branches);
        CHECK(dynamic_cast<Arena&>(*bound.memory).intact(data));
    }
    void cancel(CancelAt when) {
        if (when == CancelAt::before) CHECK(request.decide(Decision::cancelled));
        if (when == CancelAt::first)
            other.on_submit = [&](Op) { CHECK(request.decide(Decision::cancelled)); };
        if (when == CancelAt::submitted)
            gpu.on_submit = [&](Op) { CHECK(request.decide(Decision::cancelled)); };
        if (when == CancelAt::joined)
            gpu.on_finish = [&](Op op) { if (op == Op::combine) CHECK(request.decide(Decision::cancelled)); };
    }
};
// Toy mutable groups stay outside the pure region. No actual multi-lane service.
enum class Mode { h1, tasks, speculation };
struct Session {
    std::map<Bytes, Bytes> owners;
    Error run(Rig& r, Mode mode, Bytes state_root) {
        if (mode != Mode::h1) return Error::unsupported;
        const Bytes id = r.request.key.request;
        if (owners.contains(state_root) && owners.at(state_root) != id) return Error::access;
        auto out = r.run();
        if (out.y) owners[state_root] = id;
        return out.error;
    }
};
} // namespace fixture

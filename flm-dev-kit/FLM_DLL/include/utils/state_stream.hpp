// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file state_stream.hpp
/// \brief state_out / state_in: the byte stream an engine's state_save writes and its state_load reads, over the
///        caller's callbacks (flm_state_api.h)
/// \note Values go out in the host's byte order and sizes: a stream is read back by the same library on the same
///       machine (the caller checks it is the same model and build). A failed call makes every later one a no-op, so
///       a writer checks ok() once at the end.
#pragma once
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "flm_state_api.h"
#include "buffer.hpp"

class state_out {
public:
    state_out(flm_state_write_fn fn, void* ctx) : fn_(fn), ctx_(ctx) {}
    bool ok() const { return ok_; }

    state_out& raw(const void* data, size_t bytes) {
        if (ok_ && bytes > 0) ok_ = fn_(ctx_, data, bytes) == 0;
        return *this;
    }
    template <class T>
    state_out& pod(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        return raw(&value, sizeof(T));
    }
    template <class T>
    state_out& vec(const std::vector<T>& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        return pod(static_cast<uint64_t>(v.size())).raw(v.data(), v.size() * sizeof(T));
    }
    template <class T>
    state_out& buf(const buffer<T>& b) {
        return pod(static_cast<uint64_t>(b.size())).raw(b.size() ? b.data() : nullptr, b.size() * sizeof(T));
    }

private:
    flm_state_write_fn fn_;
    void* ctx_;
    bool ok_ = true;
};

class state_in {
public:
    /// \brief one array of a stream is never larger than this (a damaged size field would otherwise allocate it)
    static constexpr uint64_t kMaxArrayBytes = uint64_t(1) << 36;

    state_in(flm_state_read_fn fn, void* ctx) : fn_(fn), ctx_(ctx) {}
    bool ok() const { return ok_; }
    /// \brief mark the stream as not what was expected (a wrong tag, a shape the engine does not have)
    void fail() { ok_ = false; }

    state_in& raw(void* data, size_t bytes) {
        if (ok_ && bytes > 0) ok_ = fn_(ctx_, data, bytes) == 0;
        return *this;
    }
    template <class T>
    state_in& pod(T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        return raw(&value, sizeof(T));
    }
    /// \brief read a value and fail unless it is `expected`
    template <class T>
    state_in& expect(const T& expected) {
        T value{};
        pod(value);
        if (ok_ && std::memcmp(&value, &expected, sizeof(T)) != 0) ok_ = false;
        return *this;
    }
    template <class T>
    state_in& vec(std::vector<T>& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        const uint64_t n = count(sizeof(T));
        if (!ok_) return *this;
        v.resize(static_cast<size_t>(n));
        return raw(v.data(), v.size() * sizeof(T));
    }
    template <class T>
    state_in& buf(buffer<T>& b) {
        const uint64_t n = count(sizeof(T));
        if (!ok_) return *this;
        b = n ? buffer<T>(static_cast<size_t>(n)) : buffer<T>();
        return raw(n ? b.data() : nullptr, static_cast<size_t>(n) * sizeof(T));
    }

private:
    uint64_t count(size_t element) {
        uint64_t n = 0;
        pod(n);
        if (ok_ && n > kMaxArrayBytes / element) ok_ = false;
        return ok_ ? n : 0;
    }

    flm_state_read_fn fn_;
    void* ctx_;
    bool ok_ = true;
};

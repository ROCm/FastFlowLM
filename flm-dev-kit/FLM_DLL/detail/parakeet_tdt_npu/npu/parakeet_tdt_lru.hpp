// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_lru.hpp
/// \brief A map that keeps only its `cap` most recently used entries (the instruction sequences made per shape).
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>

namespace parakeet_tdt_lru {

template <class K, class V>
class cache {
public:
    explicit cache(size_t cap) : cap_(cap) {}

    /// the entry of k (and marks it as just used), or nullptr
    V* find(const K& k) {
        auto it = m_.find(k);
        if (it == m_.end()) return nullptr;
        it->second.used = ++clock_;
        return &it->second.v;
    }

    /// stores v under k; when full, first drops the least recently used entry
    V& put(const K& k, V v) {
        m_.erase(k);
        if (m_.size() >= cap_) drop_oldest();
        return m_.emplace(k, entry{std::move(v), ++clock_}).first->second.v;
    }

    void erase(const K& k) { m_.erase(k); }
    size_t size() const { return m_.size(); }

private:
    struct entry {
        V v;
        uint64_t used;
    };

    void drop_oldest() {
        auto oldest = m_.begin();
        for (auto it = m_.begin(); it != m_.end(); ++it)
            if (it->second.used < oldest->second.used) oldest = it;
        if (oldest != m_.end()) m_.erase(oldest);
    }

    size_t cap_;
    uint64_t clock_ = 0;
    std::map<K, entry> m_;
};

}  // namespace parakeet_tdt_lru

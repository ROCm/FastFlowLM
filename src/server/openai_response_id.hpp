/// \file openai_response_id.hpp
/// \brief Opaque hexadecimal identifiers for OpenAI responses
#pragma once

#include <cstddef>
#include <random>
#include <string>

namespace flm::openai {
inline std::string random_id(const char* prefix, std::size_t hex_digits) {
    static thread_local auto generator = [] {
        std::random_device random;
        std::seed_seq seed{random(), random(), random(), random()};
        return std::mt19937(seed);
    }();
    std::uniform_int_distribution<unsigned int> digit(0, 15);
    std::string id(prefix);
    for (std::size_t i = 0; i < hex_digits; ++i) {
        id += "0123456789abcdef"[digit(generator)];
    }
    return id;
}
}  // namespace flm::openai

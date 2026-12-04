/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file streaming_ostream_openai.hpp
 * \brief Custom ostream for streaming
 * \author FastFlowLM Team
 * \date 2025-06-24
 *  \version 0.9.24
 */
#pragma once

#include <chrono>
#include <functional>
#include <ostream>
#include <streambuf>
#include <string>
#include <utility>
#include <nlohmann/json.hpp>
#include "openai_response_id.hpp"
#include "wstream_buf.hpp"

using json = nlohmann::ordered_json;


// v1/completions
///@brief Custom streambuf that captures tokens and sends them immediately
///@note The packet is sent every std::flush, but only when UTF-8 sequences are complete
class streaming_buf_openai : public std::streambuf {
public:
    ///@brief StreamCallback
    using StreamCallback = std::function<void(const std::string&, bool)>;
    
    ///@param model the model name reported to the client
    ///@param callback receives each server-sent event
    ///@param include_usage stream_options.include_usage: send usage in its own chunk before [DONE]
    streaming_buf_openai(const std::string& model, StreamCallback callback, bool include_usage)
        : model_name(model), stream_callback(std::move(callback)), include_usage(include_usage),
          stream_id(flm::openai::random_id("cmpl-", 24)),
          created(std::chrono::duration_cast<std::chrono::seconds>(
              std::chrono::system_clock::now().time_since_epoch()).count()),
          system_fingerprint(flm::openai::random_id("fp_", 16)) {}

protected:
    ///@brief Called when buffer is full or flush is requested
    ///@param ch the character
    ///@return the character
    int_type overflow(int_type ch) override {
        if (ch != traits_type::eof()) {
            buffer += static_cast<char>(ch);
        }
        return ch;
    }
    
    ///@brief Called when stream is flushed
    ///@return 0
    int sync() override {
        flush_complete_utf8_sequences();
        return 0;
    }

public:
    ///@brief Call this when generation is complete
    void finalize(const char* finish_reason, const json& usage) {
        // Send the remaining content but not an incomplete UTF-8 sequence at
        // its end: a generation cut off by the length limit or a cancel can
        // stop partway through a multi-byte character, the missing bytes will
        // never come, and invalid UTF-8 makes json::dump() throw
        flush_complete_utf8_sequences();
        buffer.clear();
        send_choice("", finish_reason);
        if (include_usage) {
            send_chunk(json::array(), usage);
        }
        stream_callback("data: [DONE]\n\n", true);
    }
 

private:
    ///@brief Flush only complete UTF-8 sequences
    void flush_complete_utf8_sequences() {
        if (buffer.empty()) return;
        
        std::string complete_content;
        size_t pos = 0;
        
        // Process complete UTF-8 sequences
        while (pos < buffer.size()) {
            const int len = utf8_char_len(reinterpret_cast<const unsigned char*>(buffer.data()) + pos, buffer.size() - pos);
            if (len == 0) {
                // Not part of a well-formed character (e.g. a character's first byte followed by
                // another token): skip it, json::dump() would throw on it
                pos++;
                continue;
            }
            if (len < 0) {
                // Incomplete sequence, stop here
                break;
            }
            const size_t seq_len = (size_t)len;
            
            // Add complete sequence to output
            complete_content.append(buffer, pos, seq_len);
            pos += seq_len;
        }
        
        // Send complete sequences if any
        if (!complete_content.empty()) {
            send_choice(complete_content, nullptr);
        }
        
        // Remove processed bytes from buffer
        if (pos > 0) {
            buffer.erase(0, pos);
        }
    }
    
    void send_choice(const std::string& text, const json& finish_reason) {
        send_chunk(json::array({{
            {"text", text},
            {"index", 0},
            {"logprobs", nullptr},
            {"finish_reason", finish_reason}
        }}), nullptr);
    }

    void send_chunk(json choices, const json& usage) {
        json response = {
            {"id", stream_id},
            {"object", "text_completion"},
            {"created", created},
            {"system_fingerprint", system_fingerprint},
            {"model", model_name},
            {"choices", std::move(choices)}
        };
        if (include_usage) {
            response["usage"] = usage;
        }

        stream_callback("data: " + response.dump() + "\n\n", false);
    }
    

    ///@brief Buffer
    std::string buffer;
    ///@brief Model name
    std::string model_name;
    ///@brief Stream callback
    StreamCallback stream_callback;
    ///@brief Whether the client asked for usage, see stream_options.include_usage
    bool include_usage;
    ///@brief Stream ID
    std::string stream_id;
    std::chrono::seconds::rep created;
    std::string system_fingerprint;
};

///@brief Custom ostream for streaming
///@param model the model
///@param callback the callback
///@return the streaming ostream
class streaming_ostream_openai : public std::ostream {
public:
    streaming_ostream_openai(const std::string& model, streaming_buf_openai::StreamCallback callback, bool include_usage)
        : std::ostream(&buf), buf(model, std::move(callback), include_usage) {}
    
    ///@brief Finalize the completion
    void finalize(const char* finish_reason, const json& usage) {
        buf.finalize(finish_reason, usage);
    }

private:
    ///@brief Buffer
    streaming_buf_openai buf;
};

/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file server.hpp
 * \brief WebServer class and related declarations
 * \author FastFlowLM Team
 * \date 2025-06-24
 *  \version 0.9.24
 */
#pragma once
#include "http_server.hpp"
#include "program_args.hpp"
#include "model_downloader.hpp"
#include "streaming_ostream.hpp"
#include "multipart.hpp"

// Forward declarations
class model_list;

///@brief create lm server
///@param models the model list
///@param downloader the downloader
///@param default_tag the default tag
///@param port the port to listen on, default is 52625, same with the ollama server
///@return the server
std::unique_ptr<WebServer> create_lm_server(model_list& models, ModelDownloader& downloader, program_args_t& args,
                                            flm_rt::device* npu_device);

/// Validate --auto-model / --auto-models against the model catalog; throws std::invalid_argument on error.
std::vector<std::string> validate_auto_model_config(const model_list& models, const program_args_t& args,
                                                    int effective_ctx_length);


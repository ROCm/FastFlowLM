#pragma once

#include <stdexcept>
#include <string>
#include <utility>

class ModelRequestError final : public std::runtime_error {
public:
	/// \param type the OpenAI error type: "model_error", or "invalid_request_error" when the request itself is at fault
	ModelRequestError(int http_code, bool session_cleared, std::string message,
	                  std::string type = "model_error", std::string param = {})
	    : std::runtime_error(std::move(message)),
	      http_code_(http_code),
	      session_cleared_(session_cleared),
	      type_(std::move(type)),
	      param_(std::move(param)) {}
	int http_code() const noexcept { return http_code_; }
	bool session_cleared() const noexcept { return session_cleared_; }
	const std::string& type() const noexcept { return type_; }
	const std::string& param() const noexcept { return param_; }
private:
	int http_code_;
	bool session_cleared_;
	std::string type_;
	std::string param_;
};

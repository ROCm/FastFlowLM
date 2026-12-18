/// \file chat_template.hpp
/// \brief Shared Qwen4 template preparation for FLM's Minja renderer.
#pragma once

#include <string>
#include <string_view>

namespace flm::qwen4 {

inline void prepare_chat_template(std::string& source) {
    // Minja lacks Jinja's attribute sort. Positions already index the call IDs,
    // so visit them in order and preserve the arrival order of tied results.
    constexpr std::string_view sort_tool_results =
        "{%- set order.pending = order.pending | sort(attribute='position') -%}";
    const auto sort_start = source.find(sort_tool_results);
    if (sort_start != std::string::npos) {
        source.replace(sort_start, sort_tool_results.size(),
            R"jinja({%- set sorted = namespace(items=[]) -%}
{%- for position in range(order.call_ids | length) -%}
    {%- for item in order.pending -%}
        {%- if item.position == position -%}
            {%- set sorted.items = sorted.items + [item] -%}
        {%- endif -%}
    {%- endfor -%}
{%- endfor -%}
{%- set order.pending = sorted.items -%})jinja");
    }
}

} // namespace flm::qwen4

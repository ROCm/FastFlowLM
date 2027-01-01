#include "anthropic_request.hpp"
#include "protocol_anthropic.hpp"
#include <cstdio>
#include "minja/chat-template.hpp"

int test_anthropic() {
    using namespace flm::anthropic;
    int failures = 0;
    auto check = [&](bool ok, const char* label) {
        if (!ok) { std::printf("FAIL Messages: %s\n",label); ++failures; }
    };
    auto input = json::parse(R"({"model":"m","max_tokens":2048,"system":[{"type":"text","text":"guide"}],
      "thinking":{"type":"enabled","budget_tokens":1024},
      "tools":[{"name":"f","input_schema":{"type":"object"}}],
      "tool_choice":{"type":"any","disable_parallel_tool_use":true},
      "messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AQ=="}}]},
        {"role":"assistant","content":[{"type":"thinking","thinking":"history","signature":""},
          {"type":"tool_use","id":"a","name":"f","input":{"x":1}},{"type":"tool_use","id":"b","name":"f","input":{"x":2}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"b","content":"B"},{"type":"tool_result","tool_use_id":"a","content":"A"}]}]})");
    auto r = convert(input);
    const auto& msgs = r.chat.at("messages");
    check(r.thinking_budget==1024 && r.chat.at("max_tokens")==2048, "separate budgets");
    check(msgs[0]["content"]=="guide" && msgs[1]["content"][0]["image_url"]["url"]=="data:image/png;base64,AQ==","system and image");
    check(msgs[2]["reasoning_content"]=="history" && msgs[3]["tool_call_id"]=="a" && msgs[3]["content"]=="A" &&
          msgs[4]["tool_call_id"]=="b" && msgs[4]["content"]=="B","correlated reverse-order results");
    auto image_result=input;
    image_result["messages"][2]["content"][1]["content"]=json::array({
        json{{"type","text"},{"text","Image returned"}},
        json{{"type","image"},{"source",{{"type","base64"},{"media_type","image/png"},{"data","AQ=="}}}}});
    auto image_converted=convert(image_result);
    const auto& tool_image=image_converted.chat["messages"][3];
    check(tool_image["role"]=="tool" && tool_image["tool_call_id"]=="a" &&
          tool_image["content"][0]["text"]=="Image returned" &&
          tool_image["content"][1]["image_url"]["url"]=="data:image/png;base64,AQ==" &&
          tool_image["content"][1]["_source_path"]=="messages[2].content[1].content[1].source.data" &&
          image_converted.first_image=="messages[0].content[0]", "tool_result image and source path");
    auto separated = image_result;
    auto& blocks = separated["messages"][2]["content"][1]["content"];
    blocks.insert(blocks.begin()+1,json{{"type","text"},{"text",""}});
    blocks.insert(blocks.begin()+2,json{{"type","text"},{"text","caption"}});
    const auto separated_parts = convert(separated).chat["messages"][3]["content"];
    check(separated_parts[1]["text"]=="\n" && separated_parts[2]["text"]=="\ncaption", "image keeps adjacent text block newlines");
    auto after_image = [&](std::initializer_list<std::string> lines) {
        auto input = json::array({blocks.back()});
        for (const auto& line : lines) input.push_back({{"type","text"},{"text",line}});
        std::string first;
        return tool_result_content(input, "content", first);
    };
    auto caption = after_image({"", "first", "", "second", ""});
    std::string joined;
    for (const auto& part : caption) if (part["type"] == "text") joined += part["text"].get<std::string>();
    check(joined == "\nfirst\n\nsecond\n", "image does not consume blank caption lines");
    auto layout = [&](const json& parts) {
        return flm::chat::tool_image_request(json::array({{{"role","tool"},{"content",parts}}}), true);
    };
    check(layout(caption).trailing_text == "content[2].text", "report first real caption block, not an empty one");
    check(layout(after_image({"", ""})).trailing_text.empty(), "empty caption blocks do not restrict image layout");
    image_result["messages"][0]["content"]="What color is the returned image?";
    check(convert(image_result).first_image=="messages[2].content[1].content[1]", "tool-only image capability path");
    check(r.chat["tool_choice"]=="required" && r.chat["parallel_tool_calls"]==false,"tool choice");
    auto rejected = [&](json bad,const char* path) {
        try { (void)convert(bad); check(false,path); }
        catch (const request_error& e) { check(std::string(e.what()).find(path)!=std::string::npos,path); }
    };
    auto bad=input; bad["messages"][2]["content"][0]["tool_use_id"]="absent"; rejected(bad,"tool_use_id");
    bad=input; bad["messages"][0]["content"][0]["source"]["type"]="url"; rejected(bad,"source.type");
    bad=image_result; bad["messages"][2]["content"][1]["content"][1]["source"]["media_type"]="text/plain";
    rejected(bad,"messages[2].content[1].content[1].source.media_type");
    bad=image_result; bad["messages"][2]["content"][1]["content"][1]["source"]["media_type"]="image/gif";
    rejected(bad,"messages[2].content[1].content[1].source.media_type");
    bad=image_result; bad["messages"][2]["content"][1]["content"][1]["type"]="document";
    rejected(bad,"messages[2].content[1].content[1].type");
    bad=input; bad["messages"][1]["content"][0]["signature"]="foreign"; rejected(bad,"messages[1].content[0]");
    bad=input; bad["thinking"]["budget_tokens"]=1024.5; rejected(bad,"thinking.budget_tokens");
    bad=input; bad["max_tokens"]=1024; rejected(bad,"thinking.budget_tokens");
    bad=input; bad["tools"][0]["name"]=""; rejected(bad,"tools[0].name");
    bad=input; auto img=bad["messages"][0]["content"][0];
    bad["messages"][0]["content"]=json::array({json{{"type","text"},{"text","before"}},img});
    rejected(bad,"messages[0].content[1]");
    auto nullable=input;
    for (const char* key : {"temperature","top_p","top_k","system","tool_choice","stream","thinking",
                            "output_config","frequency_penalty","presence_penalty","seed"}) nullable[key]=nullptr;
    const auto nullable_converted=convert(nullable);
    check(nullable_converted.thinking_budget==0 && !nullable_converted.chat.contains("tool_choice") &&
          !nullable_converted.chat.contains("reasoning_effort") &&
          !nullable_converted.chat.contains("frequency_penalty") &&
          !nullable_converted.chat.contains("presence_penalty") &&
          !nullable_converted.chat.contains("seed"),"optional nulls are absent");

    // output_config.effort follows Inkling-2's levels and validation.
    const json base = json::parse(R"({"model":"m","max_tokens":2048,
      "messages":[{"role":"user","content":"hi"}]})");
    for (const char* level : {"none","minimal","low","medium","high","xhigh","max","0.25"}) {
        auto req=base; req["output_config"]={{"effort",level}};
        check(convert(req).chat.at("reasoning_effort")==level,"output_config.effort maps to reasoning_effort");
    }
    auto no_effort=base; no_effort["output_config"]={{ "effort",nullptr }};
    check(!convert(no_effort).chat.contains("reasoning_effort") && !convert(base).chat.contains("reasoning_effort"),
          "absent or null output_config.effort keeps the model default");
    for (const char* invalid : {"","bogus","1","0.9901"," 0.5","0.5 ","NaN"}) {
        auto req=base; req["output_config"]={{"effort",invalid}};
        rejected(req,"output_config.effort");
    }
    bad=base; bad["output_config"]={{"effort",0.5}}; rejected(bad,"output_config.effort");
    bad=base; bad["output_config"]={{"effort",true}}; rejected(bad,"output_config.effort");
    bad=base; bad["output_config"]=true; rejected(bad,"output_config");
    bad=base; bad["output_config"]={{"format","json"}}; rejected(bad,"output_config.format");
    // Qwen3::decode enforces meta_info.thinking_budget by forcing its closing token at the
    // reasoning limit; test_messages.py covers that on the NPU, while this checks the handoff.
    auto enabled=base;
    enabled["thinking"]={{"type","enabled"},{"budget_tokens",1024}};
    enabled["output_config"]={{"effort","high"}};
    const auto enabled_converted=convert(enabled);
    check(enabled_converted.chat.at("reasoning_effort")=="high" &&
          enabled_converted.thinking_budget==1024 && enabled_converted.chat.at("max_tokens")==2048,
          "output_config.effort overrides enabled medium and keeps the separate budget");
    auto enabled_default=base; enabled_default["thinking"]={{"type","enabled"},{"budget_tokens",1024}};
    check(convert(enabled_default).chat.at("reasoning_effort")=="medium","enabled defaults to medium effort");
    auto disabled=base; disabled["thinking"]={{"type","disabled"}};
    check(convert(disabled).chat.at("reasoning_effort")=="none","disabled thinking maps to none");
    disabled["output_config"]={{"effort","none"}};
    check(convert(disabled).chat.at("reasoning_effort")=="none","disabled thinking agrees with effort none");
    for (const char* conflict : {"low","medium","high","minimal","0"}) {
        auto req=disabled; req["output_config"]={{"effort",conflict}};
        rejected(req,"output_config.effort");
    }
    auto adaptive_req=base; adaptive_req["thinking"]={{"type","adaptive"}};
    auto adaptive=convert(adaptive_req);
    check(adaptive.thinking_budget==0 && !adaptive.chat.contains("reasoning_effort"),
          "adaptive thinking leaves the model default unless effort is given");
    adaptive_req["output_config"]={{"effort","low"}};
    adaptive=convert(adaptive_req);
    check(adaptive.thinking_budget==0 && adaptive.chat.at("reasoning_effort")=="low",
          "adaptive thinking takes effort from output_config");
    bad=adaptive_req; bad["thinking"]["budget_tokens"]=1024; rejected(bad,"thinking.budget_tokens");
    bad=adaptive_req; bad["thinking"]["type"]="other"; rejected(bad,"thinking.type");
    {
        auto req=adaptive_req; req["thinking"]["display"]="omitted";
        auto hidden=convert(req);
        check(!hidden.show_local_thinking && hidden.thinking_budget==0 &&
              hidden.chat.at("reasoning_effort")=="low","adaptive display is accepted");
    }

    // Sampler controls accepted by OpenAI clients are forwarded and validated.
    auto sampler=base;
    sampler["temperature"]=0.5; sampler["top_p"]=0.8; sampler["top_k"]=20;
    sampler["frequency_penalty"]=0.25; sampler["presence_penalty"]=-0.5; sampler["seed"]=-7;
    const auto sampler_chat=convert(sampler).chat;
    check(sampler_chat.at("temperature")==0.5 && sampler_chat.at("top_p")==0.8 &&
          sampler_chat.at("top_k")==20 && sampler_chat.at("frequency_penalty")==0.25 &&
          sampler_chat.at("presence_penalty")==-0.5 && sampler_chat.at("seed")==-7,
          "sampler fields map into the chat request");
    for (const char* k : {"frequency_penalty","presence_penalty"}) {
        auto edge=base; edge[k]=-2; check(convert(edge).chat.at(k)==-2,"penalty lower bound");
        edge[k]=2; check(convert(edge).chat.at(k)==2,"penalty upper bound");
        edge[k]=-2.01; rejected(edge,k);
        edge[k]=2.01; rejected(edge,k);
        edge[k]="0.5"; rejected(edge,k);
    }
    bad=base; bad["seed"]=1.5; rejected(bad,"seed");
    bad=base; bad["seed"]="42"; rejected(bad,"seed");
    bad=base; bad["unsupported_sampler"]=1; rejected(bad,"unsupported_sampler");

    // The Inkling-2 template prints the effort line; the Anthropic and OpenAI requests
    // must render the same prompt when both ask for low.
    {
        auto anthropic_req=base;
        anthropic_req["max_tokens"]=256;
        anthropic_req["output_config"]={{"effort","low"}};
        const auto anthropic_chat=convert(anthropic_req).chat;
        const json openai_chat={{"model","m"},{"max_tokens",256},
            {"messages",anthropic_chat.at("messages")},{"reasoning_effort","low"}};
        minja::chat_template renderer(
            "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
            "Thinking effort level: {{ reasoning_effort }}", "", "");
        auto rendered=[&](const json& chat) {
            minja::chat_template_inputs inputs;
            inputs.messages=chat.at("messages");
            inputs.extra_context={{"reasoning_effort",chat.at("reasoning_effort")}};
            return renderer.apply(inputs);
        };
        const auto anthropic_prompt=rendered(anthropic_chat);
        check(anthropic_prompt==rendered(openai_chat) &&
              anthropic_prompt.find("Thinking effort level: low")!=std::string::npos,
              "output_config effort renders like OpenAI reasoning_effort");
    }

    std::vector<json> events;
    bool last=false;
    sink s([&](const json&){check(false,"unexpected HTTP body");},
           [&](const json& data,bool final) {
        check(!last,"event after terminal");
        auto wire=data.get<std::string>(); auto split=wire.find("\ndata: ");
        check(split!=std::string::npos,"named SSE");
        auto event=json::parse(wire.substr(split+7));
        check(wire.substr(0,split)=="event: "+event.at("type").get<std::string>(),"event name");
        events.push_back(std::move(event)); last=final;
    },true);
    s.on_begin({"model",true}); s.on_start({12,5,{}});
    chat_msg_delta d; d.reasoning="thinking"; s.on_delta(d);
    d={}; d.content="text"; s.on_delta(d);
    d={}; d.tool_index=0; d.tool_id="a"; d.tool_name="f"; d.tool_arguments="{\"x\":"; s.on_delta(d);
    d.tool_arguments="1}"; s.on_delta(d);
    d.tool_index=1; d.tool_id="b"; d.tool_arguments="{}"; s.on_delta(d);
    chat_msg m; chat_turn_end end; end.message=&m; end.finish=chat_finish::TOOL_CALLS;
    end.prompt_tokens=12; end.cached_prompt_tokens=5; end.generated_tokens=9;
    s.on_end(end); s.on_error({500,"server_error","late",{},std::nullopt});
    check(last && events.front()["type"]=="message_start" && events.back()["type"]=="message_stop","stream boundary");
    check(events.front()["message"]["usage"]["input_tokens"]==7 && events.front()["message"]["usage"]["cache_read_input_tokens"]==5,"cache split");
    int active=-1, next=0; std::string args; bool sig=false;
    for (const auto& e : events) {
        if (e["type"]=="content_block_start") { check(active<0 && e["index"]==next,"start index"); active=next++; }
        if (e["type"]=="content_block_delta") {
            check(e["index"]==active,"delta index");
            if (e["delta"]["type"]=="signature_delta") sig=true;
            if (e["delta"]["type"]=="input_json_delta" && active==2) args+=e["delta"]["partial_json"].get<std::string>();
        }
        if (e["type"]=="content_block_stop") { check(e["index"]==active,"stop index"); active=-1; }
    }
    check(next==4 && active<0 && sig && args=="{\"x\":1}" && events[events.size()-2]["delta"]["stop_reason"]=="tool_use","blocks and stop");
    auto proto=flm::error_model::protocol_for_path("/v1/messages/?k=v");
    auto abort=flm::error_model::stream_abort_frames(proto,{500,"server_error","failed"});
    check(abort && abort->starts_with("event: error\ndata: ") && abort->find("[DONE]")==std::string::npos,"transport abort dialect");
    std::vector<std::string> wire;
    sink interrupted([&](const json&){check(false,"HTTP error after stream began");},
        [&](const json& frame,bool){ wire.push_back(frame.get<std::string>()); },true);
    interrupted.on_begin({"m",true}); interrupted.on_start({});
    interrupted.on_error({500,"server_error","failed",{},std::nullopt});
    interrupted.on_end(end); interrupted.on_error({500,"server_error","repeated",{},std::nullopt});
    check(wire.size()==2 && wire.back()==*abort,"one error event, no later success");
    wire.clear();
    sink invalid_tool([&](const json&){check(false,"HTTP body after invalid streamed tool");},
        [&](const json& frame,bool){wire.push_back(frame.get<std::string>());},true);
    invalid_tool.on_begin({"m",true}); invalid_tool.on_start({});
    d={}; d.tool_index=0; d.tool_id="a"; d.tool_name="f"; d.tool_arguments="[]"; invalid_tool.on_delta(d);
    m.tool_calls.push_back({"a","f","[]"});
    invalid_tool.on_end(end);
    check(wire.back().starts_with("event: error\n") &&
          wire.back().find("message_stop")==std::string::npos,"invalid tool input cannot stream tool_use success");
    for (bool streaming : {false,true}) for (bool capped : {false,true}) {
        std::vector<std::string> order; json msg;
        sink ordered([&](const json& body){msg=body;},[&](const json& frame,bool){
            const auto w=frame.get<std::string>(); const auto e=json::parse(w.substr(w.find("\ndata: ")+7));
            if (e["type"]=="content_block_start") order.push_back(e["content_block"]["type"]);
            if (e["type"]=="message_delta") msg=e["delta"];
        },streaming);
        ordered.on_begin({"m",true}); ordered.on_start({});
        d={}; d.tool_index=0; d.tool_id="a"; d.tool_name="f"; d.tool_arguments="{}"; ordered.on_delta(d);
        d={}; d.content="after tool"; ordered.on_delta(d);
        if (capped) { d={}; d.tool_index=1; d.tool_id="b"; d.tool_name="f"; d.tool_arguments="{\"x\":"; ordered.on_delta(d); }
        auto e=end; e.finish=capped ? chat_finish::LENGTH : chat_finish::TOOL_CALLS; ordered.on_end(e);
        if (!streaming) for (auto& b : msg.at("content")) order.push_back(b["type"]);
        check(order==std::vector<std::string>{"tool_use","text"} &&
              msg.at("stop_reason")==(capped ? "max_tokens" : "tool_use"),"ordered and capped JSON/SSE blocks");
    }
    for (const char* mode : {"summarized","omitted"}) for (bool streaming : {false,true}) {
        auto req=input; req["thinking"]["display"]=mode;
        auto cfg=convert(req);
        std::string out;
        sink hidden([&](const json& body){out=body.dump();},
                    [&](const json& frame,bool){out+=frame.get<std::string>();},streaming,cfg.show_local_thinking);
        chat_msg done; done.reasoning="PRIVATE"; done.content="OK";
        chat_turn_end e; e.message=&done;
        hidden.on_begin({"m",streaming}); hidden.on_start({});
        {
            d={}; d.reasoning=done.reasoning; hidden.on_delta(d);
            d={}; d.content=done.content; hidden.on_delta(d);
        }
        hidden.on_end(e);
        check(out.find("PRIVATE")==std::string::npos && out.find("\"thinking\":\"\"")!=std::string::npos &&
              out.find("OK")!=std::string::npos, "display never leaks raw reasoning");
    }
    // The XML parser can synthesize valid JSON from a truncated string; a
    // parseable object is not evidence the model finished requesting this tool.
    for (bool streaming : {false,true}) {
        std::string out;
        sink capped([&](const json& body){out=body.dump();},
                    [&](const json& frame,bool){out+=frame.get<std::string>();},streaming);
        const auto spec=chat_format_make(chat_format_kind::QWEN_XML,true);
        chat_parse_options options; options.parse_tool_calls=true;
        chat_stream parser(spec,"",options);
        capped.on_begin({"m",true}); capped.on_start({});
        for (const auto& part : parser.update("<tool_call>\n<function=lookup>\n<parameter=name>\nhal",false))
            capped.on_delta(part);
        for (const auto& part : parser.update("",true)) capped.on_delta(part);
        const auto& calls=parser.message().tool_calls;
        check(calls.size()==1 && json::parse(calls[0].arguments,nullptr,false).is_object(),"parser healed cut XML");
        chat_turn_end e; e.message=&parser.message(); e.finish=chat_finish::LENGTH;
        capped.on_end(e);
        check(out.find("tool_use")==std::string::npos && out.find("max_tokens")!=std::string::npos,
              "never publish a healed final tool on a capped turn");
    }
    for (bool streaming : {false,true}) {
        json final_body;
        std::vector<json> capped_events;
        sink budget_sink([&](const json& body){final_body=body;},
                         [&](const json& frame,bool){
                             const auto wire=frame.get<std::string>();
                             auto event=json::parse(wire.substr(wire.find("\ndata: ")+7));
                             if (event["type"]=="message_delta" || event["type"]=="message_start") capped_events.push_back(event);
                         },streaming);
        budget_sink.on_begin({"m",streaming}); budget_sink.on_start({});
        d={}; d.reasoning="thinking until the budget"; budget_sink.on_delta(d);
        chat_turn_end capped_end; capped_end.finish=chat_finish::LENGTH; capped_end.generated_tokens=1024;
        budget_sink.on_end(capped_end);
        if (streaming) {
            const auto& terminal=capped_events.back();
            check(terminal.at("delta").at("stop_reason")=="max_tokens" &&
                  terminal.at("usage").at("output_tokens")==1024,
                  "thinking-only budget cap reports max_tokens and counts reasoning tokens");
        } else {
            check(final_body.at("stop_reason")=="max_tokens" &&
                  final_body.at("usage").at("output_tokens")==1024 &&
                  final_body.at("content")[0].at("type")=="thinking",
                  "thinking-only budget cap reports max_tokens and counts reasoning tokens");
        }
    }
    return failures;
}

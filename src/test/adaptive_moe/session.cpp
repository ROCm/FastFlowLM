/// \file session.cpp
/// \brief Load, check, allocate and release through two fake runtime DLLs. No GPU, driver or model.
#include "models/qwen4/adaptive/windows_session.hpp"
#include "../phi4_core/test_support.hpp"

namespace {
using namespace flm::qwen4::adaptive;
namespace fs = std::filesystem;

const fs::path root = FLM_FAKE_RUNTIME_DIR;

struct Runtime {
    std::vector<std::string> lines;
    device_load::Snapshot memory;
    int readings = 0;

    Runtime(const char* fault = "") {
        SetEnvironmentVariableA("FLM_FAKE_RUNTIME", fault);
        for (const wchar_t* name : {L"amdhip64_7.dll", L"hipep_backend.dll", L"hiprtc0702.dll"})
            if (const auto reset = find<void (*)()>(name, "reset_events")) reset();
        memory.gpu.dedicated_size = 8ULL << 30;
        memory.gpu.dedicated = 2ULL << 30;
        memory.available = 14ULL << 30;
    }
    // Only the fakes export these two names, so a real runtime fails the test.
    template<class Fn>
    static Fn find(const wchar_t* dll, const char* name) {
        const auto module = GetModuleHandleW(dll);
        return module ? std::bit_cast<Fn>(GetProcAddress(module, name)) : nullptr;
    }
    static std::string events(const wchar_t* dll) {
        const auto read = find<const char* (*)()>(dll, "events");
        TEST_REQUIRE(read);
        return read();
    }
    static std::string hip() { return events(L"amdhip64_7.dll"); }
    static std::string ep() { return events(L"hipep_backend.dll"); }

    WindowsSession::Setup setup() {
        return {root / "hip", root / "ep", "C:/fake cache",
                [this] { ++readings; return memory; }, [this](const std::string& line) { lines.push_back(line); }};
    }
};

std::string failure(const char* fault, bool allocated = false) {
    Runtime r(fault);
    std::stop_source stop;
    WindowsSession session(r.setup());
    const auto text = RequireThrows<std::runtime_error>([&] { session.bind(stop.get_token()); });
    TEST_REQUIRE((r.hip().find("malloc") != std::string::npos) == allocated);
    TEST_REQUIRE(session.release());
    return text;
}

// First: nothing is loaded yet.
void before_loading() {
    std::stop_source stop;
    Runtime r;
    for (const auto change : {0, 1, 2}) {
        auto s = r.setup();
        if (change == 0) s.hip = root / "absent";
        else if (change == 1) s.ep = root / "hip";
        else s.ep = "relative";
        WindowsSession session(std::move(s));
        const auto text = RequireThrows<std::runtime_error>([&] { session.bind(stop.get_token()); });
        RequireContains(text, "missing runtime library");
        RequireContains(text, change == 0 ? "amdhip64_7.dll" : "hipep_backend.dll");
        TEST_REQUIRE(session.release());
    }
    stop.request_stop();
    WindowsSession session(r.setup());
    RequireThrows<TextStopped>([&] { session.bind(stop.get_token()); });
    TEST_REQUIRE(session.release() && !WindowsSession::loaded() && !r.readings);
    TEST_REQUIRE(!GetModuleHandleW(L"amdhip64_7.dll") && !GetModuleHandleW(L"hipep_backend.dll"));
}

void complete() {
    Runtime r;
    std::stop_source stop;
    WindowsSession session(r.setup());
    const auto b = session.bind(stop.get_token());
    TEST_REQUIRE(WindowsSession::loaded() && b.device == 2 && b.plans.rows == GenerationConfig{}.plans.rows);
    TEST_REQUIRE(r.hip() == "init;set 2;malloc;malloc;malloc;host malloc;" && r.ep() == "open 2 C:/fake cache;");
    TEST_REQUIRE(b.fixed.size() == WeightPlan::bytes(Layout::D1io) && b.bank.size() == 1ULL << 30);
    TEST_REQUIRE(b.ep.context && b.ep.version() == HIPEP_BACKEND_ABI_VERSION && b.hip.copy);
    TEST_REQUIRE(r.lines.size() == 2 && r.readings == 1);
    TEST_REQUIRE(r.lines[0] == "HIP 7.2.60201, Fake 890M (gfx1150:xnack-)");
    RequireContains(r.lines[1], "GPU memory 18.00 GiB free, 5 GiB needed; RAM 14.00 GiB free");
    // A failed compile reaches the caller as a null, with the EP's own reason on stderr.
    hipep_backend_tensor_desc tensor{};
    tensor.op = "MUL_MAT";
    hipep_backend_split_desc split{HIPEP_BACKEND_ABI_VERSION, sizeof(tensor), 0, 0, &tensor, 1};
    int status = 0;
    TEST_REQUIRE(!b.ep.compile(b.ep.context, &split, 1, &status) && status == HIPEP_BACKEND_STATUS_REFUSED);
    TEST_REQUIRE(b.ep.run(nullptr, nullptr, nullptr) == 1);
    // No buffer is freed and the context stays open until the device confirms its work is done.
    SetEnvironmentVariableA("FLM_FAKE_RUNTIME", "lost device");
    TEST_REQUIRE(!session.quiescent() && !session.release());
    TEST_REQUIRE(r.hip().find("free") == std::string::npos && r.ep().find("close") == std::string::npos);
    SetEnvironmentVariableA("FLM_FAKE_RUNTIME", "");
    TEST_REQUIRE(session.release() && session.release());
    TEST_REQUIRE(r.hip().ends_with("free;free;free;host free;") && r.ep() == "open 2 C:/fake cache;close;");
}

void failures() {
    RequireContains(failure("no driver"), "HIP found no usable GPU");
    const auto old = failure("old runtime");
    RequireContains(old, "needs HIP 7.2.0 or newer, found 7.1.53211");
    RequireContains(failure("other gpu"), "needs a gfx1150 GPU (Radeon 890M or 880M), found gfx1103, gfx1103");
    TEST_REQUIRE(Runtime::ep().empty());
    RequireContains(failure("other interface"), "interface version 5, this build needs 6");
    TEST_REQUIRE(Runtime::ep().empty());
    RequireContains(failure("no context"), "HIP EP did not open: a made-up reason");
    TEST_REQUIRE(Runtime::ep().find("close") == std::string::npos);
    RequireContains(failure("out of memory", true), "MiB of GPU memory failed");
    TEST_REQUIRE(Runtime::hip().ends_with("free;free;") && Runtime::ep().ends_with("close;"));
}

void kernel_session() {
    const auto setup = [](Runtime& r) {
        auto s = r.setup();
        s.config.kernels = true;
        return s;
    };
    std::stop_source stop;
    {
        Runtime r;
        WindowsSession session(setup(r));
        const auto b = session.bind(stop.get_token());
        TEST_REQUIRE(b.kernels && b.kernels->launch && b.hip.side && b.hip.side_fence);
        TEST_REQUIRE(b.kernels->scratch.size() == HipKernels::scratch_bytes(b.plans.rows));
        TEST_REQUIRE(b.staging.size() == 2 * WindowsPayload::kStagingBytes);
        TEST_REQUIRE(!b.kernels->scratch.overlaps(b.bank) && !b.kernels->scratch.overlaps(b.arena));
        TEST_REQUIRE(Runtime::events(L"hiprtc0702.dll") == "create;compile;destroy;");
        SetEnvironmentVariableA("FLM_FAKE_RUNTIME", "lost device");
        TEST_REQUIRE(!session.release());
        TEST_REQUIRE(r.hip().find("destroy stream") == std::string::npos);
        TEST_REQUIRE(r.hip().find("unload module") == std::string::npos);
        SetEnvironmentVariableA("FLM_FAKE_RUNTIME", "");
        TEST_REQUIRE(session.release() && session.release());
        TEST_REQUIRE(r.hip().ends_with("destroy stream;unload module;set 2;sync;free;free;free;free;host free;"));
    }
    for (const auto failed : {"rtc compile", "missing kernel"}) {
        Runtime r(failed);
        WindowsSession session(setup(r));
        const auto text = RequireThrows<std::runtime_error>([&] { session.bind(stop.get_token()); });
        RequireContains(text, std::string_view(failed) == "rtc compile" ? "fake compile error" : "kernels have no quantize");
        TEST_REQUIRE(Runtime::events(L"hiprtc0702.dll") == "create;compile;destroy;");
        TEST_REQUIRE(session.release());
        TEST_REQUIRE((r.hip().find("unload module") != std::string::npos) == (std::string_view(failed) == "missing kernel"));
    }
    // A failed unload has no confirmed return path. Repeated retirement must
    // neither retry the possibly consumed handle nor free the borrowed buffers.
    Runtime r("module unload");
    WindowsSession uncertain(setup(r));
    uncertain.bind(stop.get_token());
    TEST_REQUIRE(!uncertain.release());
    const auto calls = r.hip();
    TEST_REQUIRE(calls.ends_with("destroy stream;unload module;"));
    SetEnvironmentVariableA("FLM_FAKE_RUNTIME", "");
    TEST_REQUIRE(!uncertain.release() && r.hip() == calls && !r.ep().ends_with("close;"));
}

// The refusal comes before the first allocation and before the EP opens.
void short_of_memory() {
    Runtime r;
    r.memory.gpu.dedicated = 8ULL << 30;
    r.memory.available = 3ULL << 30;
    std::stop_source stop;
    WindowsSession session(r.setup());
    const auto text = RequireThrows<std::runtime_error>([&] { session.bind(stop.get_token()); });
    RequireContains(text, "not enough free memory to load the model: GPU memory 1.00 GiB free, 5 GiB needed");
    TEST_REQUIRE(r.readings == 11 && r.hip() == "init;set 2;" && r.ep().empty() && session.release());
    // Ctrl+C is obeyed between two readings.
    auto s = r.setup();
    s.usage = [&] {
        stop.request_stop();
        return r.memory;
    };
    WindowsSession waiting(std::move(s));
    RequireThrows<TextStopped>([&] { waiting.bind(stop.get_token()); });
    TEST_REQUIRE(waiting.release());
}
} // namespace

int main() {
    RunTest(before_loading, "a missing library or an early stop loads nothing");
    RunTest(complete, "pick the gfx1150 device, check memory, open the EP, allocate, then release in order");
    RunTest(failures, "each runtime failure names its cause and releases exactly what was acquired");
    RunTest(short_of_memory, "too little free memory refuses before any allocation");
    RunTest(kernel_session, "opt-in kernel binding, compiler diagnostics, drain and uncertain release");
}

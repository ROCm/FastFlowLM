/// \file hrx_runtime_shutdown_test.cpp
/// \brief Unit test for hrx::Runtime::shutdown() (hrx_cpp.hpp, #792), against a fake HRX.
/// \note Defines the HRX C functions the runtime calls, so it needs only the HRX headers and no NPU.
///       Built twice by the hrx-exe-key CPU job:
///         -rdynamic: Runtime::get()'s GNU-unique static is in the dynamic symbol table, as in flm,
///                    so shutdown() goes ahead (all the state checks below).
///         -DEXPECT_UNSUPPORTED, without -rdynamic: the static is not exported, so shutdown() must
///                    refuse and leave the device open.
///       An atexit handler registered before the Runtime exists runs after ~Runtime(), and checks that
///       process exit does not call hrx_gpu_shutdown() a second time.
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "hrx_cpp/hrx_cpp.hpp"

// ---- fake HRX ----------------------------------------------------------------
namespace fake {
int init_calls = 0, shutdown_calls = 0, stream_creates = 0, stream_releases = 0, exe_releases = 0;
bool init_already_exists = false;  // hrx_gpu_initialize() as when another module opened HRX first
bool shutdown_fails = false;
bool open = false;                 // initialized and not shut down
int syncs = 0;
int syncs_at_exe_release = -1;     // syncs seen when the last executable was released
char status_storage[2];            // non-null statuses: [0] already exists, [1] internal error
hrx_status_t make(int which) { return reinterpret_cast<hrx_status_t>(&status_storage[which]); }
}  // namespace fake

extern "C" {
hrx_status_t hrx_gpu_initialize(uint32_t) {
    fake::init_calls++;
    if (fake::init_already_exists || fake::open) return fake::make(0);
    fake::open = true;
    return nullptr;
}
hrx_status_t hrx_gpu_shutdown(void) {
    fake::shutdown_calls++;
    fake::open = false;
    return fake::shutdown_fails ? fake::make(1) : nullptr;
}
hrx_status_t hrx_gpu_device_get(int, hrx_device_t* device) {
    static char dev;
    *device = reinterpret_cast<hrx_device_t>(&dev);
    return nullptr;
}
hrx_status_t hrx_stream_create(hrx_device_t, uint32_t, hrx_stream_t* stream) {
    static char s;
    fake::stream_creates++;
    *stream = reinterpret_cast<hrx_stream_t>(&s);
    return nullptr;
}
void hrx_stream_release(hrx_stream_t) { fake::stream_releases++; }
hrx_status_t hrx_stream_synchronize(hrx_stream_t) {
    fake::syncs++;
    return nullptr;
}
void hrx_executable_release(hrx_executable_t) {
    fake::exe_releases++;
    fake::syncs_at_exe_release = fake::syncs;
}
hrx_status_code_t hrx_status_code(hrx_status_t s) {
    return s == fake::make(0) ? HRX_STATUS_ALREADY_EXISTS : HRX_STATUS_INTERNAL;
}
void hrx_status_ignore(hrx_status_t) {}
hrx_status_t hrx_status_to_string(hrx_status_t, char** message, size_t* length) {
    *message = nullptr;
    *length = 0;
    return nullptr;
}
void hrx_status_free_message(char*) {}
}

// ---- test --------------------------------------------------------------------
namespace {
int failures = 0;
#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", #cond, __LINE__);     \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

int shutdowns_before_exit = 0;

/// \brief Runs after ~Runtime(): exit must not shut HRX down again.
void check_exit() {
    if (fake::shutdown_calls != shutdowns_before_exit) {
        std::fprintf(stderr, "FAIL: exit called hrx_gpu_shutdown() %d time(s) after an explicit shutdown\n",
                     fake::shutdown_calls - shutdowns_before_exit);
        std::_Exit(1);
    }
    std::fflush(stdout);
    std::_Exit(failures ? 1 : 0);
}
}  // namespace

int main() {
    std::atexit(check_exit);  // before the Runtime exists, so it runs after ~Runtime()
    hrx::Runtime& r = hrx::Runtime::get();
    using hrx::shutdown_status;

    CHECK(r.shutdown() == shutdown_status::not_open);
    CHECK(fake::shutdown_calls == 0);
    CHECK(std::strcmp(hrx::shutdown_status_name(shutdown_status::not_owner), "not_owner") == 0);

#ifdef EXPECT_UNSUPPORTED
    hrx::rt();
    CHECK(r.shutdown() == shutdown_status::unsupported);
    CHECK(fake::open && r.ok && fake::shutdown_calls == 0 && fake::stream_releases == 0);
    // ~Runtime() still closes it at exit, once.
    shutdowns_before_exit = 1;
#else
    // Owner: the stream goes first, then hrx_gpu_shutdown(), and the Runtime is reset.
    hrx::rt();
    CHECK(r.ok && fake::open);
    CHECK(r.shutdown() == shutdown_status::released);
    CHECK(!fake::open && fake::shutdown_calls == 1 && fake::stream_releases == 1);
    CHECK(!r.ok && r.dev == nullptr && r.stream == nullptr && !hrx::runtime_owns_shutdown());
    CHECK(r.shutdown() == shutdown_status::not_open);
    CHECK(fake::shutdown_calls == 1);

    // Re-open after a shutdown: owned again, so it can be closed again.
    hrx::rt();
    CHECK(r.ok && fake::open && fake::init_calls == 2 && fake::stream_creates == 2);
    CHECK(r.shutdown() == shutdown_status::released);
    CHECK(fake::shutdown_calls == 2);

    // A referenced executable in exe_cache() refuses; an unreferenced one is released with the device.
    hrx::rt();
    {
        std::lock_guard<std::mutex> lk(hrx::exe_cache_mu());
        hrx::exe_cache()["busy"] = hrx::CachedExe{reinterpret_cast<hrx_executable_t>(&fake::open), 0, 1};
    }
    CHECK(r.shutdown() == shutdown_status::busy);
    CHECK(fake::open && r.ok && fake::shutdown_calls == 2);
    {
        std::lock_guard<std::mutex> lk(hrx::exe_cache_mu());
        hrx::exe_cache()["busy"].refs = 0;
    }
    CHECK(r.shutdown() == shutdown_status::released);
    CHECK(fake::exe_releases == 1 && hrx::exe_cache().empty() && fake::shutdown_calls == 3);
    CHECK(fake::syncs_at_exe_release == fake::syncs && fake::syncs > 0);  // synchronized before the release

    // hrx_gpu_shutdown() failing still resets the Runtime, so the next rt() opens it again.
    hrx::rt();
    fake::shutdown_fails = true;
    CHECK(r.shutdown() == shutdown_status::failed);
    fake::shutdown_fails = false;
    CHECK(!r.ok && !hrx::runtime_owns_shutdown() && fake::shutdown_calls == 4);

    // Not the owner (HRX already open elsewhere): nothing is touched, and exit releases only the stream.
    fake::init_already_exists = true;
    hrx::rt();
    CHECK(r.ok && !hrx::runtime_owns_shutdown());
    const int releases = fake::stream_releases;
    CHECK(r.shutdown() == shutdown_status::not_owner);
    CHECK(r.ok && fake::stream_releases == releases && fake::shutdown_calls == 4);
    shutdowns_before_exit = 4;
#endif
    if (failures == 0) std::printf("hrx_runtime_shutdown_test: OK\n");
    return failures ? 1 : 0;
}

/// \file minicpm_v_q80_fake_engine.cpp
/// \brief A CPU stand-in for minicpm_v_4_7_q80_npu (test builds only, FLM_MINICPM_V_FAKE=1)
#if defined(FLM_MINICPM_V_FAKE_ENGINE)

#include "AutoModel/minicpm_v_q80_fake_engine.hpp"
#include "AutoModel/backend_contract.hpp"
#include "models/minicpm_v_4_7_q80/flm/aie2p/minicpm_v_4_7_q80_npu.hpp"
#include "utils/utils.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace {

struct fake_settings {
    double front_fixed_ms = 440.0;     // vision + prefill of a shot, fixed part (S5a design 2.1, Krackan today)
    double front_per_view_ms = 127.0;  // ... per view (frame)
    double text_fixed_ms = 30.0;       // prefill with no picture
    double text_per_token_ms = 0.25;
    double step_fixed_ms = 13.2;       // decode step: shared part (S5a design 1.2)
    double step_per_slot_ms = 2.9;     // ... per active slot
    double speed = 1.0;                // every sleep is divided by this
    int slots = 8;
    long long fail_step = 0;           // the n-th decode step fails once (0 = never)
    std::string answers_path;
    std::string record_path;
};

const fake_settings& settings() {
    static const fake_settings s = [] {
        fake_settings v;
        if (const char* e = std::getenv("FLM_MINICPM_V_FAKE_TIMES"); e && *e) {
            std::stringstream in(e);
            double* fields[] = {&v.front_fixed_ms, &v.front_per_view_ms, &v.text_fixed_ms, &v.text_per_token_ms,
                                &v.step_fixed_ms, &v.step_per_slot_ms};
            std::string item;
            for (double* f : fields) {
                if (!std::getline(in, item, ',')) break;
                *f = std::stod(item);
            }
        }
        if (const char* e = std::getenv("FLM_MINICPM_V_FAKE_SPEED"); e && std::atof(e) > 0) v.speed = std::atof(e);
        if (const char* e = std::getenv("FLM_MINICPM_V_FAKE_SLOTS"); e && std::atoi(e) > 0) v.slots = std::atoi(e);
        if (const char* e = std::getenv("FLM_MINICPM_V_FAKE_STEP_FAIL"); e) v.fail_step = std::atoll(e);
        if (const char* e = std::getenv("FLM_MINICPM_V_FAKE_ANSWERS"); e) v.answers_path = e;
        if (const char* e = std::getenv("FLM_MINICPM_V_FAKE_RECORD"); e) v.record_path = e;
        return v;
    }();
    return s;
}

void sleep_ms(double ms) {
    if (ms <= 0) return;
    std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms / settings().speed));
}

// "key n id1 .. idn" per line: the answer a prompt with that key gets (tasks/S5c/make_answers.py writes it)
const std::unordered_map<uint64_t, std::vector<int>>& answer_table() {
    static const std::unordered_map<uint64_t, std::vector<int>> table = [] {
        std::unordered_map<uint64_t, std::vector<int>> t;
        const std::string& path = settings().answers_path;
        if (path.empty()) return t;
        std::ifstream in(path);
        if (!in) throw std::runtime_error("FLM_MINICPM_V_FAKE_ANSWERS: cannot read " + path);
        std::string line;
        while (std::getline(in, line)) {
            std::stringstream row(line);
            std::string key;
            size_t n = 0;
            if (!(row >> key >> n)) continue;
            std::vector<int> ids(n);
            for (auto& id : ids) row >> id;
            t[std::stoull(key, nullptr, 16)] = std::move(ids);
        }
        header_print("FLM", "fake engine: " << t.size() << " recorded answers from " << path);
        return t;
    }();
    return table;
}

constexpr uint64_t kFnvBasis = 0xcbf29ce484222325ull;

uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 0x100000001b3ull;
    h ^= h >> 29;
    return h;
}

uint64_t mix_bytes(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const unsigned char*>(data);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = mix(h, w);
    }
    for (; i < n; i++) h = mix(h, p[i]);
    return mix(h, n);
}

// A seeded answer for a key no table knows: 40..119 ordinary tokens.
std::vector<int> seeded_answer(uint64_t key) {
    uint64_t s = key | 1;
    auto next = [&s] {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    };
    std::vector<int> ids(40 + next() % 80);
    for (auto& id : ids) id = 300 + (int)(next() % 150000);
    return ids;
}

std::mutex record_mutex;

void record(uint64_t key, int length, int views, int calls) {
    const std::string& path = settings().record_path;
    if (path.empty()) return;
    std::lock_guard lock(record_mutex);
    std::ofstream out(path, std::ios::app);
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)key);
    out << hex << " " << length << " " << views << " " << calls << "\n";
}

}  // namespace

bool minicpm_v_q80_fake_engine::enabled() {
    const char* e = std::getenv("FLM_MINICPM_V_FAKE");
    return e && std::atoi(e) != 0;
}

minicpm_v_q80_fake_engine::minicpm_v_q80_fake_engine(const LM_Config& config, uint32_t max_length)
    : max_length_(max_length) {
    // Fill the mirrored fields with the real engine's own inline reader, then check that the app's cast lands on them.
    auto* as_real = reinterpret_cast<minicpm_v_4_7_q80_npu*>(this);
    as_real->load_vision_preprocess_parameters(const_cast<LM_Config&>(config));
    if (reinterpret_cast<void*>(&as_real->MINICPM_V_PATCH_SIZE) != reinterpret_cast<void*>(&this->MINICPM_V_PATCH_SIZE) ||
        reinterpret_cast<void*>(&as_real->MINICPM_V_VISION_RESCALE_IMAGE_STD) != reinterpret_cast<void*>(&this->MINICPM_V_VISION_RESCALE_IMAGE_STD) ||
        this->MINICPM_V_PATCH_SIZE == 0) {
        throw std::runtime_error("fake engine: field layout differs from minicpm_v_4_7_q80_npu");
    }
    this->vocab_ = (int)config.get<uint32_t>("vocab_size", 248094u);
    this->eos_ = 248046; // <|im_end|>
    this->slots_.resize((size_t)settings().slots);
    this->rows_.assign((size_t)settings().slots * (size_t)this->vocab_, bf16(0.0f));
    this->row_peak_.assign((size_t)settings().slots, 0);
    (void)answer_table();
    header_print("FLM", "fake engine (FLM_MINICPM_V_FAKE=1): " << this->slots_.size() << " slots, vocab " << this->vocab_
                        << ", speed x" << settings().speed << " -- no NPU is used");
}

void minicpm_v_q80_fake_engine::reset(slot_t& s) {
    s = slot_t{};
    s.key = kFnvBasis;
}

int minicpm_v_q80_fake_engine::target(const slot_t& s) const {
    return s.pos < s.answer.size() ? s.answer[s.pos] : this->eos_;
}

void minicpm_v_q80_fake_engine::write_row(int row, int token) {
    bf16* r = this->rows_.data() + (size_t)row * (size_t)this->vocab_;
    r[this->row_peak_[row]] = bf16(0.0f);
    r[token] = bf16(32.0f);
    this->row_peak_[row] = token;
}

buffer<bf16> minicpm_v_q80_fake_engine::prefill(std::vector<int>& ids, void* payload) {
    slot_t& s = this->slots_[(size_t)this->selected_];
    if (s.length == 0) reset(s);
    if (s.length + (int)ids.size() >= (int)this->max_length_) throw std::runtime_error("fake engine: prompt longer than the context");
    s.calls++;
    s.key = mix(s.key, 0x50ull);
    s.key = mix(s.key, ids.size());
    for (int id : ids) s.key = mix(s.key, (uint64_t)(uint32_t)id);
    int views = 0;
    if (payload != nullptr) {
        const auto* p = static_cast<const minicpm_v_q80_image_payload_t*>(payload);
        views = (int)p->images.size();
        s.key = mix(s.key, 0x49ull);
        for (const auto& v : p->images) {
            s.key = mix(s.key, ((uint64_t)v.grid_h << 32) | (uint32_t)v.grid_w);
            s.key = mix(s.key, ((uint64_t)v.height << 32) | (uint32_t)v.width);
        }
        s.key = mix_bytes(s.key, p->_data__processed.data(), p->_data__processed.size() * sizeof(bf16));
    }
    const fake_settings& t = settings();
    sleep_ms(views > 0 ? t.front_fixed_ms + t.front_per_view_ms * views
                       : t.text_fixed_ms + t.text_per_token_ms * (double)ids.size());
    s.length += (int)ids.size();
    const auto& table = answer_table();
    const auto hit = table.find(s.key);
    s.answer = hit != table.end() ? hit->second : seeded_answer(s.key);
    s.pos = 0;
    record(s.key, s.length, views, s.calls);
    write_row(0, target(s));
    return buffer<bf16>(this->rows_.data(), (size_t)this->vocab_);
}

int minicpm_v_q80_fake_engine::decode_step(int n, const int* slots, const int* ids, const uint16_t** logits) {
    if (n < 1 || n > this->max_slots()) {
        this->error_ = "fake engine: bad slot count " + std::to_string(n);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (slots[i] < 0 || slots[i] >= this->max_slots() || this->slots_[(size_t)slots[i]].length == 0) {
            this->error_ = "fake engine: slot " + std::to_string(slots[i]) + " is not a live context";
            return -1;
        }
    }
    const fake_settings& t = settings();
    sleep_ms(t.step_fixed_ms + t.step_per_slot_ms * n);
    if (++this->steps_ == t.fail_step) {
        this->error_ = "fake engine: injected decode failure (FLM_MINICPM_V_FAKE_STEP_FAIL=" + std::to_string(t.fail_step) + ")";
        for (int i = 0; i < n; i++) this->slots_[(size_t)slots[i]].answer.clear();
        return -1;
    }
    for (int i = 0; i < n; i++) {
        slot_t& s = this->slots_[(size_t)slots[i]];
        if (s.pos < s.answer.size() && ids[i] == s.answer[s.pos]) s.pos++;
        s.length++;
        write_row(i, target(s));
    }
    *logits = reinterpret_cast<const uint16_t*>(this->rows_.data());
    return 0;
}

buffer<bf16> minicpm_v_q80_fake_engine::forward(int ids) {
    const int slot = this->selected_;
    const uint16_t* rows = nullptr;
    if (this->decode_step(1, &slot, &ids, &rows) != 0) throw std::runtime_error(this->error_);
    return buffer<bf16>(this->rows_.data(), (size_t)this->vocab_);
}

int minicpm_v_q80_fake_engine::select_slot(int slot) {
    if (slot < 0 || slot >= this->max_slots()) {
        this->error_ = "fake engine: no slot " + std::to_string(slot);
        return -1;
    }
    this->selected_ = slot;
    return 0;
}

int minicpm_v_q80_fake_engine::slot_length(int slot) const {
    return slot >= 0 && slot < this->max_slots() ? this->slots_[(size_t)slot].length : -1;
}

int minicpm_v_q80_fake_engine::slot_clear(int slot) {
    if (slot < 0 || slot >= this->max_slots()) {
        this->error_ = "fake engine: no slot " + std::to_string(slot);
        return -1;
    }
    reset(this->slots_[(size_t)slot]);
    return 0;
}

void minicpm_v_q80_fake_engine::set_context_length(int L) { this->slots_[(size_t)this->selected_].length = L; }
void minicpm_v_q80_fake_engine::load_weights(Q4NX&) {}
void minicpm_v_q80_fake_engine::update_max_length(uint32_t MAX_L) { this->max_length_ = std::max(this->max_length_, MAX_L); }
void minicpm_v_q80_fake_engine::clear_context() { reset(this->slots_[(size_t)this->selected_]); }
buffer<bf16> minicpm_v_q80_fake_engine::get_k_cache(int, int) { return buffer<bf16>(); }
buffer<bf16> minicpm_v_q80_fake_engine::get_v_cache(int, int) { return buffer<bf16>(); }
int minicpm_v_q80_fake_engine::get_current_context_length() { return this->slots_[(size_t)this->selected_].length; }

int minicpm_v_q80_fake_engine::checkpoint() {
    this->checkpoint_ = this->slots_[(size_t)this->selected_];
    return this->checkpoint_.length;
}

int minicpm_v_q80_fake_engine::restore() {
    this->slots_[(size_t)this->selected_] = this->checkpoint_;
    return this->checkpoint_.length;
}

const flm_batch_api* minicpm_v_q80_fake_engine::batch_api() const {
    static const flm_batch_api api = {
        FLM_BATCH_API_VERSION, sizeof(flm_batch_api),
        [](void* e) { return static_cast<minicpm_v_q80_fake_engine*>(e)->max_slots(); },
        [](void* e) { return static_cast<minicpm_v_q80_fake_engine*>(e)->capacity(); },
        [](void* e) { return static_cast<minicpm_v_q80_fake_engine*>(e)->vocab(); },
        [](void* e, int slot) { return static_cast<minicpm_v_q80_fake_engine*>(e)->select_slot(slot); },
        [](void* e, int n, const int* slots, const int* ids, const uint16_t** logits) {
            return static_cast<minicpm_v_q80_fake_engine*>(e)->decode_step(n, slots, ids, logits);
        },
        [](void* e, int slot) { return static_cast<minicpm_v_q80_fake_engine*>(e)->slot_length(slot); },
        [](void* e, int slot) { return static_cast<minicpm_v_q80_fake_engine*>(e)->slot_clear(slot); },
        [](void* e) { return static_cast<minicpm_v_q80_fake_engine*>(e)->last_error(); },
    };
    return &api;
}

namespace flm::backend {
namespace {
class minicpm_v_q80_fake_backend final : public ModelBackend {
public:
    explicit minicpm_v_q80_fake_backend(const BackendContext& context) {
        if (!context.config) throw std::runtime_error("fake backend needs an LM_Config");
        engine_ = std::make_unique<minicpm_v_q80_fake_engine>(*context.config, context.context_length);
    }
    causal_lm& engine() override { return *engine_; }
    std::string id() const override { return kFlmBackendId; }
    std::string detail() const override { return "fake engine (FLM_MINICPM_V_FAKE=1)"; }

private:
    std::unique_ptr<minicpm_v_q80_fake_engine> engine_;
};
}  // namespace

BackendFactory minicpm_v_q80_fake_factory() {
    return [](const BackendContext& context) -> std::unique_ptr<ModelBackend> {
        return std::make_unique<minicpm_v_q80_fake_backend>(context);
    };
}

BackendTraits minicpm_v_q80_fake_traits() {
    BackendTraits traits;
    traits.needs_npu_xclbin = false;
    traits.needs_npu_device = false;
    return traits;
}
}  // namespace flm::backend

#endif

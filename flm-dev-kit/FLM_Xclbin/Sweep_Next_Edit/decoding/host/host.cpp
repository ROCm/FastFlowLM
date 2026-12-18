// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "typedef.hpp"
#include "buffer.hpp"
#include "decoding_layer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "utils/debug_utils.hpp"
#include "utils/vm_args.hpp"
#include "utils/utils.hpp"
#include "models.h"
#include "metrices.hpp"
#include "tensor_2d.hpp"
#include "lm_config.hpp"

#include <algorithm>
#include <iostream>

static double cosine(const bf16* a, const bf16* b, size_t n) {
    double dot = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (size_t i = 0; i < n; i++) {
        double x = (float)a[i];
        double y = (float)b[i];
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    return dot / (std::sqrt(aa * bb) + 1e-30);
}

static size_t argmax(const bf16* a, size_t n) {
    size_t best = 0;
    for (size_t i = 1; i < n; i++) {
        if ((float)a[i] > (float)a[best]) best = i;
    }
    return best;
}

int main(int argc, char** argv) {
    arg_utils::po::options_description desc("Allowed options");
    arg_utils::po::variables_map vm;
    arg_utils::add_default_options(desc);
    desc.add_options()
        ("model,m", arg_utils::po::value<std::string>()->default_value("SWEEP_NEXT_EDIT_1_5B"), "Model type")
        ("model-dir,p", arg_utils::po::value<std::string>()->default_value(""), "Model package folder (model.q4nx + config.json)")
        ("ref,r", arg_utils::po::value<std::string>()->default_value(""), "Reference safetensors from references/ref_gen.py")
        ("layer,l", arg_utils::po::value<int>()->default_value(0), "Decoder layer to test");

    arg_utils::parse_options(argc, argv, desc, vm);

    std::string model_type = vm["model"].as<std::string>();
    model_list::model_t model = model_list::get_model_type(model_type);
    std::string model_path = vm["model-dir"].as<std::string>();
    std::string reference_path = vm["ref"].as<std::string>();
    if (model_path.empty()) model_path = model_list::get_model_path(model);
    if (reference_path.empty()) reference_path = model_list::get_reference_path(model);
    const int layer_idx = vm["layer"].as<int>();
    const std::string lp = "layer_" + std::to_string(layer_idx) + "_";

    header_print("info", "Testing model: " + model_type + ", layer " + std::to_string(layer_idx));
    header_print("info", "Model path: " + model_path);
    header_print("info", "Reference: " + reference_path);
    LM_Config lm_config;
    lm_config.from_pretrained(model_path);

    const int D = lm_config.hidden_size;
    const int DH = lm_config.head_dim;
    const int DK = lm_config.num_key_value_heads * lm_config.head_dim;
    const int DV = DK;
    lm_config.layer_xclbin_name = model_list::get_layer_xclbin_path(model);
    header_print("info", "Layer xclbin path: " + lm_config.layer_xclbin_name);

    std::unique_ptr<Q4NX> q4nx_model = std::make_unique<Q4NX>(model_path);
    std::unique_ptr<SafeTensors> references = std::make_unique<SafeTensors>(reference_path);

    buffer<int32_t> ids;
    references->load_weights(ids, "input_ids");
    header_print("info", "Tokens: " + std::to_string(ids.size()));

    bool passed = true;
    auto check = [&](const std::string& what, double value, double limit) {
        bool ok = value >= limit;
        std::cout << "\t" << what << ": " << value << " (limit " << limit << ") " << (ok ? "ok" : "FAIL") << std::endl;
        passed = passed && ok;
    };

    buffer<bf16> ref_in;
    references->load_weights(ref_in, lp + "input");
    if (layer_idx == 0) {
        buffer<bf16> embed;
        q4nx_model->load_weights(embed, "model.embed_tokens.weight");
        buffer<bf16> embeddings(ref_in.size());
        for (size_t i = 0; i < ids.size(); i++) {
            memcpy(embeddings.data() + i * D, embed.data() + (size_t)ids[i] * D, D * sizeof(bf16));
        }
        check("embedding cosine", cosine(embeddings.data(), ref_in.data(), ref_in.size()), 0.99999);
    }

    xrt::device npu_inst = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_inst, false);
    npu_app_manager* layer_app_mgr = xclbin_mgr.register_xclbin(lm_config.layer_xclbin_name);

    int context_length = std::max<int>(4096, ids.size());
    context_length = 1 << static_cast<int>(std::ceil(std::log2(context_length)));
    header_print("info", "Max context length: " + std::to_string(context_length));

    decoding_layer layer(model, lm_config, layer_app_mgr, context_length);
    layer.load_weights(*q4nx_model, layer_idx);
    layer.set_context_length(0);

    tensor_2d<bf16> inputs(ref_in, D);
    buffer<bf16> ref_out;
    references->load_weights(ref_out, lp + "output");
    tensor_2d<bf16> ref_outputs(ref_out, D);

    const size_t T = ids.size();
    std::vector<double> step_cos(T);
    time_utils::time_with_unit total_time = {0.0f, "ms"};
    for (size_t i = 0; i < T; i++) {
        time_utils::time_point start = time_utils::now();
        buffer<bf16> output = layer(inputs[i]);
        time_utils::time_point end = time_utils::now();
        total_time.first += time_utils::duration_ms(start, end).first;
        step_cos[i] = cosine(output.data(), ref_outputs[i].data(), D);
    }
    header_print("info", "Layer latency: " + std::to_string(total_time.first / T) + " " + total_time.second);
    for (size_t i = 0; i < T; i += std::max<size_t>(1, T / 16)) {
        std::cout << "\tStep " << i << " cosine: " << step_cos[i] << std::endl;
    }
    size_t worst = std::min_element(step_cos.begin(), step_cos.end()) - step_cos.begin();
    double mean_cos = 0.0;
    size_t below = 0;
    for (double c : step_cos) {
        mean_cos += c / T;
        if (c < 0.999) below++;
    }
    std::cout << "\tsteps below 0.999: " << below << " / " << T << std::endl;
    // limits sit just under the same layer run in plain bf16 on the CPU (see README.md)
    check("layer output, worst step " + std::to_string(worst), step_cos[worst], 0.995);
    check("layer output, mean", mean_cos, 0.9995);

    buffer<bf16> ref_k;
    buffer<bf16> ref_v;
    references->load_weights(ref_k, lp + "k_cache");
    references->load_weights(ref_v, lp + "v_cache");
    tensor_2d<bf16> ref_k_rows(ref_k, DK);
    tensor_2d<bf16> ref_v_rows(ref_v, DV);
    for (size_t pos : {(size_t)0, T / 2, T - 1}) {
        buffer<bf16> k = layer.get_k_cache(pos);
        buffer<bf16> v = layer.get_v_cache(pos);
        for (int h = 0; h < DK / DH; h++) {
            std::string at = " pos " + std::to_string(pos) + " head " + std::to_string(h);
            check("K" + at, cosine(k.data() + h * DH, ref_k_rows[pos].data() + h * DH, DH), 0.999);
            check("V" + at, cosine(v.data() + h * DH, ref_v_rows[pos].data() + h * DH, DH), 0.999);
        }
    }

    buffer<bf16> head_x;
    buffer<bf16> ref_logits;
    references->load_weights(head_x, "lm_head_x");
    references->load_weights(ref_logits, "lm_head_logits");
    buffer<bf16> logits = layer.get_logits(head_x);
    const size_t V = ref_logits.size();
    assert(logits.size() == V);
    check("lm_head logits cosine", cosine(logits.data(), ref_logits.data(), V), 0.999);
    size_t top = argmax(logits.data(), V);
    size_t ref_top = argmax(ref_logits.data(), V);
    std::cout << "\tlm_head top-1: " << top << ", reference " << ref_top << std::endl;
    passed = passed && (top == ref_top);

    float tps = layer.bench(inputs[0]);
    header_print("info", "Approximate TPS (all layers + lm_head, this layer's weights): " + std::to_string(tps));

    layer.set_context_length(context_length - 128);
    {
        time_utils::time_point start = time_utils::now();
        for (int i = 0; i < 100; i++) {
            layer(inputs[0]);
        }
        time_utils::time_point end = time_utils::now();
        time_utils::time_with_unit duration = time_utils::duration_ms(start, end);
        header_print("info", "100 steps at context " + std::to_string(context_length - 128) + ": " + std::to_string(duration.first) + " " + duration.second);
    }

    std::cout << (passed ? "PASSED" : "FAILED") << std::endl;
    return passed ? 0 : 1;
}

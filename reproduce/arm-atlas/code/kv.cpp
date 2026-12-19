// Read-only audit of model dimensions and default cache types. No forward evaluation.
#include "tensor.hpp"
int main() try {
    Model q("compact.gguf");
    const auto cp = llama_context_default_params();
    const int layers = llama_model_n_layer(q.m);
    const int heads = llama_model_n_head_kv(q.m);
    int64_t k = 0, v = 0;
    for (int i = 0; i < layers; ++i) {
        const string prefix = "blk." + to_string(i) + ".attn_";
        auto *key = tensor(q, prefix + "k.weight");
        auto *val = tensor(q, prefix + "v.weight");
        check(key->ne[1] == 128*heads && val->ne[1] == 128*heads, "KV dimensions");
        k += ggml_row_size(cp.type_k, key->ne[1]);
        v += ggml_row_size(cp.type_v, val->ne[1]);
    }
    cout << "layers,kv_heads,head_width,key_type,value_type,key_bytes,value_bytes,context\n"
         << layers << ',' << heads << ",128," << ggml_type_name(cp.type_k) << ','
         << ggml_type_name(cp.type_v) << ',' << k << ',' << v << ',' << llama_n_ctx(q.ctx) << '\n';
} catch (const exception &e) {
    cerr << e.what() << '\n';
    return 1;
}

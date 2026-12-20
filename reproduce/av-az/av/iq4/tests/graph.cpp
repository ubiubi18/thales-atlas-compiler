// Compare standard and CPU_REPACK buffers using the branch's real ggml graph.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpu/repack.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

#if !defined(__aarch64__) || defined(__ARM_FEATURE_DOTPROD)
#error "Use a 64-bit ARM build without DOTPROD"
#endif

constexpr int width = 4096;
constexpr int rows = 512;
static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

static std::vector<float> evaluate(ggml_backend_t cpu, int batch, const std::vector<uint8_t>& q,
                                   const std::vector<float>& input, bool repack) {
    auto wc = ggml_init({1u << 20, nullptr, true});
    auto gc = ggml_init({2u << 20, nullptr, true});
    check(wc && gc, "context");
    auto w = ggml_new_tensor_2d(wc, GGML_TYPE_IQ4_NL, width, rows);
    auto type = repack ? ggml_backend_cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type();
    auto buf = ggml_backend_alloc_ctx_tensors_from_buft(wc, type);
    check(buf && (!repack || w->extra != nullptr), "repack not selected");
    check(ggml_nbytes(w) == q.size(), "weight size");
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
    if (repack) check(std::memcmp(w->data, q.data(), q.size()) != 0, "weight layout unchanged");

    auto x = ggml_new_tensor_2d(gc, GGML_TYPE_F32, width, batch);
    auto y = ggml_mul_mat(gc, w, x);
    auto graph = ggml_new_graph_custom(gc, 32, false);
    ggml_build_forward_expand(graph, y);
    auto data = ggml_backend_alloc_ctx_tensors(gc, cpu);
    check(data && ggml_backend_supports_op(cpu, y), "CPU matrix operation unavailable");
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    check(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS, "graph execution");
    std::vector<float> out(rows*batch);
    check(ggml_nbytes(y) == out.size()*sizeof(float), "output size");
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    ggml_backend_buffer_free(data);
    ggml_backend_buffer_free(buf);
    ggml_free(gc);
    ggml_free(wc);
    return out;
}

int main(int argc, char **argv) try {
    check(argc == 2, "expected path to gate_12.bin");
    auto cpu = ggml_backend_cpu_init();
    check(cpu && ggml_cpu_has_neon(), "NEON CPU");
    ggml_backend_cpu_set_n_threads(cpu, 1);
    std::vector<ggml_bf16_t> gate(width*rows);
    std::ifstream source(argv[1], std::ios::binary);
    check(bool(source.read(reinterpret_cast<char *>(gate.data()), gate.size()*sizeof(gate[0]))), "short gate");
    std::vector<float> floats(gate.size());
    ggml_bf16_to_fp32_row(gate.data(), floats.data(), gate.size());
    std::vector<uint8_t> codes(ggml_row_size(GGML_TYPE_IQ4_NL, width)*rows);
    check(ggml_quantize_chunk(GGML_TYPE_IQ4_NL, floats.data(), codes.data(), 0, rows, width, nullptr)
          == codes.size(), "weight quantization");
    std::mt19937 rand(30165);
    std::vector<float> x(width*12);
    for (auto& v : x) v = (int(rand()%2048)-1024)/1024.f;
    std::puts("batch,outputs,bit_diff,abs_over_1e_4,max_abs,relative_l2,top_row_changes");
    for (int batch = 1; batch <= 12; ++batch) {
        auto ref = evaluate(cpu, batch, codes, x, false);
        auto alt = evaluate(cpu, batch, codes, x, true);
        int bits = 0, large = 0, top = 0;
        double max_err = 0., ss = 0., norm = 0.;
        for (size_t i = 0; i < ref.size(); ++i) {
            check(std::isfinite(ref[i]) && std::isfinite(alt[i]), "non-finite output");
            bits += std::memcmp(&ref[i], &alt[i], sizeof(float)) != 0;
            const double e = std::abs(double(ref[i])-alt[i]);
            large += e > 1e-4;
            max_err = std::max(max_err, e);
            ss += e*e;
            norm += double(ref[i])*ref[i];
        }
        for (int i = 0; i < batch; ++i) {
            auto a = ref.begin()+i*rows, b = alt.begin()+i*rows;
            top += (std::max_element(a, a+rows)-a) != (std::max_element(b, b+rows)-b);
        }
        check(norm > 0, "empty reference");
        std::printf("%d,%zu,%d,%d,%.12g,%.12g,%d\n", batch, ref.size(), bits, large,
                    max_err, std::sqrt(ss/norm), top);
    }
    ggml_backend_free(cpu);
    ggml_quantize_free();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

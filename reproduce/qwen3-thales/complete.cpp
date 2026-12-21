// SPDX-License-Identifier: MIT
// Greedy text completion for the fixed, short-context release.
#include "runner.hpp"

int main(int argc, char** argv) {
    using namespace run;
    try {
        require(argc >= 4, "expected output length and prompt tokens");
        const int steps = std::stoi(argv[1]);
        const int eos = std::stoi(argv[2]);
        const int prompt = argc - 3;
        require(steps > 0 && steps <= T && prompt <= T - steps, "64-token limit");
#ifdef THALES_MLX_BF16
        auto model = std::make_unique<Machine>("cache/plain");
#else
        auto model = std::make_unique<Machine>("cache/qwen3-thales");
#endif
        auto scores = std::make_unique<Scores>();
        KV cache(1, T);
        Vec state;
        for (int i = 0; i < prompt; ++i) {
            int id = std::stoi(argv[i + 3]);
            model->body<1, false>(cache, &id, i, &state);
        }
        for (int i = 0; i < steps; ++i) {
            model->bank.apply<1>(&state, scores.get());
            int id = best(*scores);
            if (id == 151643 || id == eos) break;
            std::cout << id << '\n';
            if (i + 1 < steps) model->body<1, false>(cache, &id, prompt + i, &state);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

// SPDX-License-Identifier: MIT
// Capture final activations, before vocabulary projection, from the frozen AW draft.
#include "../../av-az/aw/packed.hpp"
#include <iostream>
#include <memory>

int main(int argc, char** argv) try {
    tiny::require(argc==1 || (argc==2 && std::string(argv[1])=="--follow"), "usage");
    auto net = std::make_unique<tiny::Network>("draft.aw");
    for (const auto& pair : {std::pair{"fit",640}, {"tune",128}, {"test",256}, {"follow",192}}) {
        const std::string name = pair.first;
        if ((name=="follow") != (argc==2)) continue;
        std::ifstream input(name+".u16", std::ios::binary);
        std::ofstream output(name+".f32", std::ios::binary);
        for (int i = 0; i < pair.second; ++i) {
            uint16_t ids[64];
            tiny::require(bool(input.read(reinterpret_cast<char*>(ids), sizeof(ids))), "short panel");
            for (int pos = 0; pos < 64; ++pos) {
                tiny::require(ids[pos] < tiny::V, "invalid token");
                auto h = net->body(pos ? ids[pos-1] : 1, pos);
                for (float v : h) tiny::require(std::isfinite(v), "invalid activation");
                output.write(reinterpret_cast<const char*>(h.data()), sizeof(h));
            }
        }
        tiny::require(input.peek() == EOF && bool(output.flush()), "I/O or size error");
        std::cout << name << ' ' << pair.second*64 << std::endl;
    }
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }

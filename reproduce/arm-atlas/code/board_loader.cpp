// Read one trusted ECP5 image using the external openFPGALoader file parser.
// The Python driver runs this in a fresh temporary directory for each image.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include "latticeBitParser.hpp"

int main(int argc, char **argv) {
    if (argc != 2) return EXIT_FAILURE;
    try {
        // 0.12 takes (file, machxo2, verbose). 1.2 adds ecp3 before verbose.
        LatticeBitParser image(argv[1], false, false);
        if (image.parse() != EXIT_SUCCESS) return EXIT_FAILURE;
        const int bits = image.getLength();
        if (bits <= 0 || bits % 8) return EXIT_FAILURE;
        auto id = image.getHeaderVal("idcode");
        std::FILE *out = std::fopen("payload.bin", "wbx");
        if (!out) {
            std::perror("payload.bin");
            return EXIT_FAILURE;
        }
        const auto size = static_cast<std::size_t>(bits / 8);
        const auto written = std::fwrite(image.getData(), 1, size, out);
        if (std::fclose(out) || written != size) return EXIT_FAILURE;
        std::printf("\nidcode=%s\n", id.c_str());
        return EXIT_SUCCESS;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}

#include "models/qwen4/adaptive/kernel_source.hpp"

#include <fstream>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::ofstream out(argv[1], std::ios::binary);
    out << flm::qwen4::adaptive::kernel_source();
    out.close();
    return !out;
}

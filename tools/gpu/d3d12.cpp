#include <mathurgy/d3d12/gemm.hpp>
#include "gemm_cases.hpp"

int main(int argc, char** argv) {
    using namespace mathurgy;
    using namespace mathurgy::qualification;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--list") {
            d3d12::list_adapters();
            return 0;
        }
        if (argc != 3) throw std::invalid_argument("usage: mathurgy-qualify-d3d12 <gemm.dxil> <adapter-index> | --list");
        const auto shader = read_shader(argv[1]);
        d3d12::gemm_device device(adapter_index(argv[2]), shader);
        qualify_device(device);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

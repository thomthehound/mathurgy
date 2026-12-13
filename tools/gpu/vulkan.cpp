#include <mathurgy/vulkan/gemm.hpp>
#include "gemm_cases.hpp"

int main(int argc, char** argv) {
    using namespace mathurgy;
    using namespace mathurgy::qualification;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--list") {
            vulkan::list_adapters();
            return 0;
        }
        if (argc != 3) throw std::invalid_argument("usage: mathurgy-qualify-vulkan <gemm.spv> <adapter-index> | --list");
        const auto shader = read_shader(argv[1]);
        vulkan::gemm_device device(adapter_index(argv[2]), shader, 2);
        qualify_device(device);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

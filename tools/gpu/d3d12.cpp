#include <mathurgy/d3d12/runtime.hpp>
#include "gemm_cases.hpp"

int main(int argc, char** argv) {
    using namespace mathurgy;
    using namespace mathurgy::qualification;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--list") {
            d3d12::list_adapters();
            return 0;
        }
        if (argc != 3) throw std::invalid_argument("usage: mathurgy-qualify-d3d12 <shader-directory> <adapter-index> | --list");
        const std::filesystem::path shaders(argv[1]);
        d3d12::device device(adapter_index(argv[2]));
        auto contraction = device.create_pipeline(read_shader(shaders / "gemm.dxil"), {2, 1});
        auto norm = device.create_pipeline(read_shader(shaders / "layer_norm.dxil"), {1, 1});
        qualify_device(device, contraction, norm);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

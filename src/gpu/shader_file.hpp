#pragma once
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace mathurgy::gpu::detail {

inline std::vector<char> read_shader(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open shader: " + path.string());
    const auto size = file.tellg();
    if (size <= 0) throw std::runtime_error("empty shader: " + path.string());
    std::vector<char> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
        throw std::runtime_error("cannot read shader: " + path.string());
    return bytes;
}
}

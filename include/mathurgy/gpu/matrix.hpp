#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace mathurgy::gpu {
constexpr std::size_t matrix_bytes(std::uint32_t rows, std::uint32_t cols) {
    const auto count = std::uint64_t(rows) * cols;
    if (count > UINT32_MAX) throw std::length_error("matrix exceeds shader index range");
    return static_cast<std::size_t>(count) * sizeof(float);
}
}

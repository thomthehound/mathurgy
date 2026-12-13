#pragma once
#include <cstdint>
#include <cstddef>
#include <stdexcept>

namespace mathurgy::gpu {
struct dimensions {
    std::uint32_t rows, cols, inner, padding = 0;
};
static_assert(sizeof(dimensions) == 16);

enum class memory { device, upload, readback };

// Both targets support at least 65535 groups per dispatch dimension.
constexpr bool valid_dispatch(dimensions d) {
    return d.rows && d.cols && d.inner &&
           d.rows <= 65535u * 16 && d.cols <= 65535u * 16 && d.inner <= UINT32_MAX - 15;
}

constexpr std::size_t matrix_bytes(std::uint32_t rows, std::uint32_t cols) {
    const auto count = std::uint64_t(rows) * cols;
    if (count > UINT32_MAX) throw std::length_error("matrix exceeds shader index range");
    return static_cast<std::size_t>(count) * sizeof(float);
}
}

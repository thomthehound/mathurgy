#pragma once
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace mathurgy {

// Row-major logical shape with a row pitch in elements, not bytes.
// The backing span includes inter-row padding but not trailing row padding.
struct row_major_layout {
    std::size_t rows, cols, row_stride = cols;

    constexpr std::size_t span_size() const {
        if (!rows || !cols) return 0;
        if (row_stride < cols) throw std::invalid_argument("row stride smaller than extent");
        if (rows - 1 > (std::numeric_limits<std::size_t>::max() - cols) / row_stride)
            throw std::length_error("matrix layout exceeds address range");
        return (rows - 1) * row_stride + cols;
    }
};
}

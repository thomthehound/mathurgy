#pragma once
#include <mathurgy/core/layout.hpp>
#include <array>

namespace mathurgy {

// x is contiguous; pitches are in elements. The span ends at the last
// logical element, excluding trailing padding.
struct field_layout {
    std::array<std::size_t,3> extent;
    std::size_t row_stride, plane_stride;

    constexpr std::size_t span_size() const {
        const auto [nx,ny,nz]=extent;
        if (!nx || !ny || !nz) return 0;
        const auto plane=row_major_layout{ny,nx,row_stride}.span_size();
        return row_major_layout{nz,plane,plane_stride}.span_size();
    }
};

// Zero denotes a zero-valued exterior sample, not a prescribed boundary node.
enum class field_boundary { periodic, zero };

}

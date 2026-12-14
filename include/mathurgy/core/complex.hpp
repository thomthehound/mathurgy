#pragma once
#include <cstddef>

namespace mathurgy {

// Interleaved binary32 components, real first. Storage does not prescribe
// the arithmetic or accumulation precision of an operator.
struct alignas(8) complex32 {
    float real, imag;
    friend constexpr bool operator==(const complex32&, const complex32&) = default;
};
static_assert(sizeof(complex32) == 8 && offsetof(complex32, imag) == 4);

}

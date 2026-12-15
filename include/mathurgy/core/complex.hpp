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

struct alignas(16) complex64 {
    double real, imag;
    friend constexpr bool operator==(const complex64&, const complex64&) = default;
};
static_assert(sizeof(complex64) == 16 && offsetof(complex64, imag) == 8);

}

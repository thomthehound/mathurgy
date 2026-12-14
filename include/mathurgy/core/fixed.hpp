#pragma once
#include <mathurgy/core/binary.hpp>
#include <array>
#include <cstdint>

namespace mathurgy {

// Signed two's-complement integer, least significant word first.
// The represented value is the integer multiplied by 2^-48.
struct fp16_dot_accumulator {
    std::array<std::uint32_t, 4> words;
    static constexpr int exponent = -48;
    constexpr bool operator==(const fp16_dot_accumulator&) const = default;
};
static_assert(sizeof(fp16_dot_accumulator) == 16);

// Round once, to nearest even, with tininess detected after rounding.
arithmetic_result convert(format to, fp16_dot_accumulator x);
}

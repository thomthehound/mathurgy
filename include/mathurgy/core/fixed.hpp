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

// Exact value = sum(bands[i] * 2^(16*i - 266)). Coefficients are
// signed, redundant radix-65536 digits; carries need not be propagated.
struct bf16_dot_accumulator {
    static constexpr unsigned band_count = 33;
    static constexpr int exponent = -266;
    std::array<std::int64_t, band_count> bands;
    constexpr bool operator==(const bf16_dot_accumulator&) const = default;
};
static_assert(sizeof(bf16_dot_accumulator) == 264);

arithmetic_result convert(format to, const bf16_dot_accumulator& x);
}

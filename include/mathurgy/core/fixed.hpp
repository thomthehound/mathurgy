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

// Exact value = sum(bands[i] * 2^(16*i + exponent)). Coefficients are
// signed, redundant radix-65536 digits; carries need not be propagated.
template<format F>
    requires (F == format::bf16 || F == format::fp32)
struct banded_dot_accumulator {
    static constexpr int exponent = 2 * (1 - traits(F).bias() - (traits(F).precision - 1));
    static constexpr unsigned band_count = (2 * (traits(F).max_exponent_field() - 2) + 2 * traits(F).precision + 15) / 16;
    std::array<std::int64_t, band_count> bands;
    constexpr bool operator==(const banded_dot_accumulator&) const = default;
};
using bf16_dot_accumulator = banded_dot_accumulator<format::bf16>;
using fp32_dot_accumulator = banded_dot_accumulator<format::fp32>;
static_assert(bf16_dot_accumulator::exponent == -266 && sizeof(bf16_dot_accumulator) == 264);
static_assert(fp32_dot_accumulator::exponent == -298 && sizeof(fp32_dot_accumulator) == 280);

arithmetic_result convert(format to, const bf16_dot_accumulator& x);
arithmetic_result convert(format to, const fp32_dot_accumulator& x);
}

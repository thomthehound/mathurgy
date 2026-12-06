#pragma once
#include <cstdint>

namespace mathurgy {
enum class format { fp16, bf16, fp32, fp64, fp80 };

struct format_traits {
    int precision;
    int exponent_bits;
    constexpr int bias() const noexcept { return (1 << (exponent_bits-1))-1; }
    constexpr int max_exponent_field() const noexcept { return (1 << exponent_bits)-1; }
    constexpr std::uint64_t hidden_bit() const noexcept {
        return std::uint64_t{1} << (precision-1);
    }
};

constexpr format_traits traits(format f) {
    switch (f) {
    case format::fp16: return {11,5};
    case format::bf16: return {8,8};
    case format::fp32: return {24,8};
    case format::fp64: return {53,11};
    case format::fp80: return {64,15};
    }
    throw "invalid binary format";
}

// Canonical split encoding; the leading integer bit is implicit for every format.
struct binary {
    bool sign{};
    std::uint16_t exponent{};
    std::uint64_t fraction{};
    constexpr bool operator==(const binary&) const = default;
};

struct exceptions {
    bool invalid{};
    bool overflow{};
    bool underflow{};
    bool inexact{};
};
struct arithmetic_result {
    binary value;
    exceptions flags;
};

// Round to nearest, ties to even; detect tininess after rounding.
arithmetic_result multiply(format f, binary a, binary b);
arithmetic_result add(format f, binary a, binary b);
arithmetic_result subtract(format f, binary a, binary b);
arithmetic_result fma(format f, binary a, binary b, binary c);
arithmetic_result convert(format from, format to, binary x);
}

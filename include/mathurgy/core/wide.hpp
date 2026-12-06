#pragma once
#include <array>
#include <cstdint>

namespace mathurgy {
using limbs128 = std::array<std::uint16_t, 8>;

constexpr limbs128 multiply_wide(std::uint64_t a, std::uint64_t b) noexcept {
    std::array<std::uint64_t, 8> sums{};
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned j = 0; j < 4; ++j)
            sums[i+j] += ((a >> (16*i)) & 0xffffu) * ((b >> (16*j)) & 0xffffu);
    limbs128 result{};
    for (unsigned i = 0; i < 8; ++i) {
        result[i] = static_cast<std::uint16_t>(sums[i]);
        if (i != 7) sums[i+1] += sums[i] >> 16;
    }
    return result;
}
}

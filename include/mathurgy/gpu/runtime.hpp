#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace mathurgy::gpu {
enum class memory { device, upload, readback };

struct groups {
    std::uint32_t x, y = 1, z = 1;
};
using constants = std::array<std::uint32_t, 4>;
static_assert(sizeof(constants) == 16);

struct bindings {
    unsigned reads, writes;
};
}

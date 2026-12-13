#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace mathurgy::gpu {
enum class memory { device, upload, readback, host_visible };
enum class host_access { read, write, read_write };
enum class buffer_usage { storage, indirect };

struct groups {
    std::uint32_t x, y = 1, z = 1;
};
static_assert(sizeof(groups) == 12);
using constants = std::array<std::uint32_t, 4>;
static_assert(sizeof(constants) == 16);

struct bindings {
    unsigned reads, writes;
};
}

#pragma once
#include <initializer_list>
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
// Immediate parameter words, consumed during recording.
using constants = std::initializer_list<std::uint32_t>;

struct bindings {
    unsigned reads, writes, parameter_words = 4;
};
}

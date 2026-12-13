#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace mathurgy::gpu::detail {

// Append a native resource's reserved extent, including alignment gaps.
inline std::uint64_t place_resource(std::uint64_t& end, std::uint64_t size,
                                    std::uint64_t alignment) {
    if (!size || !alignment) throw std::runtime_error("invalid native memory requirements");
    const auto remainder = end % alignment;
    const auto padding = remainder ? alignment - remainder : 0;
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    if (padding > limit - end || size > limit - end - padding)
        throw std::length_error("native allocation group exceeds address range");
    const auto offset = end + padding;
    end = offset + size;
    return offset;
}
}

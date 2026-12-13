#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <stdexcept>

namespace mathurgy::gpu {

// Produce an X-only dispatch packet. The count producer guarantees count <= capacity;
// capacity bounds the native group count. Zero elements produce zero groups.
template<class Device, class Pipeline, class Buffer>
void dispatch_groups(Device& device, Pipeline& pipeline, std::uint32_t capacity,
                     std::uint32_t group_width, Buffer& count, Buffer& arguments) {
    if (!capacity || !group_width || (capacity - 1) / group_width >= 65535 ||
        count.size() != 4 || arguments.size() != sizeof(groups))
        throw std::invalid_argument("invalid dispatch group buffers or extent");
    Buffer* reads[]{&count};
    Buffer* writes[]{&arguments};
    device.dispatch(pipeline, {1}, reads, writes, {group_width, 0, 0, 0});
}
}

#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <stdexcept>

namespace mathurgy::gpu {

// Produce a row-major dispatch grid. The consumer uses row_width as the group
// stride when Y exceeds one, and guards the final partial row. The count
// producer guarantees count <= capacity. Zero elements produce zero X groups.
template<class Device, class Pipeline, class Buffer>
void dispatch_groups(Device& device, Pipeline& pipeline, std::uint32_t capacity,
                     std::uint32_t group_width, std::uint32_t row_width,
                     Buffer& count, Buffer& arguments) {
    if (!capacity || !group_width || !row_width || row_width > 65535 ||
        (capacity - 1) / group_width / row_width >= 65535 ||
        count.size() != 4 || arguments.size() != sizeof(groups))
        throw std::invalid_argument("invalid dispatch group buffers or extent");
    Buffer* reads[]{&count};
    Buffer* writes[]{&arguments};
    device.dispatch(pipeline, {1}, reads, writes, {group_width, row_width, 0, 0});
}
}

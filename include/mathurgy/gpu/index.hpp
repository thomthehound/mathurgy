#pragma once
#include <mathurgy/gpu/scan.hpp>
#include <mathurgy/gpu/view.hpp>

namespace mathurgy::gpu {

template<class Device, class Pipeline, class Buffer>
void iota_uint(Device& device, Pipeline& pipeline, std::uint32_t count, Buffer& output) {
    const auto tiles = scan_tiles(count);
    if (output.size() != std::size_t(count) * 4)
        throw std::invalid_argument("invalid iota buffer");
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {tiles}, {}, writes, {count, 0, 0, 0});
}

// Gather opaque 32-bit elements, allowing repeated indices.
// The index producer guarantees each index is within the input allocation.
template<class Device, class Pipeline, class Buffer>
void gather_uint(Device& device, Pipeline& pipeline, std::uint32_t count,
                 buffer_range<Buffer> input, buffer_range<Buffer> indices, buffer_range<Buffer> output) {
    const auto tiles = scan_tiles(count);
    if (!input.size() || input.size() % 4 || input.size() / 4 > UINT32_MAX ||
        indices.size() != std::size_t(count) * 4 || output.size() != indices.size())
        throw std::invalid_argument("invalid gather buffers");
    const buffer_range<Buffer> reads[]{input, indices}, writes[]{output};
    device.dispatch(pipeline, {tiles}, reads, writes, {count, 0, 0, 0});
}

template<class Device, class Pipeline, class Buffer>
void gather_uint(Device& device, Pipeline& pipeline, std::uint32_t count,
                 Buffer& input, Buffer& indices, Buffer& output) {
    gather_uint(device, pipeline, count, buffer_range(input), buffer_range(indices), buffer_range(output));
}
}

#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <stdexcept>
#include <optional>
#include <utility>
#include <vector>

namespace mathurgy::gpu {

// Fixed-width contiguous blocks; the final block may be shorter.
// Integer addition is modulo 2^32.
template<class Device, class Pipeline, class Buffer>
void reduce_blocks_uint(Device& device, Pipeline& pipeline, std::uint32_t count,
                        std::uint32_t width, Buffer& input, Buffer& output) {
    if (!count || count > 65535u * 256 || !width || width > 65535u * 256)
        throw std::invalid_argument("invalid reduction extent");
    const auto blocks = (count - 1) / width + 1;
    if (blocks > 65535 || input.size() != std::size_t(count) * 4 ||
        output.size() != std::size_t(blocks) * 4)
        throw std::invalid_argument("invalid reduction buffers");
    Buffer* reads[]{&input};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {blocks}, reads, writes, {count, width, 0, 0});
}

template<class Device>
class uint_sum {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    std::uint32_t count;
    std::vector<buffer> levels;

public:
    uint_sum(Device& d, std::uint32_t elements) : device(d), count(elements) {
        if (!count || count > 65535u * 256)
            throw std::invalid_argument("invalid reduction extent");
        for (auto n = (count + 255) / 256; n > 1; n = (n + 255) / 256)
            levels.push_back(device.allocate(std::size_t(n) * 4, memory::device));
    }

    template<class Pipeline>
    void record(Pipeline& reduce, buffer& input, buffer& total) {
        auto* source = &input;
        auto n = count;
        for (auto& level : levels) {
            reduce_blocks_uint(device, reduce, n, 256, *source, level);
            n = (n + 255) / 256;
            source = &level;
        }
        reduce_blocks_uint(device, reduce, n, 256, *source, total);
    }
};

// Offsets are monotone, start at zero and end at count. The producer owns that
// invariant. Empty segments return zero.
template<class Device, class Pipeline, class Buffer>
void segmented_sum_uint(Device& device, Pipeline& pipeline, std::uint32_t count,
                        std::uint32_t segments, Buffer& input, Buffer& offsets, Buffer& output) {
    if (!count || count > 65535u * 256 || !segments || segments > 65535 ||
        input.size() != std::size_t(count) * 4 ||
        offsets.size() != (std::size_t(segments) + 1) * 4 ||
        output.size() != std::size_t(segments) * 4)
        throw std::invalid_argument("invalid segmented reduction buffers");
    Buffer* reads[]{&input, &offsets};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {segments}, reads, writes, {count, 0, 0, 0});
}

// Counts keys in [0,bins); other keys do not contribute. Output is overwritten.
// Workgroup-private bins eliminate global atomic contention.
template<class Device>
class histogram_uint {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    std::uint32_t count, bins, tiles;
    std::optional<buffer> partial;

public:
    histogram_uint(Device& d, std::uint32_t elements, std::uint32_t bin_count)
        : device(d), count(elements), bins(bin_count), tiles(elements / 4096 + (elements % 4096 != 0)) {
        if (!count || count > 65535u * 256 || !bins || bins > 256)
            throw std::invalid_argument("invalid histogram extent");
        if (tiles > 1)
            partial.emplace(device.allocate(std::size_t(tiles) * bins * 4, memory::device));
    }

    template<class Pipeline>
    void record(Pipeline& histogram, Pipeline& reduce, buffer& keys, buffer& output) {
        if (keys.size() != std::size_t(count) * 4 || output.size() != std::size_t(bins) * 4)
            throw std::invalid_argument("invalid histogram buffers");
        auto& destination = partial ? *partial : output;
        buffer* reads[]{&keys};
        buffer* writes[]{&destination};
        device.dispatch(histogram, {tiles}, reads, writes, {count, bins, tiles, 0});
        if (partial)
            reduce_blocks_uint(device, reduce, bins * tiles, tiles, *partial, output);
    }
};
}

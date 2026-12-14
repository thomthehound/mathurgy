#pragma once
#include <mathurgy/gpu/runtime.hpp>
#include <stdexcept>
#include <utility>
#include <vector>
#include <array>
#include <span>

namespace mathurgy::gpu {

constexpr std::uint32_t scan_tiles(std::uint32_t count) {
    if (!count || count > 65535u * 256)
        throw std::invalid_argument("invalid scan element count");
    return (count + 255) / 256;
}

// Exclusive uint32 addition modulo 2^32. Scratch is retained for repeated scans
// of the same extent; the total is produced on the device even for a single tile.
template<class Device>
class exclusive_scan {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    std::uint32_t count;
    std::vector<buffer> levels;

public:
    exclusive_scan(Device& d, std::uint32_t elements) : device(d), count(elements) {
        // At most 65535 first-level totals, hence two pairs of scratch buffers.
        std::array<std::size_t,4> sizes{};
        std::size_t used = 0;
        for (auto tiles = scan_tiles(count); tiles > 1; tiles = scan_tiles(tiles)) {
            sizes[used++] = std::size_t(tiles)*4;
            sizes[used++] = std::size_t(tiles)*4;
        }
        levels = device.allocate_group(std::span(sizes).first(used));
    }

    template<class Pipeline>
    void record(Pipeline& scan, Pipeline& add, buffer& input, buffer& output, buffer& total) {
        if (input.size() != std::size_t(count) * 4 || output.size() != input.size() ||
            total.size() != 4)
            throw std::invalid_argument("invalid scan buffers");

        auto* source = &input;
        auto* destination = &output;
        auto n = count;
        for (std::size_t i = 0; i < levels.size(); i += 2) {
            auto& sums = levels[i];
            auto& prefixes = levels[i+1];
            buffer* reads[]{source};
            buffer* writes[]{destination, &sums};
            device.dispatch(scan, {scan_tiles(n)}, reads, writes, {n, 0, 0, 0});
            n = scan_tiles(n);
            source = &sums;
            destination = &prefixes;
        }
        buffer* reads[]{source};
        buffer* writes[]{destination, &total};
        device.dispatch(scan, {1}, reads, writes, {n, 0, 0, 0});

        for (std::size_t i = levels.size(); i > 0; i -= 2) {
            auto& parent = i == 2 ? output : levels[i - 3];
            auto& offsets = levels[i - 1];
            const auto elements = static_cast<std::uint32_t>(parent.size() / 4);
            buffer* add_reads[]{&offsets};
            buffer* add_writes[]{&parent};
            device.dispatch(add, {scan_tiles(elements)}, add_reads, add_writes, {elements, 0, 0, 0});
        }
    }
};

// Exclusive uint32 sum within each offset-defined range. Offsets are monotone,
// begin at zero and end at count; empty ranges require no output elements.
// The producer owns offset validity.
template<class Device, class Pipeline, class Buffer>
void segmented_scan_uint(Device& device, Pipeline& pipeline, std::uint32_t count,
                         std::uint32_t segments, Buffer& input, Buffer& offsets, Buffer& output) {
    if (!count || count > 65535u * 256 || !segments || segments > 65535 ||
        input.size() != std::size_t(count) * 4 || output.size() != input.size() ||
        offsets.size() != (std::size_t(segments) + 1) * 4)
        throw std::invalid_argument("invalid segmented scan buffers");
    Buffer* reads[]{&input, &offsets};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {segments}, reads, writes, {count, 0, 0, 0});
}

// Flags must be 0 or 1. Prefixes and total are the exclusive scan of those flags.
// Output has input capacity; elements beyond the selected count are untouched.
template<class Device, class Pipeline, class Buffer>
void compact_uint(Device& device, Pipeline& pipeline, std::uint32_t count,
                  Buffer& input, Buffer& flags, Buffer& prefixes, Buffer& output) {
    const auto tiles = scan_tiles(count);
    if (input.size() != std::size_t(count) * 4 || flags.size() != input.size() ||
        prefixes.size() != input.size() || output.size() != input.size())
        throw std::invalid_argument("invalid compaction buffers");
    Buffer* reads[]{&input, &flags, &prefixes};
    Buffer* writes[]{&output};
    device.dispatch(pipeline, {tiles}, reads, writes, {count, 0, 0, 0});
}
}

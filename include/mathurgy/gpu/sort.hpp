#pragma once
#include <mathurgy/gpu/scan.hpp>
#include <bit>

namespace mathurgy::gpu {

// Both implementations sort uint32 keys and associated uint32 payloads in place,
// preserving original order among equal keys.
template<class Device, class Pipeline, class Buffer>
void sort_network_uint(Device& device, Pipeline& pipeline, std::uint32_t count,
                       Buffer& keys, Buffer& payloads) {
    if (!count || count > 256 || keys.size() != std::size_t(count) * 4 ||
        payloads.size() != keys.size())
        throw std::invalid_argument("invalid sorting network buffers");
    Buffer* writes[]{&keys, &payloads};
    device.dispatch(pipeline, {1}, {}, writes, {count, 0, 0, 0});
}

template<class Device>
class radix_sort_uint {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    std::uint32_t count, tiles;
    buffer alternate_keys, alternate_payloads, ranks, counts, offsets, total;
    exclusive_scan<Device> prefix;

public:
    radix_sort_uint(Device& d, std::uint32_t elements)
        : device(d), count(elements), tiles(scan_tiles(elements)),
          alternate_keys(d.allocate(std::size_t(count) * 4, memory::device)),
          alternate_payloads(d.allocate(std::size_t(count) * 4, memory::device)),
          ranks(d.allocate(std::size_t(count) * 4, memory::device)),
          counts(d.allocate(std::size_t(tiles) * 16 * 4, memory::device)),
          offsets(d.allocate(counts.size(), memory::device)),
          total(d.allocate(4, memory::device)), prefix(d, tiles * 16) {}

    // maximum_key bounds the resident keys by construction. Round the
    // significant bit count up to a pair of radix passes so the result
    // always resides in the original allocations, without a final copy.
    template<class Pipeline>
    void record(Pipeline& rank, Pipeline& scan, Pipeline& add, Pipeline& scatter,
                buffer& keys, buffer& payloads, std::uint32_t maximum_key = UINT32_MAX) {
        if (keys.size() != alternate_keys.size() || payloads.size() != keys.size() ||
            &keys == &payloads)
            throw std::invalid_argument("invalid radix sorting buffers");

        auto* source_keys = &keys;
        auto* source_payloads = &payloads;
        auto* destination_keys = &alternate_keys;
        auto* destination_payloads = &alternate_payloads;
        const unsigned bits = (std::bit_width(maximum_key) + 7u) / 8u * 8u;
        for (unsigned shift = 0; shift < bits; shift += 4) {
            buffer* rank_reads[]{source_keys};
            buffer* rank_writes[]{&ranks, &counts};
            device.dispatch(rank, {tiles}, rank_reads, rank_writes, {count, shift, tiles, 0});
            // Digit-major, then tile-major order provides the stable global destination.
            prefix.record(scan, add, counts, offsets, total);
            buffer* scatter_reads[]{source_keys, source_payloads, &ranks, &offsets};
            buffer* scatter_writes[]{destination_keys, destination_payloads};
            device.dispatch(scatter, {tiles}, scatter_reads, scatter_writes, {count, shift, tiles, 0});
            std::swap(source_keys, destination_keys);
            std::swap(source_payloads, destination_payloads);
        }
    }
};
}

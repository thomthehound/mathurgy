#pragma once
#include <mathurgy/gpu/scan.hpp>

namespace mathurgy::gpu {

// Encode consecutive equal uint32 keys (no sorted-input requirement).
// The first run_count keys and run_count+1 offsets are defined. Run lengths
// are adjacent offset differences. All remaining output elements are untouched.
template<class Device>
class run_encoding_uint {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    std::uint32_t count;
    exclusive_scan<Device> prefix;
    buffer heads, ranks;

public:
    run_encoding_uint(Device& d, std::uint32_t elements)
        : device(d), count(elements), prefix(d, elements),
          heads(d.allocate(std::size_t(count) * 4, memory::device)),
          ranks(d.allocate(heads.size(), memory::device)) {}

    template<class Pipeline>
    void record(Pipeline& mark, Pipeline& scan, Pipeline& add, Pipeline& encode,
                buffer& keys, buffer& run_keys, buffer& offsets, buffer& run_count) {
        if (keys.size() != heads.size() || run_keys.size() != keys.size() ||
            offsets.size() != keys.size() + 4 || run_count.size() != 4 || &keys == &run_count)
            throw std::invalid_argument("invalid run encoding buffers");
        const auto tiles = scan_tiles(count);
        buffer* mark_reads[]{&keys};
        buffer* mark_writes[]{&heads};
        device.dispatch(mark, {tiles}, mark_reads, mark_writes, {count, 0, 0, 0});
        prefix.record(scan, add, heads, ranks, run_count);
        buffer* reads[]{&keys, &heads, &ranks, &run_count};
        buffer* writes[]{&run_keys, &offsets};
        device.dispatch(encode, {tiles}, reads, writes, {count, 0, 0, 0});
    }
};
}

#pragma once
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/index.hpp>
#include <mathurgy/gpu/sort.hpp>
#include <mathurgy/gpu/storage.hpp>

namespace mathurgy::gpu {

template<class Device> class csr_transpose;

// Temporary sort storage, reusable across topologies with the same nnz.
// Retain until preparation completes, not throughout numerical execution.
template<class Device>
class csr_transpose_workspace {
    friend class csr_transpose<Device>;
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    typed_buffer<std::uint32_t, buffer> keys;
    std::optional<radix_sort_uint<Device>> radix;

    static std::uint32_t extent(std::uint32_t entries) {
        if (entries) scan_tiles(entries);
        return entries;
    }

public:
    csr_transpose_workspace(Device& device, std::uint32_t entries)
        : keys(device, extent(entries), memory::device) {
        if (entries > 256) radix.emplace(device, entries);
    }
};

// Owns transposed topology and a stable destination-to-source permutation.
// Values are separate: refresh them without rebuilding immutable topology.
template<class Device>
class csr_transpose {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    Device& device;
    std::uint32_t source_rows, source_cols, entries;
    typed_buffer<std::uint32_t, buffer> offsets, indices, permutation;

    static std::uint32_t validate(std::uint32_t rows, std::uint32_t cols, std::uint32_t nnz) {
        if (rows > 65535 || cols > 65535 || nnz > 65535u * 256 ||
            (nnz && (!rows || !cols)))
            throw std::invalid_argument("invalid CSR transpose extent");
        return rows;
    }

public:
    csr_transpose(Device& d, std::uint32_t rows, std::uint32_t cols, std::uint32_t nnz)
        : device(d), source_rows(validate(rows, cols, nnz)), source_cols(cols), entries(nnz),
          offsets(d, std::size_t(cols)+1, memory::device),
          indices(d, nnz, memory::device), permutation(d, nnz, memory::device) {}

    // Source topology and workspace must belong to this device. Input topology is valid by construction. Stable sorting of original
    // column indices preserves source row order and duplicate entries.
    template<class Pipeline>
    void record_topology(csr_transpose_workspace<Device>& scratch,
                         Pipeline& iota, Pipeline& network, Pipeline& rank,
                         Pipeline& scan, Pipeline& add, Pipeline& scatter,
                         Pipeline& make_offsets, Pipeline& make_columns, Pipeline& fill,
                         buffer_view<std::uint32_t, buffer> source_offsets,
                         buffer_view<std::uint32_t, buffer> source_indices) {
        if (source_offsets.size() != std::size_t(source_rows)+1 ||
            source_indices.size() != entries || scratch.keys.size() != entries)
            throw std::invalid_argument("invalid CSR transpose buffers");
        if (!entries) {
            fill32(device, fill, offsets.view(), 0u);
            return;
        }
        copy(device, source_indices, scratch.keys.view());
        iota_uint(device, iota, entries, permutation.native());
        if (entries <= 256)
            sort_network_uint(device, network, entries, scratch.keys.native(), permutation.native());
        else
            scratch.radix->record(rank, scan, add, scatter, scratch.keys.native(), permutation.native(), source_cols - 1);
        buffer* topology_reads[]{&scratch.keys.native(), &permutation.native(),
                                 source_offsets.bytes().allocation_ptr()};
        device.prepare_reads(topology_reads);
        csr_offsets(device, make_offsets, source_cols, entries, scratch.keys.native(), offsets.native());
        const buffer_range<buffer> reads[]{source_offsets.bytes(), permutation.view().bytes()},
                                   writes[]{indices.view().bytes()};
        device.dispatch(make_columns, {scan_tiles(entries)}, reads, writes, {source_rows, entries, 0, 0});
    }

    template<class Pipeline, class T>
        requires (sizeof(T) == 4)
    void record_values(Pipeline& gather, buffer_view<T, buffer> source, buffer_view<T, buffer> destination) {
        if (source.size() != entries || destination.size() != entries)
            throw std::invalid_argument("invalid CSR transpose values");
        if (!entries) return;
        gather_uint(device, gather, entries, source.bytes(), permutation.view().bytes(), destination.bytes());
    }

    template<class T>
    auto view(buffer_view<T, buffer> values) {
        return csr_view<T, std::uint32_t, buffer>(source_rows, offsets.view(), indices.view(), values);
    }
};
}

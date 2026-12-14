#pragma once
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <vector>

namespace mathurgy::gpu {

// Host ingestion of 32-row slices, in entry-major order within each slice.
// No row permutation; duplicates and entry order are retained. The last
// slice has only its actual rows. Padding is storage, never an operand.
class sliced_csr_topology {
    std::uint32_t row_count, column_count;
    std::size_t entry_count;
    std::vector<std::uint32_t> metadata, indices;

    template<class T>
    void pack(std::span<const T> source, std::span<T> destination) const {
        std::size_t first=0;
        for (std::uint32_t row=0;row<row_count;++row) {
            const auto slice=row/slice_rows, lane=row%slice_rows;
            const auto width=std::min(slice_rows,row_count-slice*slice_rows);
            const auto start=metadata[row_count+slice]+lane;
            for (std::uint32_t j=0;j<metadata[row];++j)
                destination[start+j*width]=source[first+j];
            first+=metadata[row];
        }
    }

public:
    static constexpr std::uint32_t slice_rows = 32;
    sliced_csr_topology(std::uint32_t rows, std::uint32_t cols,
                        std::span<const std::uint32_t> offsets,
                        std::span<const std::uint32_t> columns)
        : row_count(rows), column_count(cols), entry_count(columns.size()) {
        if (rows > 65535 || columns.size() > 65535u*256)
            throw std::invalid_argument("invalid sliced CSR extent");
        validate_csr(rows, cols, offsets, columns);
        const auto slices = (rows+slice_rows-1)/slice_rows;
        metadata.resize(std::size_t(rows)+slices);
        std::size_t slots=0;
        for (std::uint32_t s=0;s<slices;++s) {
            const auto first=s*slice_rows, width=std::min(slice_rows,rows-first);
            std::uint32_t depth=0;
            for (std::uint32_t lane=0;lane<width;++lane) {
                const auto row=first+lane, length=offsets[row+1]-offsets[row];
                metadata[row]=length;
                depth=std::max(depth,length);
            }
            metadata[rows+s]=static_cast<std::uint32_t>(slots);
            if (depth > (65535u*256-slots)/width)
                throw std::length_error("sliced CSR padded extent exceeds shader index range");
            slots+=std::size_t(depth)*width;
        }
        indices.resize(slots);
        pack<std::uint32_t>(columns,indices);
    }
    std::uint32_t rows() const noexcept { return row_count; }
    std::uint32_t cols() const noexcept { return column_count; }
    std::span<const std::uint32_t> layout() const noexcept { return metadata; }
    std::span<const std::uint32_t> columns() const noexcept { return indices; }
    std::size_t nnz() const noexcept { return entry_count; }
    std::size_t packed_slots() const noexcept { return indices.size(); }

    // Coefficients follow the original CSR entry order. Padding is untouched;
    // source and destination storage must not overlap.
    void pack_values(std::span<const float> source, std::span<float> destination) const {
        if (source.size()!=nnz() || destination.size()!=packed_slots())
            throw std::invalid_argument("invalid sliced CSR coefficient extent");
        pack<float>(source,destination);
    }
};

// Owns prepared topology independently of coefficient allocations.
// Record the topology copy explicitly and retain both owners through completion.
template<class Buffer>
class sliced_csr_storage {
    std::uint32_t row_count, column_count;
    std::size_t entry_count;
    typed_buffer<std::uint32_t,Buffer> metadata, indices;

    static memory storage_kind(memory kind) {
        if (kind!=memory::upload && kind!=memory::device)
            throw std::invalid_argument("sliced CSR storage requires upload or device memory");
        return kind;
    }
public:
    template<class Device>
    sliced_csr_storage(Device& device,const sliced_csr_topology& data,memory kind)
        : row_count(data.rows()), column_count(data.cols()), entry_count(data.nnz()),
          metadata(device,data.layout().size(),storage_kind(kind)),
          indices(device,data.packed_slots(),kind) {
        if (kind==memory::upload) {
            metadata.write(data.layout());
            indices.write(data.columns());
        }
    }
    std::size_t packed_slots() const noexcept { return indices.size(); }

    template<class Device>
    void record_copy_from(Device& device,sliced_csr_storage& source) {
        if (row_count!=source.row_count || column_count!=source.column_count ||
            entry_count!=source.entry_count || packed_slots()!=source.packed_slots())
            throw std::invalid_argument("incompatible sliced CSR storage");
        copy(device,source.metadata.view(),metadata.view());
        copy(device,source.indices.view(),indices.view());
    }

    // Source offsets describe the original CSR topology used at preparation.
    // Coefficient ranges must not overlap; padding is not written.
    template<bool Tiled=false,class Device,class Pipeline>
    void record_pack_values(Device& device,Pipeline& pipeline,
                            buffer_view<std::uint32_t,Buffer> source_offsets,
                            buffer_view<float,Buffer> source,
                            buffer_view<float,Buffer> destination) {
        if (source_offsets.size()!=std::size_t(row_count)+1 ||
            source.size()!=entry_count || destination.size()!=packed_slots())
            throw std::invalid_argument("invalid sliced CSR coefficient extent");
        if (!entry_count) return;
        const buffer_range<Buffer> reads[]{metadata.view().bytes(),source_offsets.bytes(),source.bytes()},
                                   writes[]{destination.bytes()};
        if constexpr (Tiled)
            device.dispatch(pipeline,{(row_count+31)/32},reads,writes,
                            {row_count,static_cast<std::uint32_t>(packed_slots()),0,0});
        else
            device.dispatch(pipeline,{(row_count+127)/128},reads,writes,{row_count,0,0,0});
    }

    // Scalar row arithmetic, with contiguous slot loads across adjacent lanes.
    // No preparation, allocation or submission occurs here.
    template<class Device,class Pipeline>
    void record_spmv(Device& device,Pipeline& pipeline,Pipeline& fill,
                     buffer_view<float,Buffer> coefficients,
                     buffer_view<float,Buffer> x,buffer_view<float,Buffer> y) {
        if (coefficients.size()!=packed_slots() || x.size()!=column_count || y.size()!=row_count)
            throw std::invalid_argument("invalid sliced CSR SpMV extent");
        if (!row_count) return;
        if (!packed_slots()) {
            fill32(device,fill,y,0.f);
            return;
        }
        const buffer_range<Buffer> reads[]{metadata.view().bytes(),indices.view().bytes(),
                                          coefficients.bytes(),x.bytes()}, writes[]{y.bytes()};
        device.dispatch(pipeline,{(row_count+127)/128},reads,writes,{row_count,0,0,0});
    }
};

template<class Device>
sliced_csr_storage(Device&,const sliced_csr_topology&,memory)
    -> sliced_csr_storage<decltype(std::declval<Device&>().allocate(std::size_t{},memory::device))>;
}

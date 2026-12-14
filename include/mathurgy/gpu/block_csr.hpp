#pragma once
#include <mathurgy/gpu/csr.hpp>

namespace mathurgy::gpu {

// Full rectangular blocks, in row-major order within each stored block.
// Offsets and indices address blocks, not scalar elements. The producer
// validates the block topology with validate_csr at ingestion; duplicates
// contribute with multiplicity and columns need not be sorted.
template<class Buffer>
class block_csr_topology {
    std::uint32_t column_blocks, height, width;
    buffer_view<std::uint32_t,Buffer> row_offsets, column_indices;

public:
    block_csr_topology(std::uint32_t cols,std::uint32_t block_height,std::uint32_t block_width,
                       buffer_view<std::uint32_t,Buffer> offsets,
                       buffer_view<std::uint32_t,Buffer> indices)
        : column_blocks(cols),height(block_height),width(block_width),
          row_offsets(offsets),column_indices(indices) {
        if (!offsets.size() || offsets.size()-1>65535 ||
            !height || height>65535u*4 || !width ||
            offsets.size()-1>UINT32_MAX/height || cols>UINT32_MAX/width ||
            (indices.size() && (offsets.size()==1 || !cols)) ||
            std::uint64_t(height)*width>UINT32_MAX ||
            indices.size()>UINT32_MAX/(std::uint64_t(height)*width))
            throw std::invalid_argument("invalid block CSR extent");
    }

    std::size_t rows() const noexcept { return (row_offsets.size()-1)*height; }
    std::size_t cols() const noexcept { return std::size_t(column_blocks)*width; }
    std::uint32_t block_height() const noexcept { return height; }
    std::uint32_t block_width() const noexcept { return width; }
    std::size_t blocks() const noexcept { return column_indices.size(); }
    std::size_t coefficient_count() const noexcept { return blocks()*height*width; }
    auto offsets() const noexcept { return row_offsets; }
    auto indices() const noexcept { return column_indices; }
};

// C = A*B. Borrow immutable block topology and independently replaceable
// FP32 coefficients. B and C have independent pitches. Only logical output
// cells are written. No expanded scalar topology, packing or scratch.
template<class Device,class Pipeline,class Buffer>
void block_spmm(Device& device,Pipeline& pipeline,Pipeline& fill,
                block_csr_topology<Buffer> a,buffer_view<float,Buffer> values,
                matrix_view<float,Buffer> b,matrix_view<float,Buffer> c) {
    const auto bl=b.layout(),cl=c.layout();
    if (a.cols()!=bl.rows || a.rows()!=cl.rows || bl.cols!=cl.cols ||
        values.size()!=a.coefficient_count() || cl.cols>65535u*32)
        throw std::invalid_argument("invalid block CSR contraction extent");
    if (!cl.rows || !cl.cols) return;
    if (!a.blocks()) {
        fill32(device,fill,c,0.f);
        return;
    }
    validate_matrix_indexing(b); validate_matrix_indexing(c);
    const auto owner=c.bytes().allocation_ptr();
    if (owner==b.bytes().allocation_ptr() || owner==values.bytes().allocation_ptr() ||
        owner==a.offsets().bytes().allocation_ptr() || owner==a.indices().bytes().allocation_ptr())
        throw std::invalid_argument("block CSR output must be distinct");
    const auto columns=static_cast<std::uint32_t>(cl.cols);
    const auto height=a.block_height(),width=a.block_width();
    const buffer_range<Buffer> reads[]{a.offsets().bytes(),a.indices().bytes(),values.bytes(),b.bytes()},
                               writes[]{c.bytes()};
    device.dispatch(pipeline,{(columns-1)/32+1,static_cast<std::uint32_t>(a.offsets().size()-1),
                              (height-1)/4+1},reads,writes,
        {columns,static_cast<std::uint32_t>(bl.row_stride),static_cast<std::uint32_t>(cl.row_stride),
         height,width,0,0,0});
}

}

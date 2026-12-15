#pragma once
#include <mathurgy/gpu/matrix_view.hpp>
#include <array>
#include <bit>

namespace mathurgy::gpu {

struct eigen_status {
    std::uint32_t converged, sweeps;
    float relative_offdiag;
};
static_assert(sizeof(eigen_status)==12);

// Batched real symmetric eigensystems, order 1..32. The input lower
// triangle defines A; the upper triangle is not read. Matrices are stacked
// by rows. Eigenvalues ascend within each batch; eigenvectors are columns.
// Each batch stops independently at ||offdiag||_F <= tolerance*||A||_F
// or the sweep budget. Nonconverged outputs are approximate, not certified.
// Inputs are finite normal or zero, with representable eigenvalues.
template<class Device,class Pipeline,class Buffer>
void symmetric_eigen(Device& device,Pipeline& pipeline,matrix_view<float,Buffer> a,
                     matrix_view<float,Buffer> values,matrix_view<float,Buffer> vectors,
                     buffer_view<eigen_status,Buffer> status,float tolerance,unsigned max_sweeps) {
    const auto l=a.layout(),d=values.layout(),v=vectors.layout();
    if (!l.cols || l.cols>32 || !d.rows || d.rows>65535 || d.cols!=l.cols ||
        l.rows!=d.rows*l.cols || v.rows!=l.rows || v.cols!=l.cols ||
        status.size()!=d.rows || !(tolerance>=0.f && tolerance<1.f))
        throw std::invalid_argument("invalid symmetric eigensystem extent or tolerance");
    validate_matrix_indexing(a); validate_matrix_indexing(values); validate_matrix_indexing(vectors);
    const std::array owners{a.bytes().allocation_ptr(),values.bytes().allocation_ptr(),
                            vectors.bytes().allocation_ptr(),status.bytes().allocation_ptr()};
    for (unsigned i=0;i<owners.size();++i)
        for (unsigned j=0;j<i;++j)
            if (owners[i]==owners[j])
                throw std::invalid_argument("eigensystem allocations must be distinct");
    const buffer_range<Buffer> reads[]{a.bytes()},writes[]{values.bytes(),vectors.bytes(),status.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(d.rows)},reads,writes,
        {static_cast<std::uint32_t>(l.cols),static_cast<std::uint32_t>(l.row_stride),
         static_cast<std::uint32_t>(d.row_stride),static_cast<std::uint32_t>(v.row_stride),
         std::bit_cast<std::uint32_t>(tolerance),max_sweeps,0,0});
}

}

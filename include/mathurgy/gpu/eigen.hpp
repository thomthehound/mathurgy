#pragma once
#include <mathurgy/core/complex.hpp>
#include <mathurgy/gpu/matrix_view.hpp>
#include <array>
#include <bit>

namespace mathurgy::gpu {

struct eigen_status {
    std::uint32_t converged, sweeps;
    float relative_offdiag;
};
static_assert(sizeof(eigen_status)==12);

namespace detail {
template<class T,class Device,class Pipeline,class Buffer,class... Gates>
void record_eigen(Device& device,Pipeline& pipeline,matrix_view<T,Buffer> a,
                  matrix_view<float,Buffer> values,matrix_view<T,Buffer> vectors,
                     buffer_view<eigen_status,Buffer> status,float tolerance,unsigned max_sweeps,Gates... gates) {
    const auto l=a.layout(),d=values.layout(),v=vectors.layout();
    if (!l.cols || l.cols>32 || !d.rows || d.rows>65535 || d.cols!=l.cols ||
        l.rows!=d.rows*l.cols || v.rows!=l.rows || v.cols!=l.cols ||
        status.size()!=d.rows || !(tolerance>=0.f && tolerance<1.f))
        throw std::invalid_argument("invalid eigensystem extent or tolerance");
    validate_matrix_indexing(a); validate_matrix_indexing(values); validate_matrix_indexing(vectors);
    const std::array owners{a.bytes().allocation_ptr(),values.bytes().allocation_ptr(),
                            vectors.bytes().allocation_ptr(),status.bytes().allocation_ptr(),gates.bytes().allocation_ptr()...};
    for (unsigned i=0;i<owners.size();++i)
        for (unsigned j=0;j<i;++j)
            if (owners[i]==owners[j])
                throw std::invalid_argument("eigensystem allocations must be distinct");
    const buffer_range<Buffer> reads[]{a.bytes(),gates.bytes()...},writes[]{values.bytes(),vectors.bytes(),status.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(d.rows)},reads,writes,
        {static_cast<std::uint32_t>(l.cols),static_cast<std::uint32_t>(l.row_stride),
         static_cast<std::uint32_t>(d.row_stride),static_cast<std::uint32_t>(v.row_stride),
         std::bit_cast<std::uint32_t>(tolerance),max_sweeps,0,0});
}

}

// Batched real symmetric eigensystems, order 1..32. The lower triangle
// defines A. Matrices are stacked by rows; eigenvalues ascend within each
// batch and eigenvectors are columns. Each batch independently stops at
// the relative off-diagonal Frobenius tolerance or sweep budget.
// Nonconverged outputs are approximate. Finite normal or zero operands
// and representable eigenvalues are required.
template<class Device,class Pipeline,class Buffer>
void symmetric_eigen(Device& device,Pipeline& pipeline,matrix_view<float,Buffer> a,
                     matrix_view<float,Buffer> values,matrix_view<float,Buffer> vectors,
                     buffer_view<eigen_status,Buffer> status,float tolerance,unsigned max_sweeps) {
    detail::record_eigen(device,pipeline,a,values,vectors,status,tolerance,max_sweeps);
}

// Same contract for complex Hermitian matrices. The real diagonal and
// complex strict lower triangle define A; diagonal imaginary components
// and the upper triangle are not used.
template<class Device,class Pipeline,class Buffer>
void hermitian_eigen(Device& device,Pipeline& pipeline,matrix_view<complex32,Buffer> a,
                     matrix_view<float,Buffer> values,matrix_view<complex32,Buffer> vectors,
                     buffer_view<eigen_status,Buffer> status,float tolerance,unsigned max_sweeps) {
    detail::record_eigen(device,pipeline,a,values,vectors,status,tolerance,max_sweeps);
}

}

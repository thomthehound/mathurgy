#pragma once
#include <mathurgy/gpu/direct_solve.hpp>
#include <array>

namespace mathurgy::gpu {

// One mixed-precision SPD refinement step: d = float(b - A*x),
// solve L L^T d = r in FP32, then x += double(d).
// A is the original FP32 symmetric matrix (lower triangle); L and status
// are from its Cholesky factorization. B and X retain FP64 storage.
// The caller owns the initial estimate, correction storage and iteration
// budget. A rejected factor leaves X and correction unchanged.
// Finite normal or zero operands and representable intermediates required.
// A completed step is not a convergence certificate.
template<class Device,class Pipeline,class Buffer>
void refine_spd_step(Device& device,Pipeline& residual,Pipeline& update,
                     triangular_pipelines<Pipeline>& triangular,
                     matrix_view<float,Buffer> a,matrix_view<float,Buffer> factor,
                     matrix_view<double,Buffer> rhs,matrix_view<double,Buffer> x,
                     matrix_view<float,Buffer> correction,buffer_view<std::uint32_t,Buffer> status) {
    detail::validate_direct_rhs(factor,correction,status);
    const auto l=a.layout(),b=rhs.layout(),v=x.layout(),d=correction.layout();
    if (l.rows!=factor.layout().rows || l.cols!=l.rows ||
        b.rows!=d.rows || b.cols!=d.cols || v.rows!=d.rows || v.cols!=d.cols)
        throw std::invalid_argument("invalid SPD refinement shape");
    if (!d.rows || !d.cols) return;
    validate_matrix_indexing(a); validate_matrix_indexing(rhs); validate_matrix_indexing(x);
    const std::array owners{a.bytes().allocation_ptr(),factor.bytes().allocation_ptr(),
        rhs.bytes().allocation_ptr(),x.bytes().allocation_ptr(),correction.bytes().allocation_ptr(),
        status.bytes().allocation_ptr()};
    for (std::size_t i=0;i<owners.size();++i)
        for (std::size_t j=0;j<i;++j)
            if (owners[i]==owners[j])
                throw std::invalid_argument("SPD refinement allocations must be distinct");
    const auto n=static_cast<std::uint32_t>(d.rows),cols=static_cast<std::uint32_t>(d.cols);
    const groups grid{(cols+31)/32,(n+3)/4};
    const auto xp=static_cast<std::uint32_t>(v.row_stride),dp=static_cast<std::uint32_t>(d.row_stride);
    const buffer_range<Buffer> reads[]{a.bytes(),rhs.bytes(),x.bytes(),status.bytes()},
                               writes[]{correction.bytes()};
    device.dispatch(residual,grid,reads,writes,
        {n,cols,static_cast<std::uint32_t>(l.row_stride),static_cast<std::uint32_t>(b.row_stride),xp,dp,0,0});
    detail::record_triangular(device,triangular,factor,correction,status,triangle::lower,matrix_op::none);
    detail::record_triangular(device,triangular,factor,correction,status,triangle::lower,matrix_op::transpose);
    const buffer_range<Buffer> update_reads[]{correction.bytes(),status.bytes()},update_writes[]{x.bytes()};
    device.dispatch(update,grid,update_reads,update_writes,{n,cols,xp,dp});
}

}

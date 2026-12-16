#pragma once
#include <mathurgy/core/complex.hpp>
#include <mathurgy/gpu/matrix_view.hpp>

namespace mathurgy::gpu {

// D(q)_ij = w_i w_j sum_R Phi(R)_ij phase(q,R).
// Each real force-constant matrix is stacked by rows in translation order;
// phases contain one row per q. w is the inverse square-root mass for
// each coordinate. The caller supplies reciprocal force constants and
// conjugate reciprocal phases so the result is Hermitian. Only the real
// diagonal and complex lower triangle are published, stacked by q.
// No acoustic sum-rule correction, frequency conversion or clipping.
template<class Device,class Pipeline,class Buffer>
void dynamical_matrix(Device& device,Pipeline& pipeline,matrix_view<float,Buffer> force,
                      matrix_view<complex32,Buffer> phases,buffer_view<float,Buffer> weights,
                      matrix_view<complex32,Buffer> output) {
    const auto a=force.layout(),p=phases.layout(),d=output.layout();
    const auto n=a.cols;
    if (!n || n>65535u*8 || !p.cols || p.rows>65535 || a.rows%n ||
        a.rows/n!=p.cols || weights.size()!=n || d.cols!=n || d.rows%n || d.rows/n!=p.rows)
        throw std::invalid_argument("invalid lattice dynamical matrix extent");
    if (!p.rows) return;
    validate_matrix_indexing(force); validate_matrix_indexing(phases); validate_matrix_indexing(output);
    const auto owner=output.bytes().allocation_ptr();
    if (owner==force.bytes().allocation_ptr() || owner==phases.bytes().allocation_ptr() ||
        owner==weights.bytes().allocation_ptr())
        throw std::invalid_argument("dynamical matrix output must be distinct");
    const buffer_range<Buffer> reads[]{force.bytes(),phases.bytes(),weights.bytes()},writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((n+15)/16),static_cast<std::uint32_t>((n+7)/8),
                             static_cast<std::uint32_t>(p.rows)},reads,writes,
        {static_cast<std::uint32_t>(n),static_cast<std::uint32_t>(p.cols),
         static_cast<std::uint32_t>(a.row_stride),static_cast<std::uint32_t>(p.row_stride),
         static_cast<std::uint32_t>(d.row_stride),0,0,0});
}

}

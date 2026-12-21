#pragma once
#include <mathurgy/gpu/eigen.hpp>
#include <mathurgy/gpu/direct_solve.hpp>

namespace mathurgy::gpu {

namespace detail {
template<class Buffer>
void validate_metric_matrix(matrix_view<complex32,Buffer> a,std::size_t batches) {
    const auto l=a.layout();
    if (!batches || batches>65535 || !l.cols || l.cols>32 || l.rows!=batches*l.cols)
        throw std::invalid_argument("invalid batched Hermitian metric extent");
    validate_matrix_indexing(a);
}

template<class Buffer>
void validate_metric_pair(matrix_view<complex32,Buffer> a,matrix_view<complex32,Buffer> b,
                          buffer_view<std::uint32_t,Buffer> status) {
    validate_metric_matrix(a,status.size());
    if (b.layout().rows!=a.layout().rows || b.layout().cols!=a.layout().cols)
        throw std::invalid_argument("Hermitian metric shape mismatch");
    validate_matrix_indexing(b);
    if (a.bytes().allocation_ptr()==b.bytes().allocation_ptr() ||
        a.bytes().allocation_ptr()==status.bytes().allocation_ptr() ||
        b.bytes().allocation_ptr()==status.bytes().allocation_ptr())
        throw std::invalid_argument("Hermitian metric allocations must be distinct");
}
}

// Out-of-place batched Cholesky, S = L L^H. The real diagonal and strict
// lower triangle define S. Publish only the lower triangle of L on success;
// rejected matrices leave the destination intact. Status is the first
// invalid pivot or no_invalid_pivot. No regularization.
template<class Device,class Pipeline,class Buffer>
void hermitian_cholesky(Device& device,Pipeline& pipeline,matrix_view<complex32,Buffer> metric,
                        matrix_view<complex32,Buffer> factor,buffer_view<std::uint32_t,Buffer> status) {
    detail::validate_metric_pair(metric,factor,status);
    const auto a=metric.layout(),l=factor.layout();
    const buffer_range<Buffer> reads[]{metric.bytes()},writes[]{factor.bytes(),status.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(status.size())},reads,writes,
        {static_cast<std::uint32_t>(a.cols),static_cast<std::uint32_t>(a.row_stride),
         static_cast<std::uint32_t>(l.row_stride),0});
}

// C = L^-1 A L^-H via two triangular solves. Only the lower triangle of
// C is published. A failed metric leaves the output unchanged.
template<class Device,class Pipeline,class Buffer>
void hermitian_congruence(Device& device,Pipeline& pipeline,matrix_view<complex32,Buffer> a,
                          matrix_view<complex32,Buffer> factor,matrix_view<complex32,Buffer> reduced,
                          buffer_view<std::uint32_t,Buffer> status) {
    detail::validate_metric_pair(a,reduced,status);
    const auto l=a.layout(),b=factor.layout(),c=reduced.layout();
    if (b.rows!=l.rows || b.cols!=l.cols)
        throw std::invalid_argument("Hermitian factor shape mismatch");
    validate_matrix_indexing(factor);
    if (factor.bytes().allocation_ptr()==a.bytes().allocation_ptr() ||
        factor.bytes().allocation_ptr()==reduced.bytes().allocation_ptr() ||
        factor.bytes().allocation_ptr()==status.bytes().allocation_ptr())
        throw std::invalid_argument("Hermitian factor allocation must be distinct");
    const buffer_range<Buffer> reads[]{a.bytes(),factor.bytes(),status.bytes()},writes[]{reduced.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(status.size())},reads,writes,
        {static_cast<std::uint32_t>(l.cols),static_cast<std::uint32_t>(l.row_stride),
         static_cast<std::uint32_t>(b.row_stride),static_cast<std::uint32_t>(c.row_stride)});
}

// X = L^-H V, in place. Failed metric batches are untouched. This
// operation also supports approximate eigenvectors from a limited sweep.
template<class Device,class Pipeline,class Buffer>
void hermitian_backtransform(Device& device,Pipeline& pipeline,matrix_view<complex32,Buffer> factor,
                             matrix_view<complex32,Buffer> vectors,buffer_view<std::uint32_t,Buffer> status) {
    detail::validate_metric_pair(factor,vectors,status);
    const auto l=factor.layout(),v=vectors.layout();
    const buffer_range<Buffer> reads[]{factor.bytes(),status.bytes()},writes[]{vectors.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(status.size())},reads,writes,
        {static_cast<std::uint32_t>(l.cols),static_cast<std::uint32_t>(l.row_stride),
         static_cast<std::uint32_t>(v.row_stride),0});
}

// Solve A X = S X Lambda using caller-owned factor and reduced storage.
// The eigen pipeline is hermitian_eigen_metric, which gates rejected batches
// before reading the reduced matrix. Failed metric batches publish
// {converged=0,sweeps=0,relative_offdiag=+inf}, leaving values/vectors intact.
template<class Device,class Pipeline,class Buffer>
void generalized_hermitian_eigen(Device& device,Pipeline& cholesky,Pipeline& congruence,
                                 Pipeline& eigen,Pipeline& backtransform,
                                 matrix_view<complex32,Buffer> a,matrix_view<complex32,Buffer> metric,
                                 matrix_view<complex32,Buffer> factor,matrix_view<complex32,Buffer> reduced,
                                 matrix_view<float,Buffer> values,matrix_view<complex32,Buffer> vectors,
                                 buffer_view<std::uint32_t,Buffer> metric_status,
                                 buffer_view<eigen_status,Buffer> status,float tolerance,unsigned max_sweeps) {
    const std::array owners{a.bytes().allocation_ptr(),metric.bytes().allocation_ptr(),
        factor.bytes().allocation_ptr(),reduced.bytes().allocation_ptr(),values.bytes().allocation_ptr(),
        vectors.bytes().allocation_ptr(),metric_status.bytes().allocation_ptr(),status.bytes().allocation_ptr()};
    for (std::size_t i=0;i<owners.size();++i)
        for (std::size_t j=0;j<i;++j)
            if (owners[i]==owners[j])
                throw std::invalid_argument("generalized eigensystem allocations must be distinct");
    const auto l=a.layout(),m=metric.layout(),d=values.layout();
    if (l.rows!=m.rows || l.cols!=m.cols || d.rows!=metric_status.size())
        throw std::invalid_argument("generalized eigensystem batch mismatch");
    hermitian_cholesky(device,cholesky,metric,factor,metric_status);
    hermitian_congruence(device,congruence,a,factor,reduced,metric_status);
    detail::record_eigen(device,eigen,reduced,values,vectors,status,tolerance,max_sweeps,metric_status);
    hermitian_backtransform(device,backtransform,factor,vectors,metric_status);
}

}

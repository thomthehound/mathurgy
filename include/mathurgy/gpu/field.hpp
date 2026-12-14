#pragma once
#include <mathurgy/core/field.hpp>
#include <mathurgy/gpu/view.hpp>
#include <mathurgy/gpu/runtime.hpp>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

template<class T,class Buffer>
class field_view {
    buffer_view<T,Buffer> storage;
    field_layout shape;

public:
    field_view(buffer_view<T,Buffer> range,field_layout layout)
        : storage(range.subview(0,layout.span_size())),shape(layout) {}

    field_layout layout() const noexcept { return shape; }
    buffer_range<Buffer> bytes() const noexcept { return storage.bytes(); }
};

template<class T,class Buffer>
field_view<T,Buffer> field(buffer_view<T,Buffer> range,field_layout layout) {
    return {range,layout};
}

namespace detail {
inline std::uint32_t laplacian_boundary_mask(std::array<float,3> weights,
                                              std::array<field_boundary,3> boundaries) {
    std::uint32_t mask=0;
    for (unsigned d=0;d<3;++d) {
        if (!(weights[d]>=0.f) || !std::isfinite(weights[d]))
            throw std::invalid_argument("invalid Laplacian weight");
        if (boundaries[d]==field_boundary::periodic) mask|=1u<<d;
        else if (boundaries[d]!=field_boundary::zero)
            throw std::invalid_argument("invalid field boundary");
    }
    return mask;
}

template<class Device,class Pipeline,class Buffer>
void record_field_stencil(Device& device,Pipeline& pipeline,
                          field_view<float,Buffer> input,field_view<float,Buffer> output,
                          std::array<float,3> weights,std::uint32_t mask) {
    const auto a=input.layout(),b=output.layout();
    if (a.extent!=b.extent) throw std::invalid_argument("field shape mismatch");
    const auto [nx,ny,nz]=a.extent;
    if (!nx || !ny || !nz) return;
    if (nx>65535u*32 || ny>65535u*4 || nz>65535u ||
        a.row_stride>UINT32_MAX || a.plane_stride>UINT32_MAX ||
        b.row_stride>UINT32_MAX || b.plane_stride>UINT32_MAX ||
        input.bytes().size()/sizeof(float)>UINT32_MAX ||
        output.bytes().size()/sizeof(float)>UINT32_MAX)
        throw std::length_error("field exceeds shader index or dispatch range");
    if (input.bytes().allocation_ptr()==output.bytes().allocation_ptr())
        throw std::invalid_argument("field stencil allocations must be distinct");
    const buffer_range<Buffer> reads[]{input.bytes()},writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((nx-1)/32+1),
                              static_cast<std::uint32_t>((ny-1)/4+1),
                              static_cast<std::uint32_t>(nz)},reads,writes,
        {static_cast<std::uint32_t>(nx),static_cast<std::uint32_t>(ny),static_cast<std::uint32_t>(nz),mask,
         static_cast<std::uint32_t>(a.row_stride),static_cast<std::uint32_t>(a.plane_stride),
         static_cast<std::uint32_t>(b.row_stride),static_cast<std::uint32_t>(b.plane_stride),
         std::bit_cast<std::uint32_t>(weights[0]),std::bit_cast<std::uint32_t>(weights[1]),
         std::bit_cast<std::uint32_t>(weights[2]),0});
}
}

// Apply the axis-weighted negative centered second difference in FP32.
// Weights are nonnegative inverse squared spacings (zero omits an axis).
// Finite normal/zero arithmetic without overflow or nonzero subnormal
// intermediates. Distinct allocations; only logical output cells are written.
template<class Device,class Pipeline,class Buffer>
void negative_laplacian(Device& device,Pipeline& pipeline,
                        field_view<float,Buffer> input,field_view<float,Buffer> output,
                        std::array<float,3> weights,
                        std::array<field_boundary,3> boundaries) {
    detail::record_field_stencil(device,pipeline,input,output,weights,
        detail::laplacian_boundary_mask(weights,boundaries));
}

// Forward Euler diffusion: alpha[d] = dt * diffusivity[d] / h[d]^2.
// Nonnegative alpha with sum <= 1/2 gives a convex stencil. Periodic
// boundaries conserve the field sum in exact arithmetic; zero exterior
// samples permit boundary flux. Same arithmetic and storage domain as
// negative_laplacian. The caller owns and alternates distinct endpoints.
template<class Device,class Pipeline,class Buffer>
void diffuse_step(Device& device,Pipeline& pipeline,
                  field_view<float,Buffer> input,field_view<float,Buffer> output,
                  std::array<float,3> alpha,
                  std::array<field_boundary,3> boundaries) {
    const auto mask=detail::laplacian_boundary_mask(alpha,boundaries);
    if (double(alpha[0])+alpha[1]+alpha[2]>0.5)
        throw std::invalid_argument("unstable explicit diffusion step");
    detail::record_field_stencil(device,pipeline,input,output,alpha,mask);
}

// Prepared compact field operator. No matrix coefficients or topology
// storage. The linear kernel supports the one-dimensional dispatch packets
// used by resident iterative solvers. The caller selects its numerical domain.
class field_laplacian {
    std::array<std::uint32_t,3> shape;
    std::array<std::uint32_t,3> coefficient;
    std::uint32_t mask, count;

public:
    field_laplacian(std::array<std::uint32_t,3> extent,std::array<float,3> weights,
                    std::array<field_boundary,3> boundaries)
        : shape(extent),coefficient{std::bit_cast<std::uint32_t>(weights[0]),
                                   std::bit_cast<std::uint32_t>(weights[1]),
                                   std::bit_cast<std::uint32_t>(weights[2])},
          mask(detail::laplacian_boundary_mask(weights,boundaries)),count(1) {
        for (auto n:shape) {
            if (!n || n>65535u*128/count)
                throw std::invalid_argument("invalid compact field extent");
            count*=n;
        }
    }

    std::uint32_t rows() const noexcept { return count; }
    std::uint32_t cols() const noexcept { return count; }
    std::uint32_t dispatch_groups() const noexcept { return (count-1)/128+1; }

    // Pipeline: negative_laplacian_linear. Input and output are compact.
    template<class Device,class Pipeline,class Buffer>
    void record(Device& device,Pipeline& pipeline,buffer_view<float,Buffer> input,
                buffer_view<float,Buffer> output,Buffer* arguments=nullptr) const {
        if (input.size()!=count || output.size()!=count ||
            input.bytes().allocation_ptr()==output.bytes().allocation_ptr())
            throw std::invalid_argument("invalid compact Laplacian operands");
        const auto [nx,ny,nz]=shape;
        const buffer_range<Buffer> reads[]{input.bytes()},writes[]{output.bytes()};
        const constants params{nx,ny,nz,mask,nx,nx*ny,nx,nx*ny,
                               coefficient[0],coefficient[1],coefficient[2],0};
        if (arguments) device.dispatch_indirect(pipeline,*arguments,reads,writes,params);
        else device.dispatch(pipeline,{dispatch_groups()},reads,writes,params);
    }
};

}

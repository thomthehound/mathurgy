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

// Apply the axis-weighted negative centered second difference in FP32.
// Weights are nonnegative inverse squared spacings (zero omits an axis).
// Finite normal/zero arithmetic without overflow or nonzero subnormal
// intermediates. Distinct allocations; only logical output cells are written.
template<class Device,class Pipeline,class Buffer>
void negative_laplacian(Device& device,Pipeline& pipeline,
                        field_view<float,Buffer> input,field_view<float,Buffer> output,
                        std::array<float,3> weights,
                        std::array<field_boundary,3> boundaries) {
    const auto a=input.layout(),b=output.layout();
    if (a.extent!=b.extent) throw std::invalid_argument("field shape mismatch");
    std::uint32_t mask=0;
    for (unsigned d=0;d<3;++d) {
        if (!(weights[d]>=0.f) || !std::isfinite(weights[d]))
            throw std::invalid_argument("invalid Laplacian weight");
        if (boundaries[d]==field_boundary::periodic) mask|=1u<<d;
        else if (boundaries[d]!=field_boundary::zero)
            throw std::invalid_argument("invalid field boundary");
    }
    const auto [nx,ny,nz]=a.extent;
    if (!nx || !ny || !nz) return;
    if (nx>65535u*32 || ny>65535u*4 || nz>65535u ||
        a.row_stride>UINT32_MAX || a.plane_stride>UINT32_MAX ||
        b.row_stride>UINT32_MAX || b.plane_stride>UINT32_MAX ||
        input.bytes().size()/sizeof(float)>UINT32_MAX ||
        output.bytes().size()/sizeof(float)>UINT32_MAX)
        throw std::length_error("field exceeds shader index or dispatch range");
    if (input.bytes().allocation_ptr()==output.bytes().allocation_ptr())
        throw std::invalid_argument("Laplacian allocations must be distinct");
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

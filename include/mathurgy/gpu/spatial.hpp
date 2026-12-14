#pragma once
#include <mathurgy/gpu/field.hpp>

namespace mathurgy::gpu {

// Planar channels occupy the third field axis. Output extents are explicit.
// Each tap samples output_coordinate * stride + tap * dilation - origin.
// Groups partition contiguous input and output channels independently.
struct spatial_window {
    std::array<std::uint32_t,2> taps, stride, dilation, origin;
    std::array<field_boundary,2> boundary;
    std::uint32_t groups;
};

// Grouped 2D cross-correlation, including depthwise and pointwise cases.
// Weights: [output channel][local input channel][tap y][tap x], with
// independent matrix row pitch. No reversal, bias, implicit padding,
// packing or intermediate storage. FP32 products and accumulation.
template<class Device,class Pipeline,class Buffer>
void spatial_contract(Device& device,Pipeline& pipeline,
                      field_view<float,Buffer> input,matrix_view<float,Buffer> weights,
                      field_view<float,Buffer> output,spatial_window window) {
    const auto a=input.layout(),b=output.layout();
    const auto [ix,iy,ic]=a.extent;
    const auto [ox,oy,oc]=b.extent;
    const auto w=weights.layout();
    if (!ix || !iy || !ic || !oc || !window.groups ||
        ic%window.groups || oc%window.groups || w.rows!=oc ||
        ic>UINT32_MAX || oc>65535u)
        throw std::invalid_argument("invalid spatial channel extent");
    const auto in_group=ic/window.groups,out_group=oc/window.groups;
    std::size_t inner=in_group;
    std::uint32_t mask=0;
    for (unsigned d=0;d<2;++d) {
        if (!window.taps[d] || !window.stride[d] || !window.dilation[d] ||
            window.taps[d]>UINT32_MAX/inner || window.origin[d]>INT32_MAX ||
            a.extent[d]>INT32_MAX || b.extent[d]>INT32_MAX)
            throw std::invalid_argument("invalid spatial window");
        inner*=window.taps[d];
        const auto last=b.extent[d]?b.extent[d]-1:0;
        if (std::uint64_t(last)*window.stride[d]>INT32_MAX ||
            std::uint64_t(window.taps[d]-1)*window.dilation[d]>INT32_MAX ||
            std::uint64_t(last)*window.stride[d]+
                std::uint64_t(window.taps[d]-1)*window.dilation[d]>INT32_MAX)
            throw std::length_error("spatial sample coordinate exceeds signed index range");
        if (window.boundary[d]==field_boundary::periodic) mask|=1u<<d;
        else if (window.boundary[d]!=field_boundary::zero)
            throw std::invalid_argument("invalid spatial boundary");
    }
    if (w.cols!=inner) throw std::invalid_argument("invalid spatial weight extent");
    if (!ox || !oy) return;
    validate_matrix_indexing(weights);
    if (ox>65535u*32 || oy>65535u*4 ||
        a.row_stride>UINT32_MAX || a.plane_stride>UINT32_MAX ||
        b.row_stride>UINT32_MAX || b.plane_stride>UINT32_MAX ||
        input.bytes().size()/sizeof(float)>UINT32_MAX ||
        output.bytes().size()/sizeof(float)>UINT32_MAX)
        throw std::length_error("spatial contraction exceeds shader index or dispatch range");
    const auto owner=output.bytes().allocation_ptr();
    if (owner==input.bytes().allocation_ptr() || owner==weights.bytes().allocation_ptr())
        throw std::invalid_argument("spatial output must be distinct");
    const buffer_range<Buffer> reads[]{input.bytes(),weights.bytes()},writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((ox-1)/32+1),
                              static_cast<std::uint32_t>((oy-1)/4+1),
                              static_cast<std::uint32_t>(oc)},reads,writes,
        {static_cast<std::uint32_t>(ix),static_cast<std::uint32_t>(iy),
         static_cast<std::uint32_t>(ox),static_cast<std::uint32_t>(oy),
         static_cast<std::uint32_t>(a.row_stride),static_cast<std::uint32_t>(a.plane_stride),
         static_cast<std::uint32_t>(b.row_stride),static_cast<std::uint32_t>(b.plane_stride),
         static_cast<std::uint32_t>(in_group),static_cast<std::uint32_t>(out_group),
         window.taps[0],window.taps[1],window.stride[0],window.stride[1],
         window.dilation[0],window.dilation[1],window.origin[0],window.origin[1],
         mask,static_cast<std::uint32_t>(w.row_stride)});
}

}

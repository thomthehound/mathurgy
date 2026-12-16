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

namespace detail {
template<bool Packed,bool Fused=false,class Device,class Pipeline,class Buffer,class... Epilogue>
void record_spatial_contract(Device& device,Pipeline& pipeline,
                             field_layout a,row_major_layout w,field_layout b,
                             buffer_range<Buffer> input,buffer_range<Buffer> weights,
                             buffer_range<Buffer> output,spatial_window window,
                             std::size_t ox,Epilogue... epilogue) {
    const auto [ix,iy,ic]=a.extent;
    const auto [output_width,oy,oc]=b.extent;
    if (output_width!=(Fused?ox/4+std::size_t(ox%4!=0):ox))
        throw std::invalid_argument("invalid spatial output width");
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
            a.extent[d]>INT32_MAX || (d==0?ox:oy)>INT32_MAX)
            throw std::invalid_argument("invalid spatial window");
        inner*=window.taps[d];
        const auto extent=d==0?ox:oy;
        const auto last=extent?extent-1:0;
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
    if constexpr (Packed)
        if (inner>INT32_MAX/16384u)
            throw std::length_error("INT8 spatial accumulator exceeds signed range");
    if (!ox || !oy) return;
    if (output_width>65535u*32 || oy>65535u*4 ||
        a.row_stride>UINT32_MAX || a.plane_stride>UINT32_MAX ||
        b.row_stride>UINT32_MAX || b.plane_stride>UINT32_MAX ||
        w.row_stride>UINT32_MAX || w.span_size()>UINT32_MAX ||
        a.span_size()>UINT32_MAX || b.span_size()>UINT32_MAX)
        throw std::length_error("spatial contraction exceeds shader index or dispatch range");
    const auto owner=output.allocation_ptr();
    if (owner==input.allocation_ptr() || owner==weights.allocation_ptr())
        throw std::invalid_argument("spatial output must be distinct");
    const buffer_range<Buffer> reads[]{input,weights},writes[]{output};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((output_width-1)/32+1),
                              static_cast<std::uint32_t>((oy-1)/4+1),
                              static_cast<std::uint32_t>(oc)},reads,writes,
        {static_cast<std::uint32_t>(ix),static_cast<std::uint32_t>(iy),
         static_cast<std::uint32_t>(ox),static_cast<std::uint32_t>(oy),
         static_cast<std::uint32_t>(a.row_stride),static_cast<std::uint32_t>(a.plane_stride),
         static_cast<std::uint32_t>(b.row_stride),static_cast<std::uint32_t>(b.plane_stride),
         static_cast<std::uint32_t>(in_group),static_cast<std::uint32_t>(out_group),
         window.taps[0],window.taps[1],window.stride[0],window.stride[1],
         window.dilation[0],window.dilation[1],window.origin[0],window.origin[1],
         mask,static_cast<std::uint32_t>(w.row_stride),epilogue...});
}
}

// Grouped 2D cross-correlation, including depthwise and pointwise cases.
// Weights: [output channel][local input channel][tap y][tap x], with
// independent matrix row pitch. No reversal, bias, implicit padding,
// packing or intermediate storage. FP32 products and accumulation.
template<class Device,class Pipeline,class Buffer>
void spatial_contract(Device& device,Pipeline& pipeline,
                      field_view<float,Buffer> input,matrix_view<float,Buffer> weights,
                      field_view<float,Buffer> output,spatial_window window) {
    detail::record_spatial_contract<false>(device,pipeline,input.layout(),weights.layout(),
        output.layout(),input.bytes(),weights.bytes(),output.bytes(),window,output.layout().extent[0]);
}

// Signed INT8 codes, four little-endian lanes per uint32 word. Input and
// weight layouts count bytes; each supplied range begins at a whole word.
// Symmetric zero points; zero exterior samples are integer zero.
// The worst-case term bound guarantees exact signed INT32 accumulation.
template<class Device,class Pipeline,class Buffer>
void spatial_contract_i8(Device& device,Pipeline& pipeline,
                         buffer_view<std::uint32_t,Buffer> input,field_layout input_layout,
                         buffer_view<std::uint32_t,Buffer> weights,row_major_layout weight_layout,
                         field_view<std::int32_t,Buffer> output,spatial_window window) {
    const auto a=input_layout.span_size(),w=weight_layout.span_size();
    detail::record_spatial_contract<true>(device,pipeline,input_layout,weight_layout,output.layout(),
        input.subview(0,a/4+std::size_t(a%4!=0)).bytes(),
        weights.subview(0,w/4+std::size_t(w%4!=0)).bytes(),output.bytes(),window,output.layout().extent[0]);
}

// Materialize a planar exterior-sampled region. Output coordinate (x,y)
// samples input (x-origin.x,y-origin.y); channels are unchanged.
// The caller owns the distinct destination and controls its lifetime.
template<class Device,class Pipeline,class Buffer>
void materialize_halo(Device& device,Pipeline& pipeline,
                      field_view<float,Buffer> input,field_view<float,Buffer> output,
                      std::array<std::uint32_t,2> origin,
                      std::array<field_boundary,2> boundary) {
    const auto a=input.layout(),b=output.layout();
    const auto [ix,iy,ic]=a.extent;
    const auto [ox,oy,oc]=b.extent;
    if (!ix || !iy || oc!=ic || ix>INT32_MAX || iy>INT32_MAX ||
        origin[0]>INT32_MAX || origin[1]>INT32_MAX)
        throw std::invalid_argument("invalid halo extent or origin");
    std::uint32_t mask=0;
    for (unsigned d=0;d<2;++d) {
        if (boundary[d]==field_boundary::periodic) mask|=1u<<d;
        else if (boundary[d]!=field_boundary::zero)
            throw std::invalid_argument("invalid halo boundary");
    }
    if (!ox || !oy || !oc) return;
    if (ox>65535u*32 || oy>65535u*4 || oc>65535u ||
        a.row_stride>UINT32_MAX || a.plane_stride>UINT32_MAX ||
        b.row_stride>UINT32_MAX || b.plane_stride>UINT32_MAX ||
        a.span_size()>UINT32_MAX || b.span_size()>UINT32_MAX)
        throw std::length_error("halo exceeds shader index or dispatch range");
    if (input.bytes().allocation_ptr()==output.bytes().allocation_ptr())
        throw std::invalid_argument("halo allocations must be distinct");
    const buffer_range<Buffer> reads[]{input.bytes()},writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((ox-1)/32+1),
                              static_cast<std::uint32_t>((oy-1)/4+1),
                              static_cast<std::uint32_t>(oc)},reads,writes,
        {static_cast<std::uint32_t>(ix),static_cast<std::uint32_t>(iy),
         static_cast<std::uint32_t>(ox),static_cast<std::uint32_t>(oy),
         static_cast<std::uint32_t>(a.row_stride),static_cast<std::uint32_t>(a.plane_stride),
         static_cast<std::uint32_t>(b.row_stride),static_cast<std::uint32_t>(b.plane_stride),
         origin[0],origin[1],mask,0});
}

// Stage a 3x3 window's local halo per input channel.
template<class Device,class Pipeline,class Buffer>
void spatial_contract_tiled(Device& device,Pipeline& pipeline,
                            field_view<float,Buffer> input,matrix_view<float,Buffer> weights,
                            field_view<float,Buffer> output,spatial_window window) {
    if (window.taps!=std::array<std::uint32_t,2>{3,3} ||
        window.stride!=std::array<std::uint32_t,2>{1,1} ||
        window.dilation!=std::array<std::uint32_t,2>{1,1})
        throw std::invalid_argument("tiled spatial contraction requires unit-stride 3x3 windows");
    spatial_contract(device,pipeline,input,weights,output,window);
}

// Fused INT8 contraction and requantization; output_width counts logical
// samples while the destination field counts packed words.
template<class Device,class Pipeline,class Buffer>
void spatial_contract_requantize_i8(Device& device,Pipeline& pipeline,
                                    buffer_view<std::uint32_t,Buffer> input,field_layout input_layout,
                                    buffer_view<std::uint32_t,Buffer> weights,row_major_layout weight_layout,
                                    field_view<std::uint32_t,Buffer> output,std::size_t output_width,
                                    spatial_window window,std::uint32_t multiplier,unsigned shift,
                                    std::int32_t zero_point) {
    if (!multiplier || shift>24 || zero_point<-128 || zero_point>127)
        throw std::invalid_argument("invalid INT8 requantization contract");
    const auto a=input_layout.span_size(),w=weight_layout.span_size();
    detail::record_spatial_contract<true,true>(device,pipeline,input_layout,weight_layout,output.layout(),
        input.subview(0,a/4+std::size_t(a%4!=0)).bytes(),
        weights.subview(0,w/4+std::size_t(w%4!=0)).bytes(),output.bytes(),window,output_width,
        multiplier,static_cast<std::uint32_t>(shift),std::bit_cast<std::uint32_t>(zero_point),UINT32_MAX/multiplier);
}

// q = saturate_int8(round_even(input * multiplier / 2^shift) + zero_point).
// Exact fixed-point arithmetic for every INT32 input; multiplier is positive,
// shift <= 24. The output layout counts words: ceil(input.x / 4), y, channels.
// Unused lanes of the last logical word are zero; inter-word padding is intact.
template<class Device,class Pipeline,class Buffer>
void requantize_i8(Device& device,Pipeline& pipeline,
                   field_view<std::int32_t,Buffer> input,field_view<std::uint32_t,Buffer> output,
                   std::uint32_t multiplier,unsigned shift,std::int32_t zero_point) {
    const auto a=input.layout(),b=output.layout();
    const auto [nx,ny,nz]=a.extent;
    const auto words=nx/4+std::size_t(nx%4!=0);
    if (!multiplier || shift>24 || zero_point<-128 || zero_point>127 ||
        b.extent!=std::array<std::size_t,3>{words,ny,nz})
        throw std::invalid_argument("invalid INT8 requantization contract");
    if (!nx || !ny || !nz) return;
    if (words>65535u*32 || ny>65535u*4 || nz>65535u ||
        a.row_stride>UINT32_MAX || a.plane_stride>UINT32_MAX ||
        b.row_stride>UINT32_MAX || b.plane_stride>UINT32_MAX ||
        a.span_size()>UINT32_MAX || b.span_size()>UINT32_MAX)
        throw std::length_error("requantization exceeds shader index or dispatch range");
    if (input.bytes().allocation_ptr()==output.bytes().allocation_ptr())
        throw std::invalid_argument("requantization allocations must be distinct");
    const buffer_range<Buffer> reads[]{input.bytes()},writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((words-1)/32+1),
                              static_cast<std::uint32_t>((ny-1)/4+1),
                              static_cast<std::uint32_t>(nz)},reads,writes,
        {static_cast<std::uint32_t>(nx),static_cast<std::uint32_t>(ny),
         static_cast<std::uint32_t>(a.row_stride),static_cast<std::uint32_t>(a.plane_stride),
         static_cast<std::uint32_t>(b.row_stride),static_cast<std::uint32_t>(b.plane_stride),
         multiplier,shift,std::bit_cast<std::uint32_t>(zero_point),UINT32_MAX/multiplier,
         static_cast<std::uint32_t>(words),0});
}

}

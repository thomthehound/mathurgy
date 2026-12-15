#pragma once
#include <mathurgy/core/complex.hpp>
#include <mathurgy/gpu/gemm.hpp>
#include <type_traits>

namespace mathurgy::gpu {

// Native binary64 products and accumulation, real or interleaved complex.
// Select gemm_fp64 or complex_gemm_fp64 to match T. No precision fallback.
// Empty inner dimensions use fill32 over the logical component words.
// Ordinary finite normal or zero operands and intermediates are required.
template<class Device,class Pipeline,class Buffer,class T>
    requires (std::is_same_v<T,double> || std::is_same_v<T,complex64>)
void gemm(Device& device,Pipeline& pipeline,Pipeline& fill,
          matrix_view<T,Buffer> a,matrix_view<T,Buffer> b,matrix_view<T,Buffer> c,
          matrix_op op_a=matrix_op::none,matrix_op op_b=matrix_op::none) {
    const auto al=a.layout(),bl=b.layout(),cl=c.layout();
    const bool ta=op_a!=matrix_op::none,tb=op_b!=matrix_op::none;
    const auto m=ta?al.cols:al.rows,k=ta?al.rows:al.cols,n=tb?bl.rows:bl.cols;
    if (k!=(tb?bl.cols:bl.rows) || cl.rows!=m || cl.cols!=n ||
        m>UINT32_MAX || n>UINT32_MAX || k>UINT32_MAX)
        throw std::invalid_argument("invalid FP64 GEMM shape");
    if (!m || !n) return;
    validate_matrix_indexing(c);
    if (!k) {
        constexpr auto words=sizeof(T)/sizeof(std::uint32_t);
        if (cl.span_size()>UINT32_MAX/words || cl.row_stride>UINT32_MAX/words)
            throw std::length_error("FP64 zero fill exceeds word index range");
        detail::fill_words(device,fill,c.bytes(),static_cast<std::uint32_t>(m*n*words),0,
            static_cast<std::uint32_t>(n*words),static_cast<std::uint32_t>(cl.row_stride*words));
        return;
    }
    const dimensions d{static_cast<std::uint32_t>(m),static_cast<std::uint32_t>(n),
                       static_cast<std::uint32_t>(k)};
    constexpr unsigned tile=16;
    if (!valid_dispatch(d,tile)) throw std::invalid_argument("invalid FP64 GEMM dispatch extent");
    validate_matrix_indexing(a); validate_matrix_indexing(b);
    const auto ar=static_cast<std::uint32_t>(al.row_stride),br=static_cast<std::uint32_t>(bl.row_stride);
    const buffer_range<Buffer> reads[]{a.bytes(),b.bytes()},writes[]{c.bytes()};
    device.dispatch(pipeline,{(d.cols+tile-1)/tile,(d.rows+tile-1)/tile},reads,writes,
        {d.rows,d.cols,d.inner,ta?1u:ar,ta?ar:1u,tb?1u:br,tb?br:1u,
         static_cast<std::uint32_t>(cl.row_stride),
         static_cast<std::uint32_t>(op_a==matrix_op::adjoint),
         static_cast<std::uint32_t>(op_b==matrix_op::adjoint),0,0});
}

}

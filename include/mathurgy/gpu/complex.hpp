#pragma once
#include <mathurgy/core/complex.hpp>
#include <mathurgy/gpu/gemm.hpp>
#include <bit>
#include <stdexcept>

namespace mathurgy::gpu {
namespace detail {

template<class Device, class Pipeline, class Buffer>
void complex_binary(Device& device, Pipeline& pipeline, buffer_view<complex32, Buffer> x,
                    buffer_view<complex32, Buffer> y, buffer_view<complex32, Buffer> output) {
    const auto n = x.size();
    if (y.size() != n || output.size() != n || n > 65535u * 256)
        throw std::invalid_argument("invalid complex vector extent");
    if (!n) return;
    const auto count = static_cast<std::uint32_t>(n);
    const buffer_range<Buffer> reads[]{x.bytes(), y.bytes()}, writes[]{output.bytes()};
    device.dispatch(pipeline, {(count + 255) / 256}, reads, writes, {count, 0, 0, 0});
}

template<class Device, class Pipeline, class Buffer>
void complex_unary(Device& device, Pipeline& pipeline, complex32 factor,
                   buffer_view<complex32, Buffer> x, buffer_view<complex32, Buffer> output) {
    const auto n = x.size();
    if (output.size() != n || n > 65535u * 256)
        throw std::invalid_argument("invalid complex vector extent");
    if (!n) return;
    const auto count = static_cast<std::uint32_t>(n);
    const buffer_range<Buffer> reads[]{x.bytes()}, writes[]{output.bytes()};
    device.dispatch(pipeline, {(count + 255) / 256}, reads, writes,
                    {count, std::bit_cast<std::uint32_t>(factor.real),
                     std::bit_cast<std::uint32_t>(factor.imag), 0});
}
}

// Ordinary componentwise FP32 arithmetic with contraction permitted.
// Inputs and intermediates are finite normal or zero; writable bindings
// are exclusive. Empty vectors record no work. Each pipeline selects
// the corresponding complex operation.
template<class Device, class Pipeline, class Buffer>
void add(Device& device, Pipeline& pipeline, buffer_view<complex32, Buffer> x,
         buffer_view<complex32, Buffer> y, buffer_view<complex32, Buffer> output) {
    detail::complex_binary(device, pipeline, x, y, output);
}

template<class Device, class Pipeline, class Buffer>
void subtract(Device& device, Pipeline& pipeline, buffer_view<complex32, Buffer> x,
              buffer_view<complex32, Buffer> y, buffer_view<complex32, Buffer> output) {
    detail::complex_binary(device, pipeline, x, y, output);
}

template<class Device, class Pipeline, class Buffer>
void multiply(Device& device, Pipeline& pipeline, buffer_view<complex32, Buffer> x,
              buffer_view<complex32, Buffer> y, buffer_view<complex32, Buffer> output) {
    detail::complex_binary(device, pipeline, x, y, output);
}

template<class Device, class Pipeline, class Buffer>
void conjugate(Device& device, Pipeline& pipeline, buffer_view<complex32, Buffer> x,
               buffer_view<complex32, Buffer> output) {
    detail::complex_unary(device, pipeline, {}, x, output);
}

template<class Device, class Pipeline, class Buffer>
void scale(Device& device, Pipeline& pipeline, float factor, buffer_view<complex32, Buffer> x,
           buffer_view<complex32, Buffer> output) {
    detail::complex_unary(device, pipeline, {factor, 0.f}, x, output);
}

template<class Device, class Pipeline, class Buffer>
void scale(Device& device, Pipeline& pipeline, complex32 factor, buffer_view<complex32, Buffer> x,
           buffer_view<complex32, Buffer> output) {
    detail::complex_unary(device, pipeline, factor, x, output);
}

// C = op(A)*op(B), with independent physical pitches. Transpose and adjoint
// change the loads; no operand conversion, temporary storage or allocation.
// Ordinary complex FP32 products and accumulation, contraction permitted.
// The zero pipeline writes the identity for an empty inner dimension.
template<class Device, class Pipeline, class Buffer>
void gemm(Device& device, Pipeline& pipeline, Pipeline& zero,
          matrix_view<complex32,Buffer> a, matrix_view<complex32,Buffer> b,
          matrix_view<complex32,Buffer> c,
          matrix_op op_a = matrix_op::none, matrix_op op_b = matrix_op::none) {
    const auto al=a.layout(), bl=b.layout(), cl=c.layout();
    const bool ta=op_a!=matrix_op::none, tb=op_b!=matrix_op::none;
    const auto m=ta?al.cols:al.rows, k=ta?al.rows:al.cols, n=tb?bl.rows:bl.cols;
    if (k!=(tb?bl.cols:bl.rows) || cl.rows!=m || cl.cols!=n ||
        m>UINT32_MAX || n>UINT32_MAX || k>UINT32_MAX)
        throw std::invalid_argument("invalid complex GEMM shape");
    if (!m || !n) return;
    validate_matrix_indexing(c);
    const auto pitch=static_cast<std::uint32_t>(cl.row_stride);
    if (!k) {
        detail::fill_words(device,zero,c.bytes(),static_cast<std::uint32_t>(m*n),0,
                           pitch==n?0u:static_cast<std::uint32_t>(n),pitch);
        return;
    }
    const dimensions d{static_cast<std::uint32_t>(m),static_cast<std::uint32_t>(n),
                       static_cast<std::uint32_t>(k)};
    constexpr unsigned tile=specification(kernel::complex_gemm).dxil_tile;
    static_assert(tile==specification(kernel::complex_gemm).spirv_tile);
    if (!valid_dispatch(d,tile)) throw std::invalid_argument("invalid complex GEMM dispatch extent");
    validate_matrix_indexing(a); validate_matrix_indexing(b);
    const auto ar=static_cast<std::uint32_t>(al.row_stride), br=static_cast<std::uint32_t>(bl.row_stride);
    const buffer_range<Buffer> reads[]{a.bytes(),b.bytes()}, writes[]{c.bytes()};
    device.dispatch(pipeline,{(d.cols+tile-1)/tile,(d.rows+tile-1)/tile},reads,writes,
                    {d.rows,d.cols,d.inner,ta?1u:ar,ta?ar:1u,tb?1u:br,tb?br:1u,pitch,
                     op_a==matrix_op::adjoint?0x80000000u:0u,
                     op_b==matrix_op::adjoint?0x80000000u:0u,0,0});
}

// y = op(A)*x. Transposed physical columns share coalesced loads across
// lanes; the adjoint additionally conjugates each matrix value at load.
template<class Device, class Pipeline, class Buffer>
void gemv(Device& device, Pipeline& pipeline, Pipeline& zero,
          matrix_view<complex32,Buffer> a, buffer_view<complex32,Buffer> x,
          buffer_view<complex32,Buffer> y, matrix_op op = matrix_op::none) {
    const auto l=a.layout();
    const bool transposed=op!=matrix_op::none;
    const auto rows=transposed?l.cols:l.rows, inner=transposed?l.rows:l.cols;
    if (x.size()!=inner || y.size()!=rows || rows>65535 || inner>UINT32_MAX)
        throw std::invalid_argument("invalid complex GEMV shape");
    if (!rows) return;
    const auto outputs=static_cast<std::uint32_t>(rows);
    if (!inner) {
        detail::fill_words(device,zero,y.bytes(),outputs,0);
        return;
    }
    validate_matrix_indexing(a);
    const auto pitch=static_cast<std::uint32_t>(l.row_stride);
    const buffer_range<Buffer> reads[]{a.bytes(),x.bytes()}, writes[]{y.bytes()};
    const auto groups=transposed&&pitch>1?(outputs+15)/16:outputs;
    device.dispatch(pipeline,{groups},reads,writes,
                    {outputs,static_cast<std::uint32_t>(inner),transposed?1u:pitch,
                     transposed?pitch:1u,op==matrix_op::adjoint?0x80000000u:0u,0,0,0});
}

// Compact output-major partials for the split complex column contraction.
constexpr row_major_layout complex_column_partials_layout(row_major_layout source) {
    return {source.cols, column_partials_layout(source).rows};
}

// A split transposed contraction gives independent workgroups 256 physical
// rows each. The caller owns partial storage with the layout above.
// Both passes are recorded without synchronizing or materializing A^T/A^H.
// Empty domains have the same output semantics as ordinary GEMV.
template<class Device, class Pipeline, class Buffer>
void gemv_transpose_split(Device& device, Pipeline& partial_pipeline, Pipeline& sum_pipeline,
                          Pipeline& zero, matrix_view<complex32,Buffer> a, buffer_view<complex32,Buffer> x,
                          buffer_view<complex32,Buffer> y, buffer_view<complex32,Buffer> partials,
                          matrix_op op = matrix_op::transpose) {
    const auto l=a.layout();
    const auto p=complex_column_partials_layout(l);
    if ((op!=matrix_op::transpose && op!=matrix_op::adjoint) ||
        l.cols>65535 || p.cols>65535 ||
        x.size()!=l.rows || y.size()!=l.cols || partials.size()!=p.span_size())
        throw std::invalid_argument("invalid split complex GEMV extent");
    if (!l.cols) return;
    const auto outputs=static_cast<std::uint32_t>(l.cols);
    if (!l.rows) {
        detail::fill_words(device,zero,y.bytes(),outputs,0);
        return;
    }
    validate_matrix_indexing(a);
    const auto blocks=static_cast<std::uint32_t>(p.cols);
    const buffer_range<Buffer> reads[]{a.bytes(),x.bytes()}, writes[]{partials.bytes()};
    device.dispatch(partial_pipeline,{(outputs+15)/16,blocks},reads,writes,
                    {outputs,static_cast<std::uint32_t>(l.rows),1u,
                     static_cast<std::uint32_t>(l.row_stride),
                     op==matrix_op::adjoint?0x80000000u:0u,blocks,0,0});
    const buffer_range<Buffer> partial_reads[]{partials.bytes()}, result_writes[]{y.bytes()};
    device.dispatch(sum_pipeline,{outputs},partial_reads,result_writes,
                    {outputs*blocks,blocks,0,0});
}

// Small independent compact matrices in strided batches. Strides are in
// complex elements, include any inter-matrix padding, and must cover one
// complete matrix. Views span the population through its last logical
// element. Positive dimensions <= 16; zero batches record no work.
struct batch_strides {
    std::uint32_t a, b, c;
};

template<class Device, class Pipeline, class Buffer>
void gemm_batch(Device& device, Pipeline& pipeline, dimensions d, std::uint32_t batches,
                batch_strides strides, buffer_view<complex32,Buffer> a,
                buffer_view<complex32,Buffer> b, buffer_view<complex32,Buffer> c) {
    if (!d.rows || !d.cols || !d.inner || d.rows>16 || d.cols>16 || d.inner>16)
        throw std::invalid_argument("invalid small complex batch dimensions");
    const auto check=[&](auto view, std::uint32_t stride, std::uint32_t elements) {
        const auto span=batches?std::uint64_t(batches-1)*stride+elements:0;
        if (stride<elements || span>UINT32_MAX || view.size()!=span)
            throw std::invalid_argument("invalid complex batch storage");
    };
    check(a,strides.a,d.rows*d.inner);
    check(b,strides.b,d.inner*d.cols);
    check(c,strides.c,d.rows*d.cols);
    const auto count=std::uint64_t(batches)*d.rows*d.cols;
    if (count>65535u*128) throw std::invalid_argument("invalid complex batch dispatch extent");
    if (!count) return;
    const buffer_range<Buffer> reads[]{a.bytes(),b.bytes()}, writes[]{c.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((count+127)/128)},reads,writes,
                    {d.rows,d.cols,d.inner,static_cast<std::uint32_t>(count),
                     strides.a,strides.b,strides.c,0});
}

}

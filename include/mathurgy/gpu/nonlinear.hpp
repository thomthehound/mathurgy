#pragma once
#include <mathurgy/gpu/matrix_view.hpp>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

namespace detail {
template<class Buffer>
void validate_nonlinear_matrix(matrix_view<float,Buffer> source,
                              matrix_view<float,Buffer> output) {
    const auto s=source.layout(), o=output.layout();
    if (s.rows!=o.rows || s.cols!=o.cols || !s.cols || s.rows>65535 || s.cols>65535)
        throw std::invalid_argument("invalid nonlinear matrix extent");
    validate_matrix_indexing(source); validate_matrix_indexing(output);
}
}

// Rowwise x*gamma/sqrt(mean(x*x)+epsilon), with positive normal epsilon.
// Peak scaling avoids overflow in squares. Finite normal or zero inputs
// and weights, finite output. All writable views are disjoint.
template<class Device,class Pipeline,class Buffer>
void row_rms_norm(Device& device,Pipeline& pipeline,float epsilon,
                  matrix_view<float,Buffer> source,buffer_view<float,Buffer> gamma,
                  matrix_view<float,Buffer> output) {
    detail::validate_nonlinear_matrix(source,output);
    const auto s=source.layout(),o=output.layout();
    if (gamma.size()!=s.cols || !(epsilon>0.f && std::isnormal(epsilon)))
        throw std::invalid_argument("invalid RMS normalization parameters");
    if (!s.rows) return;
    const buffer_range<Buffer> reads[]{source.bytes(),gamma.bytes()},writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(s.rows)},reads,writes,
        {static_cast<std::uint32_t>(s.cols),static_cast<std::uint32_t>(s.row_stride),
         static_cast<std::uint32_t>(o.row_stride),std::bit_cast<std::uint32_t>(std::sqrt(epsilon))});
}

// Rotate adjacent component pairs by caller-supplied (cos,sin) pairs
// per row. Coefficients are finite; unit norm is required only for a
// length-preserving rotation. No implicit phase generation or packing.
template<class Device,class Pipeline,class Buffer>
void pair_rotation(Device& device,Pipeline& pipeline,matrix_view<float,Buffer> source,
                   matrix_view<float,Buffer> coefficients,matrix_view<float,Buffer> output) {
    detail::validate_nonlinear_matrix(source,output);
    detail::validate_nonlinear_matrix(coefficients,output);
    const auto s=source.layout(),c=coefficients.layout(),o=output.layout();
    if (s.cols%2) throw std::invalid_argument("rotation requires complete pairs");
    if (!s.rows) return;
    const buffer_range<Buffer> reads[]{source.bytes(),coefficients.bytes()},writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((s.cols/2+127)/128),static_cast<std::uint32_t>(s.rows)},
        reads,writes,{static_cast<std::uint32_t>(s.cols),static_cast<std::uint32_t>(s.row_stride),
        static_cast<std::uint32_t>(c.row_stride),static_cast<std::uint32_t>(o.row_stride)});
}

// Elementwise SiLU(gate)*value, typically between two contractions
// and an output contraction. Finite inputs and representable output.
template<class Device,class Pipeline,class Buffer>
void gated_silu(Device& device,Pipeline& pipeline,matrix_view<float,Buffer> gate,
                matrix_view<float,Buffer> value,matrix_view<float,Buffer> output) {
    detail::validate_nonlinear_matrix(gate,output);
    detail::validate_nonlinear_matrix(value,output);
    const auto g=gate.layout(),v=value.layout(),o=output.layout();
    if (!g.rows) return;
    const buffer_range<Buffer> reads[]{gate.bytes(),value.bytes()},writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((g.cols+127)/128),static_cast<std::uint32_t>(g.rows)},
        reads,writes,{static_cast<std::uint32_t>(g.cols),static_cast<std::uint32_t>(g.row_stride),
        static_cast<std::uint32_t>(v.row_stride),static_cast<std::uint32_t>(o.row_stride)});
}

}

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

// Residual of a*exp(-b*t)+c against observations, with analytic
// Jacobian columns for (a,b,c). Parameters are resident. Finite normal
// or zero inputs and finite intermediates; exponential underflow is
// permitted. Writable views are disjoint from other live views.
template<class Device,class Pipeline,class Buffer>
void decay_jacobian(Device& device,Pipeline& pipeline,buffer_view<float,Buffer> times,
                    buffer_view<float,Buffer> observations,buffer_view<float,Buffer> parameters,
                    buffer_view<float,Buffer> residual,matrix_view<float,Buffer> jacobian) {
    const auto j=jacobian.layout();
    const auto n=times.size();
    if (n>65535u*256 || observations.size()!=n || residual.size()!=n ||
        parameters.size()!=3 || j.rows!=n || j.cols!=3)
        throw std::invalid_argument("invalid decay Jacobian extent");
    validate_matrix_indexing(jacobian);
    if (!n) return;
    const buffer_range<Buffer> reads[]{times.bytes(),parameters.bytes(),observations.bytes()},
        writes[]{residual.bytes(),jacobian.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((n+255)/256)},reads,writes,
        {static_cast<std::uint32_t>(n),static_cast<std::uint32_t>(j.row_stride),0,0});
}

// Apply the same analytic derivative to a parameter-space direction,
// without materializing the residual or Jacobian.
template<class Device,class Pipeline,class Buffer>
void decay_jvp(Device& device,Pipeline& pipeline,buffer_view<float,Buffer> times,
               buffer_view<float,Buffer> parameters,buffer_view<float,Buffer> direction,
               buffer_view<float,Buffer> output) {
    const auto n=times.size();
    if (n>65535u*256 || parameters.size()!=3 || direction.size()!=3 || output.size()!=n)
        throw std::invalid_argument("invalid decay Jacobian-action extent");
    if (!n) return;
    const buffer_range<Buffer> reads[]{times.bytes(),parameters.bytes(),direction.bytes()},
        writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((n+255)/256)},reads,writes,
        {static_cast<std::uint32_t>(n),0,0,0});
}

// parameters += alpha*step, only on successful direct-solver status
// (UINT32_MAX). The failed solve never publishes a parameter update.
// The caller admits subsequent iterations only after observing status.
// The step and parameter views are disjoint, with finite normal or
// zero arithmetic intermediates.
template<class Device,class Pipeline,class Buffer>
void apply_solved_step(Device& device,Pipeline& pipeline,float alpha,
                       buffer_view<float,Buffer> step,buffer_view<std::uint32_t,Buffer> status,
                       buffer_view<float,Buffer> parameters) {
    const auto n=parameters.size();
    if (n>65535u*256 || step.size()!=n || status.size()!=1 ||
        !(alpha==0.f || std::isnormal(alpha)))
        throw std::invalid_argument("invalid solved step extent or scale");
    if (!n) return;
    const buffer_range<Buffer> reads[]{step.bytes(),status.bytes()},writes[]{parameters.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>((n+255)/256)},reads,writes,
        {static_cast<std::uint32_t>(n),std::bit_cast<std::uint32_t>(alpha),0,0});
}

}

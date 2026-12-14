#pragma once
#include <mathurgy/core/fourier.hpp>
#include <mathurgy/gpu/matrix_view.hpp>
#include <bit>

namespace mathurgy::gpu {

// One workgroup per transform, 1..1024 complex values. Each matrix row
// is one transform with independent physical pitch. The coefficient view
// contains the forward roots for plan.length(). No global scratch.
// Input, coefficients and output follow the native exclusive-write
// binding contract; in-place transforms are not supported.
// Ordinary FP32 arithmetic, finite normal or zero inputs/intermediates.
template<class Device, class Pipeline, class Buffer>
void fft_local(Device& device, Pipeline& pipeline, const radix2_fft_plan& plan,
               buffer_view<complex32,Buffer> coefficients,
               matrix_view<complex32,Buffer> input, matrix_view<complex32,Buffer> output,
               fft_direction direction, fft_normalization normalization) {
    const auto a=input.layout(), b=output.layout();
    const auto n=plan.length();
    if (n>1024 || a.cols!=n || b.cols!=n || a.rows!=b.rows || a.rows>65535 ||
        coefficients.size()!=plan.coefficient_count())
        throw std::invalid_argument("invalid local FFT extent");
    if (!a.rows) return;
    validate_matrix_indexing(input);
    validate_matrix_indexing(output);
    const buffer_range<Buffer> reads[]{input.bytes(),coefficients.bytes()}, writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(a.rows)},reads,writes,
                    {n,plan.stages(),static_cast<std::uint32_t>(a.row_stride),
                     static_cast<std::uint32_t>(b.row_stride),
                     direction==fft_direction::inverse?0x80000000u:0u,
                     std::bit_cast<std::uint32_t>(plan.scale(normalization)),0,0});
}

}

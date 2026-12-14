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

// Local DIF transforms over 2/3/5-smooth lengths. Distinct input and
// output allocations; full-circle coefficients from mixed_radix_fft_plan.
// All stages and digit permutation are local; no global workspace.
template<class Device, class Pipeline, class Buffer>
void fft_local(Device& device, Pipeline& pipeline, const mixed_radix_fft_plan& plan,
               buffer_view<complex32,Buffer> coefficients,
               matrix_view<complex32,Buffer> input, matrix_view<complex32,Buffer> output,
               fft_direction direction, fft_normalization normalization) {
    const auto a=input.layout(), b=output.layout();
    const auto n=plan.length();
    if (a.cols!=n || b.cols!=n || a.rows!=b.rows || a.rows>65535 ||
        coefficients.size()!=plan.coefficient_count())
        throw std::invalid_argument("invalid mixed-radix FFT extent");
    if (!a.rows) return;
    validate_matrix_indexing(input);
    validate_matrix_indexing(output);
    const buffer_range<Buffer> reads[]{input.bytes(),coefficients.bytes()}, writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(a.rows)},reads,writes,
                    {n,plan.radices(),static_cast<std::uint32_t>(a.row_stride),
                     static_cast<std::uint32_t>(b.row_stride),
                     direction==fft_direction::inverse?0x80000000u:0u,
                     std::bit_cast<std::uint32_t>(plan.scale(normalization)),0,0});
}

// Two local factors with the first transforming the strided input
// subsequences. The intermediate is compact [batch, second-frequency,
// first-index]; no additional permutation or global butterfly passes.
struct fft_factors {
    std::uint32_t first, second;
};

inline fft_factors fft_staged_factors(const radix2_fft_plan& plan) {
    if (plan.length()<=1024 || plan.length()>1024u*1024)
        throw std::invalid_argument("staged FFT requires length 2048..1048576");
    const auto first=1u<<(plan.stages()/2);
    return {first,plan.length()/first};
}

inline row_major_layout fft_staged_workspace(const radix2_fft_plan& plan, std::size_t batches) {
    (void)fft_staged_factors(plan);
    return {batches,plan.length()};
}

// Two native dispatches. Scratch is distinct from input, output and roots;
// output may reuse input storage after the first pass. Native exclusive-write
// binding rules apply to each pass. The caller retains all storage.
template<class Device, class Pipeline, class Buffer>
void fft_staged(Device& device, Pipeline& first, Pipeline& second,
                const radix2_fft_plan& plan, buffer_view<complex32,Buffer> coefficients,
                matrix_view<complex32,Buffer> input, matrix_view<complex32,Buffer> output,
                matrix_view<complex32,Buffer> scratch,
                fft_direction direction, fft_normalization normalization) {
    const auto f=fft_staged_factors(plan);
    const auto a=input.layout(), b=output.layout(), w=scratch.layout();
    const auto n=plan.length();
    if (a.cols!=n || b.cols!=n || a.rows!=b.rows || a.rows>65535 ||
        w.rows!=a.rows || w.cols!=n || w.row_stride!=n ||
        coefficients.size()!=plan.coefficient_count())
        throw std::invalid_argument("invalid staged FFT extent");
    if (!a.rows) return;
    validate_matrix_indexing(input);
    validate_matrix_indexing(output);
    validate_matrix_indexing(scratch);
    const auto batches=static_cast<std::uint32_t>(a.rows);
    const auto sign=direction==fft_direction::inverse?0x80000000u:0u;
    const auto scale=std::bit_cast<std::uint32_t>(plan.scale(normalization));
    const buffer_range<Buffer> first_reads[]{input.bytes(),coefficients.bytes()}, first_writes[]{scratch.bytes()};
    device.dispatch(first,{f.first,batches},first_reads,first_writes,
                    {n,f.first,f.second,static_cast<std::uint32_t>(a.row_stride),
                     n,sign,0,0});
    const buffer_range<Buffer> second_reads[]{scratch.bytes(),coefficients.bytes()}, second_writes[]{output.bytes()};
    device.dispatch(second,{f.second,batches},second_reads,second_writes,
                    {n,f.first,f.second,n,static_cast<std::uint32_t>(b.row_stride),sign,
                     scale,0});
}

}

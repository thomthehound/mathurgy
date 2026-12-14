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
    if (plan.length()<4 || plan.length()>1024u*1024)
        throw std::invalid_argument("staged FFT requires length 4..1048576");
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
// Tile=4 groups neighboring transforms using the tiled first/second
// pipelines. Tile=1 uses the independent-transform pipelines.
template<unsigned Tile=1, class Device, class Pipeline, class Buffer>
void fft_staged(Device& device, Pipeline& first, Pipeline& second,
                const radix2_fft_plan& plan, buffer_view<complex32,Buffer> coefficients,
                matrix_view<complex32,Buffer> input, matrix_view<complex32,Buffer> output,
                matrix_view<complex32,Buffer> scratch,
                fft_direction direction, fft_normalization normalization) {
    static_assert(Tile==1 || Tile==4);
    const auto f=fft_staged_factors(plan);
    if constexpr (Tile==4) {
        if (f.first<4) throw std::invalid_argument("tiled FFT requires factors of at least four");
    }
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
    device.dispatch(first,{f.first/Tile,batches},first_reads,first_writes,
                    {n,f.first,f.second,static_cast<std::uint32_t>(a.row_stride),
                     n,sign,0,0});
    const buffer_range<Buffer> second_reads[]{scratch.bytes(),coefficients.bytes()}, second_writes[]{output.bytes()};
    device.dispatch(second,{f.second/Tile,batches},second_reads,second_writes,
                    {n,f.first,f.second,n,static_cast<std::uint32_t>(b.row_stride),sign,
                     scale,0});
}

inline row_major_layout fft_staged_workspace(const staged_mixed_fft_plan& plan, std::size_t batches) {
    return {batches,plan.length()};
}

// Direct smooth-length two-pass transform with a compact intermediate.
// Each pass uses the corresponding local DIF schedule and full-circle
// roots of the entire transform. Output can reuse input storage.
template<class Device, class Pipeline, class Buffer>
void fft_staged(Device& device, Pipeline& first, Pipeline& second,
                const staged_mixed_fft_plan& plan, buffer_view<complex32,Buffer> coefficients,
                matrix_view<complex32,Buffer> input, matrix_view<complex32,Buffer> output,
                matrix_view<complex32,Buffer> scratch,
                fft_direction direction, fft_normalization normalization) {
    const auto a=input.layout(), b=output.layout(), w=scratch.layout();
    const auto n=plan.length();
    const auto f=plan.first().length(), g=plan.second().length();
    if (a.cols!=n || b.cols!=n || a.rows!=b.rows || a.rows>65535 ||
        w.rows!=a.rows || w.cols!=n || w.row_stride!=n ||
        coefficients.size()!=plan.coefficient_count())
        throw std::invalid_argument("invalid staged mixed FFT extent");
    if (!a.rows) return;
    validate_matrix_indexing(input);
    validate_matrix_indexing(output);
    validate_matrix_indexing(scratch);
    const auto batches=static_cast<std::uint32_t>(a.rows);
    const auto sign=direction==fft_direction::inverse?0x80000000u:0u;
    const auto scale=std::bit_cast<std::uint32_t>(plan.scale(normalization));
    const buffer_range<Buffer> first_reads[]{input.bytes(),coefficients.bytes()}, first_writes[]{scratch.bytes()};
    device.dispatch(first,{f,batches},first_reads,first_writes,
                    {n,f,g,static_cast<std::uint32_t>(a.row_stride),
                     n,sign,plan.second().radices(),0});
    const buffer_range<Buffer> second_reads[]{scratch.bytes(),coefficients.bytes()}, second_writes[]{output.bytes()};
    device.dispatch(second,{g,batches},second_reads,second_writes,
                    {n,f,g,n,static_cast<std::uint32_t>(b.row_stride),sign,
                     plan.first().radices(),scale});
}

// A fused Bluestein transform: two local FFTs and the convolution product
// execute in shared memory. Forward chirp and unnormalized forward
// convolution spectrum are reusable for both directions. Distinct output.
template<class Device, class Pipeline, class Buffer>
void fft_bluestein_local(Device& device, Pipeline& pipeline, const bluestein_fft_plan& plan,
                         buffer_view<complex32,Buffer> chirp,
                         buffer_view<complex32,Buffer> roots,
                         buffer_view<complex32,Buffer> spectrum,
                         matrix_view<complex32,Buffer> input, matrix_view<complex32,Buffer> output,
                         fft_direction direction, fft_normalization normalization) {
    const auto a=input.layout(), b=output.layout();
    const auto convolution=plan.convolution_plan();
    const auto n=plan.length(), m=convolution.length();
    if (m>1024 || a.cols!=n || b.cols!=n || a.rows!=b.rows || a.rows>65535 ||
        chirp.size()!=n || roots.size()!=convolution.coefficient_count() || spectrum.size()!=m)
        throw std::invalid_argument("invalid local Bluestein extent");
    if (!a.rows) return;
    validate_matrix_indexing(input);
    validate_matrix_indexing(output);
    const buffer_range<Buffer> reads[]{input.bytes(),roots.bytes(),chirp.bytes(),spectrum.bytes()};
    const buffer_range<Buffer> writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(a.rows)},reads,writes,
                    {n,m,convolution.stages(),static_cast<std::uint32_t>(a.row_stride),
                     static_cast<std::uint32_t>(b.row_stride),
                     direction==fft_direction::inverse?0x80000000u:0u,
                     std::bit_cast<std::uint32_t>(plan.scale(normalization)/float(m)),0});
}

// Large Bluestein uses two equally sized compact work arrays; the
// staged FFT reuses its input after consuming it. No implicit allocation.
inline row_major_layout fft_bluestein_workspace(const bluestein_fft_plan& plan, std::size_t batches) {
    const auto convolution=plan.convolution_plan();
    (void)fft_staged_factors(convolution);
    return {batches,convolution.length()};
}

template<class Device, class Pipeline, class Buffer>
void fft_bluestein_staged(Device& device, Pipeline& prepare, Pipeline& product, Pipeline& finish,
                          Pipeline& first, Pipeline& second, const bluestein_fft_plan& plan,
                          buffer_view<complex32,Buffer> chirp, buffer_view<complex32,Buffer> roots,
                          buffer_view<complex32,Buffer> spectrum,
                          matrix_view<complex32,Buffer> input, matrix_view<complex32,Buffer> output,
                          matrix_view<complex32,Buffer> work, matrix_view<complex32,Buffer> scratch,
                          fft_direction direction, fft_normalization normalization) {
    const auto a=input.layout(), b=output.layout();
    const auto convolution=plan.convolution_plan();
    const auto n=plan.length(), m=convolution.length();
    const auto w=work.layout(), t=scratch.layout();
    if (m<4 || a.cols!=n || b.cols!=n || a.rows!=b.rows || a.rows>65535 ||
        w.rows!=a.rows || t.rows!=a.rows || w.cols!=m || t.cols!=m ||
        w.row_stride!=m || t.row_stride!=m || chirp.size()!=n ||
        roots.size()!=convolution.coefficient_count() || spectrum.size()!=m)
        throw std::invalid_argument("invalid staged Bluestein extent");
    if (!a.rows) return;
    validate_matrix_indexing(input); validate_matrix_indexing(output);
    validate_matrix_indexing(work); validate_matrix_indexing(scratch);
    const auto batches=static_cast<std::uint32_t>(a.rows);
    const auto sign=direction==fft_direction::inverse?0x80000000u:0u;
    const auto scale=std::bit_cast<std::uint32_t>(plan.scale(normalization));
    const buffer_range<Buffer> pre_reads[]{input.bytes(),chirp.bytes()}, pre_writes[]{work.bytes()};
    device.dispatch(prepare,{(m+127)/128,batches},pre_reads,pre_writes,
                    {n,m,static_cast<std::uint32_t>(a.row_stride),sign,0,0,0,0});
    fft_staged(device,first,second,convolution,roots,work,work,scratch,
               fft_direction::forward,fft_normalization::none);
    const buffer_range<Buffer> product_reads[]{work.bytes(),spectrum.bytes()}, product_writes[]{scratch.bytes()};
    device.dispatch(product,{(m+127)/128,batches},product_reads,product_writes,
                    {n,m,0,0,0,0,0,0});
    fft_staged(device,first,second,convolution,roots,scratch,scratch,work,
               fft_direction::inverse,fft_normalization::by_length);
    const buffer_range<Buffer> post_reads[]{scratch.bytes(),chirp.bytes()}, post_writes[]{output.bytes()};
    device.dispatch(finish,{(n+127)/128,batches},post_reads,post_writes,
                    {n,m,static_cast<std::uint32_t>(b.row_stride),sign,scale,0,0,0});
}

// Four-pass Bluestein: fuse the chirp/extension into the forward first
// pass, spectral multiplication into the forward second pass, and
// truncation/chirp/normalization into the inverse second pass. The two
// compact work arrays have the same layout as the unfused schedule.
// Tile=4 uses the corresponding tiled pipelines for all four passes.
template<unsigned Tile=1, class Device, class Pipeline, class Buffer>
void fft_bluestein_fused(Device& device, Pipeline& prepare_first, Pipeline& product_second,
                         Pipeline& first, Pipeline& finish_second, const bluestein_fft_plan& plan,
                         buffer_view<complex32,Buffer> chirp, buffer_view<complex32,Buffer> roots,
                         buffer_view<complex32,Buffer> spectrum,
                         matrix_view<complex32,Buffer> input, matrix_view<complex32,Buffer> output,
                         matrix_view<complex32,Buffer> work, matrix_view<complex32,Buffer> scratch,
                         fft_direction direction, fft_normalization normalization) {
    const auto a=input.layout(), b=output.layout();
    const auto convolution=plan.convolution_plan();
    static_assert(Tile==1 || Tile==4);
    const auto f=fft_staged_factors(convolution);
    if constexpr (Tile==4) {
        if (f.first<4) throw std::invalid_argument("tiled Bluestein requires factors of at least four");
    }
    const auto n=plan.length(), m=convolution.length();
    const auto w=work.layout(), t=scratch.layout();
    if (a.cols!=n || b.cols!=n || a.rows!=b.rows || a.rows>65535 ||
        w.rows!=a.rows || t.rows!=a.rows || w.cols!=m || t.cols!=m ||
        w.row_stride!=m || t.row_stride!=m || chirp.size()!=n ||
        roots.size()!=convolution.coefficient_count() || spectrum.size()!=m)
        throw std::invalid_argument("invalid fused Bluestein extent");
    if (!a.rows) return;
    validate_matrix_indexing(input); validate_matrix_indexing(output);
    validate_matrix_indexing(work); validate_matrix_indexing(scratch);
    const auto batches=static_cast<std::uint32_t>(a.rows);
    const auto sign=direction==fft_direction::inverse?0x80000000u:0u;
    const auto scale=std::bit_cast<std::uint32_t>(plan.scale(normalization)/float(m));
    const buffer_range<Buffer> pre_reads[]{input.bytes(),roots.bytes(),chirp.bytes()};
    const buffer_range<Buffer> work_write[]{work.bytes()}, scratch_write[]{scratch.bytes()};
    device.dispatch(prepare_first,{f.first/Tile,batches},pre_reads,work_write,
                    {m,f.first,f.second,static_cast<std::uint32_t>(a.row_stride),m,sign,0,n});
    const buffer_range<Buffer> product_reads[]{work.bytes(),roots.bytes(),spectrum.bytes()};
    device.dispatch(product_second,{f.second/Tile,batches},product_reads,scratch_write,
                    {m,f.first,f.second,m,m,0,0,0});
    const buffer_range<Buffer> inverse_reads[]{scratch.bytes(),roots.bytes()};
    device.dispatch(first,{f.first/Tile,batches},inverse_reads,work_write,
                    {m,f.first,f.second,m,m,0x80000000u,0,0});
    const buffer_range<Buffer> post_reads[]{work.bytes(),roots.bytes(),chirp.bytes()};
    const buffer_range<Buffer> post_writes[]{output.bytes()};
    device.dispatch(finish_second,{f.second/Tile,batches},post_reads,post_writes,
                    {m,f.first,f.second,m,static_cast<std::uint32_t>(b.row_stride),sign,scale,n});
}

}

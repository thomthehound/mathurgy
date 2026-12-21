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

// Each column of each row-stacked matrix is an independent smooth FFT.
// Preserve the matrix order and independent physical row pitches.
// The pipeline is fft_mixed_columns; no global scratch or permutation.
template<class Device, class Pipeline, class Buffer>
void fft_columns(Device& device, Pipeline& pipeline, const mixed_radix_fft_plan& plan,
                 buffer_view<complex32,Buffer> coefficients,
                 matrix_view<complex32,Buffer> input, matrix_view<complex32,Buffer> output,
                 fft_direction direction, fft_normalization normalization) {
    const auto a=input.layout(), b=output.layout();
    const auto n=plan.length();
    if (a.rows!=b.rows || a.cols!=b.cols || a.rows%n ||
        a.rows/n>65535 || a.cols>65535 || coefficients.size()!=n)
        throw std::invalid_argument("invalid column FFT extent");
    if (!a.rows || !a.cols) return;
    validate_matrix_indexing(input);
    validate_matrix_indexing(output);
    const buffer_range<Buffer> reads[]{input.bytes(),coefficients.bytes()}, writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(a.cols),static_cast<std::uint32_t>(a.rows/n)},
                    reads,writes,{n,plan.radices(),static_cast<std::uint32_t>(a.row_stride),
                     static_cast<std::uint32_t>(b.row_stride),
                     direction==fft_direction::inverse?0x80000000u:0u,
                     std::bit_cast<std::uint32_t>(plan.scale(normalization)),0,0});
}

namespace detail {
template<bool Inverse, class Device, class Pipeline, class Buffer, class Input, class Output>
void record_real_fft(Device& device, Pipeline& pipeline, const real_fft_plan& plan,
                     buffer_view<complex32,Buffer> coefficients,
                     matrix_view<Input,Buffer> input, matrix_view<Output,Buffer> output,
                     fft_normalization normalization) {
    const auto a=input.layout(), b=output.layout();
    const auto n=plan.length(), bins=plan.spectrum_count();
    const auto& local=plan.local_plan();
    if (a.cols!=(Inverse?bins:n) || b.cols!=(Inverse?n:bins) ||
        a.rows!=b.rows || a.rows>65535 || coefficients.size()!=plan.coefficient_count())
        throw std::invalid_argument("invalid local real FFT extent");
    if (!a.rows) return;
    validate_matrix_indexing(input);
    validate_matrix_indexing(output);
    // The even inverse uses an unnormalized half-length complex inverse.
    const auto scale=plan.scale(normalization)*(Inverse && n%2==0?2.f:1.f);
    const buffer_range<Buffer> reads[]{input.bytes(),coefficients.bytes()}, writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(a.rows)},reads,writes,
                    {n,local.length(),local.radices(),static_cast<std::uint32_t>(a.row_stride),
                     static_cast<std::uint32_t>(b.row_stride),Inverse?0x80000000u:0u,
                     std::bit_cast<std::uint32_t>(scale),0});
}
}

// Packed Hermitian bins 0..floor(N/2), with real DC and even Nyquist.
// Distinct input/output storage, independent pitches, no global scratch.
template<class Device, class Pipeline, class Buffer>
void rfft_local(Device& device, Pipeline& pipeline, const real_fft_plan& plan,
                buffer_view<complex32,Buffer> coefficients, matrix_view<float,Buffer> input,
                matrix_view<complex32,Buffer> output, fft_normalization normalization) {
    detail::record_real_fft<false>(device,pipeline,plan,coefficients,input,output,normalization);
}

// DC and even Nyquist imaginary components do not belong to the real
// signal and are ignored. Odd lengths have no Nyquist endpoint.
template<class Device, class Pipeline, class Buffer>
void irfft_local(Device& device, Pipeline& pipeline, const real_fft_plan& plan,
                 buffer_view<complex32,Buffer> coefficients, matrix_view<complex32,Buffer> input,
                 matrix_view<float,Buffer> output, fft_normalization normalization) {
    detail::record_real_fft<true>(device,pipeline,plan,coefficients,input,output,normalization);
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

inline row_major_layout fft_staged_workspace(const staged_real_fft_plan& plan, std::size_t batches) {
    return {batches,plan.packed_plan().length()};
}

// Both directions consume a half-length complex transform with full
// real-length roots. Forward needs a second workspace for the global
// frequency-pair reconstruction; inverse reconstructs at the first load.
template<class Device, class Pipeline, class Buffer>
void rfft_staged(Device& device, Pipeline& first, Pipeline& second, Pipeline& reconstruct,
                 const staged_real_fft_plan& plan, buffer_view<complex32,Buffer> coefficients,
                 matrix_view<float,Buffer> input, matrix_view<complex32,Buffer> output,
                 matrix_view<complex32,Buffer> scratch, matrix_view<complex32,Buffer> packed,
                 fft_normalization normalization) {
    const auto a=input.layout(), b=output.layout(), w=scratch.layout(), z=packed.layout();
    const auto& p=plan.packed_plan();
    const auto n=plan.length(), h=p.length(), f=p.first().length(), g=p.second().length();
    if (a.cols!=n || b.cols!=h+1 || a.rows!=b.rows || a.rows>65535 ||
        w.rows!=a.rows || z.rows!=a.rows || w.cols!=h || z.cols!=h ||
        w.row_stride!=h || z.row_stride!=h || coefficients.size()!=n)
        throw std::invalid_argument("invalid staged real FFT extent");
    if (!a.rows) return;
    validate_matrix_indexing(input); validate_matrix_indexing(output);
    validate_matrix_indexing(scratch); validate_matrix_indexing(packed);
    if (packed.bytes().allocation_ptr()==input.bytes().allocation_ptr())
        throw std::invalid_argument("packed real FFT workspace aliases input");
    const auto batches=static_cast<std::uint32_t>(a.rows);
    const auto scale=std::bit_cast<std::uint32_t>(plan.scale(normalization));
    const buffer_range<Buffer> first_reads[]{input.bytes(),coefficients.bytes()}, first_writes[]{scratch.bytes()};
    device.dispatch(first,{f,batches},first_reads,first_writes,
                    {n,f,g,static_cast<std::uint32_t>(a.row_stride),h,0,p.second().radices(),0});
    const buffer_range<Buffer> second_reads[]{scratch.bytes(),coefficients.bytes()}, second_writes[]{packed.bytes()};
    device.dispatch(second,{g,batches},second_reads,second_writes,
                    {n,f,g,h,h,0,p.first().radices(),std::bit_cast<std::uint32_t>(1.f)});
    const buffer_range<Buffer> last_reads[]{packed.bytes(),coefficients.bytes()}, last_writes[]{output.bytes()};
    device.dispatch(reconstruct,{(h+128)/128,batches},last_reads,last_writes,
                    {h,static_cast<std::uint32_t>(b.row_stride),scale,0});
}

template<class Device, class Pipeline, class Buffer>
void irfft_staged(Device& device, Pipeline& first, Pipeline& second,
                  const staged_real_fft_plan& plan, buffer_view<complex32,Buffer> coefficients,
                  matrix_view<complex32,Buffer> input, matrix_view<float,Buffer> output,
                  matrix_view<complex32,Buffer> scratch, fft_normalization normalization) {
    const auto a=input.layout(), b=output.layout(), w=scratch.layout();
    const auto& p=plan.packed_plan();
    const auto n=plan.length(), h=p.length(), f=p.first().length(), g=p.second().length();
    if (a.cols!=h+1 || b.cols!=n || a.rows!=b.rows || a.rows>65535 ||
        w.rows!=a.rows || w.cols!=h || w.row_stride!=h || coefficients.size()!=n)
        throw std::invalid_argument("invalid staged real inverse FFT extent");
    if (!a.rows) return;
    validate_matrix_indexing(input); validate_matrix_indexing(output);
    validate_matrix_indexing(scratch);
    const auto batches=static_cast<std::uint32_t>(a.rows);
    const auto scale=std::bit_cast<std::uint32_t>(2.f*plan.scale(normalization));
    const buffer_range<Buffer> first_reads[]{input.bytes(),coefficients.bytes()}, first_writes[]{scratch.bytes()};
    device.dispatch(first,{f,batches},first_reads,first_writes,
                    {n,f,g,static_cast<std::uint32_t>(a.row_stride),h,0x80000000u,p.second().radices(),0});
    const buffer_range<Buffer> second_reads[]{scratch.bytes(),coefficients.bytes()}, second_writes[]{output.bytes()};
    device.dispatch(second,{g,batches},second_reads,second_writes,
                    {n,f,g,h,static_cast<std::uint32_t>(b.row_stride),0x80000000u,p.first().radices(),scale});
}

// Odd smooth real lengths use the full complex schedule, with Hermitian
// expansion/truncation at the boundaries and one compact intermediate.
template<class Device, class Pipeline, class Buffer, class Input, class Output>
void fft_real_staged(Device& device, Pipeline& first, Pipeline& second,
                     const staged_mixed_fft_plan& plan, buffer_view<complex32,Buffer> coefficients,
                     matrix_view<Input,Buffer> input, matrix_view<Output,Buffer> output,
                     matrix_view<complex32,Buffer> scratch, fft_normalization normalization) {
    constexpr bool inverse=std::is_same_v<Input,complex32> && std::is_same_v<Output,float>;
    static_assert(inverse || (std::is_same_v<Input,float> && std::is_same_v<Output,complex32>));
    const auto a=input.layout(), b=output.layout(), w=scratch.layout();
    const auto n=plan.length(), bins=n/2+1;
    const auto f=plan.first().length(), g=plan.second().length();
    if (n%2==0 || a.cols!=(inverse?bins:n) || b.cols!=(inverse?n:bins) ||
        a.rows!=b.rows || a.rows>65535 || w.rows!=a.rows || w.cols!=n ||
        w.row_stride!=n || coefficients.size()!=n)
        throw std::invalid_argument("invalid odd staged real FFT extent");
    if (!a.rows) return;
    validate_matrix_indexing(input); validate_matrix_indexing(output);
    validate_matrix_indexing(scratch);
    const auto batches=static_cast<std::uint32_t>(a.rows);
    constexpr auto sign=inverse?0x80000000u:0u;
    const auto scale=std::bit_cast<std::uint32_t>(plan.scale(normalization));
    const buffer_range<Buffer> reads[]{input.bytes(),coefficients.bytes()}, writes[]{scratch.bytes()};
    device.dispatch(first,{f,batches},reads,writes,
                    {n,f,g,static_cast<std::uint32_t>(a.row_stride),n,sign,plan.second().radices(),0});
    const buffer_range<Buffer> last_reads[]{scratch.bytes(),coefficients.bytes()}, last_writes[]{output.bytes()};
    device.dispatch(second,{g,batches},last_reads,last_writes,
                    {n,f,g,n,static_cast<std::uint32_t>(b.row_stride),sign,plan.first().radices(),scale});
}

// A fused Bluestein transform: two local FFTs and the convolution product
// execute in shared memory. Forward chirp and unnormalized forward
// convolution spectrum are reusable for both directions. Distinct output.
template<class Device, class Pipeline, class Buffer, class Input, class Output>
void fft_bluestein_local(Device& device, Pipeline& pipeline, const bluestein_fft_plan& plan,
                         buffer_view<complex32,Buffer> chirp,
                         buffer_view<complex32,Buffer> roots,
                         buffer_view<complex32,Buffer> spectrum,
                         matrix_view<Input,Buffer> input, matrix_view<Output,Buffer> output,
                         fft_direction direction, fft_normalization normalization) {
    constexpr bool real_forward=std::is_same_v<Input,float> && std::is_same_v<Output,complex32>;
    constexpr bool real_inverse=std::is_same_v<Input,complex32> && std::is_same_v<Output,float>;
    static_assert(real_forward || real_inverse ||
                  (std::is_same_v<Input,complex32> && std::is_same_v<Output,complex32>));
    if ((real_forward && direction!=fft_direction::forward) ||
        (real_inverse && direction!=fft_direction::inverse))
        throw std::invalid_argument("real Bluestein direction mismatch");
    const auto a=input.layout(), b=output.layout();
    const auto convolution=plan.convolution_plan();
    const auto n=plan.length(), m=convolution.length();
    if (m>1024 || a.cols!=(real_inverse?n/2+1:n) || b.cols!=(real_forward?n/2+1:n) || a.rows!=b.rows || a.rows>65535 ||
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

// Four-pass Bluestein: fuse the chirp/extension into the forward first
// pass, spectral multiplication into the forward second pass, and
// truncation/chirp/normalization into the inverse second pass. The two
// compact work arrays contain convolution_length values per transform.
// Tile=4 uses the corresponding tiled pipelines for all four passes.
namespace detail {
// These lifetimes cross dispatch boundaries. Native exclusive-write
// binding validation handles conflicts within each individual pass.
template<class Buffer>
void validate_bluestein_lifetimes(buffer_range<Buffer> input,buffer_range<Buffer> output,
                                  buffer_range<Buffer> chirp,buffer_range<Buffer> spectrum,
                                  buffer_range<Buffer> work,buffer_range<Buffer> scratch) {
    if (work.allocation_ptr()==spectrum.allocation_ptr() ||
        scratch.allocation_ptr()==chirp.allocation_ptr() ||
        scratch.allocation_ptr()==input.allocation_ptr() ||
        output.allocation_ptr()==spectrum.allocation_ptr())
        throw std::invalid_argument("Bluestein cross-pass storage conflict");
}
}

template<unsigned Tile=1, class Device, class Pipeline, class Buffer, class Input, class Output>
void fft_bluestein_fused(Device& device, Pipeline& prepare_first, Pipeline& product_second,
                         Pipeline& first, Pipeline& finish_second, const bluestein_fft_plan& plan,
                         buffer_view<complex32,Buffer> chirp, buffer_view<complex32,Buffer> roots,
                         buffer_view<complex32,Buffer> spectrum,
                         matrix_view<Input,Buffer> input, matrix_view<Output,Buffer> output,
                         matrix_view<complex32,Buffer> work, matrix_view<complex32,Buffer> scratch,
                         fft_direction direction, fft_normalization normalization) {
    constexpr bool real_forward=std::is_same_v<Input,float> && std::is_same_v<Output,complex32>;
    constexpr bool real_inverse=std::is_same_v<Input,complex32> && std::is_same_v<Output,float>;
    static_assert(real_forward || real_inverse ||
                  (std::is_same_v<Input,complex32> && std::is_same_v<Output,complex32>));
    if ((real_forward && direction!=fft_direction::forward) ||
        (real_inverse && direction!=fft_direction::inverse))
        throw std::invalid_argument("real Bluestein direction mismatch");
    const auto a=input.layout(), b=output.layout();
    const auto convolution=plan.convolution_plan();
    static_assert(Tile==1 || Tile==4);
    const auto f=fft_staged_factors(convolution);
    if constexpr (Tile==4) {
        if (f.first<4) throw std::invalid_argument("tiled Bluestein requires factors of at least four");
    }
    const auto n=plan.length(), m=convolution.length();
    const auto w=work.layout(), t=scratch.layout();
    if (a.cols!=(real_inverse?n/2+1:n) || b.cols!=(real_forward?n/2+1:n) || a.rows!=b.rows || a.rows>65535 ||
        w.rows!=a.rows || t.rows!=a.rows || w.cols!=m || t.cols!=m ||
        w.row_stride!=m || t.row_stride!=m || chirp.size()!=n ||
        roots.size()!=convolution.coefficient_count() || spectrum.size()!=m)
        throw std::invalid_argument("invalid fused Bluestein extent");
    if (!a.rows) return;
    validate_matrix_indexing(input); validate_matrix_indexing(output);
    validate_matrix_indexing(work); validate_matrix_indexing(scratch);
    detail::validate_bluestein_lifetimes(input.bytes(),output.bytes(),chirp.bytes(),spectrum.bytes(),
                                         work.bytes(),scratch.bytes());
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

// The selected pipeline matches the real direction inferred from the
// operands. Both directions use a half-length convolution.
template<class Device, class Pipeline, class Buffer, class Input, class Output>
void fft_bluestein_local(Device& device, Pipeline& pipeline, const packed_real_bluestein_plan& plan,
                         buffer_view<complex32,Buffer> coefficients, buffer_view<complex32,Buffer> roots,
                         buffer_view<complex32,Buffer> spectrum,
                         matrix_view<Input,Buffer> input, matrix_view<Output,Buffer> output,
                         fft_normalization normalization) {
    constexpr bool inverse=std::is_same_v<Input,complex32> && std::is_same_v<Output,float>;
    static_assert(inverse || (std::is_same_v<Input,float> && std::is_same_v<Output,complex32>));
    const auto a=input.layout(), b=output.layout();
    const auto h=plan.packed_plan().length(), n=plan.length();
    const auto convolution=plan.convolution_plan();
    const auto m=convolution.length();
    if (m>1024 || a.cols!=(inverse?h+1:n) || b.cols!=(inverse?n:h+1) ||
        a.rows!=b.rows || a.rows>65535 || coefficients.size()!=plan.coefficient_count() ||
        roots.size()!=convolution.coefficient_count() || spectrum.size()!=m)
        throw std::invalid_argument("invalid local packed Bluestein extent");
    if (!a.rows) return;
    validate_matrix_indexing(input); validate_matrix_indexing(output);
    const auto scale=plan.scale(normalization)*(inverse?2.f:1.f)/float(m);
    const buffer_range<Buffer> reads[]{input.bytes(),roots.bytes(),coefficients.bytes(),spectrum.bytes()};
    const buffer_range<Buffer> writes[]{output.bytes()};
    device.dispatch(pipeline,{static_cast<std::uint32_t>(a.rows)},reads,writes,
                    {h,m,convolution.stages(),static_cast<std::uint32_t>(a.row_stride),
                     static_cast<std::uint32_t>(b.row_stride),inverse?0x80000000u:0u,
                     std::bit_cast<std::uint32_t>(scale),0});
}

inline row_major_layout fft_bluestein_workspace(const packed_real_bluestein_plan& plan, std::size_t batches) {
    return fft_bluestein_workspace(plan.packed_plan(),batches);
}

// Forward writes compact packed-complex bins into the consumed scratch
// allocation using the ordinary complex finish pipeline, then
// reconstructs the Hermitian half-spectrum. Inverse
// reconstructs in its first pass and unpacks on its last store.
// The two work arrays retain exactly the half-length convolution extent.
template<unsigned Tile=1, class Device, class Pipeline, class Buffer, class Input, class Output>
void fft_bluestein_packed(Device& device, Pipeline& prepare_first, Pipeline& product_second,
                          Pipeline& first, Pipeline& finish_second, Pipeline& reconstruct,
                          const packed_real_bluestein_plan& plan,
                          buffer_view<complex32,Buffer> coefficients, buffer_view<complex32,Buffer> roots,
                          buffer_view<complex32,Buffer> spectrum,
                          matrix_view<Input,Buffer> input, matrix_view<Output,Buffer> output,
                          matrix_view<complex32,Buffer> work, matrix_view<complex32,Buffer> scratch,
                          fft_normalization normalization) {
    constexpr bool inverse=std::is_same_v<Input,complex32> && std::is_same_v<Output,float>;
    static_assert(inverse || (std::is_same_v<Input,float> && std::is_same_v<Output,complex32>));
    static_assert(Tile==1 || Tile==4);
    const auto a=input.layout(), b=output.layout(), w=work.layout(), t=scratch.layout();
    const auto h=plan.packed_plan().length(), n=plan.length();
    const auto convolution=plan.convolution_plan();
    const auto f=fft_staged_factors(convolution);
    const auto m=convolution.length();
    if constexpr (Tile==4) {
        if (f.first<4) throw std::invalid_argument("tiled packed Bluestein requires factors of at least four");
    }
    if (a.cols!=(inverse?h+1:n) || b.cols!=(inverse?n:h+1) ||
        a.rows!=b.rows || a.rows>65535 || w.rows!=a.rows || t.rows!=a.rows ||
        w.cols!=m || t.cols!=m || w.row_stride!=m || t.row_stride!=m ||
        coefficients.size()!=plan.coefficient_count() || roots.size()!=convolution.coefficient_count() ||
        spectrum.size()!=m)
        throw std::invalid_argument("invalid staged packed Bluestein extent");
    if (!a.rows) return;
    validate_matrix_indexing(input); validate_matrix_indexing(output);
    validate_matrix_indexing(work); validate_matrix_indexing(scratch);
    detail::validate_bluestein_lifetimes(input.bytes(),output.bytes(),coefficients.bytes(),spectrum.bytes(),
                                         work.bytes(),scratch.bytes());
    if constexpr (!inverse)
        if (output.bytes().allocation_ptr()==roots.bytes().allocation_ptr())
            throw std::invalid_argument("packed Bluestein output aliases convolution roots");
    const auto batches=static_cast<std::uint32_t>(a.rows);
    constexpr auto sign=inverse?0x80000000u:0u;
    const buffer_range<Buffer> pre_reads[]{input.bytes(),roots.bytes(),coefficients.bytes()};
    const buffer_range<Buffer> work_write[]{work.bytes()}, scratch_write[]{scratch.bytes()};
    device.dispatch(prepare_first,{f.first/Tile,batches},pre_reads,work_write,
                    {m,f.first,f.second,static_cast<std::uint32_t>(a.row_stride),m,sign,0,h});
    const buffer_range<Buffer> product_reads[]{work.bytes(),roots.bytes(),spectrum.bytes()};
    device.dispatch(product_second,{f.second/Tile,batches},product_reads,scratch_write,
                    {m,f.first,f.second,m,m,0,0,0});
    const buffer_range<Buffer> inverse_reads[]{scratch.bytes(),roots.bytes()};
    device.dispatch(first,{f.first/Tile,batches},inverse_reads,work_write,
                    {m,f.first,f.second,m,m,0x80000000u,0,0});
    const buffer_range<Buffer> post_reads[]{work.bytes(),roots.bytes(),coefficients.bytes()};
    if constexpr (inverse) {
        const buffer_range<Buffer> output_write[]{output.bytes()};
        const auto scale=std::bit_cast<std::uint32_t>(2.f*plan.scale(normalization)/float(m));
        device.dispatch(finish_second,{f.second/Tile,batches},post_reads,output_write,
                        {m,f.first,f.second,m,static_cast<std::uint32_t>(b.row_stride),sign,scale,h});
    } else {
        device.dispatch(finish_second,{f.second/Tile,batches},post_reads,scratch_write,
                        {m,f.first,f.second,m,h,0,std::bit_cast<std::uint32_t>(1.f/float(m)),h});
        const buffer_range<Buffer> reads[]{scratch.bytes(),coefficients.bytes()}, writes[]{output.bytes()};
        device.dispatch(reconstruct,{(h+128)/128,batches},reads,writes,
                        {h,static_cast<std::uint32_t>(b.row_stride),
                         std::bit_cast<std::uint32_t>(plan.scale(normalization)),h});
    }
}

}

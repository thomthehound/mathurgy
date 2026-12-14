#pragma once
#include <mathurgy/gpu/fourier.hpp>
#include <algorithm>
#include <utility>

namespace mathurgy::gpu {

enum class fft_axis_access { strided, transposed };

// Axes are supplied from innermost to outermost, excluding the contiguous
// signal axis. Axis zero is contiguous on the signal side. Frequency order
// is expressed as logical axis indices, fastest to slowest.
struct fft_grid_axis {
    std::uint32_t length;
    fft_axis_access access;
};

template<class Contiguous>
class fft_grid_plan {
    static_assert(std::is_same_v<Contiguous,mixed_radix_fft_plan> ||
                  std::is_same_v<Contiguous,real_fft_plan>);
public:
    enum class operation { columns, rows, transpose };
    struct pass {
        operation kind;
        std::size_t axis;
        row_major_layout source, destination;
        std::uint32_t populations;
    };

private:
    Contiguous x;
    std::vector<mixed_radix_fft_plan> outer;
    std::vector<pass> schedule;
    std::vector<std::size_t> order{0};
    row_major_layout signal{}, packed{}, spectrum{};
    std::size_t spectral_cells;

    static std::size_t product(std::size_t a, std::size_t b) {
        if (a && b>UINT32_MAX/a) throw std::length_error("Fourier grid exceeds shader index range");
        return a*b;
    }

public:
    fft_grid_plan(Contiguous contiguous, std::span<const fft_grid_axis> axes, std::uint32_t batches)
        : x(std::move(contiguous)) {
        std::size_t populations=batches;
        outer.reserve(axes.size());
        for (const auto& axis:axes) {
            outer.emplace_back(axis.length);
            populations=product(populations,axis.length);
        }
        if (populations>65535) throw std::length_error("contiguous Fourier population exceeds dispatch extent");
        std::size_t inner=x.length();
        if constexpr (std::is_same_v<Contiguous,real_fft_plan>) inner=x.spectrum_count();
        (void)product(populations,x.length());
        signal={populations,x.length()};
        packed={populations,inner};
        spectrum=packed;
        for (std::size_t i=0;i<axes.size();++i) {
            const auto n=axes[i].length;
            populations/=n;
            const auto access=axes[i].access;
            if (access==fft_axis_access::transposed) order.insert(order.begin(),i+1);
            else if (access==fft_axis_access::strided) order.push_back(i+1);
            else throw std::invalid_argument("invalid Fourier axis access");
            // A singleton axis changes neither values nor physical storage.
            if (n==1) continue;
            const row_major_layout columns{product(populations,n),inner};
            const row_major_layout rows{product(populations,inner),n};
            if (access==fft_axis_access::transposed) {
                if (rows.rows>65535 || populations>65535)
                    throw std::length_error("transposed Fourier population exceeds dispatch extent");
                schedule.push_back({operation::transpose,i+1,columns,rows,static_cast<std::uint32_t>(populations)});
                schedule.push_back({operation::rows,i+1,rows,rows,0});
                spectrum=rows;
            } else {
                if (populations>65535 || inner>65535)
                    throw std::length_error("strided Fourier population exceeds dispatch extent");
                schedule.push_back({operation::columns,i+1,columns,columns,0});
                spectrum=columns;
            }
            inner=product(inner,n);
        }
        spectral_cells=inner;
    }

    const Contiguous& contiguous_plan() const noexcept { return x; }
    std::span<const mixed_radix_fft_plan> outer_plans() const noexcept { return outer; }
    std::span<const pass> passes() const noexcept { return schedule; }
    std::span<const std::size_t> spectrum_order() const noexcept { return order; }
    row_major_layout signal_layout() const noexcept { return signal; }
    row_major_layout packed_layout() const noexcept { return packed; }
    row_major_layout spectrum_layout() const noexcept { return spectrum; }
    std::size_t spectrum_elements_per_grid() const noexcept { return spectral_cells; }
    std::size_t workspace_count() const noexcept { return packed.rows?std::min<std::size_t>(2,schedule.size()):0; }
    std::size_t workspace_elements() const { return packed.span_size(); }
};

// Record the prepared schedule or its reverse. Coefficients are in
// logical axis order. Work arrays are compact, distinct from one another,
// both endpoints and all coefficients. Input/output can share an allocation
// only when an intermediate separates their use. No allocations, uploads
// or implicit layout canonicalization occur during recording.
// The contiguous pipeline matches the direction and signal representation.
template<fft_direction Direction,class Device,class Pipeline,class Buffer,class Contiguous,class Input,class Output>
void fft_grid(Device& device, Pipeline& contiguous, Pipeline& rows, Pipeline& columns, Pipeline& transpose,
              const fft_grid_plan<Contiguous>& plan,
              std::type_identity_t<std::span<const buffer_view<complex32,Buffer>>> coefficients,
              matrix_view<Input,Buffer> input, matrix_view<Output,Buffer> output,
              std::type_identity_t<std::span<const buffer_view<complex32,Buffer>>> workspace,
              fft_normalization normalization) {
    constexpr bool forward=Direction==fft_direction::forward;
    constexpr bool real=std::is_same_v<Contiguous,real_fft_plan>;
    using signal_type=std::conditional_t<real,float,complex32>;
    static_assert(Direction==fft_direction::forward || Direction==fft_direction::inverse);
    static_assert(std::is_same_v<Input,std::conditional_t<forward,signal_type,complex32>> &&
                  std::is_same_v<Output,std::conditional_t<forward,complex32,signal_type>>);
    const auto signal=plan.signal_layout(), spectrum=plan.spectrum_layout(), packed=plan.packed_layout();
    const auto a=input.layout(), b=output.layout();
    const auto expected_input=forward?signal:spectrum, expected_output=forward?spectrum:signal;
    const auto passes=plan.passes();
    const auto axes=plan.outer_plans();
    if (a.rows!=expected_input.rows || a.cols!=expected_input.cols ||
        b.rows!=expected_output.rows || b.cols!=expected_output.cols ||
        coefficients.size()!=axes.size()+1 || workspace.size()!=plan.workspace_count())
        throw std::invalid_argument("invalid Fourier grid extent");
    if (coefficients[0].size()!=plan.contiguous_plan().coefficient_count())
        throw std::invalid_argument("invalid contiguous Fourier coefficients");
    for (std::size_t i=0;i<axes.size();++i)
        if (coefficients[i+1].size()!=axes[i].coefficient_count())
            throw std::invalid_argument("invalid outer Fourier coefficients");
    if (!signal.rows) return;
    validate_matrix_indexing(input);
    validate_matrix_indexing(output);
    const auto out_owner=output.bytes().allocation_ptr(), in_owner=input.bytes().allocation_ptr();
    for (auto coeff:coefficients)
        if (coeff.bytes().allocation_ptr()==out_owner)
            throw std::invalid_argument("Fourier output aliases coefficients");
    for (std::size_t i=0;i<workspace.size();++i) {
        const auto w=workspace[i];
        const auto owner=w.bytes().allocation_ptr();
        if (w.size()!=plan.workspace_elements() || owner==in_owner || owner==out_owner ||
            (i && owner==workspace[0].bytes().allocation_ptr()))
            throw std::invalid_argument("invalid Fourier grid workspace");
        for (auto coeff:coefficients)
            if (owner==coeff.bytes().allocation_ptr())
                throw std::invalid_argument("Fourier workspace aliases coefficients");
    }

    const auto work=[&](std::size_t i,row_major_layout layout) {
        const auto bytes=workspace[i%2].bytes();
        return matrix<complex32>(bytes.allocation(),layout,bytes.offset()/sizeof(complex32));
    };
    const auto record=[&](const auto& pass,matrix_view<complex32,Buffer> src,
                           matrix_view<complex32,Buffer> dst) {
        using operation=typename fft_grid_plan<Contiguous>::operation;
        if (pass.kind==operation::transpose)
            transpose_matrices_64(device,transpose,src,dst,pass.populations);
        else if (pass.kind==operation::rows)
            fft_local(device,rows,axes[pass.axis-1],coefficients[pass.axis],src,dst,Direction,normalization);
        else
            fft_columns(device,columns,axes[pass.axis-1],coefficients[pass.axis],src,dst,Direction,normalization);
    };
    if constexpr (forward) {
        const auto first_output=passes.empty()?output:work(0,packed);
        if constexpr (real)
            rfft_local(device,contiguous,plan.contiguous_plan(),coefficients[0],input,first_output,normalization);
        else
            fft_local(device,contiguous,plan.contiguous_plan(),coefficients[0],input,first_output,Direction,normalization);
        for (std::size_t i=0;i<passes.size();++i) {
            const auto& pass=passes[i];
            record(pass,work(i,pass.source),i+1==passes.size()?output:work(i+1,pass.destination));
        }
    } else {
        for (std::size_t i=0;i<passes.size();++i) {
            const auto& pass=passes[passes.size()-1-i];
            record(pass,i?work(i-1,pass.destination):input,work(i,pass.source));
        }
        const auto last_input=passes.empty()?input:work(passes.size()-1,packed);
        if constexpr (real)
            irfft_local(device,contiguous,plan.contiguous_plan(),coefficients[0],last_input,output,normalization);
        else
            fft_local(device,contiguous,plan.contiguous_plan(),coefficients[0],last_input,output,Direction,normalization);
    }
}

}

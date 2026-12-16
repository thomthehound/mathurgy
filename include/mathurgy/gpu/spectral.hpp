#pragma once
#include <mathurgy/gpu/fourier_grid.hpp>
#include <limits>

namespace mathurgy::gpu {

enum class poisson_operator { continuous, centered_difference };

// Periodic -Laplacian pseudoinverse for the continuous or second-order
// centered-difference operator. Periods are in logical axis order.
// The zero mode is projected out; the solution has zero mean.
// The real diagonal is shared by all grids and follows the prepared
// physical frequency order, including Hermitian packing.
template<class Contiguous>
std::vector<float> periodic_poisson_diagonal(const fft_grid_plan<Contiguous>& plan,
                                             std::span<const double> periods,
                                             poisson_operator op=poisson_operator::continuous) {
    if (op!=poisson_operator::continuous && op!=poisson_operator::centered_difference)
        throw std::invalid_argument("invalid periodic Poisson operator");
    const auto outer=plan.outer_plans();
    const auto rank=outer.size()+1;
    if (periods.size()!=rank) throw std::invalid_argument("invalid periodic domain rank");
    std::vector<std::vector<double>> squared(rank);
    for (std::size_t a=0;a<rank;++a) {
        if (!(periods[a]>0.0) || !std::isfinite(periods[a]))
            throw std::invalid_argument("invalid periodic domain length");
        const auto n=a?outer[a-1].length():plan.contiguous_plan().length();
        auto bins=n;
        if constexpr (std::is_same_v<Contiguous,real_fft_plan>)
            if (!a) bins=plan.contiguous_plan().spectrum_count();
        auto& table=squared[a];
        table.resize(bins);
        for (std::uint32_t k=1;k<bins;++k) {
            const auto magnitude=std::min(k,n-k);
            const double wave=op==poisson_operator::continuous
                ?2.0*std::numbers::pi_v<double>*magnitude/periods[a]
                :2.0*n*std::sin(std::numbers::pi_v<double>*magnitude/n)/periods[a];
            table[k]=wave*wave;
            if (!(table[k]>0.0) || !std::isfinite(table[k]))
                throw std::invalid_argument("periodic wave number exceeds preparation range");
        }
    }
    std::vector<float> diagonal(plan.spectrum_elements_per_grid());
    for (std::size_t i=1;i<diagonal.size();++i) {
        auto q=i;
        double eigenvalue=0.0;
        for (auto a:plan.spectrum_order()) {
            const auto& table=squared[a];
            eigenvalue+=table[q%table.size()];
            q/=table.size();
        }
        const double inverse=1.0/eigenvalue;
        if (!(inverse>=std::numeric_limits<float>::min() &&
              inverse<=(std::numeric_limits<float>::max)()))
            throw std::invalid_argument("periodic inverse eigenvalue exceeds FP32 normal range");
        diagonal[i]=static_cast<float>(inverse);
    }
    return diagonal;
}

// Multiply a resident complex spectrum by one real diagonal, in place.
// No data rearrangement or allocation; the same diagonal is broadcast
// across the grid population. Only logical elements are modified.
template<class Device,class Pipeline,class Buffer,class Contiguous>
void apply_spectral_diagonal(Device& device,Pipeline& pipeline,const fft_grid_plan<Contiguous>& plan,
                             buffer_view<float,Buffer> diagonal,matrix_view<complex32,Buffer> spectrum) {
    const auto a=spectrum.layout(), b=plan.spectrum_layout();
    if (a.rows!=b.rows || a.cols!=b.cols || diagonal.size()!=plan.spectrum_elements_per_grid())
        throw std::invalid_argument("invalid spectral diagonal extent");
    if (!a.rows) return;
    validate_matrix_indexing(spectrum);
    const auto cols=static_cast<std::uint32_t>(a.cols);
    const auto rows_per_grid=static_cast<std::uint32_t>(diagonal.size()/cols);
    const buffer_range<Buffer> reads[]{diagonal.bytes()}, writes[]{spectrum.bytes()};
    device.dispatch(pipeline,{(cols-1)/128+1,static_cast<std::uint32_t>(a.rows)},
                    reads,writes,{cols,static_cast<std::uint32_t>(a.row_stride),rows_per_grid,0});
}

}

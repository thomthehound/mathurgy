#pragma once
#include <mathurgy/core/complex.hpp>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace mathurgy {

// Forward uses exp(-2*pi*i*k/N); inverse uses the conjugate sign.
// Scaling is independent of direction.
enum class fft_direction { forward, inverse };
enum class fft_normalization { none, by_length, unitary };

class radix2_fft_plan {
    std::uint32_t n;

public:
    explicit radix2_fft_plan(std::uint32_t length) : n(length) {
        if (!std::has_single_bit(n))
            throw std::invalid_argument("radix-2 FFT requires a positive power of two");
    }

    std::uint32_t length() const noexcept { return n; }
    unsigned stages() const noexcept { return std::countr_zero(n); }
    std::uint32_t coefficient_count() const noexcept { return n==1?1:n/2; }

    // Forward roots in binary32, prepared from binary64 independently of
    // execution storage. The same table serves both transform directions.
    std::vector<complex32> coefficients() const {
        std::vector<complex32> roots(coefficient_count());
        roots[0]={1.f,0.f};
        for (std::uint32_t k=1;k<roots.size();++k) {
            if (k==n/4) roots[k]={0.f,-1.f};
            else {
                const double phase=-2.0*std::numbers::pi_v<double>*double(k)/double(n);
                roots[k]={float(std::cos(phase)),float(std::sin(phase))};
            }
        }
        return roots;
    }

    float scale(fft_normalization normalization) const {
        switch (normalization) {
        case fft_normalization::none: return 1.f;
        case fft_normalization::by_length: return 1.f/float(n);
        case fft_normalization::unitary: return float(1.0/std::sqrt(double(n)));
        }
        throw std::invalid_argument("invalid FFT normalization");
    }
};

}

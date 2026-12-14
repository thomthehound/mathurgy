#pragma once
#include <mathurgy/core/complex.hpp>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <initializer_list>
#include <stdexcept>
#include <span>
#include <vector>

namespace mathurgy {

// Forward uses exp(-2*pi*i*k/N); inverse uses the conjugate sign.
// Scaling is independent of direction.
enum class fft_direction { forward, inverse };
enum class fft_normalization { none, by_length, unitary };

namespace detail {
inline float fft_scale(std::uint32_t length, fft_normalization normalization) {
    switch (normalization) {
    case fft_normalization::none: return 1.f;
    case fft_normalization::by_length: return 1.f/float(length);
    case fft_normalization::unitary: return float(1.0/std::sqrt(double(length)));
    }
    throw std::invalid_argument("invalid FFT normalization");
}

// Full-circle forward roots, with exact axial values and conjugate pairs.
inline std::vector<complex32> fft_full_roots(std::uint32_t n) {
    std::vector<complex32> roots(n);
    roots[0]={1.f,0.f};
    for (std::uint32_t k=1;k<=(n-1)/2;++k) {
        if (4*k==n) roots[k]={0.f,-1.f};
        else {
            const double phase=-2.0*std::numbers::pi_v<double>*double(k)/double(n);
            roots[k]={float(std::cos(phase)),float(std::sin(phase))};
        }
        roots[n-k]={roots[k].real,-roots[k].imag};
    }
    if (n%2==0) roots[n/2]={-1.f,0.f};
    return roots;
}
}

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
        return detail::fft_scale(n,normalization);
    }
};

// Local mixed-radix DIF schedule. Three bits per radix, earliest stage
// in the low bits. Only factors 2, 3 and 5; no convolution or padding.
class mixed_radix_fft_plan {
    std::uint32_t n, schedule=0;
    unsigned count=0;

public:
    explicit mixed_radix_fft_plan(std::uint32_t length) : n(length) {
        if (!n || n>1024)
            throw std::invalid_argument("local mixed-radix FFT requires length 1..1024");
        auto remaining=n;
        for (const unsigned radix:{5u,3u,2u}) {
            while (remaining%radix==0) {
                schedule|=radix<<(3*count++);
                remaining/=radix;
            }
        }
        if (remaining!=1) throw std::invalid_argument("unsupported mixed-radix FFT factor");
    }

    std::uint32_t length() const noexcept { return n; }
    unsigned stages() const noexcept { return count; }
    std::uint32_t radices() const noexcept { return schedule; }
    std::uint32_t coefficient_count() const noexcept { return n; }

    std::vector<complex32> coefficients() const {
        return detail::fft_full_roots(n);
    }

    float scale(fft_normalization normalization) const {
        return detail::fft_scale(n,normalization);
    }
};

// Real local FFT: pack even/odd samples into a half-length complex
// transform for even N; odd smooth N uses a full local transform.
// Spectrum contains bins 0..floor(N/2), not a redundant full spectrum.
class real_fft_plan {
    std::uint32_t n;
    mixed_radix_fft_plan local;

public:
    explicit real_fft_plan(std::uint32_t length)
        : n(length), local(length%2==0?length/2:length) {}

    std::uint32_t length() const noexcept { return n; }
    std::uint32_t spectrum_count() const noexcept { return n/2+1; }
    const mixed_radix_fft_plan& local_plan() const noexcept { return local; }
    unsigned stages() const noexcept { return local.stages(); }
    std::uint32_t coefficient_count() const noexcept { return n; }
    std::vector<complex32> coefficients() const { return detail::fft_full_roots(n); }
    float scale(fft_normalization normalization) const {
        return detail::fft_scale(n,normalization);
    }
};

// Explicit two-factor smooth schedule. Each factor has a local DIF plan;
// order determines physical access and available parallelism.
class staged_mixed_fft_plan {
    mixed_radix_fft_plan a, b;

public:
    staged_mixed_fft_plan(std::uint32_t first, std::uint32_t second) : a(first), b(second) {
        if (first<2 || second<2)
            throw std::invalid_argument("staged mixed FFT requires two nontrivial factors");
    }

    const mixed_radix_fft_plan& first() const noexcept { return a; }
    const mixed_radix_fft_plan& second() const noexcept { return b; }
    std::uint32_t length() const noexcept { return a.length()*b.length(); }
    unsigned stages() const noexcept { return a.stages()+b.stages(); }
    std::uint32_t coefficient_count() const noexcept { return length(); }
    std::vector<complex32> coefficients() const {
        return detail::fft_full_roots(length());
    }
    float scale(fft_normalization normalization) const {
        return detail::fft_scale(length(),normalization);
    }
};

// Even real transforms with an explicitly factored half-length complex FFT.
class staged_real_fft_plan {
    staged_mixed_fft_plan packed;

public:
    staged_real_fft_plan(std::uint32_t first, std::uint32_t second) : packed(first,second) {}

    const staged_mixed_fft_plan& packed_plan() const noexcept { return packed; }
    std::uint32_t length() const noexcept { return 2*packed.length(); }
    std::uint32_t spectrum_count() const noexcept { return packed.length()+1; }
    unsigned stages() const noexcept { return packed.stages(); }
    std::uint32_t coefficient_count() const noexcept { return length(); }
    std::vector<complex32> coefficients() const { return detail::fft_full_roots(length()); }
    float scale(fft_normalization normalization) const {
        return detail::fft_scale(length(),normalization);
    }
};

// Arbitrary positive lengths through 524288. The convolution length is
// the smallest power of two covering the full linear convolution.
class bluestein_fft_plan {
    std::uint32_t n;

public:
    explicit bluestein_fft_plan(std::uint32_t length) : n(length) {
        if (!n || n>524288)
            throw std::invalid_argument("Bluestein FFT requires length 1..524288");
    }

    std::uint32_t length() const noexcept { return n; }
    radix2_fft_plan convolution_plan() const { return radix2_fft_plan(std::bit_ceil(2*n-1)); }
    unsigned stages() const noexcept { return 2*std::countr_zero(std::bit_ceil(2*n-1)); }
    std::uint32_t coefficient_count() const noexcept { return n; }

    // Forward chirp, exp(-pi*i*j^2/N). Reduce the integer phase before
    // evaluating it, including for large lengths.
    std::vector<complex32> coefficients() const {
        std::vector<complex32> chirp(n);
        for (std::uint32_t j=0;j<n;++j) {
            const auto phase=(std::uint64_t(j)*j)%(2u*n);
            if (phase==0) chirp[j]={1.f,0.f};
            else if (phase==n) chirp[j]={-1.f,0.f};
            else if (2*phase==n) chirp[j]={0.f,-1.f};
            else if (2*phase==3u*n) chirp[j]={0.f,1.f};
            else {
                const double angle=-std::numbers::pi_v<double>*double(phase)/double(n);
                chirp[j]={float(std::cos(angle)),float(std::sin(angle))};
            }
        }
        return chirp;
    }

    // Transform this symmetric, zero-padded sequence once with an
    // unnormalized forward radix-2 FFT. Retain its spectrum for both
    // directions of every subsequent Bluestein invocation.
    std::vector<complex32> convolution_kernel(std::span<const complex32> chirp) const {
        if (chirp.size()!=n) throw std::invalid_argument("invalid Bluestein chirp extent");
        const auto m=convolution_plan().length();
        std::vector<complex32> kernel(m);
        kernel[0]={chirp[0].real,-chirp[0].imag};
        for (std::uint32_t j=1;j<n;++j)
            kernel[j]=kernel[m-j]={chirp[j].real,-chirp[j].imag};
        return kernel;
    }

    float scale(fft_normalization normalization) const {
        return detail::fft_scale(n,normalization);
    }
};

// Even real lengths: convolve the N/2 packed complex samples, not N.
// Coefficients are the packed chirp followed by real-length roots
// W_N^k for k=0..N/2. The convolution spectrum is prepared separately.
class packed_real_bluestein_plan {
    bluestein_fft_plan packed;

public:
    explicit packed_real_bluestein_plan(std::uint32_t length) : packed(length/2) {
        if (length%2) throw std::invalid_argument("packed Bluestein requires even length");
    }

    const bluestein_fft_plan& packed_plan() const noexcept { return packed; }
    std::uint32_t length() const noexcept { return 2*packed.length(); }
    std::uint32_t spectrum_count() const noexcept { return packed.length()+1; }
    radix2_fft_plan convolution_plan() const { return packed.convolution_plan(); }
    unsigned stages() const noexcept { return packed.stages(); }
    std::uint32_t coefficient_count() const noexcept { return length()+1; }

    std::vector<complex32> coefficients() const {
        const auto h=packed.length();
        auto table=packed.coefficients();
        table.resize(coefficient_count());
        table[h]={1.f,0.f};
        for (std::uint32_t k=1;k<h;++k) {
            if (2*k==h) table[h+k]={0.f,-1.f};
            else {
                const double phase=-std::numbers::pi_v<double>*double(k)/h;
                table[h+k]={float(std::cos(phase)),float(std::sin(phase))};
            }
        }
        table[2*h]={-1.f,0.f};
        return table;
    }

    std::vector<complex32> convolution_kernel(std::span<const complex32> table) const {
        if (table.size()!=coefficient_count())
            throw std::invalid_argument("invalid packed Bluestein coefficient extent");
        return packed.convolution_kernel(table.first(packed.length()));
    }

    float scale(fft_normalization normalization) const {
        return detail::fft_scale(length(),normalization);
    }
};

}

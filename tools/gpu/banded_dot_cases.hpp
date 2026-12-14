#pragma once
#include <mathurgy/gpu/exact_dot.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <bit>
#include <random>
#include "gemm_cases.hpp"

namespace mathurgy::qualification {

template<format F>
std::uint32_t rounded_band_bits(const banded_dot_accumulator<F>& x) {
    const auto v = convert(format::fp32, x).value;
    return (std::uint32_t(v.sign) << 31) | (std::uint32_t(v.exponent) << 23) | std::uint32_t(v.fraction);
}

template<format F, class Device, class Pipeline>
void qualify_band_rounding(Device& device, Pipeline& round) {
    using gpu::memory;
    using accumulator = banded_dot_accumulator<F>;
    constexpr unsigned offset = -accumulator::exponent;
    std::vector<accumulator> values(1);
    // FP32 midpoint boundaries across the exponent range, including subnormals,
    // overflow, and cancellation of distant redundant coefficients.
    for (unsigned highest = offset - 150; highest <= offset + 128; ++highest) {
        const unsigned guard = highest > offset - 126 ? highest - 24 : offset - 150;
        for (unsigned parity = 0; parity < 3; ++parity) {
            accumulator tie{};
            tie.bands[highest / 16] += std::int64_t{1} << (highest % 16);
            if (guard != highest)
                tie.bands[guard / 16] += std::int64_t{1} << (guard % 16);
            if (parity == 1 && guard + 1 < highest)
                tie.bands[(guard+1)/16] += std::int64_t{1} << ((guard+1)%16);
            if (parity == 2)
                for (unsigned bit = guard + 1; bit < highest; ++bit)
                    tie.bands[bit/16] += std::int64_t{1} << (bit%16);
            for (int delta : {-1,0,1}) {
                auto x = tie;
                x.bands[0] += delta;
                x.bands[accumulator::band_count - 1] += 1;
                x.bands[accumulator::band_count - 2] -= 65536;
                values.push_back(x);
                for (auto& b : x.bands) b = -b;
                values.push_back(x);
            }
        }
    }
    std::mt19937_64 rng(42);
    for (unsigned i = 0; i < 1024; ++i) {
        accumulator x{};
        const unsigned end = 1 + i % x.bands.size();
        for (unsigned j = 0; j < end; ++j)
            x.bands[j] = std::bit_cast<std::int64_t>(rng());
        values.push_back(x);
    }
    auto upload = gpu::allocate<accumulator>(device, values.size(), memory::upload);
    auto input = gpu::allocate<accumulator>(device, values.size(), memory::device);
    auto output = gpu::allocate<float>(device, values.size(), memory::device);
    auto readback = gpu::allocate<float>(device, values.size(), memory::readback);
    upload.write(values);
    device.begin();
    gpu::copy(device, upload.view(), input.view());
    gpu::round_fp32(device, round, input.view(), output.view());
    gpu::copy(device, output.view(), readback.view());
    device.submit();
    std::vector<float> actual(values.size());
    readback.read(actual);
    for (std::size_t i = 0; i < values.size(); ++i)
        if (std::bit_cast<std::uint32_t>(actual[i]) != rounded_band_bits(values[i]))
            throw std::runtime_error("band accumulator rounding mismatch");
    std::cout << (F == format::bf16 ? "BF16" : "FP32") << " banded accumulator rounding: " << values.size() << " FP32 encodings passed\n";
}

template<format F, class Device, class Pipeline>
void qualify_exact_banded_dot(Device& device, gpu::exact_banded_dot_pipelines<F, Pipeline>& pipelines, Pipeline& round) {
    using gpu::memory;
    using accumulator = banded_dot_accumulator<F>;
    using word = std::conditional_t<F == format::bf16, gpu::packed_pair<format::bf16>, float>;
    constexpr unsigned fraction_bits = traits(F).precision - 1;
    constexpr unsigned sign_bit = 1u << (fraction_bits + 8);
    constexpr unsigned fraction_mask = (1u << fraction_bits) - 1;
    constexpr unsigned max_finite = (255u << fraction_bits) - 1;
    for (unsigned n : {0u, 1u, 127u, 128u, 129u, 255u, 256u, 257u, 1023u, 1024u, 1025u, 65537u, 1000003u}) {
        const auto words = F == format::bf16 ? (n + 1) / 2 : n;
        auto ha = gpu::allocate<word>(device, words, memory::upload);
        auto hb = gpu::allocate<word>(device, words, memory::upload);
        auto a = gpu::allocate<word>(device, words, memory::device);
        auto b = gpu::allocate<word>(device, words, memory::device);
        auto total = gpu::allocate<accumulator>(device, 1, memory::device);
        auto result = gpu::allocate<accumulator>(device, 1, memory::readback);
        auto rounded = gpu::allocate<float>(device, 1, memory::device);
        auto rounded_readback = gpu::allocate<float>(device, 1, memory::readback);
        auto seed = gpu::allocate<accumulator>(device, 1, memory::upload);
        std::array<accumulator, 1> poison{};
        poison[0].bands.fill(-1);
        seed.write(poison);
        gpu::exact_banded_dot<F, Device> workspace(device, n);
        std::vector<word> av(words), bv(words);
        for (unsigned pattern = 0; pattern < 5; ++pattern) {
            accumulator expected{};
            if constexpr (F == format::bf16) {
                std::fill(av.begin(), av.end(), word{0x7fc07fc0u});
                std::fill(bv.begin(), bv.end(), word{0x7fc07fc0u});
            }
            for (unsigned i = 0; i < n; ++i) {
                const auto x = pattern == 0 ? max_finite :
                    pattern == 1 ? sign_bit | max_finite :
                    pattern == 2 ? (i % 4 == 0 ? max_finite : i % 4 == 2 ? sign_bit | max_finite : 1u) :
                    pattern == 4 ? (i % 7 == 0 ? 0u : (127u << fraction_bits) | ((i * 7919u) & fraction_mask) | ((i & 1u) ? sign_bit : 0u)) :
                    static_cast<unsigned>((std::uint64_t(i) * 104729u + 13u) % (std::uint64_t(max_finite)+1)) | ((i & 1u) ? sign_bit : 0u);
                const auto y = pattern < 2 ? max_finite :
                    pattern == 2 ? (i % 2 == 0 ? max_finite : 1u) :
                    pattern == 4 ? (127u << fraction_bits) | ((i * 257u) & fraction_mask) :
                    static_cast<unsigned>((std::uint64_t(i) * 524287u + 311u) % (std::uint64_t(max_finite)+1)) | ((i & 2u) ? sign_bit : 0u);
                if constexpr (F == format::bf16) {
                    const unsigned shift = (i & 1) * 16;
                    const auto mask = ~(0xffffu << shift);
                    av[i/2].bits = (av[i/2].bits & mask) | (x << shift);
                    bv[i/2].bits = (bv[i/2].bits & mask) | (y << shift);
                } else {
                    av[i] = std::bit_cast<float>(x);
                    bv[i] = std::bit_cast<float>(y);
                }

                // Independent native 64-bit integer product and bit deposition.
                const unsigned ex = (x >> fraction_bits) & 255u, ey = (y >> fraction_bits) & 255u;
                const unsigned mx = (x & fraction_mask) + (ex ? 1u << fraction_bits : 0u);
                const unsigned my = (y & fraction_mask) + (ey ? 1u << fraction_bits : 0u);
                const unsigned e = (ex ? ex - 1 : 0) + (ey ? ey - 1 : 0);
                const std::uint64_t p = std::uint64_t(mx) * my;
                const int sign = ((x ^ y) & sign_bit) ? -1 : 1;
                for (unsigned bit = 0; bit < 2 * traits(F).precision; ++bit)
                    if ((p >> bit) & 1u)
                        expected.bands[(e+bit)/16] += sign * std::int64_t(1u << ((e+bit)%16));
            }
            ha.write(av); hb.write(bv);
            device.begin();
            gpu::copy(device, ha.view(), a.view());
            gpu::copy(device, hb.view(), b.view());
            gpu::copy(device, seed.view(), total.view());
            workspace.record(pipelines, a.view(), b.view(), total.view());
            gpu::round_fp32(device, round, total.view(), rounded.view());
            gpu::copy(device, rounded.view(), rounded_readback.view());
            gpu::copy(device, total.view(), result.view());
            device.submit();
            std::array<accumulator, 1> actual{};
            result.read(actual);
            if (actual[0] != expected) throw std::runtime_error("exact band mismatch");
            std::array<float, 1> fp32{};
            rounded_readback.read(fp32);
            if (std::bit_cast<std::uint32_t>(fp32[0]) != rounded_band_bits(expected))
                throw std::runtime_error("resident rounded banded dot mismatch");
        }
        std::cout << (F == format::bf16 ? "Exact BF16" : "Exact FP32") << " banded dot: " << n
                  << " elements, signed coefficients, cancellation and full exponent range passed\n";
    }
}
}

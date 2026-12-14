#pragma once
#include <mathurgy/gpu/exact_dot.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <bit>
#include <random>
#include "gemm_cases.hpp"

namespace mathurgy::qualification {

inline std::uint32_t rounded_bf16_dot_bits(const bf16_dot_accumulator& x) {
    const auto v = convert(format::fp32, x).value;
    return (std::uint32_t(v.sign) << 31) | (std::uint32_t(v.exponent) << 23) | std::uint32_t(v.fraction);
}

template<class Device, class Pipeline>
void qualify_band_rounding(Device& device, Pipeline& round) {
    using gpu::memory;
    std::vector<bf16_dot_accumulator> values(1);
    // FP32 midpoint boundaries across the exponent range, including subnormals,
    // overflow, and cancellation of distant redundant coefficients.
    for (unsigned highest = 116; highest <= 394; ++highest) {
        const unsigned guard = highest > 140 ? highest - 24 : 116;
        for (unsigned parity = 0; parity < 3; ++parity) {
            bf16_dot_accumulator tie{};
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
                x.bands[32] += 1;
                x.bands[31] -= 65536;
                values.push_back(x);
                for (auto& b : x.bands) b = -b;
                values.push_back(x);
            }
        }
    }
    std::mt19937_64 rng(42);
    for (unsigned i = 0; i < 1024; ++i) {
        bf16_dot_accumulator x{};
        const unsigned end = 1 + i % x.bands.size();
        for (unsigned j = 0; j < end; ++j)
            x.bands[j] = std::bit_cast<std::int64_t>(rng());
        values.push_back(x);
    }
    auto upload = gpu::allocate<bf16_dot_accumulator>(device, values.size(), memory::upload);
    auto input = gpu::allocate<bf16_dot_accumulator>(device, values.size(), memory::device);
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
        if (std::bit_cast<std::uint32_t>(actual[i]) != rounded_bf16_dot_bits(values[i]))
            throw std::runtime_error("band accumulator rounding mismatch");
    std::cout << "Banded accumulator rounding: " << values.size() << " FP32 encodings passed\n";
}

template<class Device, class Pipeline>
void qualify_exact_bf16_dot(Device& device, gpu::exact_bf16_dot_pipelines<Pipeline>& pipelines, Pipeline& round) {
    using gpu::memory;
    using word = gpu::packed_pair<format::bf16>;
    for (unsigned n : {0u, 1u, 255u, 256u, 257u, 65537u, 1000003u}) {
        const auto words = (n + 1) / 2;
        auto ha = gpu::allocate<word>(device, words, memory::upload);
        auto hb = gpu::allocate<word>(device, words, memory::upload);
        auto a = gpu::allocate<word>(device, words, memory::device);
        auto b = gpu::allocate<word>(device, words, memory::device);
        auto total = gpu::allocate<bf16_dot_accumulator>(device, 1, memory::device);
        auto result = gpu::allocate<bf16_dot_accumulator>(device, 1, memory::readback);
        auto rounded = gpu::allocate<float>(device, 1, memory::device);
        auto rounded_readback = gpu::allocate<float>(device, 1, memory::readback);
        auto seed = gpu::allocate<bf16_dot_accumulator>(device, 1, memory::upload);
        std::array<bf16_dot_accumulator, 1> poison{};
        poison[0].bands.fill(-1);
        seed.write(poison);
        gpu::exact_bf16_dot workspace(device, n);
        std::vector<word> av(words), bv(words);
        for (unsigned pattern = 0; pattern < 4; ++pattern) {
            bf16_dot_accumulator expected{};
            std::fill(av.begin(), av.end(), word{0x7fc07fc0u});
            std::fill(bv.begin(), bv.end(), word{0x7fc07fc0u});
            for (unsigned i = 0; i < n; ++i) {
                const auto x = static_cast<std::uint16_t>(
                    pattern == 0 ? 0x7f7fu :
                    pattern == 1 ? 0xff7fu :
                    pattern == 2 ? (i % 4 == 0 ? 0x7f7fu : i % 4 == 2 ? 0xff7fu : 1u) :
                    ((i * 7919u + 13u) % 0x7f80u) | ((i & 1u) << 15));
                const auto y = static_cast<std::uint16_t>(
                    pattern < 2 ? 0x7f7fu :
                    pattern == 2 ? (i % 2 == 0 ? 0x7f7fu : 1u) :
                    ((i * 257u + 311u) % 0x7f80u) | ((i & 2u) << 14));
                const unsigned shift = (i & 1) * 16;
                const auto mask = ~(0xffffu << shift);
                av[i/2].bits = (av[i/2].bits & mask) | (std::uint32_t(x) << shift);
                bv[i/2].bits = (bv[i/2].bits & mask) | (std::uint32_t(y) << shift);

                // Independently decode the significands and scales. Deposit
                // the set product bits into their mathematical radix bands.
                const unsigned ex = (x >> 7) & 255u, ey = (y >> 7) & 255u;
                const unsigned mx = (x & 127u) + (ex ? 128u : 0u);
                const unsigned my = (y & 127u) + (ey ? 128u : 0u);
                const unsigned e = (ex ? ex - 1 : 0) + (ey ? ey - 1 : 0);
                const unsigned p = mx * my;
                const int sign = ((x ^ y) & 0x8000u) ? -1 : 1;
                for (unsigned bit = 0; bit < 16; ++bit)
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
            std::array<bf16_dot_accumulator, 1> actual{};
            result.read(actual);
            if (actual[0] != expected) throw std::runtime_error("exact BF16 band mismatch");
            std::array<float, 1> fp32{};
            rounded_readback.read(fp32);
            if (std::bit_cast<std::uint32_t>(fp32[0]) != rounded_bf16_dot_bits(expected))
                throw std::runtime_error("resident rounded BF16 dot mismatch");
        }
        std::cout << "Exact BF16 banded dot: " << n
                  << " elements, signed coefficients, cancellation and full exponent range passed\n";
    }
}
}

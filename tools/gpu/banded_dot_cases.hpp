#pragma once
#include <mathurgy/gpu/exact_dot.hpp>
#include <mathurgy/gpu/storage.hpp>
#include "gemm_cases.hpp"

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_exact_bf16_dot(Device& device, gpu::exact_bf16_dot_pipelines<Pipeline>& pipelines) {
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
            gpu::copy(device, total.view(), result.view());
            device.submit();
            std::array<bf16_dot_accumulator, 1> actual{};
            result.read(actual);
            if (actual[0] != expected) throw std::runtime_error("exact BF16 band mismatch");
        }
        std::cout << "Exact BF16 banded dot: " << n
                  << " elements, signed coefficients, cancellation and full exponent range passed\n";
    }
}
}

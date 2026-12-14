#pragma once
#include <mathurgy/core/wide.hpp>
#include <mathurgy/gpu/exact_dot.hpp>
#include <mathurgy/gpu/storage.hpp>
#include "gemm_cases.hpp"

namespace mathurgy::qualification {

// Independent 16-bit limb reference, using exact scaled integer operands.
inline void accumulate_fp16_product(limbs128& sum, std::uint16_t a, std::uint16_t b) {
    const auto magnitude = [](std::uint16_t bits) {
        const unsigned e = (bits >> 10) & 31u;
        const std::uint64_t m = (bits & 1023u) + (e ? 1024u : 0u);
        return m << (e ? e - 1 : 0);
    };
    const auto p = multiply_wide(magnitude(a), magnitude(b));
    const bool negative = ((a ^ b) & 0x8000u) != 0;
    std::uint32_t carry = 0;
    for (unsigned j = 0; j < sum.size(); ++j) {
        if (negative) {
            const std::uint32_t sub = std::uint32_t(p[j]) + carry;
            carry = sum[j] < sub;
            sum[j] = static_cast<std::uint16_t>(std::uint32_t(sum[j]) - sub);
        } else {
            const std::uint32_t s = std::uint32_t(sum[j]) + p[j] + carry;
            sum[j] = static_cast<std::uint16_t>(s);
            carry = s >> 16;
        }
    }
}

template<class Device, class Pipeline>
void qualify_exact_fp16_dot(Device& device, gpu::exact_fp16_dot_pipelines<Pipeline>& pipelines) {
    using gpu::memory;
    using word = gpu::packed_pair<format::fp16>;
    for (unsigned n : {0u, 1u, 255u, 256u, 257u, 65537u, 1000003u}) {
        const auto words = (n + 1) / 2;
        auto ha = gpu::allocate<word>(device, words, memory::upload);
        auto hb = gpu::allocate<word>(device, words, memory::upload);
        auto a = gpu::allocate<word>(device, words, memory::device);
        auto b = gpu::allocate<word>(device, words, memory::device);
        auto total = gpu::allocate<fp16_dot_accumulator>(device, 1, memory::device);
        auto result = gpu::allocate<fp16_dot_accumulator>(device, 1, memory::readback);
        const std::array<fp16_dot_accumulator, 1> poison{{{{1, 2, 3, 4}}}};
        auto seed = gpu::allocate<fp16_dot_accumulator>(device, 1, memory::upload);
        seed.write(poison);
        gpu::exact_fp16_dot workspace(device, n);
        std::vector<word> av(words), bv(words);
        for (unsigned pattern = 0; pattern < 4; ++pattern) {
            limbs128 sum{};
            std::fill(av.begin(), av.end(), word{0x7e007e00u});
            std::fill(bv.begin(), bv.end(), word{0x7e007e00u});
            for (unsigned i = 0; i < n; ++i) {
                // Largest same-sign products, cancellation across the full
                // exponent span, and independently varied finite encodings.
                const auto x = static_cast<std::uint16_t>(
                    pattern == 0 ? 0x7bffu :
                    pattern == 1 ? 0xfbffu :
                    pattern == 2 ? (i % 4 == 0 ? 0x7bffu : i % 4 == 2 ? 0xfbffu : 1u) :
                    ((i * 7919u + 13u) % 0x7c00u) | ((i & 1u) << 15));
                const auto y = static_cast<std::uint16_t>(
                    pattern < 2 ? 0x7bffu :
                    pattern == 2 ? (i % 2 == 0 ? 0x7bffu : 1u) :
                    ((i * 257u + 311u) % 0x7c00u) | ((i & 2u) << 14));
                const unsigned shift = (i & 1) * 16;
                const auto mask = ~(0xffffu << shift);
                av[i / 2].bits = (av[i / 2].bits & mask) | (std::uint32_t(x) << shift);
                bv[i / 2].bits = (bv[i / 2].bits & mask) | (std::uint32_t(y) << shift);
                accumulate_fp16_product(sum, x, y);
            }
            fp16_dot_accumulator expected{};
            for (unsigned i = 0; i < 4; ++i)
                expected.words[i] = std::uint32_t(sum[2 * i]) | (std::uint32_t(sum[2 * i + 1]) << 16);
            ha.write(av); hb.write(bv);
            device.begin();
            gpu::copy(device, ha.view(), a.view());
            gpu::copy(device, hb.view(), b.view());
            gpu::copy(device, seed.view(), total.view());
            workspace.record(pipelines, a.view(), b.view(), total.view());
            gpu::copy(device, total.view(), result.view());
            device.submit();
            std::array<fp16_dot_accumulator, 1> actual{};
            result.read(actual);
            if (actual[0] != expected) throw std::runtime_error("exact FP16 dot mismatch");
        }
        std::cout << "Exact FP16 dot: " << n
                  << " elements, full exponent span, cancellation and signed limb equality passed\n";
    }
}
}

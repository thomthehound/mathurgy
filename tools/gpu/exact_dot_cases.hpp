#pragma once
#include <mathurgy/core/wide.hpp>
#include <bit>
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

inline std::uint32_t rounded_fp32_bits(fp16_dot_accumulator x) {
    const auto v = convert(format::fp32, x).value;
    return (std::uint32_t(v.sign) << 31) | (std::uint32_t(v.exponent) << 23) | std::uint32_t(v.fraction);
}

template<class Device, class Pipeline>
void qualify_fixed_rounding(Device& device, Pipeline& round) {
    using gpu::memory;
    std::vector<fp16_dot_accumulator> values{{}, {{0,0,0,0x80000000u}}};
    // Exercise every leading bit, both signs, midpoint parities and normalization carries.
    // Include exact values and the integer immediately on either side of a tie.
    for (unsigned highest = 0; highest < 127; ++highest) {
        fp16_dot_accumulator x{};
        x.words[highest / 32] = 1u << (highest % 32);
        const auto append = [&](fp16_dot_accumulator v) {
            values.push_back(v);
            std::uint32_t carry = 1;
            for (auto& word : v.words) {
                word = ~word + carry;
                carry = carry && word == 0;
            }
            values.push_back(v);
        };
        append(x);
        if (highest < 24) continue;
        const unsigned guard = highest - 24;
        for (unsigned parity = 0; parity < 3; ++parity) {
            auto tie = x;
            tie.words[guard / 32] |= 1u << (guard % 32);
            if (parity == 1)
                tie.words[(guard+1)/32] |= 1u << ((guard+1)%32);
            else if (parity == 2)
                for (unsigned bit = guard + 1; bit < highest; ++bit)
                    tie.words[bit/32] |= 1u << (bit%32);
            auto below = tie, above = tie;
            for (auto& word : below.words) if (word-- != 0) break;
            for (auto& word : above.words) if (++word != 0) break;
            append(below); append(tie); append(above);
        }
    }
    auto upload = gpu::allocate<fp16_dot_accumulator>(device, values.size(), memory::upload);
    auto input = gpu::allocate<fp16_dot_accumulator>(device, values.size(), memory::device);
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
        if (std::bit_cast<std::uint32_t>(actual[i]) != rounded_fp32_bits(values[i]))
            throw std::runtime_error("fixed accumulator rounding mismatch");
    std::cout << "Exact accumulator rounding: " << values.size() << " FP32 encodings passed\n";
}

template<class Device, class Pipeline>
void qualify_exact_fp16_dot(Device& device, gpu::exact_fp16_dot_pipelines<Pipeline>& pipelines, Pipeline& round) {
    using gpu::memory;
    using word = gpu::packed_pair<format::fp16>;
    for (unsigned n : {0u, 1u, 255u, 256u, 257u, 1023u, 1024u, 1025u, 65537u, 262145u, 1000003u}) {
        const auto words = (n + 1) / 2;
        auto ha = gpu::allocate<word>(device, words, memory::upload);
        auto hb = gpu::allocate<word>(device, words, memory::upload);
        auto a = gpu::allocate<word>(device, words, memory::device);
        auto b = gpu::allocate<word>(device, words, memory::device);
        auto total = gpu::allocate<fp16_dot_accumulator>(device, 1, memory::device);
        auto result = gpu::allocate<fp16_dot_accumulator>(device, 1, memory::readback);
        auto rounded = gpu::allocate<float>(device, 1, memory::device);
        auto rounded_readback = gpu::allocate<float>(device, 1, memory::readback);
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
            gpu::round_fp32(device, round, total.view(), rounded.view());
            gpu::copy(device, rounded.view(), rounded_readback.view());
            gpu::copy(device, total.view(), result.view());
            device.submit();
            std::array<fp16_dot_accumulator, 1> actual{};
            result.read(actual);
            if (actual[0] != expected) throw std::runtime_error("exact FP16 dot mismatch");
            std::array<float, 1> fp32{};
            rounded_readback.read(fp32);
            if (std::bit_cast<std::uint32_t>(fp32[0]) != rounded_fp32_bits(expected))
                throw std::runtime_error("resident rounded FP16 dot mismatch");
        }
        std::cout << "Exact FP16 dot: " << n
                  << " elements, full exponent span, cancellation and signed limb equality passed\n";
    }
}
}

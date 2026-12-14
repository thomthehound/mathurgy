#pragma once
#include <mathurgy/gpu/reduction.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <bit>
#include "gemm_cases.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace mathurgy::qualification {

// A path of d rounded operations is bounded by gamma(d) times the sum
// of absolute terms. Include the independent FP64 reference's summation error.
inline double fp32_reduction_bound(unsigned depth, unsigned terms, double magnitude) {
    const double x = depth * (std::numeric_limits<float>::epsilon() / 2.0);
    const double y = terms * (std::numeric_limits<double>::epsilon() / 2.0);
    return (x / (1 - x) + y / (1 - y)) * magnitude;
}

template<format F, class Device, class Pipeline>
void qualify_packed_dot(Device& device, gpu::narrow_dot_pipelines<F, Pipeline>& pipelines) {
    using gpu::memory;
    using word = gpu::packed_pair<F>;
    const auto encode = [](float value) {
        constexpr unsigned fraction_bits = traits(F).precision - 1;
        const auto x = std::bit_cast<std::uint32_t>(value);
        const auto v = convert(format::fp32, F,
            {bool(x >> 31), static_cast<std::uint16_t>((x >> 23) & 255u), x & 0x7fffffu}).value;
        const auto w = convert(F, format::fp32, v).value;
        const auto bits = (std::uint32_t(v.sign) << 15) |
                          (std::uint32_t(v.exponent) << fraction_bits) | std::uint32_t(v.fraction);
        const auto wide = (std::uint32_t(w.sign) << 31) |
                          (std::uint32_t(w.exponent) << 23) | std::uint32_t(w.fraction);
        return std::pair{bits, std::bit_cast<float>(wide)};
    };
    for (unsigned n : {0u, 1u, 255u, 256u, 257u, 65537u, 1000003u}) {
        const auto words = (n + 1) / 2;
        auto ha = gpu::allocate<word>(device, words, memory::upload);
        auto hb = gpu::allocate<word>(device, words, memory::upload);
        auto a = gpu::allocate<word>(device, words, memory::device);
        auto b = gpu::allocate<word>(device, words, memory::device);
        auto total = gpu::allocate<float>(device, 1, memory::device);
        auto readback = gpu::allocate<float>(device, 1, memory::readback);
        gpu::sum32 workspace(device, n);
        std::vector<word> av(words), bv(words);
        unsigned levels = 1;
        for (unsigned tiles = (n + 255) / 256; tiles > 1; tiles = (tiles + 255) / 256)
            ++levels;
        for (unsigned pattern = 0; pattern < 2; ++pattern) {
            double reference = 0, magnitude = 0;
            // Poison the unused final half. Exact dyadics and independently
            // rounded signed inputs exercise both representation and accumulation.
            constexpr word poison{F == format::fp16 ? 0x7e007e00u : 0x7fc07fc0u};
            std::fill(av.begin(), av.end(), poison);
            std::fill(bv.begin(), bv.end(), poison);
            for (unsigned i = 0; i < n; ++i) {
                const auto [ab, aw] = encode(float(int(i % 17) - 8) / (pattern ? 13.f : 8.f));
                const auto [bb, bw] = encode(float(int(i % 19) - 9) / (pattern ? 7.f : 4.f));
                const unsigned shift = (i & 1) * 16;
                const auto mask = ~(0xffffu << shift);
                av[i / 2].bits = (av[i / 2].bits & mask) | (ab << shift);
                bv[i / 2].bits = (bv[i / 2].bits & mask) | (bb << shift);
                const double product = double(aw) * bw;
                reference += product;
                magnitude += std::abs(product);
            }
            ha.write(av); hb.write(bv);
            device.begin();
            gpu::copy(device, ha.view(), a.view());
            gpu::copy(device, hb.view(), b.view());
            gpu::fill32(device, pipelines.fill, total.view(), 12345.f);
            workspace.record_dot(pipelines, a.view(), b.view(), total.view());
            gpu::copy(device, total.view(), readback.view());
            device.submit();
            std::array<float, 1> actual{};
            readback.read(actual);
            const double error = std::abs(double(actual[0]) - reference);
            const double bound = pattern ? fp32_reduction_bound(levels * 9 + 1, n, magnitude) : 0;
            if (!std::isfinite(error) || error > bound)
                throw std::runtime_error("packed dot numerical contract violated");
        }
        std::cout << (F == format::fp16 ? "FP16" : "BF16") << " packed dot, FP32 accumulation: "
                  << n << " elements, exact dyadic and bounded signed cases passed\n";
    }
}

template<class Device, class Pipeline>
void qualify_fp32_reduction(Device& device, Pipeline& reduce, Pipeline& dot,
                            gpu::segmented_sum_pipelines<Pipeline>& segmented,
                            gpu::segmented_sum_pipelines<Pipeline>* native = nullptr) {
    using gpu::memory;
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    for (unsigned n : {1u, 255u, 256u, 257u, 65536u, 65537u, 1000003u}) {
        const auto bytes = std::size_t(n) * 4;
        std::vector<float> a(n), b(n);
        std::vector<std::uint32_t> ranges{0, 0, std::min(n, 1u), std::min(n, 129u),
            std::min(n, 386u), n, n};
        const auto segments = static_cast<unsigned>(ranges.size() - 1);
        auto hr = stage(ranges);
        auto da = device.allocate(bytes, memory::device);
        auto db = device.allocate(bytes, memory::device);
        auto offsets = device.allocate(hr.size(), memory::device);
        auto sum = device.allocate(4, memory::device);
        auto product = device.allocate(4, memory::device);
        auto results = device.allocate(std::size_t(segments) * 4, memory::device);
        auto rs = device.allocate(4, memory::readback);
        auto rp = device.allocate(4, memory::readback);
        auto rr = device.allocate(results.size(), memory::readback);
        gpu::sum32 workspace(device, n);
        const std::array<float, 1> poison{std::numeric_limits<float>::quiet_NaN()};
        auto hs = stage(poison);
        auto hseg = stage(std::vector<float>(segments, poison[0]));
        unsigned levels = 1;
        for (unsigned tiles = (n + 255) / 256; tiles > 1; tiles = (tiles + 255) / 256)
            ++levels;
        for (unsigned pattern = 0; pattern < 4; ++pattern) {
            for (unsigned i = 0; i < n; ++i) {
                constexpr float cancellation[]{16777216.0f, 1.0f, -16777216.0f, -0.25f};
                a[i] = pattern == 2 ? cancellation[i % 4] : pattern == 3 ? float(1 + i % 17) / 13.0f :
                    float(int(i % 17) - 8) / (pattern == 0 ? 8.0f : 13.0f);
                b[i] = pattern == 2 ? 1.0f : pattern == 3 ? float(1 + i % 19) / 7.0f :
                    float(int(i % 19) - 9) / (pattern == 0 ? 4.0f : 7.0f);
            }
            auto ha = stage(a), hb = stage(b);
            device.begin();
            device.copy(ha, da); device.copy(hb, db); device.copy(hr, offsets);
            device.copy(hs, sum); device.copy(hs, product); device.copy(hseg, results);
            workspace.record(reduce, segmented.fill, da, sum);
            workspace.record_dot(dot, reduce, segmented.fill, da, db, product);
            gpu::segmented_sum(device, segmented, gpu::view<float>(da, 0, n),
                gpu::view<std::uint32_t>(offsets, 0, segments + 1), gpu::view<float>(results, 0, segments));
            device.copy(sum, rs); device.copy(product, rp); device.copy(results, rr);
            device.submit();
            std::array<float, 1> actual_sum{}, actual_dot{};
            std::vector<float> actual_segments(segments);
            rs.read(std::as_writable_bytes(std::span(actual_sum)));
            rp.read(std::as_writable_bytes(std::span(actual_dot)));
            rr.read(std::as_writable_bytes(std::span(actual_segments)));
            double reference = 0, magnitude = 0, dot_ref = 0, dot_mag = 0;
            double max_error = 0, max_fraction = 0;
            const auto check = [&](float actual, double expected, double absolute_sum,
                                   unsigned terms, unsigned depth) {
                const double error = std::abs(double(actual) - expected);
                const double bound = pattern == 0 ? 0 : fp32_reduction_bound(depth, terms, absolute_sum);
                if (!std::isfinite(error) || error > bound)
                    throw std::runtime_error("FP32 reduction contract violated");
                max_error = std::max(max_error, error);
                if (bound > 0) max_fraction = std::max(max_fraction, error / bound);
            };
            for (unsigned s = 0; s < segments; ++s) {
                double expected = 0, abs_sum = 0;
                for (unsigned i = ranges[s]; i < ranges[s + 1]; ++i) {
                    expected += a[i]; abs_sum += std::abs(double(a[i]));
                    reference += a[i]; magnitude += std::abs(double(a[i]));
                    const double v = double(a[i]) * b[i];
                    dot_ref += v; dot_mag += std::abs(v);
                }
                const unsigned length = ranges[s + 1] - ranges[s];
                check(actual_segments[s], expected, abs_sum, length, (length + 127) / 128 + 7);
            }
            if (native) {
                device.begin(); device.copy(hseg, results);
                gpu::segmented_sum(device, *native, gpu::view<float>(da, 0, n),
                    gpu::view<std::uint32_t>(offsets, 0, segments + 1), gpu::view<float>(results, 0, segments));
                device.copy(results, rr); device.submit();
                rr.read(std::as_writable_bytes(std::span(actual_segments)));
                for (unsigned s = 0; s < segments; ++s) {
                    double expected = 0, abs_sum = 0;
                    for (unsigned i = ranges[s]; i < ranges[s+1]; ++i) {
                        expected += a[i]; abs_sum += std::abs(double(a[i]));
                    }
                    const unsigned length = ranges[s+1]-ranges[s];
                    check(actual_segments[s], expected, abs_sum, length, (length+127)/128+7);
                }
            }
            check(actual_sum[0], reference, magnitude, n, levels * 9);
            check(actual_dot[0], dot_ref, dot_mag, n, levels * 9 + 1);
            std::cout << "FP32 sum/dot/segmented sum: " << n << " elements, "
                      << (pattern == 0 ? "exact dyadic" : pattern == 1 ? "signed bounded" : pattern == 2 ? "cancellation" : "positive bounded")
                      << ", maximum absolute error " << max_error
                      << ", maximum bound fraction " << max_fraction << '\n';
        }
    }
}
}

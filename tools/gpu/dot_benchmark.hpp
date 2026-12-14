#pragma once
#include "fp32_reduction_cases.hpp"
#include <mathurgy/gpu/exact_dot.hpp>
#include <chrono>
#include <random>
#include <cstring>
#include <iomanip>

namespace mathurgy::qualification {

template<format F, class Word, class Accumulator, class Workspace,
         class Device, class Pipeline, class ExactPipelines, class Ordinary>
void benchmark_dot_format(Device& device, Pipeline& round, ExactPipelines& exact,
                          Ordinary ordinary) {
    using gpu::memory;
    using clock = std::chrono::steady_clock;
    constexpr unsigned fraction_bits = traits(F).precision - 1;
    constexpr unsigned sign_bit = 1u << (fraction_bits + traits(F).exponent_bits);
    constexpr const char* name = F == format::fp16 ? "fp16" : F == format::bf16 ? "bf16" : "fp32";
    for (unsigned n : {1024u, 65536u, 1048576u, 8388608u}) {
        const auto words = F == format::fp32 ? n : n / 2;
        auto ha = gpu::allocate<Word>(device, words, memory::upload);
        auto hb = gpu::allocate<Word>(device, words, memory::upload);
        auto a = gpu::allocate<Word>(device, words, memory::device);
        auto b = gpu::allocate<Word>(device, words, memory::device);
        auto total = gpu::allocate<float>(device, 1, memory::device);
        auto result = gpu::allocate<float>(device, 1, memory::readback);
        auto retained = gpu::allocate<Accumulator>(device, 1, memory::device);
        auto retained_result = gpu::allocate<Accumulator>(device, 1, memory::readback);
        auto seed = gpu::allocate<float>(device, 1, memory::upload);
        auto exact_seed = gpu::allocate<Accumulator>(device, 1, memory::upload);
        const std::array<float,1> poison{std::numeric_limits<float>::quiet_NaN()};
        std::array<Accumulator,1> exact_poison{};
        std::memset(exact_poison.data(), 0x55, sizeof(Accumulator));
        seed.write(poison);
        exact_seed.write(exact_poison);
        gpu::sum32 ordinary_workspace(device, n);
        Workspace exact_workspace(device, n);
        unsigned levels = 1;
        for (unsigned tiles = (n + 255) / 256; tiles > 1; tiles = (tiles + 255) / 256)
            ++levels;
        std::vector<Word> av(words), bv(words);
        for (bool spread : {false, true}) {
            std::mt19937 rng(42);
            std::int64_t integer_sum = 0, integer_magnitude = 0;
            // Common exactly representable operands across all three formats.
            // In units of 2^-12 each operand has magnitude <= 261120.
            // The absolute product sum is below 2^59, exact in binary80.
            const auto operand = [&](std::vector<Word>& dst, unsigned i) {
                const auto r = rng();
                const unsigned m = 128 + (r & 127u);
                const int e = spread ? int((r >> 7) % 11u) - 5 : 0;
                const bool neg = ((r >> 16) & 1u) != 0;
                const unsigned bits = (neg ? sign_bit : 0u) |
                    (unsigned(traits(F).bias() + e) << fraction_bits) |
                    ((m - 128) << (fraction_bits - 7));
                if constexpr (F == format::fp32) dst[i] = std::bit_cast<float>(bits);
                else {
                    if ((i & 1u) == 0) dst[i/2].bits = bits;
                    else dst[i/2].bits |= bits << 16;
                }
                const auto scaled = std::int64_t(m) << (e + 5);
                return neg ? -scaled : scaled;
            };
            for (unsigned i = 0; i < n; ++i) {
                const auto x = operand(av, i), y = operand(bv, i);
                const auto p = x * y;
                integer_sum += p;
                integer_magnitude += p < 0 ? -p : p;
            }
            const double reference = std::ldexp(double(integer_sum), -24);
            const double magnitude = std::ldexp(double(integer_magnitude), -24);
            const auto absolute = std::uint64_t(integer_sum < 0 ? -integer_sum : integer_sum);
            binary expected{};
            if (absolute) {
                const int highest = std::bit_width(absolute) - 1;
                expected = {integer_sum < 0, std::uint16_t(16383 + highest - 24),
                            (absolute << (63 - highest)) & 0x7fffffffffffffffull};
            }
            const auto v = convert(format::fp80, format::fp32, expected).value;
            const auto rounded = (std::uint32_t(v.sign) << 31) |
                (std::uint32_t(v.exponent) << 23) | std::uint32_t(v.fraction);
            const double bound = fp32_reduction_bound(levels * 9 + 1, n, magnitude);
            ha.write(av); hb.write(bv);
            device.begin();
            gpu::copy(device, ha.view(), a.view());
            gpu::copy(device, hb.view(), b.view());
            device.submit();

            constexpr const char* methods[]{"ordinary", "exact", "exact_round", "round_only"};
            // Rotate method order to distribute short-term clock and cache effects.
            for (unsigned sample = 0; sample < 4; ++sample) {
                for (unsigned slot = 0; slot < 4; ++slot) {
                    const unsigned mode = (slot + sample) % 4;
                    const char* method = methods[mode];
                    device.begin();
                    if (mode != 1) gpu::copy(device, seed.view(), total.view());
                    if (mode != 0) gpu::copy(device, exact_seed.view(), retained.view());
                    if (mode == 3)
                        exact_workspace.record(exact, a.view(), b.view(), retained.view());
                    device.submit();
                    const auto start = clock::now();
                    device.begin(true);
                    if (mode == 0) ordinary(ordinary_workspace, a.view(), b.view(), total.view());
                    else {
                        if (mode != 3) exact_workspace.record(exact, a.view(), b.view(), retained.view());
                        if (mode >= 2) gpu::round_fp32(device, round, retained.view(), total.view());
                    }
                    device.submit();
                    const double wall = std::chrono::duration<double, std::milli>(clock::now() - start).count();
                    const double gpu_ms = device.elapsed_ms();
                    if (!(gpu_ms > 0) || !std::isfinite(gpu_ms) || !(wall > 0) || !std::isfinite(wall))
                        throw std::runtime_error("invalid dot benchmark timestamp");
                    device.begin();
                    if (mode != 1) gpu::copy(device, total.view(), result.view());
                    if (mode != 0) gpu::copy(device, retained.view(), retained_result.view());
                    device.submit();
                    double error = 0;
                    if (mode != 0) {
                        std::array<Accumulator,1> actual{};
                        retained_result.read(actual);
                        const auto v = convert(format::fp80, actual[0]);
                        if (v.flags.inexact || v.value != expected)
                            throw std::runtime_error("exact benchmark accumulator mismatch");
                    }
                    if (mode != 1) {
                        std::array<float,1> actual{};
                        result.read(actual);
                        error = std::abs(double(actual[0]) - reference);
                        if (mode == 0 ? (!std::isfinite(error) || error > bound) :
                            std::bit_cast<std::uint32_t>(actual[0]) != rounded)
                            throw std::runtime_error("dot benchmark result mismatch");
                    }
                    if (sample != 0)
                        std::cout << "dot," << name << ',' << n << ',' << (spread ? "spread" : "concentrated")
                                  << ',' << method << ',' << sample - 1 << ',' << gpu_ms << ',' << wall
                                  << ',' << error << ',' << reference << ',' << magnitude << '\n';
                }
            }
        }
    }
}

template<class Device>
void benchmark_dots(Device& device, const std::filesystem::path& shaders) {
    auto fill = device.create_pipeline(gpu::kernel::fill32, shaders);
    auto reduce = device.create_pipeline(gpu::kernel::reduce_fp32, shaders);
    auto dot = device.create_pipeline(gpu::kernel::dot_fp32, shaders);
    auto fp16 = gpu::make_narrow_dot_pipelines<format::fp16>(device, shaders, reduce, fill);
    auto bf16 = gpu::make_narrow_dot_pipelines<format::bf16>(device, shaders, reduce, fill);
    auto exact_fp16 = gpu::make_exact_fp16_dot_pipelines(device, shaders, fill);
    auto band_reduce = device.create_pipeline(gpu::kernel::reduce_dot_bands, shaders);
    auto exact_bf16 = gpu::make_exact_banded_dot_pipelines<format::bf16>(device, shaders, band_reduce, fill);
    auto exact_fp32 = gpu::make_exact_banded_dot_pipelines<format::fp32>(device, shaders, band_reduce, fill);
    auto round_fp16 = device.create_pipeline(gpu::kernel::round_fp16_dot_fp32, shaders);
    auto round_bf16 = device.create_pipeline(gpu::kernel::round_bf16_dot_fp32, shaders);
    auto round_fp32 = device.create_pipeline(gpu::kernel::round_fp32_dot_fp32, shaders);
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "operation,format,count,distribution,method,sample,gpu_ms,wall_ms,abs_error,reference,abs_product_sum\n";
    benchmark_dot_format<format::fp16, gpu::packed_pair<format::fp16>, fp16_dot_accumulator,
                         gpu::exact_fp16_dot<Device>>(device, round_fp16, exact_fp16,
        [&](auto& work, auto a, auto b, auto total) { work.record_dot(fp16, a, b, total); });
    benchmark_dot_format<format::bf16, gpu::packed_pair<format::bf16>, bf16_dot_accumulator,
                         gpu::exact_banded_dot<format::bf16, Device>>(device, round_bf16, exact_bf16,
        [&](auto& work, auto a, auto b, auto total) { work.record_dot(bf16, a, b, total); });
    benchmark_dot_format<format::fp32, float, fp32_dot_accumulator,
                         gpu::exact_banded_dot<format::fp32, Device>>(device, round_fp32, exact_fp32,
        [&](auto& work, auto a, auto b, auto total) { work.record_dot(dot, reduce, fill, a, b, total); });
}
}

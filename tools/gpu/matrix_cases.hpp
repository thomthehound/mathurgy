#pragma once
#include <mathurgy/vulkan/runtime.hpp>
#include "gemm_cases.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>

namespace mathurgy::qualification {

inline void qualify_cooperative_fp16(unsigned adapter, const std::filesystem::path& shaders, bool bounded) {
    using gpu::memory;
    vulkan::device device(adapter, 1, 3, vulkan::matrix_arithmetic::fp16);
    auto ordinary = device.create_pipeline(read_shader(shaders / "gemm.spv"), {2, 1});
    auto matrix = device.create_pipeline(read_shader(shaders / "cooperative_fp16.spv"), {2, 1}, 32);
    auto reference = device.create_pipeline(read_shader(shaders / "cooperative_fp16_reference.spv"), {2, 1}, 32);
    auto blocked = device.create_pipeline(read_shader(shaders / "cooperative_fp16_blocked.spv"), {2, 1}, 32);
    // Exact half encodings with corresponding FP32 values, including both signs and zero.
    constexpr std::array<std::uint16_t, 9> half{0xc000, 0xbe00, 0xbc00, 0xb800, 0,
                                                0x3800, 0x3c00, 0x3e00, 0x4000};
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    enum class pattern { zero, left_identity, right_identity, general };
    bool passed = true;
    std::cout << (bounded ? "Bounded-error matrix experiment (FP32-style componentwise bound)\n"
                          : "Exact matrix experiment\n");
    const auto test = [&](gpu::dimensions d, pattern input, bool benchmark) {
        std::vector<float> a(d.rows * d.inner), b(d.inner * d.cols);
        std::vector<std::uint16_t> ah(a.size()), bh(b.size());
        const auto fill = [&](auto& fp32, auto& fp16, unsigned salt) {
            for (std::size_t i = 0; i < fp32.size(); ++i) {
                const auto j = (i * 7 + i / 11 + salt) % half.size();
                fp32[i] = float(int(j) - 4) * 0.5f;
                fp16[i] = half[j];
            }
        };
        fill(a, ah, 1); fill(b, bh, 4);
        if (input == pattern::zero) {
            std::fill(a.begin(), a.end(), 0.f);
            std::fill(ah.begin(), ah.end(), half[4]);
        } else if (input == pattern::left_identity) {
            for (unsigned r = 0; r < d.rows; ++r)
                for (unsigned k = 0; k < d.inner; ++k) {
                    a[r * d.inner + k] = r == k ? 1.f : 0.f;
                    ah[r * d.inner + k] = half[r == k ? 6 : 4];
                }
        } else if (input == pattern::right_identity) {
            for (unsigned k = 0; k < d.inner; ++k)
                for (unsigned c = 0; c < d.cols; ++c) {
                    b[k * d.cols + c] = k == c ? 1.f : 0.f;
                    bh[k * d.cols + c] = half[k == c ? 6 : 4];
                }
        }
        const char* names[]{"zero product", "left identity", "right identity", "general"};
        std::cout << names[static_cast<unsigned>(input)] << ": "
                  << d.rows << 'x' << d.inner << " * " << d.inner << 'x' << d.cols << '\n';
        std::vector<float> expected(d.rows * d.cols), actual(expected.size(),
            std::numeric_limits<float>::quiet_NaN());
        // Compare with a conventional FP32 dot-product error envelope. The matrix
        // instruction's internal precision is implementation-dependent; this is a
        // qualification criterion, not an error theorem for that instruction.
        constexpr double u = std::numeric_limits<float>::epsilon() / 2.0;
        const double ku = 2.0 * d.inner * u;
        const double gamma = ku / (1.0 - ku);
        std::vector<double> bounds(expected.size());
        for (unsigned r = 0; r < d.rows; ++r)
            for (unsigned c = 0; c < d.cols; ++c) {
                double sum = 0, magnitude = 0;
                for (unsigned k = 0; k < d.inner; ++k) {
                    const double product = double(a[r * d.inner + k]) * b[k * d.cols + c];
                    sum += product;
                    magnitude += std::abs(product);
                }
                const auto index = r * d.cols + c;
                expected[index] = static_cast<float>(sum);
                bounds[index] = gamma * magnitude;
            }

        auto ha = stage(a), hb = stage(b), hha = stage(ah), hhb = stage(bh), seed = stage(actual);
        auto da = device.allocate(ha.size(), memory::device);
        auto db = device.allocate(hb.size(), memory::device);
        auto dha = device.allocate(hha.size(), memory::device);
        auto dhb = device.allocate(hhb.size(), memory::device);
        auto output = device.allocate(seed.size(), memory::device);
        auto readback = device.allocate(output.size(), memory::readback);
        device.begin();
        device.copy(ha, da); device.copy(hb, db); device.copy(hha, dha); device.copy(hhb, dhb);
        device.submit();

        const auto run = [&](const char* label, vulkan::pipeline* cooperative, unsigned tile = 16) {
            const auto record = [&] {
                if (cooperative) {
                    vulkan::buffer* reads[]{&dha, &dhb};
                    vulkan::buffer* writes[]{&output};
                    device.dispatch(*cooperative, {(d.cols + tile - 1) / tile, (d.rows + tile - 1) / tile}, reads, writes,
                                    {d.rows, d.cols, d.inner, 0});
                } else {
                    gpu::gemm(device, ordinary, d, da, db, output);
                }
            };
            device.begin();
            device.copy(seed, output);
            record();
            device.copy(output, readback);
            device.submit();
            readback.read(std::as_writable_bytes(std::span(actual)));
            const bool use_bound = bounded && cooperative;
            const auto verify = [&] {
                std::size_t mismatches = 0, violations = 0, nonfinite = 0;
                double maximum = 0, maximum_ratio = 0;
                for (std::size_t j = 0; j < actual.size(); ++j) {
                    if (actual[j] == expected[j]) continue;
                    ++mismatches;
                    const double error = std::abs(double(actual[j]) - expected[j]);
                    const double limit = use_bound ? bounds[j] : 0;
                    if (!std::isfinite(actual[j])) ++nonfinite;
                    else {
                        maximum = std::max(maximum, error);
                        if (use_bound && bounds[j] > 0)
                            maximum_ratio = std::max(maximum_ratio, error / bounds[j]);
                    }
                    if (!std::isfinite(actual[j]) || error > limit) {
                        if (violations < 4)
                            std::cout << "  [" << j / d.cols << ',' << j % d.cols << "] expected "
                                      << std::hexfloat << expected[j] << ", got " << actual[j]
                                      << std::defaultfloat << ", error " << error
                                      << ", limit " << limit << '\n';
                        ++violations;
                    }
                }
                if (violations || use_bound) {
                    std::cout << label << ": " << (violations ? "FAIL" : "bounded pass")
                              << ", " << mismatches << '/' << actual.size()
                              << " exact mismatches, " << violations << " contract violations, "
                              << nonfinite << " nonfinite, maximum finite error " << maximum;
                    if (use_bound) std::cout << ", maximum bound fraction " << maximum_ratio;
                    std::cout << '\n';
                } else {
                    std::cout << label << ": exact\n";
                }
                if (violations) passed = false;
                return violations == 0;
            };
            if (!verify() || !benchmark) return;
            std::array<double, 21> samples{};
            for (unsigned i = 0; i < 24; ++i) {
                device.begin(true);
                record();
                device.submit();
                const double time = device.elapsed_ms();
                if (!(time > 0) || !std::isfinite(time)) throw std::runtime_error("invalid matrix timing");
                if (i >= 3) samples[i - 3] = time;
            }
            device.begin();
            device.copy(output, readback);
            device.submit();
            readback.read(std::as_writable_bytes(std::span(actual)));
            if (!verify()) return;
            std::sort(samples.begin(), samples.end());
            std::cout << label << ": "
                      << d.rows << 'x' << d.inner << " * " << d.inner << 'x' << d.cols
                      << (use_bound ? ", bounded contract passed" : ", exact")
                      << ", GPU ms min/median/max " << samples.front() << '/'
                      << samples[10] << '/' << samples.back() << '\n';
        };
        run("Scalar FP32", nullptr);
        run("Cooperative Slang FP16/FP32", &matrix);
        run("Cooperative GLSL FP16/FP32", &reference);
        // The blocked experiment accepts complete 32x32 subgroup tiles only.
        if (d.rows % 32 == 0 && d.cols % 32 == 0)
            run("Cooperative blocked FP16/FP32", &blocked, 64);
    };
    test({16, 16, 16}, pattern::zero, false);
    test({16, 16, 16}, pattern::left_identity, false);
    test({16, 16, 16}, pattern::right_identity, false);
    test({16, 16, 16}, pattern::general, false);
    test({16, 16, 32}, pattern::general, false);
    test({32, 32, 32}, pattern::left_identity, false);
    test({32, 48, 32}, pattern::general, false);
    test({32, 32, 32}, pattern::right_identity, false);
    test({96, 96, 48}, pattern::general, false);
    test({64, 96, 128}, pattern::general, false);
    if (!passed) throw std::runtime_error("cooperative matrix correctness qualification failed");
    for (const auto d : {gpu::dimensions{64, 96, 128}, gpu::dimensions{1024, 384, 96},
                         gpu::dimensions{4096, 96, 384}})
        test(d, pattern::general, true);
    if (!passed) throw std::runtime_error("cooperative matrix benchmark qualification failed");
}
}

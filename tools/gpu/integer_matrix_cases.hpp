#pragma once
#include <mathurgy/vulkan/runtime.hpp>
#include "gemm_cases.hpp"
#include <algorithm>
#include <array>
#include <limits>

namespace mathurgy::qualification {

inline void qualify_cooperative_int8(unsigned adapter, const std::filesystem::path& shaders) {
    using gpu::memory;
    vulkan::device device(adapter, 1, 3, vulkan::matrix_arithmetic::int8);
    auto scalar = device.create_pipeline(gpu::kernel::gemm_int8, shaders);
    auto cooperative = device.create_pipeline(gpu::kernel::cooperative_int8, shaders);
    auto blocked = device.create_pipeline(gpu::kernel::cooperative_int8_blocked, shaders);
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    enum class pattern { zero, left_identity, right_identity, general, positive_limit, negative_limit, cancellation };
    const char* names[]{"zero", "left identity", "right identity", "general",
                        "positive limit", "negative limit", "cancellation"};
    const auto test = [&](gpu::dimensions d, pattern input, bool benchmark) {
        // Every prefix sum fits INT32 for any signed INT8 operands.
        constexpr unsigned max_inner = std::numeric_limits<std::int32_t>::max() / (128 * 128);
        if (!d.rows || !d.cols || !d.inner || d.rows % 16 || d.cols % 16 ||
            d.inner % 16 || d.inner > max_inner)
            throw std::invalid_argument("invalid exact INT8 contraction dimensions");
        std::vector<std::int8_t> a(std::size_t(d.rows) * d.inner), b(std::size_t(d.inner) * d.cols);
        const auto fill = [](auto& values, unsigned salt) {
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] = static_cast<std::int8_t>(int((i * 73 + i / 17 + salt) % 256) - 128);
        };
        fill(a, 11); fill(b, 47);
        switch (input) {
        case pattern::zero: std::fill(a.begin(), a.end(), 0); break;
        case pattern::left_identity:
            std::fill(a.begin(), a.end(), 0);
            for (unsigned i = 0; i < d.rows; ++i) a[i * d.inner + i] = 1;
            break;
        case pattern::right_identity:
            std::fill(b.begin(), b.end(), 0);
            for (unsigned i = 0; i < d.cols; ++i) b[i * d.cols + i] = 1;
            break;
        case pattern::positive_limit:
            std::fill(a.begin(), a.end(), -128);
            std::fill(b.begin(), b.end(), -128);
            break;
        case pattern::negative_limit:
            std::fill(a.begin(), a.end(), -128);
            std::fill(b.begin(), b.end(), 127);
            break;
        case pattern::cancellation:
            std::fill(a.begin(), a.end(), -128);
            for (unsigned k = 0; k < d.inner; ++k)
                for (unsigned c = 0; c < d.cols; ++c)
                    b[k * d.cols + c] = k < d.inner / 2 ? -127 : 127;
            break;
        case pattern::general: break;
        }

        std::vector<std::int32_t> expected(std::size_t(d.rows) * d.cols);
        std::vector<std::int32_t> actual(expected.size(), std::numeric_limits<std::int32_t>::min());
        for (unsigned r = 0; r < d.rows; ++r)
            for (unsigned c = 0; c < d.cols; ++c) {
                std::int64_t sum = 0;
                for (unsigned k = 0; k < d.inner; ++k)
                    sum += int(a[r * d.inner + k]) * int(b[k * d.cols + c]);
                expected[r * d.cols + c] = static_cast<std::int32_t>(sum);
            }
        auto ha = stage(a), hb = stage(b), seed = stage(actual);
        auto da = device.allocate(ha.size(), memory::device);
        auto db = device.allocate(hb.size(), memory::device);
        auto output = device.allocate(seed.size(), memory::device);
        auto readback = device.allocate(output.size(), memory::readback);
        device.begin();
        device.copy(ha, da); device.copy(hb, db);
        device.submit();

        const auto run = [&](const char* label, vulkan::pipeline& kernel, unsigned tile) {
            const auto record = [&] {
                vulkan::buffer* reads[]{&da, &db};
                vulkan::buffer* writes[]{&output};
                device.dispatch(kernel, {(d.cols + tile - 1) / tile, (d.rows + tile - 1) / tile}, reads, writes,
                                {d.rows, d.cols, d.inner, 0});
            };
            const auto verify = [&] {
                readback.read(std::as_writable_bytes(std::span(actual)));
                for (std::size_t i = 0; i < actual.size(); ++i)
                    if (actual[i] != expected[i]) {
                        std::cerr << label << " [" << i / d.cols << ',' << i % d.cols
                                  << "] expected " << expected[i] << ", got " << actual[i] << '\n';
                        throw std::runtime_error("INT8 contraction exact mismatch");
                    }
            };
            device.begin();
            device.copy(seed, output);
            record();
            device.copy(output, readback);
            device.submit();
            verify();
            std::cout << label << ": " << names[static_cast<unsigned>(input)] << ", "
                      << d.rows << 'x' << d.inner << " * " << d.inner << 'x' << d.cols << ", exact";
            if (benchmark) {
                std::array<double, 21> samples{};
                for (unsigned i = 0; i < 24; ++i) {
                    device.begin(true);
                    record();
                    device.submit();
                    const double elapsed = device.elapsed_ms();
                    if (!std::isfinite(elapsed) || elapsed <= 0)
                        throw std::runtime_error("invalid integer matrix timing");
                    if (i >= 3) samples[i - 3] = elapsed;
                }
                device.begin();
                device.copy(output, readback);
                device.submit();
                verify();
                std::sort(samples.begin(), samples.end());
                std::cout << ", GPU ms min/median/max " << samples.front() << '/'
                          << samples[10] << '/' << samples.back();
            }
            std::cout << '\n';
        };
        run("Scalar INT8/INT32", scalar, gpu::specification(gpu::kernel::gemm_int8).spirv_tile);
        run("Cooperative INT8/INT32", cooperative, gpu::specification(gpu::kernel::cooperative_int8).spirv_tile);
        if (d.rows % 32 == 0 && d.cols % 32 == 0)
            run("Cooperative blocked INT8/INT32", blocked,
                gpu::specification(gpu::kernel::cooperative_int8_blocked).spirv_tile);
    };
    test({16, 16, 16}, pattern::zero, false);
    test({16, 16, 16}, pattern::left_identity, false);
    test({16, 16, 16}, pattern::right_identity, false);
    test({32, 32, 32}, pattern::left_identity, false);
    test({32, 32, 32}, pattern::right_identity, false);
    test({32, 48, 32}, pattern::general, false);
    test({96, 96, 48}, pattern::general, false);
    test({32, 32, 131056}, pattern::positive_limit, false);
    test({32, 32, 131056}, pattern::negative_limit, false);
    test({32, 32, 131056}, pattern::cancellation, false);
    for (const auto d : {gpu::dimensions{64, 96, 128}, gpu::dimensions{1024, 384, 96},
                         gpu::dimensions{4096, 96, 384}})
        test(d, pattern::general, true);
}
}

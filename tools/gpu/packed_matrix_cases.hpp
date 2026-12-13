#pragma once
#include <mathurgy/core/binary.hpp>
#include <mathurgy/gpu/packed_matrix.hpp>
#include <mathurgy/vulkan/runtime.hpp>
#include "gemm_cases.hpp"
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

namespace mathurgy::qualification {

inline void qualify_packed_matrix(unsigned adapter, const std::filesystem::path& shaders) {
    using gpu::memory;
    using gpu::cooperative_geometry;
    vulkan::device device(adapter, 4, 9, vulkan::matrix_arithmetic::fp16);
    auto pack = device.create_pipeline(read_shader(shaders / "pack_fp16.spv"), {1, 1});
    auto crop = device.create_pipeline(read_shader(shaders / "crop_fp32.spv"), {1, 1});
    auto single = device.create_pipeline(read_shader(shaders / "cooperative_fp16.spv"), {2, 1}, 32);
    auto blocked = device.create_pipeline(read_shader(shaders / "cooperative_fp16_blocked.spv"), {2, 1}, 32);
    const auto stage = [&](const auto& values) {
        auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    const auto reference_half = [](float value) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        const auto h = convert(format::fp32, format::fp16,
            {bool(bits >> 31), static_cast<std::uint16_t>((bits >> 23) & 255), bits & 0x7fffffu}).value;
        const auto x = convert(format::fp16, format::fp32, h).value;
        const auto encoding = static_cast<std::uint16_t>((unsigned(h.sign) << 15) |
                                (unsigned(h.exponent) << 10) | h.fraction);
        const auto decoded = std::bit_cast<float>((std::uint32_t(x.sign) << 31) |
                              (std::uint32_t(x.exponent) << 23) | std::uint32_t(x.fraction));
        return std::pair{encoding, decoded};
    };
    const auto test = [&](gpu::dimensions d, cooperative_geometry geometry) {
        const unsigned align = geometry == cooperative_geometry::blocked ? 32 : 16;
        const gpu::dimensions p{(d.rows + align - 1) / align * align,
                                (d.cols + align - 1) / align * align,
                                (d.inner + 15) / 16 * 16};
        std::vector<float> a(d.rows * d.inner), b(d.inner * d.cols);
        const auto fill = [](auto& values, unsigned salt) {
            for (std::size_t i = 0; i < values.size(); ++i) {
                // Include nonrepresentable values and halfway cases in the normal range.
                values[i] = float(int((i * 73 + i / 11 + salt) % 8193) - 4096) / 2048.f;
            }
            if (values.size() > 1) values.front() = -0.f;
        };
        fill(a, 11); fill(b, 47);
        std::vector<std::uint16_t> ah(p.rows * p.inner), bh(p.inner * p.cols);
        std::vector<float> aq(a.size()), bq(b.size());
        const auto reference_pack = [&](const auto& source, auto& bits, auto& rounded,
                                         unsigned rows, unsigned cols, unsigned stride) {
            for (unsigned r = 0; r < rows; ++r)
                for (unsigned c = 0; c < cols; ++c) {
                    const auto [h, x] = reference_half(source[r * cols + c]);
                    bits[r * stride + c] = h;
                    rounded[r * cols + c] = x;
                }
        };
        reference_pack(a, ah, aq, d.rows, d.inner, p.inner);
        reference_pack(b, bh, bq, d.inner, d.cols, p.cols);
        auto ha = stage(a), hb = stage(b);
        auto da = device.allocate(ha.size(), memory::device);
        auto db = device.allocate(hb.size(), memory::device);
        auto pa = device.allocate(ah.size() * sizeof(std::uint16_t), memory::device);
        auto pb = device.allocate(bh.size() * sizeof(std::uint16_t), memory::device);
        auto pc = device.allocate(gpu::matrix_bytes(p.rows, p.cols), memory::device);
        auto dc = device.allocate(gpu::matrix_bytes(d.rows, d.cols), memory::device);
        auto ra = device.allocate(pa.size(), memory::readback);
        auto rb = device.allocate(pb.size(), memory::readback);
        auto rc = device.allocate(dc.size(), memory::readback);
        std::vector<std::uint16_t> actual_a(ah.size(), 0x7e00), actual_b(bh.size(), 0x7e00);
        std::vector<float> actual(d.rows * d.cols, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> padded_seed(p.rows * p.cols, std::numeric_limits<float>::quiet_NaN());
        auto sa = stage(actual_a), sb = stage(actual_b), sc = stage(actual), sp = stage(padded_seed);
        device.begin();
        device.copy(ha, da); device.copy(hb, db);
        device.copy(sa, pa); device.copy(sb, pb); device.copy(sc, dc); device.copy(sp, pc);
        gpu::pack_narrow(device, pack, d.rows, d.inner, p.rows, p.inner, da, pa);
        gpu::pack_narrow(device, pack, d.inner, d.cols, p.inner, p.cols, db, pb);
        auto& kernel = geometry == cooperative_geometry::blocked ? blocked : single;
        gpu::cooperative_fp16(device, kernel, p, geometry, pa, pb, pc);
        gpu::crop_fp32(device, crop, d.rows, d.cols, p.rows, p.cols, pc, dc);
        device.copy(pa, ra); device.copy(pb, rb); device.copy(dc, rc);
        device.submit();
        ra.read(std::as_writable_bytes(std::span(actual_a)));
        rb.read(std::as_writable_bytes(std::span(actual_b)));
        rc.read(std::as_writable_bytes(std::span(actual)));
        if (actual_a != ah || actual_b != bh)
            throw std::runtime_error("FP16 packing or zero padding mismatch");
        constexpr double u = std::numeric_limits<float>::epsilon() / 2.0;
        const double ku = 2.0 * p.inner * u, gamma = ku / (1 - ku);
        double maximum = 0, conversion_error = 0;
        for (unsigned r = 0; r < d.rows; ++r)
            for (unsigned c = 0; c < d.cols; ++c) {
                double reference = 0, original = 0, magnitude = 0;
                for (unsigned k = 0; k < d.inner; ++k) {
                    const double product = double(aq[r * d.inner + k]) * bq[k * d.cols + c];
                    reference += product;
                    magnitude += std::abs(product);
                    original += double(a[r * d.inner + k]) * b[k * d.cols + c];
                }
                const double error = std::abs(double(actual[r * d.cols + c]) - reference);
                if (!std::isfinite(error) || error > gamma * magnitude)
                    throw std::runtime_error("packed FP16 contraction bound violated");
                maximum = std::max(maximum, error);
                conversion_error = std::max(conversion_error, std::abs(reference - original));
            }
        std::cout << "Resident pack + matrix + crop: " << d.rows << 'x' << d.inner
                  << " * " << d.inner << 'x' << d.cols << ", "
                  << (geometry == cooperative_geometry::blocked ? "blocked" : "single")
                  << ", exact packed representation, bounded contraction error " << maximum
                  << ", maximum input-conversion error " << conversion_error << '\n';
    };
    test({1, 1, 1}, cooperative_geometry::single);
    test({17, 33, 19}, cooperative_geometry::single);
    test({65, 97, 31}, cooperative_geometry::blocked);
    test({257, 384, 96}, cooperative_geometry::blocked);
}
}

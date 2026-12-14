#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/vector.hpp>
#include <mathurgy/gpu/reduction.hpp>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_vector(Device& device, Pipeline& combine, Pipeline& update,
                    Pipeline& resident_combine, Pipeline& resident_update,
                    Pipeline& dot, Pipeline& reduce, Pipeline& fill) {
    using gpu::memory;
    const auto start = device.storage_alignment() / sizeof(float);
    constexpr float guard = -12345.0f;
    const auto stage = [&](const auto& values) {
        const auto bytes = std::as_bytes(std::span(values));
        auto result = device.allocate(bytes.size(), memory::upload);
        result.write(bytes);
        return result;
    };
    const std::array<float, 2> u{0.5f, 1.0f}, v{-0.5f, 0.25f};
    auto hu = stage(u), hv = stage(v);
    auto du = device.allocate(hu.size(), memory::device);
    auto dv = device.allocate(hv.size(), memory::device);
    auto alpha = device.allocate(4, memory::device);
    auto beta = device.allocate(4, memory::device);
    auto ra = device.allocate(4, memory::readback);
    auto rb = device.allocate(4, memory::readback);
    gpu::sum32 scalar_sum(device, 2);
    for (const unsigned n : {1u, 255u, 256u, 257u, 65537u}) {
        std::vector<float> x(start + n + 3, guard), y(x), seed(x), actual(x);
        auto hx = device.allocate(x.size() * sizeof(float), memory::upload);
        auto hy = device.allocate(hx.size(), memory::upload);
        auto hs = stage(seed);
        auto dx = device.allocate(hx.size(), memory::device);
        auto dy = device.allocate(hx.size(), memory::device);
        auto dz = device.allocate(hx.size(), memory::device);
        auto r_x = device.allocate(hx.size(), memory::readback);
        auto r_y = device.allocate(hx.size(), memory::readback);
        auto r_z = device.allocate(hx.size(), memory::readback);
        auto r_initial_y = device.allocate(hx.size(), memory::readback);
        auto r_initial_z = device.allocate(hx.size(), memory::readback);
        auto r_rebound_z = device.allocate(hx.size(), memory::readback);
        const auto xv = gpu::view<float>(dx, start, n);
        const auto yv = gpu::view<float>(dy, start, n);
        const auto zv = gpu::view<float>(dz, start, n);
        const auto av = gpu::view<float>(alpha, 0, 1);
        const auto bv = gpu::view<float>(beta, 0, 1);
        for (const bool exact : {true, false}) {
            const float a = exact ? 2.0f : 1.3f, b = exact ? -0.5f : -0.7f;
            for (unsigned i = 0; i < n; ++i) {
                x[start + i] = float(int(i % 17) - 8) / (exact ? 8.0f : 13.0f);
                y[start + i] = float(int(i % 19) - 9) / (exact ? 4.0f : 11.0f);
            }
            hx.write(std::as_bytes(std::span(x)));
            hy.write(std::as_bytes(std::span(y)));
            device.begin();
            device.copy(hx, dx); device.copy(hy, dy); device.copy(hs, dz);
            device.copy(hu, du); device.copy(hv, dv);
            scalar_sum.record_dot(dot, reduce, fill, du, du, alpha);
            scalar_sum.record(reduce, fill, dv, beta);
            gpu::axpby(device, combine, a, xv, b, yv, zv);
            device.copy(dz, r_initial_z);
            gpu::axpby(device, combine, -a, yv, b, xv, zv);
            device.copy(dz, r_rebound_z);
            gpu::axpby_inplace(device, update, b, xv, a, yv);
            device.copy(dy, r_initial_y);
            gpu::axpby(device, resident_combine, av, xv, bv, yv, zv);
            gpu::axpby_inplace(device, resident_update, av, xv, bv, yv);
            gpu::axpby(device, combine, a, xv.subview(n, 0), b, yv.subview(n, 0), zv.subview(n, 0));
            device.copy(dx, r_x); device.copy(dy, r_y); device.copy(dz, r_z);
            device.copy(alpha, ra); device.copy(beta, rb);
            device.submit();

            std::array<float, 1> ca{}, cb{};
            ra.read(std::as_writable_bytes(std::span(ca)));
            rb.read(std::as_writable_bytes(std::span(cb)));
            if (ca[0] != 1.25f || cb[0] != -0.25f)
                throw std::runtime_error("resident coefficient mismatch");
            r_x.read(std::as_writable_bytes(std::span(actual)));
            if (actual != x) throw std::runtime_error("vector input modified");
            const auto verify = [&](auto& storage, unsigned operation) {
                storage.read(std::as_writable_bytes(std::span(actual)));
                for (std::size_t i = 0; i < actual.size(); ++i) {
                    double expected = guard, magnitude = 0;
                    if (i >= start && i < start + n) {
                        const double xx = x[i], yy = y[i];
                        const double initial_y = double(b) * xx + double(a) * yy;
                        const double y_magnitude = std::abs(double(b) * xx) + std::abs(double(a) * yy);
                        if (operation == 0) {
                            expected = double(a) * xx + double(b) * yy;
                            magnitude = std::abs(double(a) * xx) + std::abs(double(b) * yy);
                        } else if (operation == 3) {
                            expected = -double(a) * yy + double(b) * xx;
                            magnitude = std::abs(double(a) * yy) + std::abs(double(b) * xx);
                        } else if (operation == 1) {
                            expected = initial_y;
                            magnitude = y_magnitude;
                        } else {
                            expected = 1.25 * xx - 0.25 * initial_y;
                            magnitude = 1.25 * std::abs(xx) + 0.25 * y_magnitude;
                        }
                    }
                    if (!std::isfinite(actual[i]) || std::abs(double(actual[i]) - expected) >
                        (exact ? 0.0 : 5e-7 * magnitude))
                        throw std::runtime_error("vector combination or guard mismatch");
                }
            };
            verify(r_initial_z, 0);
            verify(r_rebound_z, 3);
            verify(r_initial_y, 1);
            verify(r_z, 2);
            verify(r_y, 2);
        }
        std::cout << "Resident FP32 vector combinations: " << n
                  << " elements, immediate/device coefficients, in-place/out-of-place, exact guards\n";
    }
}
}

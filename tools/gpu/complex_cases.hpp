#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/complex.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <complex>

namespace mathurgy::qualification {

template<class Device>
void qualify_complex(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto add = device.create_pipeline(gpu::kernel::complex_add, shaders);
    auto subtract = device.create_pipeline(gpu::kernel::complex_subtract, shaders);
    auto multiply = device.create_pipeline(gpu::kernel::complex_multiply, shaders);
    auto conjugate = device.create_pipeline(gpu::kernel::complex_conjugate, shaders);
    auto scale_real = device.create_pipeline(gpu::kernel::complex_scale_real, shaders);
    auto scale = device.create_pipeline(gpu::kernel::complex_scale, shaders);

    const auto start = std::max<std::size_t>(1, device.storage_alignment() / sizeof(complex32));
    constexpr complex32 guard{-12345.f, 98765.f}, factor{0.5f, -0.25f};
    const auto wide = [](complex32 v) { return std::complex<double>(v.real, v.imag); };
    const auto upload = [&](const auto& values) {
        auto h = gpu::allocate<complex32>(device, values.size(), memory::upload);
        h.write(values);
        return h;
    };

    for (const unsigned n : {1u, 255u, 256u, 257u, 65537u}) {
        for (const bool exact : {true, false}) {
            std::vector<complex32> x(start + n + 3, guard), y(x), seed(x), actual(x);
            for (unsigned i = 0; i < n; ++i) {
                const auto v = [&](unsigned k, unsigned m) {
                    return float(int((i * k + m) % 29) - 14) / (exact ? 16.f : 11.f);
                };
                x[start+i] = {v(7, 3), v(11, 5)};
                y[start+i] = {v(13, 9), v(17, 2)};
            }
            auto hx = upload(x), hy = upload(y), hs = upload(seed);
            auto dx = gpu::allocate<complex32>(device, x.size(), memory::device);
            auto dy = gpu::allocate<complex32>(device, x.size(), memory::device);
            auto da = gpu::allocate<complex32>(device, x.size(), memory::device);
            auto db = gpu::allocate<complex32>(device, x.size(), memory::device);
            auto read_x = gpu::allocate<complex32>(device, x.size(), memory::readback);
            auto read_y = gpu::allocate<complex32>(device, x.size(), memory::readback);
            std::vector<decltype(read_x)> results;
            for (unsigned j = 0; j < 6; ++j)
                results.push_back(gpu::allocate<complex32>(device, x.size(), memory::readback));

            const auto xv = dx.view(start,n), yv = dy.view(start,n);
            const auto a = da.view(start,n), b = db.view(start,n);
            device.begin();
            gpu::copy(device, hx.view(), dx.view());
            gpu::copy(device, hy.view(), dy.view());
            gpu::copy(device, hs.view(), da.view());
            gpu::copy(device, hs.view(), db.view());
            gpu::add(device, add, xv, yv, a);
            gpu::copy(device, da.view(), results[0].view());
            gpu::subtract(device, subtract, a, yv, b);
            gpu::copy(device, db.view(), results[1].view());
            gpu::multiply(device, multiply, b, yv, a);
            gpu::copy(device, da.view(), results[2].view());
            gpu::conjugate(device, conjugate, a, b);
            gpu::copy(device, db.view(), results[3].view());
            gpu::scale(device, scale_real, -0.5f, b, a);
            gpu::copy(device, da.view(), results[4].view());
            gpu::scale(device, scale, factor, a, b);
            gpu::scale(device, scale, factor, xv.subview(n,0), b.subview(n,0));
            gpu::copy(device, db.view(), results[5].view());
            gpu::copy(device, dx.view(), read_x.view());
            gpu::copy(device, dy.view(), read_y.view());
            device.submit();

            read_x.read(actual);
            if (actual != x) throw std::runtime_error("complex input modified");
            read_y.read(actual);
            if (actual != y) throw std::runtime_error("complex input modified");
            for (unsigned j = 0; j < results.size(); ++j) {
                results[j].read(actual);
                for (std::size_t i = 0; i < actual.size(); ++i) {
                    if (i < start || i >= start+n) {
                        if (actual[i] != guard) throw std::runtime_error("complex guard modified");
                        continue;
                    }
                    const auto u = wide(x[i]), v = wide(y[i]);
                    const auto product = u*v, conjugated = std::conj(product);
                    const std::array expected{u+v, u, product, conjugated,
                                              -0.5*conjugated, wide(factor)*(-0.5*conjugated)};
                    // Bounds include the preceding add/subtract rounding and
                    // cancellation; exact dyadic fixtures require equality.
                    const double tolerance = exact ? 0.0 : 2e-6*(1+std::abs(u)+std::abs(v)+std::abs(u)*std::abs(v));
                    const auto error = wide(actual[i])-expected[j];
                    if (!std::isfinite(error.real()) || !std::isfinite(error.imag()) ||
                        std::abs(error.real()) > tolerance || std::abs(error.imag()) > tolerance)
                        throw std::runtime_error("complex arithmetic mismatch");
                }
            }
        }
        std::cout << "Resident complex FP32: " << n << " elements, dependent arithmetic and guards passed\n";
    }
}
}

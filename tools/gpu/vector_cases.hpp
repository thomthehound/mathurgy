#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/vector.hpp>
#include <mathurgy/gpu/reduction.hpp>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_vector(Device& device, Pipeline& combine, Pipeline& update, Pipeline& fused,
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
        auto r_fused = device.allocate(hx.size(), memory::readback);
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
            gpu::axpby_add(device, fused, a, xv, b, yv, xv, zv);
            gpu::axpby_add(device, fused, a, xv.subview(n, 0), b, yv.subview(n, 0),
                           xv.subview(n, 0), zv.subview(n, 0));
            device.copy(dz, r_fused);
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
                        } else if (operation == 4) {
                            expected = double(a) * xx + double(b) * yy + xx;
                            magnitude = std::abs(double(a) * xx) + std::abs(double(b) * yy) + std::abs(xx);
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
            verify(r_fused, 4);
            verify(r_initial_y, 1);
            verify(r_z, 2);
            verify(r_y, 2);
        }
        std::cout << "Resident FP32 vector combinations: " << n
                  << " elements, immediate/device coefficients, in-place/out-of-place, exact guards\n";
    }
}

template<class Device, class Pipeline>
void qualify_binding_reuse(Device& device, const std::filesystem::path& shaders,
                           Pipeline& combine, Pipeline& update) {
    using gpu::memory;
    auto multiply=device.create_pipeline(gpu::kernel::vector_multiply_fp32,shaders);
    auto scale=device.create_pipeline(gpu::kernel::vector_scale_fp32,shaders);
    constexpr unsigned n=8;
    const auto start=device.storage_alignment()/sizeof(float);
    const auto second=start+((n+start-1)/start)*start;
    std::vector<float> a(second+n+1,2.f), b(a.size(),3.f), seed(a.size(),-12345.f);
    std::fill_n(a.begin()+second,n,5.f);
    const auto stage=[&](const auto& values) {
        auto h=device.allocate(values.size()*sizeof(float),memory::upload);
        h.write(std::as_bytes(std::span(values)));
        return h;
    };
    auto ha=stage(a), hb=stage(b), hz=stage(seed);
    auto da=device.allocate(ha.size(),memory::device), db=device.allocate(hb.size(),memory::device);
    auto dz=device.allocate(hz.size(),memory::device);
    auto first=device.allocate(hz.size(),memory::readback), product=device.allocate(hz.size(),memory::readback),
         final=device.allocate(hz.size(),memory::readback);
    const auto x=gpu::view<float>(da,start,n), y=gpu::view<float>(db,start,n), z=gpu::view<float>(dz,start,n);
    const auto x2=gpu::view<float>(da,second,n), z2=gpu::view<float>(dz,second,n);
    for (unsigned pass=0;pass<2;++pass) {
        device.begin();
        device.copy(ha,da); device.copy(hb,db); device.copy(hz,dz);
        gpu::axpby(device,combine,2.f,x,1.f,y,z);
        gpu::axpby(device,combine,3.f,x,2.f,y,z);
        device.copy(dz,first);
        gpu::multiply(device,multiply,x,y,z);
        device.copy(dz,product);
        gpu::scale(device,scale,4.f,x,z);
        gpu::multiply(device,multiply,x.subview(0,4),y.subview(0,4),z.subview(0,4));
        // Change offsets with equal extents, then grow the bound ranges.
        gpu::multiply(device,multiply,x2.subview(0,4),y.subview(0,4),z2.subview(0,4));
        gpu::multiply(device,multiply,x2,y,z2);
        gpu::axpby_inplace(device,update,1.f,x,1.f,z);
        gpu::axpby_inplace(device,update,1.f,x,1.f,z);
        device.copy(dz,final); device.submit();
        auto expected=seed, actual=seed;
        std::fill_n(expected.begin()+start,n,12.f);
        first.read(std::as_writable_bytes(std::span(actual)));
        if (actual!=expected) throw std::runtime_error("repeated binding or constant mismatch");
        std::fill_n(expected.begin()+start,n,6.f);
        product.read(std::as_writable_bytes(std::span(actual)));
        if (actual!=expected) throw std::runtime_error("compatible pipeline binding mismatch");
        std::fill_n(expected.begin()+start,4,10.f);
        std::fill_n(expected.begin()+start+4,4,12.f);
        std::fill_n(expected.begin()+second,n,15.f);
        final.read(std::as_writable_bytes(std::span(actual)));
        if (actual!=expected) throw std::runtime_error("layout switch or rebound range mismatch");
    }
    std::cout << "Native bindings: repeated operands, compatible and incompatible pipelines, subranges and recording reset passed\n";
}

}

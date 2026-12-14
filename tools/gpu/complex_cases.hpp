#pragma once
#include "gemm_cases.hpp"
#include <mathurgy/gpu/complex.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <mathurgy/gpu/reduction.hpp>
#include <complex>

namespace mathurgy::qualification {

template<class Device>
void qualify_complex_reductions(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto fill = device.create_pipeline(gpu::kernel::fill32, shaders);
    auto pipelines = gpu::make_complex_sum_pipelines(device, shaders, fill);
    auto norm = device.create_pipeline(gpu::kernel::complex_norm_squared, shaders);
    auto reduce = device.create_pipeline(gpu::kernel::reduce_fp32, shaders);
    const auto start = std::max<std::size_t>(1, device.storage_alignment()/sizeof(complex32));
    constexpr complex32 guard{-12345.f,98765.f};
    const auto wide = [](complex32 z) { return std::complex<double>(z.real,z.imag); };

    for (const unsigned n : {0u,1u,255u,256u,257u,65536u,65537u}) {
        gpu::complex_sum sum(device,n);
        gpu::sum32 real_sum(device,n);
        auto x = gpu::allocate<complex32>(device,start+n+1,memory::device);
        auto y = gpu::allocate<complex32>(device,start+n+1,memory::device);
        auto hx = gpu::allocate<complex32>(device,x.size(),memory::upload);
        auto hy = gpu::allocate<complex32>(device,y.size(),memory::upload);
        auto result = gpu::allocate<complex32>(device,start+2,memory::device);
        auto seed = gpu::allocate<complex32>(device,result.size(),memory::upload);
        std::vector<decltype(seed)> snapshots;
        for (unsigned j=0; j<5; ++j)
            snapshots.push_back(gpu::allocate<complex32>(device,result.size(),memory::readback));
        auto real = gpu::allocate<float>(device,1,memory::device);
        auto real_read = gpu::allocate<float>(device,1,memory::readback);
        std::vector<complex32> guards(result.size(),guard), actual(guards);
        seed.write(guards);
        const auto xv=n?x.view(start,n):decltype(x.view()){},
                   yv=n?y.view(start,n):decltype(y.view()){}, out=result.view(start,1);
        for (const bool exact : {true,false}) {
            std::vector<complex32> a(x.size(),guard), b(y.size(),guard);
            std::array<std::complex<double>,5> expected{};
            double magnitude=0, norm_ref=0, sum_magnitude=0;
            for (unsigned i=0; i<n; ++i) {
                const auto v=[&](unsigned k,unsigned m) {
                    return float(int((i/2*k+m)%15)-7)/(exact?16.f:11.f);
                };
                const float sign=(i%4==1)?-1.f:1.f;
                a[start+i]={sign*v(7,3),sign*v(11,5)};
                b[start+i]={v(13,9),v(17,2)};
                const auto u=wide(a[start+i]), w=wide(b[start+i]);
                expected[0]+=u; expected[1]+=u*w; expected[2]+=std::conj(u)*w;
                expected[3]+=std::conj(w)*u; expected[4]+=std::conj(u)*u;
                sum_magnitude+=std::abs(u);
                magnitude+=std::abs(u)*std::abs(w);
                norm_ref+=std::norm(u);
            }
            hx.write(a); hy.write(b);
            device.begin();
            gpu::copy(device,hx.view(),x.view());
            gpu::copy(device,hy.view(),y.view());
            gpu::fill32(device,fill,real.view(),-1.f);
            for (unsigned operation=0; operation<5; ++operation) {
                gpu::copy(device,seed.view(),result.view());
                switch (operation) {
                case 0: sum.record(pipelines,xv,out); break;
                case 1: sum.record_dot(pipelines,xv,yv,out); break;
                case 2: sum.record_dotc(pipelines,xv,yv,out); break;
                case 3: sum.record_dotc(pipelines,yv,xv,out); break;
                case 4: sum.record_dotc(pipelines,xv,xv,out); break;
                }
                gpu::copy(device,result.view(),snapshots[operation].view());
            }
            real_sum.record_norm_squared(norm,reduce,fill,xv,real.view());
            gpu::copy(device,real.view(),real_read.view());
            device.submit();

            std::array<std::complex<double>,5> observed{};
            for (unsigned operation=0; operation<5; ++operation) {
                snapshots[operation].read(actual);
                observed[operation]=wide(actual[start]);
                actual[start]=guard;
                if (actual!=guards) throw std::runtime_error("complex reduction guard modified");
                const auto bound=operation==0?sum_magnitude:operation==4?norm_ref:magnitude;
                const double tolerance=exact?0:4e-6*bound;
                const auto error=observed[operation]-expected[operation];
                if (!std::isfinite(error.real()) || !std::isfinite(error.imag()) ||
                    std::abs(error.real())>tolerance || std::abs(error.imag())>tolerance)
                    throw std::runtime_error("complex reduction mismatch");
            }
            if (std::abs(observed[2]-std::conj(observed[3]))>(exact?0:8e-6*magnitude))
                throw std::runtime_error("Hermitian symmetry mismatch");
            std::array<float,1> squared{};
            real_read.read(squared);
            if (!std::isfinite(squared[0]) || squared[0]<0 ||
                std::abs(double(squared[0])-norm_ref)>(exact?0:4e-6*norm_ref))
                throw std::runtime_error("complex squared norm mismatch");
        }
        std::cout << "Complex reductions: " << n << " elements, sum, dot, dotc, norm and guards passed\n";
    }
}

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
    qualify_complex_reductions(device, shaders);
}
}

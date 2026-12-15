#pragma once
#include <mathurgy/gpu/boys.hpp>
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void qualify_boys(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    constexpr float guard=-12345.f;
    auto ladder=device.create_pipeline(gpu::kernel::boys_fp32,shaders);
    auto gemv=device.create_pipeline(gpu::kernel::gemv_fp32,shaders);
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    const auto upload=[&](const std::vector<float>& data) {
        auto host=gpu::allocate<float>(device,data.size(),memory::upload);
        auto resident=gpu::allocate<float>(device,data.size(),memory::device);
        host.write(data); device.begin();
        gpu::copy(device,host.view(),resident.view()); device.submit();
        return resident;
    };
    const auto read=[&](auto& source) {
        auto target=gpu::allocate<float>(device,source.size(),memory::readback);
        device.begin(); gpu::copy(device,source.view(),target.view()); device.submit();
        std::vector<float> data(source.size()); target.read(data); return data;
    };
    const auto quadrature=[](double t,unsigned order) {
        constexpr unsigned panels=4096;
        std::array<double,17> sum{};
        for (unsigned i=0;i<=panels;++i) {
            const double u=double(i)/panels, u2=u*u;
            double term=std::exp(-t*u2)*double(i==0 || i==panels?1:i%2?4:2);
            for (unsigned m=0;m<=order;++m) {
                sum[m]+=term; term*=u2;
            }
        }
        for (unsigned m=0;m<=order;++m) sum[m]/=3.*panels;
        return sum;
    };
    const std::array boundary{0.f,1e-30f,1e-6f,.125f,1.f,8.f,16.f,
        std::nextafter(32.f,0.f),32.f,std::nextafter(32.f,64.f),64.f,128.f,256.f};
    for (auto [n,order]:{std::array{0u,16u},std::array{1u,0u},std::array{65u,0u},
                         std::array{65u,1u},std::array{65u,8u},std::array{257u,16u}}) {
        const row_major_layout l{n,order+1,order+6};
        std::vector<float> ts(start+n+3,guard),cs(ts),seed(start+l.span_size()+3,guard),
            accum_seed(start+order+1+3,guard);
        std::vector<std::array<double,17>> reference(n);
        std::array<double,17> sums{},magnitudes{};
        double fd_error=0.;
        for (unsigned i=0;i<n;++i) {
            const unsigned pair=i/2;
            const float arg=pair<boundary.size()?boundary[pair]:
                float((pair*197u)%1025u)/4.f;
            ts[start+i]=arg;
            const float weight=float(1+pair%7);
            cs[start+i]=n==1?1.f:i+1==n && i%2==0?0.f:i%2?(-weight+1.f/4096.f):weight;
            reference[i]=quadrature(arg,order);
            for (unsigned m=0;m<=order;++m) {
                const double term=double(cs[start+i])*reference[i][m];
                sums[m]+=term; magnitudes[m]+=std::abs(term);
            }
            if (i%2==0 && pair<boundary.size() && order) {
                const double h=1e-4*(1.+arg);
                const auto plus=quadrature(double(arg)+h,order-1);
                const auto minus=quadrature(double(arg)-h,order-1);
                for (unsigned m=0;m<order;++m) {
                    const double derivative=-(plus[m]-minus[m])/(2.*h);
                    fd_error=std::max(fd_error,std::abs(derivative/reference[i][m+1]-1.));
                }
            }
        }
        if (!(fd_error<=2e-6)) throw std::runtime_error("Boys quadrature derivative mismatch");
        auto dt=upload(ts),dc=upload(cs),moments=upload(seed),accum=upload(accum_seed);
        device.begin();
        gpu::boys(device,ladder,dt.view(start,n),moments.matrix(l,start));
        gpu::gemv(device,gemv,fill,moments.matrix(l,start),dc.view(start,n),
            accum.view(start,order+1),gpu::matrix_op::transpose);
        device.submit();
        const auto observed=read(moments),reduced=read(accum);
        auto expected_guard=seed;
        double relative=0., derivative_error=0.,absolute=0.,scaled=0.,cancellation=0.;
        for (unsigned i=0;i<n;++i) for (unsigned m=0;m<=order;++m) {
            const auto index=start+i*l.row_stride+m;
            const double error=std::abs(double(observed[index])/reference[i][m]-1.);
            if (!(error<=4e-6)) throw std::runtime_error("Boys relative error");
            relative=std::max(relative,error);
            if (m) derivative_error=std::max(derivative_error,error);
            expected_guard[index]=observed[index];
        }
        if (observed!=expected_guard) throw std::runtime_error("Boys ladder storage guard mismatch");
        for (unsigned m=0;m<=order;++m) {
            const double error=std::abs(double(reduced[start+m])-sums[m]);
            if (!(error<=8e-6*magnitudes[m])) throw std::runtime_error("screened moment accumulation mismatch");
            absolute=std::max(absolute,error);
            if (magnitudes[m]) {
                scaled=std::max(scaled,error/magnitudes[m]);
                cancellation=std::max(cancellation,std::abs(sums[m])/magnitudes[m]);
            }
            accum_seed[start+m]=reduced[start+m];
        }
        if (reduced!=accum_seed) throw std::runtime_error("screened moment storage guard mismatch");
        if (n>1 && !(cancellation<1e-3)) throw std::runtime_error("screened moment fixture lacks cancellation");
        std::cout << "Boys ladder: " << n << " arguments, order " << order
                  << ", maximum relative error " << relative
                  << ", derivative relative error " << derivative_error
                  << ", FP64 finite difference relative error " << fd_error
                  << ", accumulated absolute error " << absolute
                  << ", accumulation error/sum of magnitudes " << scaled
                  << ", residual/sum of magnitudes " << cancellation << '\n';
    }
}

}

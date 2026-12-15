#pragma once
#include <mathurgy/gpu/burgers.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numbers>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void qualify_burgers(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    constexpr float guard=-12345.f, speed=1.f;
    constexpr double pi=std::numbers::pi_v<double>, final_time=1./16.;
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    auto fused=device.create_pipeline(gpu::kernel::burgers_step,shaders);
    auto flux=device.create_pipeline(gpu::kernel::burgers_flux,shaders);
    auto update=device.create_pipeline(gpu::kernel::burgers_update,shaders);
    const auto upload=[&](const std::vector<float>& data) {
        auto host=gpu::allocate<float>(device,data.size(),memory::upload);
        auto resident=gpu::allocate<float>(device,data.size(),memory::device);
        host.write(data); device.begin();
        gpu::copy(device,host.view(),resident.view()); device.submit();
        return resident;
    };
    const auto initial=[](double x) {return .25+.5*std::sin(2.*pi*x);};
    const auto exact=[&](double x,double time) {
        double y=x;
        for (unsigned i=0;i<12;++i)
            y-=(y+time*initial(y)-x)/(1.+time*pi*std::cos(2.*pi*y));
        if (std::abs(y+time*initial(y)-x)>1e-13)
            throw std::runtime_error("Burgers characteristic reference failed");
        return initial(y);
    };
    std::array<double,2> previous_error{};
    for (unsigned n:{0u,1u,2u,64u,128u,256u,257u}) {
        const bool smooth=n>=64;
        const unsigned steps=smooth?(n+3)/4:8;
        const float lambda=smooth?float(final_time*n/steps):.25f;
        std::vector<float> seed(start+n+3,guard),blank(seed);
        std::vector<double> initial_values(n),continuum(n);
        double initial_mass=0.,initial_entropy=0.;
        for (unsigned i=0;i<n;++i) {
            const double x=(double(i)+.5)/n;
            const double u=smooth?.25+.5*std::sin(2.*pi*x)*std::sin(pi/n)/(pi/n):
                n==1?.375:i==0?-.5:.75;
            seed[start+i]=float(u); initial_values[i]=seed[start+i];
            initial_mass+=initial_values[i]; initial_entropy+=initial_values[i]*initial_values[i];
            if (smooth) {
                for (unsigned j=0;j<=8;++j) {
                    const double z=x+(double(j)/8.-.5)/n;
                    continuum[i]+=double(j==0 || j==8?1:j%2?4:2)*exact(z,double(lambda)*steps/n)/24.;
                }
            }
        }
        auto read=gpu::allocate<float>(device,seed.size(),memory::readback);
        for (unsigned schedule=0;schedule<2;++schedule) {
            auto a=upload(seed),b=upload(blank);
            auto scratch=schedule==1?upload(blank):gpu::allocate<float>(device,0,memory::device);
            auto reference=initial_values,next=reference;
            std::vector<float> actual(seed.size());
            double max_error=0.,mass_drift=0.,entropy_increase=0.,previous_entropy=initial_entropy;
            const double lo=n?*std::min_element(initial_values.begin(),initial_values.end()):0.;
            const double hi=n?*std::max_element(initial_values.begin(),initial_values.end()):0.;
            for (unsigned step=0;step<steps;) {
                device.begin();
                const unsigned end=std::min(steps,step+8);
                for (;step<end;++step) {
                    auto& src=step%2?b:a;
                    auto& dst=step%2?a:b;
                    if (schedule==0)
                        gpu::burgers_step(device,fused,lambda,speed,src.view(start,n),dst.view(start,n));
                    else gpu::burgers_step_materialized(device,flux,update,lambda,speed,
                        src.view(start,n),scratch.view(start,n),dst.view(start,n));
                    for (unsigned i=0;i<n;++i) {
                        const double u=reference[i],l=reference[i==0?n-1:i-1],r=reference[i+1==n?0:i+1];
                        // Algebraically expanded independent FP64 update.
                        next[i]=u-double(lambda)*(.25*(r*r-l*l)-.5*speed*(r-2.*u+l));
                    }
                    reference.swap(next);
                }
                gpu::copy(device,(step%2?b:a).view(),read.view()); device.submit();
                read.read(actual);
                auto expected=blank;
                double mass=0.,entropy=0.;
                for (unsigned i=0;i<n;++i) {
                    const double u=actual[start+i],error=std::abs(u-reference[i]);
                    if (!(error<=4e-6 && u>=lo-2e-6 && u<=hi+2e-6))
                        throw std::runtime_error("Burgers evolution or maximum principle mismatch");
                    if (n==1 && u!=initial_values[i]) throw std::runtime_error("Burgers constant field changed");
                    max_error=std::max(max_error,error);
                    mass+=u; entropy+=u*u;
                    expected[start+i]=actual[start+i];
                }
                if (actual!=expected) throw std::runtime_error("Burgers storage guard mismatch");
                if (n) {
                    mass_drift=std::max(mass_drift,std::abs(mass-initial_mass)/n);
                    entropy_increase=std::max(entropy_increase,(entropy-previous_entropy)/n);
                    previous_entropy=entropy;
                }
            }
            if (!(mass_drift<=2e-6 && entropy_increase<=2e-6))
                throw std::runtime_error("Burgers conservation or entropy mismatch");
            double continuum_error=0.,reference_error=0.;
            if (smooth) {
                for (unsigned i=0;i<n;++i) {
                    const double d=actual[start+i]-continuum[i],e=reference[i]-continuum[i];
                    continuum_error+=d*d; reference_error+=e*e;
                }
                continuum_error=std::sqrt(continuum_error/n); reference_error=std::sqrt(reference_error/n);
                if (!(std::abs(continuum_error-reference_error)<=4e-6))
                    throw std::runtime_error("Burgers continuum reference mismatch");
                if (n<=256) {
                    if (n>64 && !(previous_error[schedule]/continuum_error>1.8 &&
                                   previous_error[schedule]/continuum_error<2.2))
                        throw std::runtime_error("Burgers grid convergence mismatch");
                    previous_error[schedule]=continuum_error;
                }
            }
            if (schedule==1) {
                device.begin(); gpu::copy(device,scratch.view(),read.view()); device.submit();
                read.read(actual);
                auto expected=blank;
                for (unsigned i=0;i<n;++i) {
                    const double a=next[i],b=next[i+1==n?0:i+1];
                    const double f=.25*(a*a+b*b)-.5*speed*(b-a);
                    if (!(std::abs(double(actual[start+i])-f)<=4e-6))
                        throw std::runtime_error("Burgers interface flux mismatch");
                    expected[start+i]=actual[start+i];
                }
                if (actual!=expected) throw std::runtime_error("Burgers flux guard mismatch");
            }
            std::cout << "Burgers " << (schedule==0?"fused":"materialized") << ": " << n
                      << " cells, " << steps << " steps, maximum discrete error " << max_error
                      << ", mean mass drift " << mass_drift << ", mean entropy increase " << entropy_increase
                      << ", continuum RMS error " << continuum_error
                      << ", FP64 continuum RMS error " << reference_error << '\n';
        }
    }
}

}

#pragma once
#include <mathurgy/gpu/periodic_integrate.hpp>
#include <mathurgy/gpu/periodic_pairs.hpp>
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/sort.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <vector>
#include <iostream>

namespace mathurgy::qualification {

template<class Device>
void qualify_periodic_trajectory(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using vec=std::array<double,3>;
    constexpr unsigned n=16,steps=256,chunk=16;
    constexpr float dt=1.f/128.f,guard=-12345.f;
    const gpu::periodic_pair_parameters params{{4,5,7},{4.f,6.f,8.f},.75f,1.25f};
    const row_major_layout pl{n,3,5},vl{n,3,7},fl{n,10,13};
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    std::vector<float> pseed(start+pl.span_size()+3,guard),vseed(start+vl.span_size()+3,guard),
        fseed(start+fl.span_size()+3,guard),mass(n);
    for (unsigned i=0;i<n;++i) {
        const unsigned g=i/2,side=i%2;
        const float x=.03125f+.5f*(g%2)+(side?.0625f:-.0625f);
        pseed[start+i*pl.row_stride]=x-std::floor(x);
        pseed[start+i*pl.row_stride+1]=.25f+.5f*((g/2)%2);
        pseed[start+i*pl.row_stride+2]=.25f+.5f*(g/4);
        vseed[start+i*vl.row_stride]=.75f+(side?.25f:-.25f);
        vseed[start+i*vl.row_stride+1]=float(int(g%3)-1)*.0625f;
        vseed[start+i*vl.row_stride+2]=g%2?.03125f:-.03125f;
        mass[i]=side?.5f:1.f;
    }
    auto upload=[&](const std::vector<float>& data) {
        auto b=gpu::allocate<float>(device,data.size(),memory::upload); b.write(data); return b;
    };
    auto pi=upload(pseed),vi=upload(vseed),fi=upload(fseed),mi=upload(mass);
    auto p=gpu::allocate<float>(device,pseed.size(),memory::device);
    auto v=gpu::allocate<float>(device,vseed.size(),memory::device);
    auto f=gpu::allocate<float>(device,fseed.size(),memory::device);
    auto m=gpu::allocate<float>(device,n,memory::device);
    auto rp=gpu::allocate<float>(device,pseed.size(),memory::readback);
    auto rv=gpu::allocate<float>(device,vseed.size(),memory::readback);
    auto rf=gpu::allocate<float>(device,fseed.size(),memory::readback);
    auto keys=gpu::allocate<std::uint32_t>(device,n,memory::device);
    auto indices=gpu::allocate<std::uint32_t>(device,n,memory::device);
    auto offsets=gpu::allocate<std::uint32_t>(device,params.grid.cells()+1,memory::device);
    auto bin=device.create_pipeline(gpu::kernel::periodic_bin_keys,shaders);
    auto sort=device.create_pipeline(gpu::kernel::sort_network_uint,shaders);
    auto csr=device.create_pipeline(gpu::kernel::csr_offsets,shaders);
    auto scalar=device.create_pipeline(gpu::kernel::periodic_pairs_full,shaders);
    auto parallel=device.create_pipeline(gpu::kernel::periodic_pairs_parallel,shaders);
    auto drift=device.create_pipeline(gpu::kernel::periodic_kick_drift,shaders);
    auto kick=device.create_pipeline(gpu::kernel::periodic_kick,shaders);
    std::vector<float> ap(pseed.size()),av(vseed.size()),af(fseed.size());
    for (bool wide:{false,true}) {
        std::vector<vec> x(n),u(n),force(n);
        for (unsigned i=0;i<n;++i) for (unsigned c=0;c<3;++c) {
            x[i][c]=pseed[start+i*pl.row_stride+c];
            u[i][c]=vseed[start+i*vl.row_stride+c];
        }
        unsigned pairs=0;
        const auto evaluate=[&] {
            std::fill(force.begin(),force.end(),vec{});
            double energy=0.; pairs=0;
            for (unsigned i=0;i<n;++i) for (unsigned j=i+1;j<n;++j) {
                vec delta{}; double r2=0.;
                for (unsigned c=0;c<3;++c) {
                    const double d=x[i][c]-x[j][c];
                    delta[c]=(d-std::round(d))*params.periods[c];
                    r2+=delta[c]*delta[c];
                }
                const double h=double(params.cutoff)*params.cutoff-r2;
                if (h<=0.) continue;
                ++pairs; energy+=.5*params.stiffness*h*h;
                for (unsigned c=0;c<3;++c) {
                    const double contribution=2.*params.stiffness*h*delta[c];
                    force[i][c]+=contribution; force[j][c]-=contribution;
                }
            }
            return energy;
        };
        const auto kinetic=[&] {
            double energy=0.; for (unsigned i=0;i<n;++i)
                for (double z:u[i]) energy+=.5*z*z/mass[i];
            return energy;
        };
        const double energy0=evaluate()+kinetic();
        vec momentum0{};
        for (unsigned i=0;i<n;++i) for (unsigned c=0;c<3;++c)
            momentum0[c]+=u[i][c]/mass[i];
        unsigned min_pairs=pairs,max_pairs=pairs,crossings=0;
        const auto record_force=[&] {
            gpu::periodic_bin_keys(device,bin,params.grid,p.matrix(pl,start),keys.view(),indices.view());
            gpu::sort_network_uint(device,sort,n,keys.native(),indices.native());
            gpu::csr_offsets(device,csr,params.grid.cells(),n,keys.native(),offsets.native());
            if (wide) gpu::periodic_pairs_full<32>(device,parallel,params,p.matrix(pl,start),
                keys.view(),indices.view(),offsets.view(),f.matrix(fl,start));
            else gpu::periodic_pairs_full(device,scalar,params,p.matrix(pl,start),
                keys.view(),indices.view(),offsets.view(),f.matrix(fl,start));
        };
        device.begin();
        gpu::copy(device,pi.view(),p.view()); gpu::copy(device,vi.view(),v.view());
        gpu::copy(device,fi.view(),f.view()); gpu::copy(device,mi.view(),m.view());
        record_force(); device.submit();
        double max_position=0.,max_velocity=0.,max_force=0.,max_drift=0.,max_reference_drift=0.,max_momentum=0.;
        for (unsigned step=0;step<steps;step+=chunk) {
            device.begin();
            double potential=0.;
            for (unsigned j=0;j<chunk;++j) {
                gpu::periodic_kick_drift(device,drift,p.matrix(pl,start),v.matrix(vl,start),
                    f.matrix(fl,start),m.view(),params.periods,dt);
                record_force();
                gpu::periodic_kick(device,kick,v.matrix(vl,start),f.matrix(fl,start),m.view(),dt);
            }
            gpu::copy(device,p.view(),rp.view()); gpu::copy(device,v.view(),rv.view());
            gpu::copy(device,f.view(),rf.view()); device.submit();
            rp.read(ap); rv.read(av); rf.read(af);
            for (unsigned j=0;j<chunk;++j) {
                for (unsigned i=0;i<n;++i) for (unsigned c=0;c<3;++c) {
                    u[i][c]+=.5*dt*mass[i]*force[i][c];
                    const double next=x[i][c]+dt*u[i][c]/params.periods[c];
                    if (next<0. || next>=1.) ++crossings;
                    x[i][c]=next-std::floor(next);
                }
                potential=evaluate();
                min_pairs=std::min(min_pairs,pairs); max_pairs=std::max(max_pairs,pairs);
                for (unsigned i=0;i<n;++i) for (unsigned c=0;c<3;++c)
                    u[i][c]+=.5*dt*mass[i]*force[i][c];
            }
            const double reference_energy=potential+kinetic();
            max_reference_drift=std::max(max_reference_drift,std::abs(reference_energy-energy0));
            double energy=0.; vec momentum{};
            for (unsigned i=0;i<n;++i) {
                energy+=af[start+i*fl.row_stride+3];
                for (unsigned c=0;c<3;++c) {
                    const double position=ap[start+i*pl.row_stride+c],velocity=av[start+i*vl.row_stride+c];
                    if (!(position>=0. && position<1.)) throw std::runtime_error("trajectory position domain");
                    const double d=position-x[i][c];
                    const double ep=std::abs(d-std::round(d))*params.periods[c];
                    const double ev=std::abs(velocity-u[i][c]);
                    const double ef=std::abs(double(af[start+i*fl.row_stride+c])-force[i][c]);
                    if (!(ep<=2e-4 && ev<=2e-4 && ef<=5e-4))
                        throw std::runtime_error("periodic trajectory reference mismatch");
                    max_position=std::max(max_position,ep); max_velocity=std::max(max_velocity,ev);
                    max_force=std::max(max_force,ef);
                    energy+=.5*velocity*velocity/mass[i]; momentum[c]+=velocity/mass[i];
                }
            }
            const double de=std::abs(energy-energy0);
            double dp=0.; for (unsigned c=0;c<3;++c) dp+=std::pow(momentum[c]-momentum0[c],2);
            dp=std::sqrt(dp);
            if (!(std::abs(energy-reference_energy)<=2e-4 && de<=3e-4 && dp<=2e-4))
                throw std::runtime_error("periodic trajectory conservation mismatch");
            max_drift=std::max(max_drift,de); max_momentum=std::max(max_momentum,dp);
            const auto guards=[&](const auto& actual,row_major_layout layout) {
                for (std::size_t i=0;i<actual.size();++i)
                    if ((i<start || i>=start+layout.span_size() || (i-start)%layout.row_stride>=layout.cols)
                        && actual[i]!=guard) throw std::runtime_error("periodic trajectory guard mismatch");
            };
            guards(ap,pl); guards(av,vl); guards(af,fl);
        }
        if (!crossings || min_pairs==max_pairs) throw std::runtime_error("trajectory fixture lacks topology changes");
        std::cout << "Periodic trajectory " << (wide?"parallel":"scalar") << ": " << steps
                  << " steps, pairs " << min_pairs << ".." << max_pairs << ", crossings " << crossings
                  << ", position error " << max_position << ", velocity error " << max_velocity
                  << ", force error " << max_force << ", maximum energy drift " << max_drift
                  << ", FP64 drift " << max_reference_drift << ", momentum drift " << max_momentum << '\n';
    }
}

}

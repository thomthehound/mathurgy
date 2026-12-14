#pragma once
#include <mathurgy/gpu/field.hpp>
#include <mathurgy/gpu/conjugate_gradient.hpp>
#include <mathurgy/gpu/storage.hpp>
#include "spectral_cases.hpp"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void qualify_field_cg(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using enum field_boundary;
    auto lap=device.create_pipeline(gpu::kernel::negative_laplacian_linear,shaders);
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto kernels=gpu::make_cg_pipelines(device,shaders,fill);
    constexpr std::array<float,3> weights{1.f,.75f,1.5f};
    struct fixture {
        std::array<std::uint32_t,3> shape;
        std::array<field_boundary,3> boundary;
        bool limited, exact, modal;
    };
    constexpr fixture cases[]{
        {{17,9,1},{periodic,periodic,periodic},false,false,false},
        {{9,7,5},{periodic,zero,periodic},false,false,false},
        {{17,9,1},{periodic,periodic,periodic},true,false,false},
        {{9,7,5},{periodic,zero,periodic},false,true,false},
        {{66,34,32},{periodic,periodic,periodic},false,false,true},
        {{128,128,128},{periodic,periodic,periodic},false,false,true}};
    for (const auto& test:cases) {
        const auto [nx,ny,nz]=test.shape;
        const gpu::field_laplacian op(test.shape,weights,test.boundary);
        const auto n=op.rows();
        std::vector<float> expected(n),rhs(n),initial(n),actual(n);
        for (unsigned i=0;i<n;++i) {
            if (test.modal) {
                // Three distinct exact periodic eigenmodes on even extents.
                expected[i]=((i%nx)&1u?-.5f:.5f)+
                            ((i/nx%ny)&1u?-.25f:.25f)+
                            ((i/(nx*ny))&1u?-.125f:.125f);
            } else {
                expected[i]=float(int((i*13)%31)-15)*.0625f;
            }
        }
        if (!test.modal && test.boundary[1]==periodic) {
            // A dyadic zero-mean solution, without a DC component.
            float sum=0;
            for (unsigned i=0;i+1<n;++i) sum+=expected[i];
            expected.back()=-sum;
        }
        if (test.exact) initial=expected;
        const auto apply=[&](const std::vector<float>& v,unsigned i) {
            const std::array<int,3> p{int(i%nx),int(i/nx%ny),int(i/(nx*ny))};
            const auto sample=[&](std::array<int,3> q) -> double {
                for (unsigned d=0;d<3;++d) {
                    const int extent=int(test.shape[d]);
                    if (q[d]<0 || q[d]>=extent) {
                        if (test.boundary[d]==zero) return 0.0;
                        q[d]=(q[d]+extent)%extent;
                    }
                }
                return v[q[0]+nx*(q[1]+ny*q[2])];
            };
            double sum=0;
            for (unsigned d=0;d<3;++d) {
                auto lo=p,hi=p; --lo[d]; ++hi[d];
                sum+=weights[d]*(2*sample(p)-sample(lo)-sample(hi));
            }
            return sum;
        };
        double rhs_sq=0;
        for (unsigned i=0;i<n;++i) {
            rhs[i]=static_cast<float>(apply(expected,i));
            rhs_sq+=double(rhs[i])*rhs[i];
        }
        auto hb=gpu::allocate<float>(device,n,memory::upload);
        auto hx=gpu::allocate<float>(device,n,memory::upload);
        auto db=gpu::allocate<float>(device,n,memory::device);
        auto dx=gpu::allocate<float>(device,n,memory::device);
        auto norm=gpu::allocate<float>(device,1,memory::device);
        auto rx=gpu::allocate<float>(device,n,memory::readback);
        auto rn=gpu::allocate<float>(device,1,memory::readback);
        auto rs=gpu::allocate<iteration_state>(device,1,memory::readback);
        hb.write(rhs); hx.write(initial);
        const float tolerance=static_cast<float>(rhs_sq*1e-12);
        gpu::conjugate_gradient solver(device,kernels,lap,op,tolerance,dx.view());
        device.begin();
        gpu::copy(device,hb.view(),db.view()); gpu::copy(device,hx.view(),dx.view());
        solver.record_init(db.view()); device.submit();
        const unsigned budget=test.limited?1:test.modal?8:128;
        for (unsigned i=0;i<budget;i+=8) {
            device.begin();
            for (unsigned j=i;j<(std::min)(i+8,budget);++j) solver.record_step();
            device.submit();
        }
        const auto observe=[&] {
            device.begin();
            solver.record_residual_sq(db.view(),norm.view());
            gpu::copy(device,dx.view(),rx.view());
            gpu::copy(device,norm.view(),rn.view());
            gpu::copy(device,solver.status_view(),rs.view());
            device.submit();
            std::array<iteration_state,1> state{};
            rs.read(state); rx.read(actual);
            return state[0];
        };
        const auto state=observe();
        std::array<float,1> observed_norm{}; rn.read(observed_norm);
        double residual=0,error=0,mean=0;
        for (unsigned i=0;i<n;++i) {
            const double r=rhs[i]-apply(actual,i);
            residual+=r*r;
            error=(std::max)(error,std::abs(double(actual[i])-expected[i]));
            mean+=actual[i];
        }
        if (!std::isfinite(residual) || !std::isfinite(observed_norm[0]) || observed_norm[0]<0 ||
            std::abs(std::sqrt(residual)-std::sqrt(double(observed_norm[0])))>2e-6*std::sqrt(rhs_sq))
            throw std::runtime_error("matrix-free CG true residual mismatch");
        if (test.limited) {
            if (state.status!=iteration_status::running || state.iterations!=1 || !(error>1e-3))
                throw std::runtime_error("matrix-free CG budget mismatch");
        } else {
            if (state.status!=iteration_status::residual_converged ||
                !(state.residual_squared>=0 && state.residual_squared<=tolerance) ||
                residual>1e-10*rhs_sq || error>2e-4 ||
                (test.boundary[1]==periodic && std::abs(mean/n)>2e-5) ||
                (test.exact ? state.iterations!=0 || actual!=initial : state.iterations==0) ||
                (test.modal && state.iterations!=3))
                throw std::runtime_error("matrix-free CG convergence mismatch");
            const auto saved=actual;
            device.begin(); solver.record_step(); device.submit();
            const auto after=observe();
            if (actual!=saved || after.status!=state.status || after.iterations!=state.iterations ||
                after.residual_squared!=state.residual_squared)
                throw std::runtime_error("matrix-free CG terminal state changed");
        }
        std::cout << "Matrix-free CG: " << n << " cells, iterations " << state.iterations
                  << ", true residual squared " << residual << ", maximum error " << error << '\n';
    }
}

template<class Device>
void qualify_field(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using enum field_boundary;
    auto lap=device.create_pipeline(gpu::kernel::negative_laplacian,shaders);
    constexpr float guard=-12345.f;
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    constexpr std::array<std::size_t,3> shapes[]{{1,1,1},{2,1,1},{65,1,1},{33,7,1},{35,9,5},{7,3,2}};
    constexpr std::array<field_boundary,3> modes[]{{periodic,periodic,periodic},
        {zero,zero,zero},{periodic,zero,periodic}};
    constexpr std::array<float,3> weights{.75f,1.25f,2.f};
    for (auto shape:shapes) {
        const auto [nx,ny,nz]=shape;
        const field_layout a{shape,nx+3,(nx+3)*ny+5},b{shape,nx+7,(nx+7)*ny+9};
        const auto index=[](field_layout l,std::size_t x,std::size_t y,std::size_t z) {
            return x+y*l.row_stride+z*l.plane_stride;
        };
        std::vector<float> source(start+a.span_size()+3,guard),seed(start+b.span_size()+5,guard);
        auto hs=gpu::allocate<float>(device,source.size(),memory::upload);
        auto hg=gpu::allocate<float>(device,seed.size(),memory::upload);
        auto ds=gpu::allocate<float>(device,source.size(),memory::device);
        auto dd=gpu::allocate<float>(device,seed.size(),memory::device);
        auto rs=gpu::allocate<float>(device,source.size(),memory::readback);
        auto rd=gpu::allocate<float>(device,seed.size(),memory::readback);
        const auto in=gpu::field(ds.view(start,a.span_size()),a);
        const auto out=gpu::field(dd.view(start,b.span_size()),b);
        hg.write(seed);
        for (auto boundary:modes) for (unsigned repetition=0;repetition<2;++repetition) {
            for (std::size_t z=0;z<nz;++z)
                for (std::size_t y=0;y<ny;++y)
                    for (std::size_t x=0;x<nx;++x)
                        source[start+index(a,x,y,z)]=repetition?2.f:
                            float(int((13*x+7*y+19*z)%31)-15)*.125f;
            const auto sample=[&](std::array<std::ptrdiff_t,3> q) -> double {
                for (unsigned d=0;d<3;++d) {
                    const auto n=static_cast<std::ptrdiff_t>(shape[d]);
                    if (q[d]<0 || q[d]>=n) {
                        if (boundary[d]==zero) return 0.0;
                        q[d]=(q[d]+n)%n;
                    }
                }
                return source[start+index(a,q[0],q[1],q[2])];
            };
            auto expected=seed;
            for (std::size_t z=0;z<nz;++z)
                for (std::size_t y=0;y<ny;++y)
                    for (std::size_t x=0;x<nx;++x) {
                        const std::array<std::ptrdiff_t,3> q{static_cast<std::ptrdiff_t>(x),
                            static_cast<std::ptrdiff_t>(y),static_cast<std::ptrdiff_t>(z)};
                        double v=0.0;
                        for (unsigned d=0;d<3;++d) {
                            auto lo=q,hi=q; --lo[d]; ++hi[d];
                            v+=weights[d]*(2*sample(q)-sample(lo)-sample(hi));
                        }
                        expected[start+index(b,x,y,z)]=static_cast<float>(v);
                    }
            hs.write(source);
            device.begin();
            gpu::copy(device,hs.view(),ds.view()); gpu::copy(device,hg.view(),dd.view());
            gpu::negative_laplacian(device,lap,in,out,weights,boundary);
            gpu::copy(device,dd.view(),rd.view()); gpu::copy(device,ds.view(),rs.view());
            device.submit();
            auto observed=seed,retained=source;
            rd.read(observed); rs.read(retained);
            // Dyadic operands and weights make this reference exactly representable.
            if (observed!=expected || retained!=source)
                throw std::runtime_error("field Laplacian or storage guard mismatch");
        }
    }
    std::cout << "Field Laplacian: pitched extents, boundaries, singleton axes, reuse and guards passed\n";
    qualify_discrete_poisson(device,shaders);
    qualify_field_cg(device,shaders);
}

}

#pragma once
#include <mathurgy/gpu/field.hpp>
#include <mathurgy/gpu/conjugate_gradient.hpp>
#include <mathurgy/gpu/storage.hpp>
#include "spectral_cases.hpp"
#include "block_sparse_cases.hpp"
#include "spatial_cases.hpp"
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
            // From x=0, the first CG iterate is (b^T b / b^T A b) b.
            double curvature=0;
            for (unsigned i=0;i<n;++i) curvature+=double(rhs[i])*apply(rhs,i);
            const double alpha=rhs_sq/curvature;
            double step_error=0;
            for (unsigned i=0;i<n;++i)
                step_error=(std::max)(step_error,std::abs(double(actual[i])-alpha*rhs[i]));
            if (state.status!=iteration_status::running || state.iterations!=1 ||
                !(error>1e-3) || !(step_error<=2e-6))
                throw std::runtime_error("matrix-free CG budget mismatch");
            std::cout << "Matrix-free CG one-step reference: maximum error " << step_error << '\n';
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
        const auto kind=test.limited?"one-step budget":test.exact?"exact initial solution":
                        test.modal?"three eigenmodes":"general manufactured solution";
        std::cout << "Matrix-free CG (" << kind << "): " << n << " cells, iterations " << state.iterations
                  << ", recursive relative residual " << std::sqrt(double(state.residual_squared)/rhs_sq)
                  << ", true relative residual " << std::sqrt(residual/rhs_sq)
                  << ", maximum solution error " << error << '\n';
    }
}

template<class Device>
void qualify_diffusion(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using enum field_boundary;
    auto step=device.create_pipeline(gpu::kernel::diffuse_step,shaders);
    constexpr std::array<std::size_t,3> shape{35,9,5};
    const auto [nx,ny,nz]=shape;
    const field_layout a{shape,nx+3,(nx+3)*ny+5},b{shape,nx+7,(nx+7)*ny+9};
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    constexpr float guard=-12345.f;
    const auto index=[&](field_layout l,std::size_t x,std::size_t y,std::size_t z) {
        return start+x+y*l.row_stride+z*l.plane_stride;
    };
    std::vector<float> initial(start+a.span_size()+3,guard),seed(start+b.span_size()+5,guard);
    constexpr double pi=std::numbers::pi_v<double>;
    constexpr std::array<double,3> amplitude{.5,.25,.125},total{1.,.75,.5};
    std::array<double,3> decay{};
    for (unsigned d=0;d<3;++d)
        decay[d]=2.*(1.-std::cos(2*pi/shape[d]))*total[d];
    const auto mode=[&](unsigned d,std::size_t q) {
        return amplitude[d]*std::cos(2*pi*q/shape[d]);
    };
    double mass=0.,energy=0.;
    for (std::size_t z=0;z<nz;++z) for (std::size_t y=0;y<ny;++y)
        for (std::size_t x=0;x<nx;++x) {
            const auto v=float(2.+mode(0,x)+mode(1,y)+mode(2,z));
            initial[index(a,x,y,z)]=v;
            mass+=v; energy+=(v-2.)*(v-2.);
        }
    auto ha=gpu::allocate<float>(device,initial.size(),memory::upload);
    auto hb=gpu::allocate<float>(device,seed.size(),memory::upload);
    auto da=gpu::allocate<float>(device,initial.size(),memory::device);
    auto db=gpu::allocate<float>(device,seed.size(),memory::device);
    auto ra=gpu::allocate<float>(device,initial.size(),memory::readback);
    auto rb=gpu::allocate<float>(device,seed.size(),memory::readback);
    const auto u=gpu::field(da.view(start,a.span_size()),a);
    const auto v=gpu::field(db.view(start,b.span_size()),b);
    constexpr std::array<field_boundary,3> boundaries{periodic,periodic,periodic};
    ha.write(initial); hb.write(seed);
    double previous=0.;
    for (unsigned count:{8u,16u,32u}) {
        const std::array<float,3> alpha{float(total[0]/count),float(total[1]/count),float(total[2]/count)};
        device.begin();
        gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hb.view(),db.view());
        for (unsigned i=0;i<count;++i)
            gpu::diffuse_step(device,step,i%2?v:u,i%2?u:v,alpha,boundaries);
        gpu::copy(device,da.view(),ra.view()); gpu::copy(device,db.view(),rb.view());
        device.submit();
        auto observed=initial,other=seed; ra.read(observed); rb.read(other);
        double observed_mass=0.,observed_energy=0.,error=0.,euler_error=0.,temporal_error=0.;
        for (std::size_t z=0;z<nz;++z) for (std::size_t y=0;y<ny;++y)
            for (std::size_t x=0;x<nx;++x) {
                const std::array<std::size_t,3> q{x,y,z};
                double semidiscrete=2.,euler=2.,penultimate=2.;
                for (unsigned d=0;d<3;++d) {
                    const double m=mode(d,q[d]),factor=1.-decay[d]/count;
                    semidiscrete+=m*std::exp(-decay[d]);
                    euler+=m*std::pow(factor,count);
                    penultimate+=m*std::pow(factor,count-1);
                }
                const auto i=index(a,x,y,z),j=index(b,x,y,z);
                const double value=observed[i],prior=other[j];
                if (!(std::abs(value-euler)<=5e-6 && std::abs(prior-penultimate)<=5e-6 &&
                      value>=1.125 && value<=2.875))
                    throw std::runtime_error("diffusion modal solution or range mismatch");
                observed_mass+=value; observed_energy+=(value-2.)*(value-2.);
                error+=(value-semidiscrete)*(value-semidiscrete);
                euler_error+=(value-euler)*(value-euler);
                temporal_error+=(euler-semidiscrete)*(euler-semidiscrete);
                observed[i]=guard; other[j]=guard;
            }
        auto guards=initial;
        for (std::size_t z=0;z<nz;++z) for (std::size_t y=0;y<ny;++y)
            for (std::size_t x=0;x<nx;++x) guards[index(a,x,y,z)]=guard;
        const double rms=std::sqrt(error/(nx*ny*nz));
        if (observed!=guards || other!=seed || std::abs(observed_mass-mass)>2e-6*mass ||
            !(observed_energy<energy) || (previous && !(previous/rms>1.8 && previous/rms<2.3)))
            throw std::runtime_error("diffusion conservation, guards or temporal convergence mismatch");
        std::cout << "Periodic diffusion: " << count << " steps, relative mass drift " << (observed_mass-mass)/mass
                  << ", Euler-reference RMS error " << std::sqrt(euler_error/(nx*ny*nz))
                  << ", temporal truncation RMS " << std::sqrt(temporal_error/(nx*ny*nz))
                  << ", semidiscrete RMS error " << rms << '\n';
        previous=rms;
    }
    bool rejected=false;
    try { gpu::diffuse_step(device,step,u,v,{.25f,.25f,.125f},boundaries); }
    catch (const std::invalid_argument&) { rejected=true; }
    if (!rejected) throw std::runtime_error("unstable diffusion step accepted");
}

template<class Device>
void qualify_field_basis(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    auto pipeline=device.create_pipeline(gpu::kernel::field_basis,shaders);
    constexpr float guard=-12345.f;
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    constexpr std::array<std::size_t,3> source_shapes[]{{7,5,3},{1,9,2}};
    constexpr std::array<std::size_t,3> output_shapes[]{{35,4,6},{3,1,5}};
    for (unsigned test=0;test<2;++test) {
        const auto source_shape=source_shapes[test],target=output_shapes[test];
        std::array<row_major_layout,3> matrices;
        std::array<std::vector<float>,3> coefficients;
        using Storage=decltype(gpu::allocate<float>(device,0,memory::device));
        std::vector<Storage> bases;
        bases.reserve(3);
        for (unsigned d=0;d<3;++d) {
            const row_major_layout m{target[d],source_shape[d],source_shape[d]+3+d};
            matrices[d]=m;
            auto& values=coefficients[d];
            values.assign(start+m.span_size()+3,guard);
            for (std::size_t j=0;j<m.rows;++j)
                for (std::size_t i=0;i<m.cols;++i)
                    values[start+j*m.row_stride+i]=float(int((7*j+3*i+d)%11)-5)*.125f;
            auto upload=gpu::allocate<float>(device,values.size(),memory::upload);
            bases.push_back(gpu::allocate<float>(device,values.size(),memory::device));
            upload.write(values);
            device.begin(); gpu::copy(device,upload.view(),bases.back().view()); device.submit();
        }
        const auto value=[](std::size_t x,std::size_t y,std::size_t z) {
            return float(int((13*x+7*y+19*z)%31)-15)*.125f;
        };
        // Reverse the physical pass order without changing the mathematics.
        for (const auto order:{std::array{0u,1u,2u},std::array{2u,1u,0u}}) {
            std::array<field_layout,4> layouts;
            std::vector<Storage> fields,uploads,readbacks;
            std::array<std::vector<float>,4> seeds;
            fields.reserve(4); uploads.reserve(4); readbacks.reserve(4);
            auto shape=source_shape;
            const auto index=[&](field_layout l,std::size_t x,std::size_t y,std::size_t z) {
                return start+x+y*l.row_stride+z*l.plane_stride;
            };
            for (unsigned pass=0;pass<4;++pass) {
                if (pass) shape[order[pass-1]]=target[order[pass-1]];
                const auto row=shape[0]+3+pass;
                const field_layout l{shape,row,row*shape[1]+5+pass};
                layouts[pass]=l;
                auto& seed=seeds[pass];
                seed.assign(start+l.span_size()+3,guard);
                if (!pass)
                    for (std::size_t z=0;z<shape[2];++z)
                        for (std::size_t y=0;y<shape[1];++y)
                            for (std::size_t x=0;x<shape[0];++x)
                                seed[index(l,x,y,z)]=value(x,y,z);
                fields.push_back(gpu::allocate<float>(device,seed.size(),memory::device));
                uploads.push_back(gpu::allocate<float>(device,seed.size(),memory::upload));
                readbacks.push_back(gpu::allocate<float>(device,seed.size(),memory::readback));
                uploads.back().write(seed);
            }
            const auto view=[&](unsigned i) {
                return gpu::field(fields[i].view(start,layouts[i].span_size()),layouts[i]);
            };
            device.begin();
            for (unsigned i=0;i<4;++i) gpu::copy(device,uploads[i].view(),fields[i].view());
            for (unsigned i=0;i<3;++i) {
                const auto d=order[i];
                gpu::apply_field_basis(device,pipeline,view(i),bases[d].matrix(matrices[d],start),view(i+1),d);
            }
            for (unsigned i=0;i<4;++i) gpu::copy(device,fields[i].view(),readbacks[i].view());
            device.submit();
            std::array<bool,3> transformed{};
            for (unsigned pass=0;pass<4;++pass) {
                if (pass) transformed[order[pass-1]]=true;
                auto expected=seeds[pass],actual=expected;
                const auto l=layouts[pass];
                for (std::size_t z=0;z<l.extent[2];++z)
                    for (std::size_t y=0;y<l.extent[1];++y)
                        for (std::size_t x=0;x<l.extent[0];++x) {
                            const std::array q{x,y,z};
                            double sum=0.;
                            // Direct tensor-product reference; no sequential
                            // axis contraction or dependence on pass order.
                            for (std::size_t k=0;k<source_shape[2];++k)
                                for (std::size_t j=0;j<source_shape[1];++j)
                                    for (std::size_t i=0;i<source_shape[0];++i) {
                                        const std::array p{i,j,k};
                                        double v=value(i,j,k);
                                        for (unsigned d=0;d<3;++d)
                                            v*=transformed[d]?coefficients[d][start+q[d]*matrices[d].row_stride+p[d]]:
                                                double(q[d]==p[d]);
                                        sum+=v;
                                    }
                            expected[index(l,x,y,z)]=float(sum);
                        }
                readbacks[pass].read(actual);
                if (actual!=expected) throw std::runtime_error("separable field basis or guard mismatch");
            }
        }
    }
    std::cout << "Separable field basis: rectangular axes, singleton extents, reversed pass order and guards passed\n";
}

template<class Device>
void qualify_field(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using enum field_boundary;
    auto lap=device.create_pipeline(gpu::kernel::negative_laplacian,shaders);
    auto step=device.create_pipeline(gpu::kernel::diffuse_step,shaders);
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
            // Exactly representable one-step composition, including exterior flux.
            for (std::size_t z=0;z<nz;++z)
                for (std::size_t y=0;y<ny;++y)
                    for (std::size_t x=0;x<nx;++x) {
                        const auto i=start+index(a,x,y,z),j=start+index(b,x,y,z);
                        expected[j]=source[i]-expected[j]*.0625f;
                    }
            device.begin();
            gpu::diffuse_step(device,step,in,out,
                {weights[0]*.0625f,weights[1]*.0625f,weights[2]*.0625f},boundary);
            gpu::copy(device,dd.view(),rd.view()); device.submit();
            rd.read(observed);
            if (observed!=expected) throw std::runtime_error("field diffusion step or guard mismatch");
        }
    }
    std::cout << "Field Laplacian: pitched extents, boundaries, singleton axes, reuse and guards passed\n";
    qualify_diffusion(device,shaders);
    qualify_field_basis(device,shaders);
    qualify_block_sparse(device,shaders);
    qualify_spatial(device,shaders);
    qualify_discrete_poisson(device,shaders);
    qualify_field_cg(device,shaders);
}

}

#pragma once
#include <mathurgy/gpu/nonlinear.hpp>
#include <mathurgy/gpu/direct_solve.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>
#include <utility>

namespace mathurgy::qualification {

template<class Device>
void qualify_decay_fit(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using triple=std::array<double,3>;
    constexpr float guard=-12345.f;
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    auto gemv=device.create_pipeline(gpu::kernel::gemv_fp32,shaders);
    auto evaluate=device.create_pipeline(gpu::kernel::decay_jacobian,shaders);
    auto jvp=device.create_pipeline(gpu::kernel::decay_jvp,shaders);
    auto update=device.create_pipeline(gpu::kernel::apply_solved_step,shaders);
    auto factor=gpu::make_cholesky_pipelines(device,shaders,fill);
    auto solve=gpu::make_triangular_pipelines(device,shaders,fill);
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
    const auto verify=[&](const auto& actual,auto expected_guard,row_major_layout l,const auto& ref,double bound) {
        double maximum=0.;
        for (std::size_t i=0;i<l.rows;++i) for (std::size_t j=0;j<l.cols;++j) {
            const auto index=start+i*l.row_stride+j;
            const double error=std::abs(double(actual[index])-ref[i*l.cols+j]);
            if (!(error<=bound)) throw std::runtime_error("decay fit reference mismatch");
            maximum=std::max(maximum,error); expected_guard[index]=actual[index];
        }
        if (actual!=expected_guard) throw std::runtime_error("decay fit storage guard mismatch");
        return maximum;
    };
    for (auto [n,singular]:{std::pair{0u,false},std::pair{65u,false},
                            std::pair{257u,false},std::pair{65u,true}}) {
        const row_major_layout jl{n,3,7},nl{3,3,5},vl{n,1},pl{1,3},sl{3,1};
        const auto seed=[&](row_major_layout l) {
            return std::vector<float>(start+l.span_size()+3,guard);
        };
        auto times=seed(vl),observations=seed(vl),pseed=seed(pl),dseed=seed(pl);
        const auto rseed=seed(vl),jseed=seed(jl);
        triple reference{1.5,.5,.125};
        const triple direction{.25,-.5,.125};
        for (unsigned c=0;c<3;++c) {
            pseed[start+c]=static_cast<float>(reference[c]);
            dseed[start+c]=static_cast<float>(direction[c]);
        }
        for (unsigned i=0;i<n;++i) {
            const float t=singular?0.f:4.f*float(i)/float(n-1);
            times[start+i]=t;
            observations[start+i]=static_cast<float>(2.*std::exp(-.75*double(t))+.25);
        }
        auto dt=upload(times),dy=upload(observations),dp=upload(pseed),dd=upload(dseed),
            residual=upload(rseed),jacobian=upload(jseed),action=upload(rseed),materialized=upload(rseed);
        auto normal=upload(seed(nl)),step=upload(seed(sl));
        auto status=gpu::allocate<std::uint32_t>(device,1,memory::device);
        auto status_read=gpu::allocate<std::uint32_t>(device,1,memory::readback);
        const auto record_evaluate=[&] {
            gpu::decay_jacobian(device,evaluate,dt.view(start,n),dy.view(start,n),dp.view(start,3),
                residual.view(start,n),jacobian.matrix(jl,start));
        };
        const auto model=[](const triple& p,double t) {return p[0]*std::exp(-p[1]*t)+p[2];};
        const auto derivative=[](const triple& p,double t) {
            const double e=std::exp(-p[1]*t);
            return triple{e,-p[0]*t*e,1.};
        };
        std::vector<double> rr(n),rj(std::size_t(n)*3),ra(n);
        double finite_difference_error=0.,initial_norm=0.;
        triple plus=reference,minus=reference;
        constexpr double delta=1e-4;
        for (unsigned c=0;c<3;++c) {
            plus[c]+=delta*direction[c]; minus[c]-=delta*direction[c];
        }
        for (unsigned i=0;i<n;++i) {
            const double t=times[start+i];
            rr[i]=model(reference,t)-observations[start+i];
            initial_norm+=rr[i]*rr[i];
            const auto j=derivative(reference,t);
            for (unsigned c=0;c<3;++c) {
                rj[3*i+c]=j[c]; ra[i]+=j[c]*direction[c];
            }
            finite_difference_error=std::max(finite_difference_error,
                std::abs(ra[i]-(model(plus,t)-model(minus,t))/(2.*delta)));
        }
        if (!(finite_difference_error<=2e-7))
            throw std::runtime_error("decay derivative finite difference mismatch");
        device.begin();
        record_evaluate();
        gpu::decay_jvp(device,jvp,dt.view(start,n),dp.view(start,3),dd.view(start,3),action.view(start,n));
        gpu::gemv(device,gemv,fill,jacobian.matrix(jl,start),dd.view(start,3),materialized.view(start,n));
        device.submit();
        const double re=verify(read(residual),rseed,vl,rr,2e-6);
        const double je=verify(read(jacobian),jseed,jl,rj,2e-6);
        const double ae=verify(read(action),rseed,vl,ra,2e-6);
        const double me=verify(read(materialized),rseed,vl,ra,2e-6);
        std::cout << "Decay derivative: " << n << " samples, singular " << singular
                  << ", residual error " << re << ", Jacobian error " << je
                  << ", direct action error " << ae << ", materialized action error " << me
                  << ", FP64 finite difference error " << finite_difference_error << '\n';
        if (!n) continue;
        // Independent FP64 normal equations and pivoted elimination.
        const auto reference_step=[&] {
            std::array<std::array<double,4>,3> a{};
            for (unsigned i=0;i<n;++i) {
                const double t=times[start+i],res=model(reference,t)-observations[start+i];
                const auto j=derivative(reference,t);
                for (unsigned c=0;c<3;++c) {
                    for (unsigned d=0;d<3;++d) a[c][d]+=j[c]*j[d];
                    a[c][3]+=j[c]*res;
                }
            }
            for (unsigned c=0;c<3;++c) {
                unsigned pivot=c;
                for (unsigned i=c+1;i<3;++i)
                    if (std::abs(a[i][c])>std::abs(a[pivot][c])) pivot=i;
                std::swap(a[pivot],a[c]);
                const double diagonal=a[c][c];
                if (diagonal==0.) throw std::runtime_error("singular FP64 fit fixture");
                for (unsigned j=c;j<4;++j) a[c][j]/=diagonal;
                for (unsigned i=0;i<3;++i) if (i!=c) {
                    const double scale=a[i][c];
                    for (unsigned j=c;j<4;++j) a[i][j]-=scale*a[c][j];
                }
            }
            for (unsigned c=0;c<3;++c) reference[c]-=a[c][3];
        };
        double parameter_error=0.;
        const unsigned iterations=singular?1:4;
        for (unsigned iteration=0;iteration<iterations;++iteration) {
            device.begin();
            record_evaluate();
            gpu::gemm(device,gemm,jacobian.matrix(jl,start),jacobian.matrix(jl,start),
                normal.matrix(nl,start),gpu::matrix_op::transpose);
            gpu::gemv(device,gemv,fill,jacobian.matrix(jl,start),residual.view(start,n),
                step.view(start,3),gpu::matrix_op::transpose);
            gpu::cholesky_factor(device,factor,normal.matrix(nl,start),status.view());
            gpu::cholesky_solve(device,solve,normal.matrix(nl,start),step.matrix(sl,start),status.view());
            gpu::apply_solved_step(device,update,-1.f,step.view(start,3),status.view(),dp.view(start,3));
            gpu::copy(device,status.view(),status_read.view()); device.submit();
            std::array<std::uint32_t,1> result{}; status_read.read(result);
            if (singular) {
                if (result[0]!=1u || read(dp)!=pseed)
                    throw std::runtime_error("failed decay fit published a step");
            } else {
                if (result[0]!=gpu::no_invalid_pivot) throw std::runtime_error("decay fit factorization failed");
                reference_step();
                parameter_error=std::max(parameter_error,verify(read(dp),pseed,pl,reference,1e-4));
            }
        }
        if (singular) {
            std::cout << "Decay fit: singular pivot rejected, parameters unchanged\n";
            continue;
        }
        device.begin(); record_evaluate(); device.submit();
        const auto final_residual=read(residual);
        double final_norm=0.;
        for (unsigned i=0;i<n;++i) {
            rr[i]=model(reference,times[start+i])-observations[start+i];
            const double z=final_residual[start+i]; final_norm+=z*z;
        }
        verify(final_residual,rseed,vl,rr,3e-5);
        final_norm=std::sqrt(final_norm);
        if (!(final_norm<=3e-5))
            throw std::runtime_error("decay fit did not converge");
        std::cout << "Decay fit: " << n << " samples, " << iterations
                  << " steps, maximum parameter error " << parameter_error
                  << ", residual norm " << std::sqrt(initial_norm) << " -> " << final_norm << '\n';
    }
}

}

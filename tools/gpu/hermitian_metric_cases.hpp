#pragma once
#include <mathurgy/gpu/hermitian_metric.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <iostream>
#include <vector>
#include <type_traits>

namespace mathurgy::qualification {

template<class Device>
void qualify_generalized_eigen(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using W=std::complex<double>;
    auto chol=device.create_pipeline(gpu::kernel::hermitian_cholesky,shaders);
    auto reduce=device.create_pipeline(gpu::kernel::hermitian_congruence,shaders);
    auto eigen=device.create_pipeline(gpu::kernel::hermitian_eigen_metric,shaders);
    auto back=device.create_pipeline(gpu::kernel::hermitian_backtransform,shaders);
    constexpr unsigned batches=4;
    constexpr complex32 guard{-12345.f,98765.f};
    constexpr float real_guard=-12345.f;
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(complex32));
    const auto ds=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    const auto narrow=[](W x) { return complex32{static_cast<float>(x.real()),static_cast<float>(x.imag())}; };
    const auto wide=[](complex32 x) { return W(x.real,x.imag); };
    for (unsigned n:{1u,2u,7u,16u,32u}) {
        const row_major_layout al{n*batches,n,n+1},sl{n*batches,n,n+3},fl{n*batches,n,n+5},
                               cl{n*batches,n,n+7},vl{n*batches,n,n+9},dl{batches,n,n+2};
        const auto at=[&](row_major_layout l,unsigned b,unsigned r,unsigned c) {
            return start+(std::size_t(b)*n+r)*l.row_stride+c;
        };
        const auto storage=[&](row_major_layout l) { return std::vector<complex32>(start+l.span_size()+3,guard); };
        auto a=storage(al),s=storage(sl),factor=storage(fl),reduced=storage(cl),vectors=storage(vl);
        std::vector<float> values(ds+dl.span_size()+3,real_guard);
        std::vector<double> spectrum(batches*n);
        for (unsigned b=0;b<batches;++b) {
            std::vector<W> l(n*n),q(n*n),c(n*n),product(n*n);
            for (unsigned i=0;i<n;++i) {
                l[i*n+i]=b==2?1.+double(i)/n:1.25+double(i%5)/8.;
                q[i*n+i]=1.;
                spectrum[b*n+i]=double(i)-double(n)/2.;
                for (unsigned j=0;j<i;++j)
                    l[i*n+j]=W(double(int((i*7+j*3)%9)-4),double(int((i*3+j*13)%7)-3))/32.;
            }
            if (b==2 && n>2) spectrum[b*n+1]=spectrum[b*n]+1e-7;
            if (b!=0)
                for (unsigned i=0;i<n;++i) for (unsigned j=i+1;j<n;++j) {
                    const double angle=double(int((i*7+j*13)%19)-9)*.07;
                    const W rot=std::sin(angle)*std::polar(1.,.31*double(i+j+1));
                    const double cosine=std::cos(angle);
                    for (unsigned r=0;r<n;++r) {
                        const W x=q[r*n+i],y=q[r*n+j];
                        q[r*n+i]=cosine*x-std::conj(rot)*y;
                        q[r*n+j]=rot*x+cosine*y;
                    }
                }
            for (unsigned r=0;r<n;++r) for (unsigned j=0;j<n;++j)
                for (unsigned k=0;k<n;++k)
                    c[r*n+j]+=q[r*n+k]*spectrum[b*n+k]*std::conj(q[j*n+k]);
            for (unsigned r=0;r<n;++r) for (unsigned j=0;j<n;++j)
                for (unsigned k=0;k<=r;++k) product[r*n+j]+=l[r*n+k]*c[k*n+j];
            for (unsigned r=0;r<n;++r) for (unsigned j=0;j<=r;++j) {
                W av=0.,sv=0.;
                for (unsigned k=0;k<=j;++k) {
                    av+=product[r*n+k]*std::conj(l[j*n+k]);
                    sv+=l[r*n+k]*std::conj(l[j*n+k]);
                }
                a[at(al,b,r,j)]=narrow(av);
                s[at(sl,b,r,j)]=narrow(sv);
                if (r==j) {
                    a[at(al,b,r,j)].imag=guard.imag;
                    s[at(sl,b,r,j)].imag=guard.imag;
                }
            }
            if (b==3) s[at(sl,b,n-1,n-1)].real=-1.f;
        }
        const auto upload=[&](const auto& data) {
            using T=typename std::decay_t<decltype(data)>::value_type;
            auto h=gpu::allocate<T>(device,data.size(),memory::upload); h.write(data); return h;
        };
        auto ha=upload(a),hs=upload(s),hf=upload(factor),hc=upload(reduced),hv=upload(vectors);
        auto hd=upload(values);
        auto da=gpu::allocate<complex32>(device,a.size(),memory::device);
        auto sm=gpu::allocate<complex32>(device,s.size(),memory::device);
        auto df=gpu::allocate<complex32>(device,factor.size(),memory::device);
        auto dc=gpu::allocate<complex32>(device,reduced.size(),memory::device);
        auto dv=gpu::allocate<complex32>(device,vectors.size(),memory::device);
        auto dd=gpu::allocate<float>(device,values.size(),memory::device);
        auto ra=gpu::allocate<complex32>(device,a.size(),memory::readback);
        auto rr=gpu::allocate<complex32>(device,s.size(),memory::readback);
        auto rf=gpu::allocate<complex32>(device,factor.size(),memory::readback);
        auto rc=gpu::allocate<complex32>(device,reduced.size(),memory::readback);
        auto rv=gpu::allocate<complex32>(device,vectors.size(),memory::readback);
        auto rd=gpu::allocate<float>(device,values.size(),memory::readback);
        auto ms=gpu::allocate<std::uint32_t>(device,batches,memory::device);
        auto mr=gpu::allocate<std::uint32_t>(device,batches,memory::readback);
        auto es=gpu::allocate<gpu::eigen_status>(device,batches,memory::device);
        auto er=gpu::allocate<gpu::eigen_status>(device,batches,memory::readback);
        device.begin();
        gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hs.view(),sm.view());
        gpu::copy(device,hf.view(),df.view()); gpu::copy(device,hc.view(),dc.view());
        gpu::copy(device,hv.view(),dv.view()); gpu::copy(device,hd.view(),dd.view());
        gpu::generalized_hermitian_eigen(device,chol,reduce,eigen,back,da.matrix(al,start),
            sm.matrix(sl,start),df.matrix(fl,start),dc.matrix(cl,start),dd.matrix(dl,ds),
            dv.matrix(vl,start),ms.view(),es.view(),2e-6f,32);
        gpu::copy(device,da.view(),ra.view()); gpu::copy(device,sm.view(),rr.view());
        gpu::copy(device,df.view(),rf.view()); gpu::copy(device,dc.view(),rc.view());
        gpu::copy(device,dv.view(),rv.view()); gpu::copy(device,dd.view(),rd.view());
        gpu::copy(device,ms.view(),mr.view()); gpu::copy(device,es.view(),er.view());
        device.submit();
        auto aa=a,ss=s; ra.read(aa); rr.read(ss);
        if (aa!=a || ss!=s) throw std::runtime_error("generalized eigen input changed");
        rf.read(factor); rc.read(reduced); rv.read(vectors); rd.read(values);
        std::vector<std::uint32_t> metric_status(batches);
        std::vector<gpu::eigen_status> status(batches);
        mr.read(metric_status); er.read(status);
        const auto check=[&](const auto& data,row_major_layout l,std::size_t offset,auto sentinel,bool lower) {
            for (std::size_t i=0;i<data.size();++i) {
                const bool logical=i>=offset && i-offset<l.span_size() && (i-offset)%l.row_stride<l.cols;
                if ((!logical || (lower && (i-offset)%l.row_stride>(i-offset)/l.row_stride%n)) &&
                    data[i]!=sentinel) throw std::runtime_error("generalized eigen guard changed");
            }
        };
        check(factor,fl,start,guard,true); check(reduced,cl,start,guard,true);
        check(vectors,vl,start,guard,false); check(values,dl,ds,real_guard,false);
        for (unsigned b=0;b<batches;++b) {
            if (b==3) {
                if (metric_status[b]!=n-1 || status[b].converged || status[b].sweeps ||
                    !std::isinf(status[b].relative_offdiag))
                    throw std::runtime_error("indefinite metric status mismatch");
                for (unsigned r=0;r<n;++r) {
                    if (values[ds+b*dl.row_stride+r]!=real_guard)
                        throw std::runtime_error("rejected eigenvalue changed");
                    for (unsigned j=0;j<n;++j)
                        if (vectors[at(vl,b,r,j)]!=guard || factor[at(fl,b,r,j)]!=guard ||
                            reduced[at(cl,b,r,j)]!=guard)
                            throw std::runtime_error("rejected metric output changed");
                }
                continue;
            }
            if (metric_status[b]!=gpu::no_invalid_pivot || !status[b].converged ||
                !(status[b].relative_offdiag<=2e-6f))
                throw std::runtime_error("generalized eigen convergence failed");
            const auto h=[&](const auto& data,row_major_layout l,unsigned r,unsigned j) {
                auto z=wide(data[at(l,b,std::max(r,j),std::min(r,j))]);
                return r==j?W(z.real(),0.):r<j?std::conj(z):z;
            };
            const auto x=[&](unsigned r,unsigned j) { return wide(vectors[at(vl,b,r,j)]); };
            std::vector<W> sx(n*n);
            double anorm=0.,snorm=0.,xnorm=0.,residual=0.,orth=0.,factor_error=0.,spectrum_error=0.,max_eig=0.;
            for (unsigned r=0;r<n;++r) for (unsigned j=0;j<n;++j) {
                anorm+=std::norm(h(a,al,r,j)); snorm+=std::norm(h(s,sl,r,j)); xnorm+=std::norm(x(r,j));
                for (unsigned k=0;k<n;++k) sx[r*n+j]+=h(s,sl,r,k)*x(k,j);
                if (r>=j) {
                    W z=0.;
                    for (unsigned k=0;k<=j;++k)
                        z+=wide(factor[at(fl,b,r,k)])*std::conj(wide(factor[at(fl,b,j,k)]));
                    factor_error+=(r==j?1.:2.)*std::norm(z-h(s,sl,r,j));
                }
            }
            for (unsigned j=0;j<n;++j) {
                const double value=values[ds+b*dl.row_stride+j];
                if (!std::isfinite(value) || (j && value<values[ds+b*dl.row_stride+j-1]))
                    throw std::runtime_error("generalized eigenvalue ordering");
                max_eig=std::max(max_eig,std::abs(value));
                spectrum_error=std::max(spectrum_error,std::abs(value-spectrum[b*n+j]));
                for (unsigned r=0;r<n;++r) {
                    W ax=0.,o=0.;
                    for (unsigned k=0;k<n;++k) {
                        ax+=h(a,al,r,k)*x(k,j);
                        o+=std::conj(x(k,r))*sx[k*n+j];
                    }
                    residual+=std::norm(ax-value*sx[r*n+j]);
                    orth+=std::norm(o-(r==j?1.:0.));
                }
            }
            const double scale=(std::sqrt(anorm)+max_eig*std::sqrt(snorm))*std::sqrt(xnorm);
            const double backward=std::sqrt(residual)/scale,orth_error=std::sqrt(orth/n),
                         chol_error=std::sqrt(factor_error/snorm);
            if (!(backward<=5e-6 && orth_error<=2e-5 && chol_error<=3e-6 &&
                  spectrum_error<=2e-5*std::max(1.,double(n))))
                throw std::runtime_error("generalized eigen residual, metric orthogonality or spectrum mismatch");
            std::cout << "Generalized Hermitian eigen: " << n << ", batch " << b
                      << ", sweeps " << status[b].sweeps << ", scaled residual " << backward
                      << ", metric orthogonality RMS " << orth_error << ", relative Cholesky error "
                      << chol_error << ", maximum eigenvalue error " << spectrum_error << '\n';
        }
    }
}

}

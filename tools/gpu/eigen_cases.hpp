#pragma once
#include <mathurgy/gpu/eigen.hpp>
#include "hermitian_metric_cases.hpp"
#include "lattice_cases.hpp"
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <type_traits>
#include <filesystem>
#include <iostream>
#include <vector>

namespace mathurgy::qualification {

template<bool Complex,class Device>
void qualify_eigen(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using T=std::conditional_t<Complex,complex32,float>;
    using W=std::conditional_t<Complex,std::complex<double>,double>;
    auto pipeline=device.create_pipeline(Complex?gpu::kernel::hermitian_eigen:gpu::kernel::symmetric_eigen,shaders);
    constexpr float guard=-12345.f,tolerance=2e-6f;
    constexpr T element_guard=[] {
        if constexpr (Complex) return complex32{-12345.f,98765.f};
        else return -12345.f;
    }();
    const auto alignment=device.storage_alignment();
    const auto start=std::max<std::size_t>(1,alignment/sizeof(T));
    const auto value_start=std::max<std::size_t>(1,alignment/sizeof(float));
    const auto wide=[](T x)->W {
        if constexpr (Complex) return {x.real,x.imag};
        else return double(x);
    };
    const auto narrow=[](W x)->T {
        if constexpr (Complex) return {static_cast<float>(x.real()),static_cast<float>(x.imag())};
        else return static_cast<float>(x);
    };
    const auto conj=[](W x)->W {
        if constexpr (Complex) return std::conj(x);
        else return x;
    };
    const auto squared=[](W x) {
        if constexpr (Complex) return std::norm(x);
        else return x*x;
    };
    constexpr unsigned batches=4;
    for (unsigned n:{1u,2u,7u,16u,32u}) {
        const row_major_layout a{n*batches,n,n+3},d{batches,n,n+5},v{n*batches,n,n+7};
        const auto at=[&](row_major_layout l,unsigned b,unsigned r,unsigned c) {
            return start+(std::size_t(b)*n+r)*l.row_stride+c;
        };
        std::vector<T> input(start+a.span_size()+3,element_guard),vectors(start+v.span_size()+3,element_guard);
        std::vector<float> values(value_start+d.span_size()+3,guard);
        std::vector<double> lambda(batches*n);
        std::vector<W> basis(std::size_t(batches)*n*n);
        for (unsigned b=0;b<batches;++b) {
            auto* q=basis.data()+std::size_t(b)*n*n;
            auto* eig=lambda.data()+b*n;
            const double scale=b==1?1e12:b==2?1e-12:1.;
            for (unsigned i=0;i<n;++i) {
                q[i*n+i]=1.;
                eig[i]=b==3?0.:(double(i)-double(n)/2.)*scale;
            }
            if (b==2 && n>=3) eig[1]=eig[0]+scale*1e-7;
            if (b==1 || b==2)
                for (unsigned pass=0;pass<3;++pass)
                    for (unsigned i=0;i<n;++i) for (unsigned j=i+1;j<n;++j) {
                        const double angle=double((i*7+j*13+pass*11)%31-15.0)*.037;
                        const double c=std::cos(angle);
                        W s=std::sin(angle);
                        if constexpr (Complex) {
                            const double phase=n==2?1.5707963267948966:
                                double((i*11+j*5+pass*17)%37)*.17;
                            s*=W(std::cos(phase),std::sin(phase));
                        }
                        for (unsigned r=0;r<n;++r) {
                            const W x=q[r*n+i],y=q[r*n+j];
                            q[r*n+i]=c*x-conj(s)*y; q[r*n+j]=s*x+c*y;
                        }
                    }
            // Diagonal input is deliberately reversed relative to sorted output.
            if (b==0)
                for (unsigned r=0;r<n;++r) {
                    q[r*n+r]=0.;
                    q[r*n+(n-1-r)]=1.;
                }
            for (unsigned r=0;r<n;++r) for (unsigned c=0;c<=r;++c) {
                W sum=0.;
                for (unsigned k=0;k<n;++k) sum+=q[r*n+k]*eig[k]*conj(q[c*n+k]);
                auto x=narrow(sum);
                if constexpr (Complex) if (r==c) x.imag=element_guard.imag;
                input[at(a,b,r,c)]=x;
            }
        }
        const auto upload=[&](const auto& data) {
            using U=typename std::decay_t<decltype(data)>::value_type;
            auto h=gpu::allocate<U>(device,data.size(),memory::upload);
            h.write(data); return h;
        };
        auto ha=upload(input),hv=upload(vectors);
        auto hd=upload(values);
        auto da=gpu::allocate<T>(device,input.size(),memory::device);
        auto dd=gpu::allocate<float>(device,values.size(),memory::device);
        auto dv=gpu::allocate<T>(device,vectors.size(),memory::device);
        auto ra=gpu::allocate<T>(device,input.size(),memory::readback);
        auto rd=gpu::allocate<float>(device,values.size(),memory::readback);
        auto rv=gpu::allocate<T>(device,vectors.size(),memory::readback);
        auto ds=gpu::allocate<gpu::eigen_status>(device,batches,memory::device);
        auto rs=gpu::allocate<gpu::eigen_status>(device,batches,memory::readback);
        for (unsigned budget:{0u,32u}) {
            device.begin();
            gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hd.view(),dd.view());
            gpu::copy(device,hv.view(),dv.view());
            if constexpr (Complex)
                gpu::hermitian_eigen(device,pipeline,da.matrix(a,start),dd.matrix(d,value_start),
                    dv.matrix(v,start),ds.view(),tolerance,budget);
            else
                gpu::symmetric_eigen(device,pipeline,da.matrix(a,start),dd.matrix(d,value_start),
                    dv.matrix(v,start),ds.view(),tolerance,budget);
            gpu::copy(device,da.view(),ra.view()); gpu::copy(device,dd.view(),rd.view());
            gpu::copy(device,dv.view(),rv.view()); gpu::copy(device,ds.view(),rs.view());
            device.submit();
            auto original=input;
            std::vector<gpu::eigen_status> status(batches);
            ra.read(original); rd.read(values); rv.read(vectors); rs.read(status);
            if (original!=input) throw std::runtime_error("eigen input changed");
            const auto guards=[](const auto& data,row_major_layout l,std::size_t offset,auto sentinel) {
                for (std::size_t i=0;i<data.size();++i)
                    if ((i<offset || i-offset>=l.span_size() || (i-offset)%l.row_stride>=l.cols) &&
                        data[i]!=sentinel) throw std::runtime_error("eigen output guard changed");
            };
            guards(values,d,value_start,guard); guards(vectors,v,start,element_guard);
            for (unsigned b=0;b<batches;++b) {
                const auto state=status[b];
                const auto eig=[&](unsigned k) { return double(values[value_start+b*d.row_stride+k]); };
                const auto vec=[&](unsigned r,unsigned k) { return wide(vectors[at(v,b,r,k)]); };
                const auto mat=[&](unsigned r,unsigned c)->W {
                    const auto x=input[at(a,b,std::max(r,c),std::min(r,c))];
                    if constexpr (Complex) if (r==c) return W(x.real,0.);
                    return r<c?conj(wide(x)):wide(x);
                };
                double norm=0.,residual=0.,orthogonality=0.,spectrum=0.,projector=0.,offdiag=0.;
                for (unsigned r=0;r<n;++r) for (unsigned c=0;c<n;++c) {
                    const W x=mat(r,c); norm+=squared(x);
                    if (r!=c) offdiag+=squared(x);
                    W av=0.,vv=0.;
                    for (unsigned k=0;k<n;++k) {
                        av+=mat(r,k)*vec(k,c); vv+=conj(vec(k,r))*vec(k,c);
                    }
                    residual+=squared(av-eig(c)*vec(r,c));
                    orthogonality+=squared(vv-(r==c?1.:0.));
                    if (b==2 && n>=3) {
                        const auto* q=basis.data()+std::size_t(b)*n*n;
                        const W p=vec(r,0)*conj(vec(c,0))+vec(r,1)*conj(vec(c,1))-
                                  q[r*n]*conj(q[c*n])-q[r*n+1]*conj(q[c*n+1]);
                        projector+=squared(p);
                    }
                }
                const double scale=norm>0.?std::sqrt(norm):1.;
                const double initial=std::sqrt(offdiag)/scale;
                for (unsigned k=0;k<n;++k) {
                    if (!std::isfinite(eig(k)) || (k && eig(k)<eig(k-1)))
                        throw std::runtime_error("eigenvalue order or finiteness mismatch");
                    spectrum=std::max(spectrum,std::abs(eig(k)-lambda[b*n+k])/scale);
                }
                const double rel=std::sqrt(residual)/scale,
                             orth=std::sqrt(orthogonality/double(n));
                const bool diagonal=initial==0.;
                if (!(orth<=2e-5 && state.relative_offdiag>=0.f && state.relative_offdiag<=1.000001f &&
                      state.sweeps<=budget && state.converged==std::uint32_t(state.relative_offdiag<=tolerance)))
                    throw std::runtime_error("eigen status or orthogonality mismatch");
                if (diagonal && (state.sweeps!=0 || !state.converged))
                    throw std::runtime_error("diagonal eigensystem did not converge immediately");
                if (!budget) {
                    if (state.sweeps!=0 || state.converged!=std::uint32_t(initial<=tolerance) ||
                        !(std::abs(state.relative_offdiag-initial)<=2e-6 && std::abs(rel-initial)<=2e-6))
                        throw std::runtime_error("eigen zero-budget mismatch");
                } else {
                    if (!state.converged || !(rel<=1e-5 && spectrum<=5e-6 &&
                        std::sqrt(projector)<=5e-5))
                        throw std::runtime_error("eigensystem residual, spectrum or cluster mismatch");
                    std::cout << (Complex?"Hermitian eigen: ":"Symmetric eigen: ") << n << ", batch " << b
                              << ", sweeps " << state.sweeps << ", relative residual " << rel
                              << ", orthogonality RMS " << orth << ", scaled eigenvalue error " << spectrum
                              << ", cluster projector error " << std::sqrt(projector) << '\n';
                }
            }
        }
    }
}

template<class Device>
void qualify_eigensystems(Device& device,const std::filesystem::path& shaders) {
    qualify_eigen<false>(device,shaders);
    qualify_eigen<true>(device,shaders);
    qualify_generalized_eigen(device,shaders);
    qualify_lattice_dynamics(device,shaders);
}

}

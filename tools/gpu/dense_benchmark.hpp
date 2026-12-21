#pragma once
#include <mathurgy/gpu/qr.hpp>
#include <mathurgy/gpu/hermitian_metric.hpp>
#include <complex>

namespace mathurgy::qualification {

// Included after the foundation timing and upload helpers.
template<class Device>
void benchmark_dense_solvers(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using W=std::complex<double>;
    auto qr=device.create_pipeline(gpu::kernel::qr_factor,shaders);
    auto validate=device.create_pipeline(gpu::kernel::qr_validate,shaders);
    auto solve=device.create_pipeline(gpu::kernel::qr_least_squares,shaders);
    auto symmetric=device.create_pipeline(gpu::kernel::symmetric_eigen,shaders);
    auto hermitian=device.create_pipeline(gpu::kernel::hermitian_eigen,shaders);
    auto chol=device.create_pipeline(gpu::kernel::hermitian_cholesky,shaders);
    auto congruence=device.create_pipeline(gpu::kernel::hermitian_congruence,shaders);
    auto gated=device.create_pipeline(gpu::kernel::hermitian_eigen_metric,shaders);
    auto back=device.create_pipeline(gpu::kernel::hermitian_backtransform,shaders);
    constexpr unsigned rhs_cols=5;
    constexpr float tolerance=2e-6f;
    for (unsigned n:{8u,16u,32u}) for (unsigned count:{1u,32u,256u}) {
        const unsigned m=4*n;
        const row_major_layout al{count*m,n},tl{count,n},bl{count*m,rhs_cols};
        std::vector<float> a(al.span_size()),b(bl.span_size());
        const auto truth=[](unsigned batch,unsigned r,unsigned j) {
            return float(int((batch+r*7+j*3)%17)-8)/8.f;
        };
        // Four identical blocks, with a residual orthogonal to the columns.
        for (unsigned batch=0;batch<count;++batch)
            for (unsigned r=0;r<m;++r) {
                for (unsigned c=0;c<n;++c)
                    a[(batch*m+r)*n+c]=(r%n==c?2.f:0.f)+float(int((r%n*7+c*13+batch)%11)-5)/64.f;
                for (unsigned j=0;j<rhs_cols;++j) {
                    double value=0.;
                    for (unsigned c=0;c<n;++c)
                        value+=double(a[(batch*m+r)*n+c])*truth(batch,c,j);
                    const double e=double(int((r%n+j*3)%7)-3)/32.;
                    b[(batch*m+r)*rhs_cols+j]=static_cast<float>(value+(r/n%2?-e:e));
                }
            }
        auto input=foundation_upload(device,a),right=foundation_upload(device,b);
        auto factor=gpu::allocate<float>(device,a.size(),memory::device);
        auto tau=gpu::allocate<float>(device,tl.span_size(),memory::device);
        auto x=gpu::allocate<float>(device,b.size(),memory::device);
        auto status=gpu::allocate<std::uint32_t>(device,count,memory::device);
        auto rx=gpu::allocate<float>(device,b.size(),memory::readback);
        auto rs=gpu::allocate<std::uint32_t>(device,count,memory::readback);
        std::vector<float> actual(b.size());
        std::vector<std::uint32_t> codes(count);
        for (bool reuse:{false,true}) {
            foundation_samples(device,reuse?"dense_qr_reuse":"dense_qr_solve",m,n,count,rhs_cols,[&] {
                device.begin();
                if (!reuse) gpu::copy(device,input.view(),factor.view());
                gpu::copy(device,right.view(),x.view());
                device.submit();
            },[&] {
                if (!reuse) gpu::qr_factor(device,qr,factor.matrix(al),tau.matrix(tl));
                gpu::qr_least_squares(device,validate,solve,factor.matrix(al),tau.matrix(tl),
                    x.matrix(bl),status.view(),1e-5f);
            },[&] {
                device.begin(); gpu::copy(device,x.view(),rx.view());
                gpu::copy(device,status.view(),rs.view()); device.submit();
                rx.read(actual); rs.read(codes);
                for (unsigned batch=0;batch<count;++batch) {
                    if (codes[batch]!=gpu::no_invalid_pivot)
                        throw std::runtime_error("dense benchmark QR rejected");
                    double tail=0.,residual=0.;
                    for (unsigned r=0;r<m;++r) for (unsigned j=0;j<rhs_cols;++j) {
                        const double value=actual[(batch*m+r)*rhs_cols+j];
                        if (r<n) {
                            if (!(std::abs(value-truth(batch,r,j))<=2e-5))
                                throw std::runtime_error("dense benchmark QR solution");
                        } else tail+=value*value;
                        double e=-double(b[(batch*m+r)*rhs_cols+j]);
                        for (unsigned c=0;c<n;++c)
                            e+=double(a[(batch*m+r)*n+c])*actual[(batch*m+c)*rhs_cols+j];
                        residual+=e*e;
                    }
                    if (!(std::abs(std::sqrt(tail)-std::sqrt(residual))<=2e-5*std::sqrt(residual)))
                        throw std::runtime_error("dense benchmark QR residual");
                }
                return 0u;
            });
        }

        const row_major_layout square{count*n,n},diagonal{count,n};
        auto eigenvalues=gpu::allocate<float>(device,diagonal.span_size(),memory::device);
        auto states=gpu::allocate<gpu::eigen_status>(device,count,memory::device);
        auto ev=gpu::allocate<float>(device,diagonal.span_size(),memory::readback);
        auto es=gpu::allocate<gpu::eigen_status>(device,count,memory::readback);
        std::vector<float> lambda(diagonal.span_size());
        std::vector<gpu::eigen_status> observed(count);
        // A dense Householder similarity with distinct eigenvalues; complex
        // cases additionally apply a diagonal unitary phase. The generalized
        // metric is positive diagonal, with independently varying masses.
        for (unsigned mode:{0u,1u,2u}) {
            auto run=[&]<class T>() {
                const auto narrow=[](W z)->T {
                    if constexpr (std::is_same_v<T,float>) return static_cast<float>(z.real());
                    else return {static_cast<float>(z.real()),static_cast<float>(z.imag())};
                };
                const auto wide=[](T z)->W {
                    if constexpr (std::is_same_v<T,float>) return W(z,0.);
                    else return W(z.real,z.imag);
                };
                std::vector<T> h(square.span_size()),metric(h.size());
                std::vector<double> expected(diagonal.span_size()),mass(expected.size());
                for (unsigned batch=0;batch<count;++batch) {
                    std::vector<double> u(n);
                    std::vector<W> phase(n);
                    double norm=0.;
                    for (unsigned r=0;r<n;++r) {
                        u[r]=double(1+(r*7+batch)%11); norm+=u[r]*u[r];
                        phase[r]=mode?std::polar(1.,.19*double(r+batch%7)):W(1.);
                        expected[batch*n+r]=double(r)-double(n)/2.+double(batch%3)/8.;
                        const double scale=mode==2?1.+double(r%5)/4.:1.;
                        mass[batch*n+r]=scale*scale;
                    }
                    for (unsigned r=0;r<n;++r) for (unsigned c=0;c<=r;++c) {
                        double value=0.;
                        for (unsigned k=0;k<n;++k) {
                            const double q1=(r==k?1.:0.)-2.*u[r]*u[k]/norm;
                            const double q2=(c==k?1.:0.)-2.*u[c]*u[k]/norm;
                            value+=q1*expected[batch*n+k]*q2;
                        }
                        const auto index=(batch*n+r)*n+c;
                        h[index]=narrow(value*phase[r]*std::conj(phase[c])*
                            std::sqrt(mass[batch*n+r]*mass[batch*n+c]));
                        if (r==c) metric[index]=narrow(W(mass[batch*n+r]));
                    }
                }
                auto a_gpu=foundation_upload(device,h);
                auto vectors=gpu::allocate<T>(device,h.size(),memory::device);
                auto read_vectors=gpu::allocate<T>(device,h.size(),memory::readback);
                std::vector<T> eigenvectors(h.size());
                auto verify=[&] {
                    device.begin(); gpu::copy(device,eigenvalues.view(),ev.view());
                    gpu::copy(device,vectors.view(),read_vectors.view());
                    gpu::copy(device,states.view(),es.view()); device.submit();
                    ev.read(lambda); es.read(observed); read_vectors.read(eigenvectors);
                    unsigned sweeps=0;
                    for (unsigned batch=0;batch<count;++batch) {
                        if (!observed[batch].converged || observed[batch].sweeps>32 ||
                            !(observed[batch].relative_offdiag<=tolerance))
                            throw std::runtime_error("dense benchmark eigen convergence");
                        sweeps+=observed[batch].sweeps;
                        double residual=0.,norm=0.,orth=0.;
                        const auto v=[&](unsigned r,unsigned c) { return wide(eigenvectors[(batch*n+r)*n+c]); };
                        for (unsigned r=0;r<n;++r) for (unsigned c=0;c<n;++c) {
                            const auto z=wide(h[(batch*n+std::max(r,c))*n+std::min(r,c)]);
                            norm+=std::norm(z);
                            const double eig=lambda[batch*n+c];
                            if (!(std::abs(eig-expected[batch*n+c])<=2e-5*n))
                                throw std::runtime_error("dense benchmark eigen spectrum");
                            W ax=0.,o=0.;
                            for (unsigned k=0;k<n;++k) {
                                const auto hrc=wide(h[(batch*n+std::max(r,k))*n+std::min(r,k)]);
                                ax+=(r<k?std::conj(hrc):hrc)*v(k,c);
                                o+=std::conj(v(k,r))*mass[batch*n+k]*v(k,c);
                            }
                            residual+=std::norm(ax-eig*mass[batch*n+r]*v(r,c));
                            orth+=std::norm(o-(r==c?1.:0.));
                        }
                        if (!(std::sqrt(residual/norm)<=1e-5 && std::sqrt(orth/n)<=2e-5))
                            throw std::runtime_error("dense benchmark eigen residual or orthogonality");
                    }
                    return sweeps;
                };
                if constexpr (std::is_same_v<T,float>) {
                    foundation_samples(device,"dense_symmetric",n,n,count,0,[]{},[&] {
                        gpu::symmetric_eigen(device,symmetric,a_gpu.matrix(square),eigenvalues.matrix(diagonal),
                            vectors.matrix(square),states.view(),tolerance,32);
                    },verify);
                } else if (mode==1) {
                    foundation_samples(device,"dense_hermitian",n,n,count,0,[]{},[&] {
                        gpu::hermitian_eigen(device,hermitian,a_gpu.matrix(square),eigenvalues.matrix(diagonal),
                            vectors.matrix(square),states.view(),tolerance,32);
                    },verify);
                } else {
                    auto s=foundation_upload(device,metric);
                    auto l=gpu::allocate<T>(device,h.size(),memory::device);
                    auto reduced=gpu::allocate<T>(device,h.size(),memory::device);
                    auto metric_status=gpu::allocate<std::uint32_t>(device,count,memory::device);
                    foundation_samples(device,"dense_generalized",n,n,count,0,[]{},[&] {
                        gpu::generalized_hermitian_eigen(device,chol,congruence,gated,back,a_gpu.matrix(square),
                            s.matrix(square),l.matrix(square),reduced.matrix(square),eigenvalues.matrix(diagonal),
                            vectors.matrix(square),metric_status.view(),states.view(),tolerance,32);
                    },verify);
                }
            };
            if (mode==0) run.template operator()<float>();
            else run.template operator()<complex32>();
        }
    }
}

}

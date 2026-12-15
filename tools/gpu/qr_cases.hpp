#pragma once
#include <mathurgy/gpu/qr.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void qualify_qr(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    auto factor=device.create_pipeline(gpu::kernel::qr_factor,shaders);
    auto apply=device.create_pipeline(gpu::kernel::qr_apply,shaders);
    constexpr float guard=-12345.f;
    const auto start=device.storage_alignment()/sizeof(float);
    struct fixture { unsigned m,n,batches; };
    for (const auto test:{fixture{1,1,3},fixture{17,5,3},fixture{32,32,3},fixture{128,32,3}}) {
        const auto [m,n,batches]=test;
        const row_major_layout a{m*batches,n,n+3},t{batches,n,n+5},q{m*batches,m,m+7};
        const auto index=[&](row_major_layout l,unsigned b,unsigned r,unsigned c) {
            return start+(std::size_t(b)*m+r)*l.row_stride+c;
        };
        std::vector<float> input(start+a.span_size()+3,guard),tau(start+t.span_size()+3,guard),
                           identity(start+q.span_size()+3,guard);
        for (unsigned b=0;b<batches;++b)
            for (unsigned r=0;r<m;++r) {
                for (unsigned c=0;c<n;++c) {
                    float v=float(int((r*17+c*13+r*c*3)%47)-23)/32.f;
                    if (r==c) v+=2.f;
                    // A zero first column, and a small but nonzero last
                    // column, exercise non-full-rank and scaled factors.
                    if (b==1 && c==0) v=0.f;
                    if (b==2 && c==n-1) v*=.0001f;
                    input[index(a,b,r,c)]=v;
                }
                for (unsigned c=0;c<m;++c) identity[index(q,b,r,c)]=r==c?1.f:0.f;
            }
        const auto upload=[&](const std::vector<float>& values) {
            auto h=gpu::allocate<float>(device,values.size(),memory::upload);
            h.write(values); return h;
        };
        auto ha=upload(input),ht=upload(tau),hq=upload(identity);
        auto da=gpu::allocate<float>(device,input.size(),memory::device);
        auto dt=gpu::allocate<float>(device,tau.size(),memory::device);
        auto dq=gpu::allocate<float>(device,identity.size(),memory::device);
        auto db=gpu::allocate<float>(device,input.size(),memory::device);
        auto ra=gpu::allocate<float>(device,input.size(),memory::readback);
        auto rt=gpu::allocate<float>(device,tau.size(),memory::readback);
        auto rq=gpu::allocate<float>(device,identity.size(),memory::readback);
        auto rb=gpu::allocate<float>(device,input.size(),memory::readback);
        const auto av=da.matrix(a,start),tv=dt.matrix(t,start),qv=dq.matrix(q,start),bv=db.matrix(a,start);
        device.begin();
        gpu::copy(device,ha.view(),da.view()); gpu::copy(device,ht.view(),dt.view());
        gpu::copy(device,hq.view(),dq.view()); gpu::copy(device,ha.view(),db.view());
        gpu::qr_factor(device,factor,av,tv);
        gpu::qr_apply(device,apply,av,tv,qv,gpu::orthogonal_action::q);
        gpu::qr_apply(device,apply,av,tv,bv,gpu::orthogonal_action::transpose);
        gpu::copy(device,da.view(),ra.view()); gpu::copy(device,dt.view(),rt.view());
        gpu::copy(device,dq.view(),rq.view()); gpu::copy(device,db.view(),rb.view());
        device.submit();
        auto packed=input,orthogonal=identity,transformed=input,coefficients=tau;
        ra.read(packed); rt.read(coefficients); rq.read(orthogonal); rb.read(transformed);
        const auto check_guards=[&](const auto& values,row_major_layout l) {
            for (std::size_t i=0;i<values.size();++i)
                if ((i<start || i-start>=l.span_size() || (i-start)%l.row_stride>=l.cols)
                    && values[i]!=guard)
                    throw std::runtime_error("QR guard changed");
        };
        check_guards(packed,a); check_guards(transformed,a); check_guards(orthogonal,q);
        check_guards(coefficients,t);
        for (unsigned b=0;b<batches;++b) {
            double norm=0.,reconstruction=0.,orthogonality=0.,application=0.;
            for (unsigned r=0;r<m;++r) {
                for (unsigned c=0;c<n;++c) {
                    const double original=input[index(a,b,r,c)];
                    double product=0.;
                    for (unsigned k=0;k<=c;++k)
                        product+=double(orthogonal[index(q,b,r,k)])*packed[index(a,b,k,c)];
                    const double upper=r<=c?packed[index(a,b,r,c)]:0.;
                    const double error=double(transformed[index(a,b,r,c)])-upper;
                    norm+=original*original;
                    reconstruction+=(original-product)*(original-product);
                    application+=error*error;
                }
                for (unsigned c=0;c<m;++c) {
                    double dot=0.;
                    for (unsigned k=0;k<m;++k)
                        dot+=double(orthogonal[index(q,b,k,r)])*orthogonal[index(q,b,k,c)];
                    dot-=r==c?1.:0.;
                    orthogonality+=dot*dot;
                }
            }
            for (unsigned k=0;k<n;++k) {
                const auto value=coefficients[start+b*t.row_stride+k];
                if (!(value>=0.f && value<=2.000001f) || (b==1 && k==0 && value!=0.f))
                    throw std::runtime_error("QR reflector coefficient mismatch");
            }
            const double scale=norm>0.?std::sqrt(norm):1.;
            const double residual=std::sqrt(reconstruction)/scale,
                         action=std::sqrt(application)/scale,
                         orth=std::sqrt(orthogonality)/std::sqrt(double(m));
            if (!(residual<=2e-5 && action<=2e-5 && orth<=2e-5))
                throw std::runtime_error("QR reconstruction, orthogonality or application mismatch");
            std::cout << "QR: " << m << 'x' << n << ", batch " << b
                      << ", relative reconstruction " << residual
                      << ", orthogonality RMS " << orth
                      << ", relative Q^T action error " << action << '\n';
        }
    }
}

}

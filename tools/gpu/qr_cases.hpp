#pragma once
#include <mathurgy/gpu/qr.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void qualify_qr_solve(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    auto factor=device.create_pipeline(gpu::kernel::qr_factor,shaders);
    auto validate=device.create_pipeline(gpu::kernel::qr_validate,shaders);
    auto solve=device.create_pipeline(gpu::kernel::qr_least_squares,shaders);
    constexpr float guard=-12345.f;
    const auto start=device.storage_alignment()/sizeof(float);
    for (unsigned n:{2u,7u,32u}) {
        const unsigned m=2*n,batches=4,rhs_count=5;
        const row_major_layout a{m*batches,n,n+3},t{batches,n,n+5},b{m*batches,rhs_count,rhs_count+7};
        std::vector<float> input(start+a.span_size()+3,guard),tau(start+t.span_size()+3,guard),
                           rhs(start+b.span_size()+3,guard);
        const auto ai=[&](unsigned batch,unsigned r,unsigned c) {
            return start+(std::size_t(batch)*m+r)*a.row_stride+c;
        };
        const auto bi=[&](unsigned batch,unsigned r,unsigned c) {
            return start+(std::size_t(batch)*m+r)*b.row_stride+c;
        };
        const auto solution=[](unsigned c,unsigned j) {
            return float(int((c*7+j*3)%13)-6)/8.f;
        };
        for (unsigned batch=0;batch<batches;++batch) for (unsigned r=0;r<m;++r)
            for (unsigned c=0;c<n;++c) {
                float value=float(int((r%n*7+c*13)%11)-5)/64.f;
                if (r%n==c) value+=2.f;
                if (batch==1 && c==0) value=0.f;
                if (batch==2 && c==n-1) value*=1.f/1024.f;
                if (batch==3 && c==n-1) value*=1.f/1048576.f;
                input[ai(batch,r,c)]=value;
            }
        // The two identical row blocks make (+e,-e) exactly orthogonal
        // to every column. The minimizer is known without forming A^T A.
        for (unsigned batch=0;batch<batches;++batch) for (unsigned r=0;r<m;++r)
            for (unsigned j=0;j<rhs_count;++j) {
                double sum=0.;
                for (unsigned c=0;c<n;++c) sum+=double(input[ai(batch,r,c)])*solution(c,j);
                const double e=double(int((r%n*3+j)%7)-3)/32.;
                rhs[bi(batch,r,j)]=static_cast<float>(sum+(r<n?e:-e));
            }
        const auto upload=[&](const std::vector<float>& values) {
            auto h=gpu::allocate<float>(device,values.size(),memory::upload);
            h.write(values); return h;
        };
        auto ha=upload(input),ht=upload(tau),hb=upload(rhs);
        auto da=gpu::allocate<float>(device,input.size(),memory::device);
        auto dt=gpu::allocate<float>(device,tau.size(),memory::device);
        auto db=gpu::allocate<float>(device,rhs.size(),memory::device);
        auto rb=gpu::allocate<float>(device,rhs.size(),memory::readback);
        auto status=gpu::allocate<std::uint32_t>(device,batches,memory::device);
        auto rs=gpu::allocate<std::uint32_t>(device,batches,memory::readback);
        const auto av=da.matrix(a,start),tv=dt.matrix(t,start),bv=db.matrix(b,start);
        device.begin();
        gpu::copy(device,ha.view(),da.view()); gpu::copy(device,ht.view(),dt.view());
        gpu::copy(device,hb.view(),db.view());
        gpu::qr_factor(device,factor,av,tv);
        gpu::qr_least_squares(device,validate,solve,av,tv,bv,status.view(),1e-5f);
        gpu::copy(device,db.view(),rb.view()); gpu::copy(device,status.view(),rs.view());
        device.submit();
        auto actual=rhs;
        std::array<std::uint32_t,4> codes{};
        rb.read(actual); rs.read(codes);
        const std::array<std::uint32_t,4> expected{gpu::no_invalid_pivot,0,
            gpu::no_invalid_pivot,n-1};
        if (codes!=expected) throw std::runtime_error("QR solve diagonal status mismatch");
        for (std::size_t i=0;i<actual.size();++i)
            if ((i<start || i-start>=b.span_size() || (i-start)%b.row_stride>=b.cols) &&
                actual[i]!=guard)
                throw std::runtime_error("QR solve guard changed");
        for (unsigned batch=0;batch<batches;++batch) {
            if (codes[batch]!=gpu::no_invalid_pivot) {
                for (unsigned r=0;r<m;++r) for (unsigned j=0;j<rhs_count;++j)
                    if (actual[bi(batch,r,j)]!=rhs[bi(batch,r,j)])
                        throw std::runtime_error("rejected QR solve modified RHS");
                continue;
            }
            double forward=0.,residual=0.,reference_residual=0.,stationarity=0.,anorm=0.,bnorm=0.;
            for (unsigned r=0;r<m;++r) for (unsigned c=0;c<n;++c) {
                const double v=input[ai(batch,r,c)]; anorm+=v*v;
            }
            for (unsigned j=0;j<rhs_count;++j) {
                std::vector<double> error(m);
                for (unsigned c=0;c<n;++c)
                    forward=std::max(forward,std::abs(double(actual[bi(batch,c,j)])-solution(c,j)));
                for (unsigned r=0;r<m;++r) {
                    double v=-double(rhs[bi(batch,r,j)]);
                    for (unsigned c=0;c<n;++c)
                        v+=double(input[ai(batch,r,c)])*actual[bi(batch,c,j)];
                    error[r]=v; residual+=v*v;
                    const double e=double(int((r%n*3+j)%7)-3)/32.;
                    reference_residual+=e*e;
                    const double bv=rhs[bi(batch,r,j)]; bnorm+=bv*bv;
                }
                for (unsigned c=0;c<n;++c) {
                    double v=0.;
                    for (unsigned r=0;r<m;++r) v+=double(input[ai(batch,r,c)])*error[r];
                    stationarity+=v*v;
                }
            }
            double tail=0.;
            for (unsigned r=n;r<m;++r) for (unsigned j=0;j<rhs_count;++j) {
                const double v=actual[bi(batch,r,j)]; tail+=v*v;
            }
            const double optimality=std::sqrt(stationarity/(anorm*bnorm));
            const double norm_error=std::abs(std::sqrt(residual)-std::sqrt(reference_residual));
            const double tail_error=std::abs(std::sqrt(tail)-std::sqrt(residual));
            if (!(forward<=(batch==0?2e-5:2e-3) && optimality<=2e-6 &&
                  norm_error<=2e-5*std::sqrt(bnorm) && tail_error<=2e-5*std::sqrt(bnorm)))
                throw std::runtime_error("QR least-squares numerical mismatch");
            std::cout << "QR least squares: " << m << 'x' << n << ", batch " << batch
                      << ", maximum solution error " << forward << ", scaled stationarity " << optimality
                      << ", residual norm " << std::sqrt(residual) << '\n';
        }
    }
}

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
    qualify_qr_solve(device,shaders);
}

}

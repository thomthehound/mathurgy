#pragma once
#include <mathurgy/gpu/precision.hpp>
#include <mathurgy/gpu/refinement.hpp>
#include <bit>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <filesystem>
#include <iostream>
#include <vector>

namespace mathurgy::qualification {

template<bool Complex,class Device>
void qualify_fp64_gemm(Device& device,const std::filesystem::path& shaders) {
    using T=std::conditional_t<Complex,complex64,double>;
    using W=std::conditional_t<Complex,std::complex<double>,double>;
    using gpu::memory;
    using gpu::matrix_op;
    auto pipeline=device.create_pipeline(Complex?gpu::kernel::complex_gemm_fp64:gpu::kernel::gemm_fp64,shaders);
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    constexpr T guard=[] {
        if constexpr (Complex) return complex64{-12345.,98765.};
        else return -12345.;
    }();
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(T));
    const auto narrow=[](W x)->T {
        if constexpr (Complex) return {x.real(),x.imag()};
        else return x;
    };
    const auto wide=[](T x)->W {
        if constexpr (Complex) return {x.real,x.imag};
        else return x;
    };
    const auto transform=[](W x,matrix_op op)->W {
        if constexpr (Complex) return op==matrix_op::adjoint?std::conj(x):x;
        else return x;
    };
    const auto upload=[&](const std::vector<T>& data) {
        auto h=gpu::allocate<T>(device,data.size(),memory::upload);
        h.write(data); return h;
    };
    for (const auto shape:{std::array{3u,5u,7u},std::array{33u,19u,65u},std::array{64u,47u,129u}})
        for (auto oa:{matrix_op::none,matrix_op::transpose,matrix_op::adjoint})
            for (auto ob:{matrix_op::none,matrix_op::transpose,matrix_op::adjoint}) {
                const auto [m,n,k]=shape;
                const bool ta=oa!=matrix_op::none,tb=ob!=matrix_op::none;
                const row_major_layout al{ta?k:m,ta?m:k,(ta?m:k)+3},
                    bl{tb?n:k,tb?k:n,(tb?k:n)+5},cl{m,n,n+7};
                std::vector<T> a(start+al.span_size()+3,guard),b(start+bl.span_size()+3,guard),
                    expected(start+cl.span_size()+3,guard),initial=expected;
                // Integer numerators below 2^21, denominator 2^20.
                // All real/complex products and every partial sum fit
                // exactly within the 53-bit binary64 significand.
                const auto datum=[&](unsigned r,unsigned c,unsigned salt) {
                    const double x=double(int((r*123457u+c*456791u+salt)%2097143u)-1048571)/1048576.;
                    const double y=double(int((r*65713u+c*91381u+salt)%2097131u)-1048565)/1048576.;
                    if constexpr (Complex) return narrow(W(x,y));
                    else return x;
                };
                for (unsigned r=0;r<al.rows;++r) for (unsigned c=0;c<al.cols;++c)
                    a[start+r*al.row_stride+c]=datum(r,c,11);
                for (unsigned r=0;r<bl.rows;++r) for (unsigned c=0;c<bl.cols;++c)
                    b[start+r*bl.row_stride+c]=datum(r,c,23);
                for (unsigned r=0;r<m;++r) for (unsigned c=0;c<n;++c) {
                    W sum=0.;
                    for (unsigned i=0;i<k;++i)
                        sum+=transform(wide(a[start+(ta?i:r)*al.row_stride+(ta?r:i)]),oa)*
                             transform(wide(b[start+(tb?c:i)*bl.row_stride+(tb?i:c)]),ob);
                    expected[start+r*cl.row_stride+c]=narrow(sum);
                }
                auto ha=upload(a),hb=upload(b),hc=upload(initial);
                auto da=gpu::allocate<T>(device,a.size(),memory::device);
                auto db=gpu::allocate<T>(device,b.size(),memory::device);
                auto dc=gpu::allocate<T>(device,initial.size(),memory::device);
                auto rc=gpu::allocate<T>(device,initial.size(),memory::readback);
                device.begin();
                gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hb.view(),db.view());
                gpu::copy(device,hc.view(),dc.view());
                gpu::gemm(device,pipeline,fill,da.matrix(al,start),db.matrix(bl,start),dc.matrix(cl,start),oa,ob);
                gpu::copy(device,dc.view(),rc.view()); device.submit();
                auto actual=initial; rc.read(actual);
                if (actual!=expected) throw std::runtime_error("native FP64 exact GEMM or guard mismatch");
                using Buffer=std::remove_reference_t<decltype(dc.view().bytes().allocation())>;
                device.begin();
                gpu::gemm(device,pipeline,fill,gpu::matrix_view<T,Buffer>(row_major_layout{m,0}),
                    gpu::matrix_view<T,Buffer>(row_major_layout{0,n}),dc.matrix(cl,start));
                gpu::copy(device,dc.view(),rc.view()); device.submit(); rc.read(actual);
                for (unsigned r=0;r<m;++r) for (unsigned c=0;c<n;++c)
                    initial[start+r*cl.row_stride+c]=T{};
                if (actual!=initial) throw std::runtime_error("FP64 zero-inner contraction mismatch");
            }
    // Exactly representable binary64 information below binary32 resolution.
    const std::vector<T> x{narrow(W(1.+std::ldexp(1.,-40))),narrow(W(-1.))},
                         y{narrow(W(1.)),narrow(W(1.))};
    auto hx=upload(x),hy=upload(y);
    auto dx=gpu::allocate<T>(device,2,memory::device),dy=gpu::allocate<T>(device,2,memory::device);
    auto dz=gpu::allocate<T>(device,1,memory::device),rz=gpu::allocate<T>(device,1,memory::readback);
    device.begin();
    gpu::copy(device,hx.view(),dx.view()); gpu::copy(device,hy.view(),dy.view());
    gpu::gemm(device,pipeline,fill,dx.matrix({1,2}),dy.matrix({2,1}),dz.matrix({1,1}));
    gpu::copy(device,dz.view(),rz.view()); device.submit();
    std::array<T,1> result{};
    rz.read(result);
    if (result[0]!=narrow(W(std::ldexp(1.,-40))))
        throw std::runtime_error("FP64 cancellation precision lost");
    std::cout << (Complex?"Complex":"Real")
              << " FP64 GEMM: exact dyadic products, all matrix actions, pitches, guards, empty inner and cancellation passed\n";
}

template<class Device>
void qualify_compensated_gemm(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using gpu::matrix_op;
    auto pipeline=device.create_pipeline(gpu::kernel::gemm_compensated,shaders);
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto ordinary=gpu::make_gemm_pipelines(device,shaders,fill);
    constexpr float guard=-12345.f;
    constexpr unsigned m=19,n=17;
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    const auto upload=[&](const std::vector<float>& data) {
        auto h=gpu::allocate<float>(device,data.size(),memory::upload);
        h.write(data); return h;
    };
    for (unsigned fixture=0;fixture<3;++fixture)
        for (bool ta:{false,true}) for (bool tb:{false,true}) {
            const unsigned k=fixture==0?3:fixture==1?2:259;
            const row_major_layout al{ta?k:m,ta?m:k,(ta?m:k)+3},
                bl{tb?n:k,tb?k:n,(tb?k:n)+5},cl{m,n,n+7};
            std::vector<float> a(start+al.span_size()+3,guard),b(start+bl.span_size()+3,guard),
                               initial(start+cl.span_size()+3,guard);
            const auto ai=[&](unsigned r,unsigned i) {
                return start+(ta?i:r)*al.row_stride+(ta?r:i);
            };
            const auto bi=[&](unsigned i,unsigned c) {
                return start+(tb?c:i)*bl.row_stride+(tb?i:c);
            };
            for (unsigned r=0;r<m;++r) for (unsigned i=0;i<k;++i) {
                const float scale=std::ldexp(1.f,int(r%5)-2);
                if (fixture==0)
                    a[ai(r,i)]=scale*(i==0?1.f:i==1?std::ldexp(1.f,-25):-1.f);
                else if (fixture==1)
                    a[ai(r,i)]=scale*(i==0?1.f+std::ldexp(1.f,-13):-1.f);
                else
                    a[ai(r,i)]=float(int((r*123457u+i*456791u+11)%2097143u)-1048571)/1048576.f;
            }
            for (unsigned i=0;i<k;++i) for (unsigned c=0;c<n;++c) {
                const float scale=std::ldexp(1.f,int(c%5)-2);
                if (fixture==0) b[bi(i,c)]=scale;
                else if (fixture==1) b[bi(i,c)]=scale*(i==0?1.f-std::ldexp(1.f,-13):1.f);
                else b[bi(i,c)]=float(int((i*65713u+c*91381u+23)%2097131u)-1048565)/1048576.f;
            }
            auto ha=upload(a),hb=upload(b),hc=upload(initial);
            auto da=gpu::allocate<float>(device,a.size(),memory::device);
            auto db=gpu::allocate<float>(device,b.size(),memory::device);
            auto dc=gpu::allocate<float>(device,initial.size(),memory::device);
            auto df=gpu::allocate<float>(device,initial.size(),memory::device);
            auto rc=gpu::allocate<float>(device,initial.size(),memory::readback);
            auto rf=gpu::allocate<float>(device,initial.size(),memory::readback);
            const auto oa=ta?matrix_op::transpose:matrix_op::none,ob=tb?matrix_op::transpose:matrix_op::none;
            device.begin();
            gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hb.view(),db.view());
            gpu::copy(device,hc.view(),dc.view()); gpu::copy(device,hc.view(),df.view());
            gpu::gemm(device,ordinary,da.matrix(al,start),db.matrix(bl,start),df.matrix(cl,start),oa,ob);
            gpu::gemm_compensated(device,pipeline,fill,da.matrix(al,start),db.matrix(bl,start),dc.matrix(cl,start),oa,ob);
            gpu::copy(device,dc.view(),rc.view()); gpu::copy(device,df.view(),rf.view());
            device.submit();
            auto actual=initial,baseline=initial;
            rc.read(actual); rf.read(baseline);
            double max_error=0.,ordinary_error=0.;
            for (unsigned r=0;r<m;++r) for (unsigned c=0;c<n;++c) {
                double exact=0.,magnitude=0.;
                for (unsigned i=0;i<k;++i) {
                    const double product=double(a[ai(r,i)])*b[bi(i,c)];
                    exact+=product; magnitude+=std::abs(product);
                }
                const auto j=start+r*cl.row_stride+c;
                const double e=std::abs(double(actual[j])-exact),e0=std::abs(double(baseline[j])-exact);
                if (fixture<2?actual[j]!=static_cast<float>(exact):
                    !(e<=6e-8*std::abs(exact)+3e-12*magnitude))
                    throw std::runtime_error("compensated GEMM numerical mismatch");
                max_error=std::max(max_error,e);
                ordinary_error=std::max(ordinary_error,e0);
                actual[j]=baseline[j]=guard;
            }
            if (actual!=initial || baseline!=initial)
                throw std::runtime_error("compensated GEMM guard changed");
            using Buffer=std::remove_reference_t<decltype(dc.view().bytes().allocation())>;
            device.begin();
            gpu::gemm_compensated(device,pipeline,fill,gpu::matrix_view<float,Buffer>(row_major_layout{m,0}),
                gpu::matrix_view<float,Buffer>(row_major_layout{0,n}),dc.matrix(cl,start));
            gpu::copy(device,dc.view(),rc.view()); device.submit(); rc.read(actual);
            for (unsigned r=0;r<m;++r) for (unsigned c=0;c<n;++c)
                initial[start+r*cl.row_stride+c]=0.f;
            if (actual!=initial) throw std::runtime_error("compensated GEMM zero-inner mismatch");
            std::cout << "Compensated FP32 GEMM: fixture " << fixture << ", transpose " << ta << tb
                      << ", ordinary max absolute error " << ordinary_error
                      << ", compensated max absolute error " << max_error << '\n';
        }
}

template<class Device>
void qualify_spd_refinement(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto chol=gpu::make_cholesky_pipelines(device,shaders,fill);
    auto triangular=gpu::make_triangular_pipelines(device,shaders,fill);
    auto residual=device.create_pipeline(gpu::kernel::spd_residual_fp64,shaders);
    auto update=device.create_pipeline(gpu::kernel::refinement_update_fp64,shaders);
    constexpr float guard=-12345.f;
    const auto fs=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    const auto ds=std::max<std::size_t>(1,device.storage_alignment()/sizeof(double));
    constexpr unsigned cols=5;
    const auto upload=[&](const auto& values) {
        using T=typename std::decay_t<decltype(values)>::value_type;
        auto h=gpu::allocate<T>(device,values.size(),memory::upload);
        h.write(values); return h;
    };
    for (const auto shape:{std::array{32u,12u},std::array{64u,16u},std::array{128u,18u}}) {
        const auto [n,bits]=shape;
        const row_major_layout al{n,n,n+3},fl{n,n,n+5},bl{n,cols,cols+3},
            xl{n,cols,cols+5},dl{n,cols,cols+7};
        std::vector<float> a(fs+al.span_size()+3,guard),factor(fs+fl.span_size()+3,guard),
                           delta(fs+dl.span_size()+3,guard);
        std::vector<double> b(ds+bl.span_size()+3,guard),initial(ds+xl.span_size()+3,guard),
                            exact(n*cols);
        // A = H diag(2^-e) H^T/n, with H an unnormalized Walsh matrix.
        // All stored coefficients are exact dyadics, and the condition
        // number is prescribed independently of the factorization.
        std::vector<std::int64_t> weights(n);
        for (unsigned i=0;i<n;++i) {
            const unsigned e=i==0?0:i==n-1?bits:(i*7+i*i*3)%(bits+1);
            weights[i]=std::int64_t(1)<<(bits-e);
        }
        for (unsigned r=0;r<n;++r) for (unsigned c=0;c<=r;++c) {
            std::int64_t sum=0;
            for (unsigned k=0;k<n;++k)
                sum+=(std::popcount((r^c)&k)&1)?-weights[k]:weights[k];
            const double v=std::ldexp(double(sum)/n,-int(bits));
            const float stored=static_cast<float>(v);
            if (double(stored)!=v) throw std::runtime_error("inexact manufactured SPD matrix");
            a[fs+r*al.row_stride+c]=factor[fs+r*fl.row_stride+c]=stored;
        }
        const auto mat=[&](unsigned r,unsigned c) {
            return double(a[fs+std::max(r,c)*al.row_stride+std::min(r,c)]);
        };
        for (unsigned r=0;r<n;++r) for (unsigned j=0;j<cols;++j) {
            exact[r*cols+j]=double(int((r*13+j*7+r*j*3)%29)-14)/8.;
            initial[ds+r*xl.row_stride+j]=0.;
        }
        double anorm=0.,bnorm=0.,truth_norm=0.;
        for (unsigned r=0;r<n;++r) {
            for (unsigned k=0;k<n;++k) anorm+=mat(r,k)*mat(r,k);
            for (unsigned j=0;j<cols;++j) {
                double sum=0.;
                for (unsigned k=0;k<n;++k) sum+=mat(r,k)*exact[k*cols+j];
                b[ds+r*bl.row_stride+j]=sum;
                bnorm+=sum*sum; truth_norm+=exact[r*cols+j]*exact[r*cols+j];
            }
        }
        auto ha=upload(a),hf=upload(factor),hd=upload(delta);
        auto hb=upload(b),hx=upload(initial);
        auto da=gpu::allocate<float>(device,a.size(),memory::device);
        auto df=gpu::allocate<float>(device,factor.size(),memory::device);
        auto dd=gpu::allocate<float>(device,delta.size(),memory::device);
        auto db=gpu::allocate<double>(device,b.size(),memory::device);
        auto dx=gpu::allocate<double>(device,initial.size(),memory::device);
        auto rx=gpu::allocate<double>(device,initial.size(),memory::readback);
        auto rd=gpu::allocate<float>(device,delta.size(),memory::readback);
        auto status=gpu::allocate<std::uint32_t>(device,1,memory::device);
        auto rs=gpu::allocate<std::uint32_t>(device,1,memory::readback);
        const auto av=da.matrix(al,fs),fv=df.matrix(fl,fs),dv=dd.matrix(dl,fs);
        const auto bv=db.matrix(bl,ds),xv=dx.matrix(xl,ds);
        device.begin();
        gpu::copy(device,ha.view(),da.view()); gpu::copy(device,hf.view(),df.view());
        gpu::copy(device,hd.view(),dd.view()); gpu::copy(device,hb.view(),db.view());
        gpu::copy(device,hx.view(),dx.view());
        gpu::cholesky_factor(device,chol,fv,status.view());
        gpu::copy(device,status.view(),rs.view()); device.submit();
        std::array<std::uint32_t,1> code{};
        rs.read(code);
        if (code[0]!=gpu::no_invalid_pivot) throw std::runtime_error("refinement factor rejected");
        auto actual=initial;
        double first_error=0.,forward=0.,backward=0.;
        // Record the first FP32 correction from X=0 separately, then five
        // further corrections in one submission, without host decisions.
        for (unsigned steps:{1u,5u}) {
            device.begin();
            for (unsigned step=0;step<steps;++step)
                gpu::refine_spd_step(device,residual,update,triangular,av,fv,bv,xv,dv,status.view());
            gpu::copy(device,dx.view(),rx.view()); device.submit();
            rx.read(actual);
            double err=0.,res=0.,xnorm=0.;
            for (unsigned r=0;r<n;++r) for (unsigned j=0;j<cols;++j) {
                const double x=actual[ds+r*xl.row_stride+j],e=x-exact[r*cols+j];
                double rr=b[ds+r*bl.row_stride+j];
                for (unsigned k=0;k<n;++k) rr-=mat(r,k)*actual[ds+k*xl.row_stride+j];
                err+=e*e; res+=rr*rr; xnorm+=x*x;
            }
            forward=std::sqrt(err/truth_norm);
            backward=std::sqrt(res)/(std::sqrt(anorm*xnorm)+std::sqrt(bnorm));
            if (steps==1) {
                first_error=forward;
                if (!(forward<=.02 && backward<=1e-6))
                    throw std::runtime_error("initial FP32 correction inaccurate");
            } else if (!(forward<=5e-10 && backward<=5e-14 &&
                         forward<=std::max(first_error*1e-4,1e-12)))
                throw std::runtime_error("SPD refinement forward or backward error mismatch");
            for (std::size_t i=0;i<actual.size();++i)
                if ((i<ds || i-ds>=xl.span_size() || (i-ds)%xl.row_stride>=cols) && actual[i]!=guard)
                    throw std::runtime_error("refinement solution guard changed");
            std::cout << "SPD refinement: order " << n << ", condition " << (1u<<bits)
                      << ", corrections " << (steps==1?1:6) << ", relative forward error "
                      << forward << ", backward error " << backward << '\n';
        }
        device.begin(); gpu::copy(device,dd.view(),rd.view()); device.submit();
        std::vector<float> final_delta(delta.size()); rd.read(final_delta);
        for (std::size_t i=0;i<final_delta.size();++i)
            if ((i<fs || i-fs>=dl.span_size() || (i-fs)%dl.row_stride>=cols) && final_delta[i]!=guard)
                throw std::runtime_error("refinement correction guard changed");
        // A factor rejected at its first pivot suppresses residual, solves
        // and update. The existing solution and correction must survive.
        factor[fs]=-1.f; hf.write(factor);
        device.begin();
        gpu::copy(device,hf.view(),df.view()); gpu::copy(device,hd.view(),dd.view());
        gpu::cholesky_factor(device,chol,fv,status.view());
        gpu::refine_spd_step(device,residual,update,triangular,av,fv,bv,xv,dv,status.view());
        gpu::copy(device,dx.view(),rx.view()); gpu::copy(device,dd.view(),rd.view());
        gpu::copy(device,status.view(),rs.view()); device.submit();
        auto rejected=initial; std::vector<float> unchanged(delta.size());
        rx.read(rejected); rd.read(unchanged); rs.read(code);
        if (code[0]!=0 || rejected!=actual || unchanged!=delta)
            throw std::runtime_error("rejected refinement modified storage");
    }
}

template<class Device>
void qualify_precision(Device& device,const std::filesystem::path& shaders) {
    qualify_fp64_gemm<false>(device,shaders);
    qualify_fp64_gemm<true>(device,shaders);
    qualify_compensated_gemm(device,shaders);
    qualify_spd_refinement(device,shaders);
}

}

#pragma once
#include <mathurgy/gpu/precision.hpp>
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
void qualify_precision(Device& device,const std::filesystem::path& shaders) {
    qualify_fp64_gemm<false>(device,shaders);
    qualify_fp64_gemm<true>(device,shaders);
    qualify_compensated_gemm(device,shaders);
}

}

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
void qualify_precision(Device& device,const std::filesystem::path& shaders) {
    qualify_fp64_gemm<false>(device,shaders);
    qualify_fp64_gemm<true>(device,shaders);
}

}

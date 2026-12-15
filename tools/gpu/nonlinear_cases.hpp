#pragma once
#include <mathurgy/gpu/nonlinear.hpp>
#include "decay_fit_cases.hpp"
#include "boys_cases.hpp"
#include "burgers_cases.hpp"
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void qualify_nonlinear(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    constexpr float guard=-12345.f, epsilon=1e-5f;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto norm=device.create_pipeline(gpu::kernel::row_rms_norm,shaders);
    auto rotation=device.create_pipeline(gpu::kernel::pair_rotation,shaders);
    auto gate=device.create_pipeline(gpu::kernel::gated_silu,shaders);
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    const auto upload=[&](const std::vector<float>& data) {
        auto host=gpu::allocate<float>(device,data.size(),memory::upload);
        auto resident=gpu::allocate<float>(device,data.size(),memory::device);
        host.write(data);
        device.begin(); gpu::copy(device,host.view(),resident.view()); device.submit();
        return resident;
    };
    for (auto [rows,width,hidden]:{std::array{0u,2u,1u},std::array{1u,2u,1u},
                                  std::array{17u,34u,65u},std::array{33u,258u,131u}}) {
        const row_major_layout xl{rows,width,width+3},cl{rows,width,width+5},
            nl{rows,width,width+7},rl{rows,width,width+9},
            wl{width,hidden,hidden+3},gl{rows,hidden,hidden+5},
            vl{rows,hidden,hidden+7},hl{rows,hidden,hidden+9},
            dl{hidden,width,width+3},ol{rows,width,width+11};
        const auto seed=[&](row_major_layout l) {return std::vector<float>(start+l.span_size()+3,guard);};
        auto x=seed(xl),coeff=seed(cl),n=seed(nl),rot=seed(rl),wg=seed(wl),wv=seed(wl),
            g=seed(gl),v=seed(vl),h=seed(hl),wd=seed(dl),o=seed(ol);
        std::vector<float> gamma(width);
        for (unsigned c=0;c<width;++c) gamma[c]=.5f+float(c%7)/8.f;
        for (unsigned row=0;row<rows;++row) {
            const float magnitude=row%4==0?0.f:row%4==1?1e20f:row%4==2?1e-20f:1.f;
            for (unsigned c=0;c<width;++c)
                x[start+row*xl.row_stride+c]=magnitude*float(int((row*7+c*3)%17)-8)/8.f;
            for (unsigned c=0;c<width;c+=2) {
                const double phase=.17*(row+1)*(c/2+1);
                coeff[start+row*cl.row_stride+c]=float(std::cos(phase));
                coeff[start+row*cl.row_stride+c+1]=float(std::sin(phase));
            }
        }
        for (unsigned i=0;i<width;++i) for (unsigned j=0;j<hidden;++j) {
            wg[start+i*wl.row_stride+j]=float(int((i*7+j*11)%19)-9)/128.f;
            wv[start+i*wl.row_stride+j]=float(int((i*13+j*5)%23)-11)/128.f;
            wd[start+j*dl.row_stride+i]=float(int((i*3+j*7)%17)-8)/128.f;
        }
        std::vector<double> rn(std::size_t(rows)*width),rr(rn.size()),rg(std::size_t(rows)*hidden),
            rv(rg.size()),rh(rg.size()),ro(rn.size());
        for (unsigned row=0;row<rows;++row) {
            double squares=0.;
            for (unsigned c=0;c<width;++c) {
                const double a=x[start+row*xl.row_stride+c]; squares+=a*a;
            }
            const double inv=1./std::sqrt(squares/width+epsilon);
            for (unsigned c=0;c<width;++c) rn[row*width+c]=x[start+row*xl.row_stride+c]*inv*gamma[c];
            for (unsigned c=0;c<width;c+=2) {
                const double a=coeff[start+row*cl.row_stride+c],b=coeff[start+row*cl.row_stride+c+1];
                const double xx=rn[row*width+c],yy=rn[row*width+c+1];
                rr[row*width+c]=a*xx-b*yy; rr[row*width+c+1]=b*xx+a*yy;
            }
            for (unsigned j=0;j<hidden;++j) {
                for (unsigned c=0;c<width;++c) {
                    rg[row*hidden+j]+=rr[row*width+c]*wg[start+c*wl.row_stride+j];
                    rv[row*hidden+j]+=rr[row*width+c]*wv[start+c*wl.row_stride+j];
                }
                const double a=rg[row*hidden+j];
                rh[row*hidden+j]=a/(1.+std::exp(-a))*rv[row*hidden+j];
                for (unsigned c=0;c<width;++c) ro[row*width+c]+=rh[row*hidden+j]*wd[start+j*dl.row_stride+c];
            }
        }
        auto dx=upload(x),dc=upload(coeff),dgamma=upload(gamma),dn=upload(n),dr=upload(rot),
            dwg=upload(wg),dwv=upload(wv),dg=upload(g),dv=upload(v),dh=upload(h),dwd=upload(wd),dout=upload(o);
        device.begin();
        gpu::row_rms_norm(device,norm,epsilon,dx.matrix(xl,start),dgamma.view(),dn.matrix(nl,start));
        gpu::pair_rotation(device,rotation,dn.matrix(nl,start),dc.matrix(cl,start),dr.matrix(rl,start));
        gpu::gemm(device,gemm,dr.matrix(rl,start),dwg.matrix(wl,start),dg.matrix(gl,start));
        gpu::gemm(device,gemm,dr.matrix(rl,start),dwv.matrix(wl,start),dv.matrix(vl,start));
        gpu::gated_silu(device,gate,dg.matrix(gl,start),dv.matrix(vl,start),dh.matrix(hl,start));
        gpu::gemm(device,gemm,dh.matrix(hl,start),dwd.matrix(dl,start),dout.matrix(ol,start));
        device.submit();
        const auto check=[&](auto& resident,std::vector<float> expected_guard,
                             row_major_layout l,const std::vector<double>& ref,bool scaled_rows=false) {
            auto read=gpu::allocate<float>(device,expected_guard.size(),memory::readback);
            device.begin(); gpu::copy(device,resident.view(),read.view()); device.submit();
            std::vector<float> observed(expected_guard.size()); read.read(observed);
            double maximum=0.;
            for (unsigned i=0;i<l.rows;++i) {
                double row_scale=0.;
                for (unsigned j=0;j<l.cols;++j)
                    row_scale=std::max(row_scale,std::abs(ref[i*l.cols+j]));
                const double bound=2e-5*(scaled_rows || i%4==0 ?
                    row_scale:std::max(1.,row_scale));
                for (unsigned j=0;j<l.cols;++j) {
                    const auto index=start+i*l.row_stride+j;
                    const double expected=ref[i*l.cols+j],error=std::abs(double(observed[index])-expected);
                    if (!(error<=bound))
                        throw std::runtime_error("nonlinear composition reference mismatch");
                    maximum=std::max(maximum,error); expected_guard[index]=observed[index];
                }
            }
            if (observed!=expected_guard) throw std::runtime_error("nonlinear composition guard mismatch");
            return maximum;
        };
        const double ne=check(dn,n,nl,rn,true),re=check(dr,rot,rl,rr,true),ge=check(dg,g,gl,rg),
            ve=check(dv,v,vl,rv),he=check(dh,h,hl,rh),oe=check(dout,o,ol,ro);
        std::cout << "Nonlinear composition: " << rows << " rows, width " << width
                  << ", hidden " << hidden << ", RMS error " << ne << ", rotation error " << re
                  << ", gate projection error " << ge << ", value projection error " << ve
                  << ", gated error " << he << ", output error " << oe << '\n';
    }
    qualify_decay_fit(device,shaders);
    qualify_boys(device,shaders);
    qualify_burgers(device,shaders);
}

}

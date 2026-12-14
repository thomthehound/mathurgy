#pragma once
#include <mathurgy/gpu/spatial.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void qualify_spatial(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using enum field_boundary;
    auto pipeline=device.create_pipeline(gpu::kernel::spatial_contract,shaders);
    struct fixture {
        std::array<std::size_t,3> input,output;
        gpu::spatial_window window;
    };
    constexpr fixture cases[]{
        {{35,7,6},{19,5,8},{{3,2},{2,1},{1,2},{1,2},{zero,periodic},2}},
        {{9,5,3},{9,5,6},{{3,3},{1,1},{1,1},{1,1},{periodic,periodic},3}},
        {{1,3,4},{7,3,4},{{5,3},{1,1},{2,1},{6,1},{periodic,zero},4}},
        {{7,3,5},{7,3,7},{{1,1},{1,1},{1,1},{0,0},{zero,zero},1}},
        {{13,7,4},{8,5,6},{{2,4},{2,2},{2,1},{3,4},{zero,zero},2}}
    };
    constexpr float guard=-12345.f;
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    for (const auto& test:cases) {
        const auto [ix,iy,ic]=test.input;
        const auto [ox,oy,oc]=test.output;
        const auto w=test.window;
        const auto in_group=ic/w.groups,out_group=oc/w.groups;
        const auto [kx,ky]=w.taps;
        const auto inner=in_group*kx*ky;
        const field_layout a{test.input,ix+3,(ix+3)*iy+5},b{test.output,ox+7,(ox+7)*oy+9};
        const row_major_layout weights{oc,inner,inner+3};
        const auto index=[&](field_layout l,std::size_t x,std::size_t y,std::size_t c) {
            return start+x+y*l.row_stride+c*l.plane_stride;
        };
        std::vector<float> source(start+a.span_size()+3,guard),
                           seed(start+b.span_size()+5,guard),
                           coefficients(start+weights.span_size()+3,guard);
        for (std::size_t c=0;c<ic;++c) for (std::size_t y=0;y<iy;++y)
            for (std::size_t x=0;x<ix;++x)
                source[index(a,x,y,c)]=float(int((13*x+7*y+19*c)%31)-15)*.125f;
        auto ha=gpu::allocate<float>(device,source.size(),memory::upload);
        auto hb=gpu::allocate<float>(device,seed.size(),memory::upload);
        auto hw=gpu::allocate<float>(device,coefficients.size(),memory::upload);
        auto da=gpu::allocate<float>(device,source.size(),memory::device);
        auto db=gpu::allocate<float>(device,seed.size(),memory::device);
        auto dw=gpu::allocate<float>(device,coefficients.size(),memory::device);
        auto ra=gpu::allocate<float>(device,source.size(),memory::readback);
        auto rb=gpu::allocate<float>(device,seed.size(),memory::readback);
        auto rw=gpu::allocate<float>(device,coefficients.size(),memory::readback);
        ha.write(source); hb.write(seed);
        device.begin(); gpu::copy(device,ha.view(),da.view()); device.submit();
        const auto input=gpu::field(da.view(start,a.span_size()),a);
        const auto output=gpu::field(db.view(start,b.span_size()),b);
        const auto sample=[&](std::int64_t x,std::int64_t y,std::size_t c) {
            const auto extent_x=static_cast<std::int64_t>(ix),extent_y=static_cast<std::int64_t>(iy);
            if (w.boundary[0]==periodic) x=((x%extent_x)+extent_x)%extent_x;
            if (w.boundary[1]==periodic) y=((y%extent_y)+extent_y)%extent_y;
            if (x<0 || x>=extent_x || y<0 || y>=extent_y) return 0.;
            return double(source[index(a,static_cast<std::size_t>(x),static_cast<std::size_t>(y),c)]);
        };
        for (unsigned generation=0;generation<2;++generation) {
            for (std::size_t c=0;c<oc;++c) for (std::size_t i=0;i<inner;++i)
                coefficients[start+c*weights.row_stride+i]=float(int((7*c+3*i+5*generation)%19)-9)*.125f;
            auto expected=seed;
            for (std::size_t c=0;c<oc;++c) for (std::size_t y=0;y<oy;++y)
                for (std::size_t x=0;x<ox;++x) {
                    double sum=0.;
                    for (std::size_t i=0;i<ic;++i) {
                        if (i/in_group!=c/out_group) continue;
                        for (unsigned j=0;j<ky;++j) for (unsigned k=0;k<kx;++k) {
                            const auto sx=static_cast<std::int64_t>(x)*w.stride[0]+
                                std::int64_t(k)*w.dilation[0]-w.origin[0];
                            const auto sy=static_cast<std::int64_t>(y)*w.stride[1]+
                                std::int64_t(j)*w.dilation[1]-w.origin[1];
                            const auto weight=start+c*weights.row_stride+((i%in_group)*ky+j)*kx+k;
                            sum+=sample(sx,sy,i)*coefficients[weight];
                        }
                    }
                    expected[index(b,x,y,c)]=static_cast<float>(sum);
                }
            hw.write(coefficients);
            device.begin();
            gpu::copy(device,hb.view(),db.view()); gpu::copy(device,hw.view(),dw.view());
            gpu::spatial_contract(device,pipeline,input,dw.matrix(weights,start),output,w);
            gpu::copy(device,db.view(),rb.view()); gpu::copy(device,da.view(),ra.view());
            gpu::copy(device,dw.view(),rw.view()); device.submit();
            auto observed=seed,retained=source,retained_weights=coefficients;
            rb.read(observed); ra.read(retained); rw.read(retained_weights);
            if (observed!=expected || retained!=source || retained_weights!=coefficients)
                throw std::runtime_error("grouped spatial contraction or guard mismatch");
        }
    }
    std::cout << "Spatial contraction: grouped, depthwise multiplier, pointwise, stride, dilation, boundaries and guards passed\n";
}

}

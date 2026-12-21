#pragma once
#include <mathurgy/gpu/spatial.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void qualify_quantized_spatial(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using enum field_boundary;
    auto spatial=device.create_pipeline(gpu::kernel::spatial_contract_i8,shaders);
    auto quant=device.create_pipeline(gpu::kernel::requantize_i8,shaders);
    auto fused=device.create_pipeline(gpu::kernel::spatial_contract_requantize_i8,shaders);
    constexpr std::uint32_t guard=0xdeadbeefu;
    constexpr std::int32_t sentinel=-987654321;
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/4);
    const auto put=[](std::vector<std::uint32_t>& data,std::size_t i,std::int32_t v) {
        const auto shift=unsigned(i%4)*8;
        data[i/4]=(data[i/4]&~(255u<<shift))|((static_cast<std::uint32_t>(v)&255u)<<shift);
    };
    const auto code=[](std::int32_t v,std::uint32_t multiplier,unsigned shift,std::int32_t zero_point) {
        const auto product=std::int64_t(v)*multiplier;
        const auto divisor=std::int64_t(1)<<shift;
        auto q=product/divisor;
        const auto remainder=std::abs(product%divisor);
        if (2*remainder>divisor || (2*remainder==divisor && q%2!=0))
            q+=product<0?-1:1;
        return static_cast<std::int32_t>(std::clamp(q+zero_point,std::int64_t(-128),std::int64_t(127)));
    };
    const auto upload=[&](const auto& values) {
        using T=typename std::decay_t<decltype(values)>::value_type;
        auto h=gpu::allocate<T>(device,values.size(),memory::upload);
        auto d=gpu::allocate<T>(device,values.size(),memory::device);
        h.write(values);
        device.begin(); gpu::copy(device,h.view(),d.view()); device.submit();
        return d;
    };
    // Requantization consumes the whole INT32 domain, not only values
    // produced by spatial contraction.
    const auto verify_quant=[&](auto& input,field_layout a,const std::vector<std::int32_t>& reference,auto record_fused) {
        const auto [nx,ny,nz]=a.extent;
        const auto words=(nx+3)/4;
        const field_layout b{{words,ny,nz},words+3,(words+3)*ny+5};
        std::vector<std::uint32_t> seed(start+b.span_size()+3,guard);
        auto h=gpu::allocate<std::uint32_t>(device,seed.size(),memory::upload);
        auto d=gpu::allocate<std::uint32_t>(device,seed.size(),memory::device);
        auto r=gpu::allocate<std::uint32_t>(device,seed.size(),memory::readback);
        h.write(seed);
        struct scale { std::uint32_t multiplier; unsigned shift; std::int32_t zero_point; };
        constexpr scale scales[]{{1,1,0},{3,3,-7},{1,24,127},{UINT32_MAX,24,-128},{17,0,13}};
        for (auto s:scales) {
            auto expected=seed;
            for (std::size_t z=0;z<nz;++z) for (std::size_t y=0;y<ny;++y)
                for (std::size_t w=0;w<words;++w) {
                    std::uint32_t packed=0;
                    for (unsigned j=0;j<4;++j) if (4*w+j<nx) {
                        const auto value=reference[start+z*a.plane_stride+y*a.row_stride+4*w+j];
                        packed|=(static_cast<std::uint32_t>(code(value,s.multiplier,s.shift,s.zero_point))&255u)<<(8*j);
                    }
                    expected[start+z*b.plane_stride+y*b.row_stride+w]=packed;
                }
            device.begin(); gpu::copy(device,h.view(),d.view());
            gpu::requantize_i8(device,quant,gpu::field(input.view(start,a.span_size()),a),
                gpu::field(d.view(start,b.span_size()),b),s.multiplier,s.shift,s.zero_point);
            gpu::copy(device,d.view(),r.view()); device.submit();
            auto actual=seed; r.read(actual);
            if (actual!=expected) throw std::runtime_error("exact INT8 requantization mismatch");
            if constexpr (!std::is_same_v<decltype(record_fused),std::nullptr_t>) {
                device.begin(); gpu::copy(device,h.view(),d.view());
                record_fused(gpu::field(d.view(start,b.span_size()),b),s.multiplier,s.shift,s.zero_point);
                gpu::copy(device,d.view(),r.view()); device.submit();
                r.read(actual);
                if (actual!=expected) throw std::runtime_error("fused INT8 spatial mismatch");
            }
        }
    };
    {
        constexpr std::int32_t values[]{INT32_MIN,INT32_MAX,-16777217,16777217,-255,-253,-5,-3,-1,
            0,1,3,5,253,255,-256,256,127,-128};
        const field_layout l{{std::size(values),1,1},std::size(values),std::size(values)};
        std::vector<std::int32_t> reference(start+l.span_size()+3,sentinel);
        std::copy(std::begin(values),std::end(values),reference.begin()+start);
        auto input=upload(reference);
        verify_quant(input,l,reference,nullptr);
    }
    for (unsigned groups:{2u,4u}) {
        constexpr std::size_t ix=9,iy=5,ic=4,ox=7,oy=6,oc=8,kx=3,ky=2;
        const gpu::spatial_window window{{3,2},{2,1},{1,2},{2,1},{periodic,zero},groups};
        const auto inner=ic/groups*kx*ky;
        const field_layout a{{ix,iy,ic},ix+2,(ix+2)*iy+3},b{{ox,oy,oc},ox+3,(ox+3)*oy+5};
        const row_major_layout w{oc,inner,inner+1};
        std::vector<std::uint32_t> source(start+(a.span_size()+3)/4+3,guard),
                                   weights(start+(w.span_size()+3)/4+3,guard);
        const auto sample=[](std::size_t x,std::size_t y,std::size_t c) {
            return int((13*x+71*y+43*c)%256)-128;
        };
        const auto weight=[](std::size_t c,std::size_t i) {
            return int((97*c+31*i)%256)-128;
        };
        for (std::size_t c=0;c<ic;++c) for (std::size_t y=0;y<iy;++y)
            for (std::size_t x=0;x<ix;++x)
                put(source,4*start+c*a.plane_stride+y*a.row_stride+x,sample(x,y,c));
        for (std::size_t c=0;c<oc;++c) for (std::size_t i=0;i<inner;++i)
            put(weights,4*start+c*w.row_stride+i,weight(c,i));
        std::vector<std::int32_t> seed(start+b.span_size()+3,sentinel),expected=seed;
        for (std::size_t c=0;c<oc;++c) for (std::size_t y=0;y<oy;++y)
            for (std::size_t x=0;x<ox;++x) {
                std::int64_t sum=0;
                for (std::size_t i=0;i<ic;++i) {
                    if (i/(ic/groups)!=c/(oc/groups)) continue;
                    for (std::size_t j=0;j<ky;++j) for (std::size_t k=0;k<kx;++k) {
                        auto px=std::int64_t(2*x+k)-2,py=std::int64_t(y+2*j)-1;
                        px=(px%std::int64_t(ix)+std::int64_t(ix))%std::int64_t(ix);
                        if (py>=0 && py<std::int64_t(iy))
                            sum+=std::int64_t(sample(std::size_t(px),std::size_t(py),i))*
                                weight(c,((i%(ic/groups))*ky+j)*kx+k);
                    }
                }
                expected[start+c*b.plane_stride+y*b.row_stride+x]=static_cast<std::int32_t>(sum);
            }
        auto da=upload(source),dw=upload(weights);
        auto db=upload(seed);
        auto rb=gpu::allocate<std::int32_t>(device,seed.size(),memory::readback);
        device.begin();
        gpu::spatial_contract_i8(device,spatial,da.view(start,(a.span_size()+3)/4),a,
            dw.view(start,(w.span_size()+3)/4),w,gpu::field(db.view(start,b.span_size()),b),window);
        gpu::copy(device,db.view(),rb.view()); device.submit();
        auto actual=seed; rb.read(actual);
        if (actual!=expected) throw std::runtime_error("exact spatial INT8 accumulator mismatch");
        verify_quant(db,b,expected,[&](auto output,std::uint32_t multiplier,unsigned shift,std::int32_t zero_point) {
            gpu::spatial_contract_requantize_i8(device,fused,da.view(start,(a.span_size()+3)/4),a,
                dw.view(start,(w.span_size()+3)/4),w,output,ox,window,multiplier,shift,zero_point);
        });
    }
    std::cout << "Quantized spatial: exact INT32 accumulation, byte pitches, rounding ties, saturation and guards passed\n";
}

template<class Device>
void qualify_spatial(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using enum field_boundary;
    auto pipeline=device.create_pipeline(gpu::kernel::spatial_contract,shaders);
    auto tiled=device.create_pipeline(gpu::kernel::spatial_contract_tiled,shaders);
    struct fixture {
        std::array<std::size_t,3> input,output;
        gpu::spatial_window window;
    };
    constexpr fixture cases[]{
        {{35,7,6},{19,5,8},{{3,2},{2,1},{1,2},{1,2},{zero,periodic},2}},
        {{9,5,3},{9,5,6},{{3,3},{1,1},{1,1},{1,1},{periodic,periodic},3}},
        {{35,9,4},{37,9,6},{{3,3},{1,1},{1,1},{2,1},{periodic,zero},2}},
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
            if (w.taps==std::array<std::uint32_t,2>{3,3}) {
                device.begin(); gpu::copy(device,hb.view(),db.view());
                gpu::spatial_contract_tiled(device,tiled,input,dw.matrix(weights,start),output,w);
                gpu::copy(device,db.view(),rb.view()); device.submit();
                rb.read(observed);
                if (observed!=expected) throw std::runtime_error("tiled spatial contraction or guard mismatch");
            }
        }
    }
    std::cout << "Spatial contraction: grouped, depthwise multiplier, pointwise, stride, dilation, boundaries and guards passed\n";
    qualify_quantized_spatial(device,shaders);
}

}

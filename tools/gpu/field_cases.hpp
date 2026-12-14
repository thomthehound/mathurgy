#pragma once
#include <mathurgy/gpu/field.hpp>
#include <mathurgy/gpu/storage.hpp>
#include "spectral_cases.hpp"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void qualify_field(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using enum field_boundary;
    auto lap=device.create_pipeline(gpu::kernel::negative_laplacian,shaders);
    constexpr float guard=-12345.f;
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    constexpr std::array<std::size_t,3> shapes[]{{1,1,1},{2,1,1},{65,1,1},{33,7,1},{35,9,5},{7,3,2}};
    constexpr std::array<field_boundary,3> modes[]{{periodic,periodic,periodic},
        {zero,zero,zero},{periodic,zero,periodic}};
    constexpr std::array<float,3> weights{.75f,1.25f,2.f};
    for (auto shape:shapes) {
        const auto [nx,ny,nz]=shape;
        const field_layout a{shape,nx+3,(nx+3)*ny+5},b{shape,nx+7,(nx+7)*ny+9};
        const auto index=[](field_layout l,std::size_t x,std::size_t y,std::size_t z) {
            return x+y*l.row_stride+z*l.plane_stride;
        };
        std::vector<float> source(start+a.span_size()+3,guard),seed(start+b.span_size()+5,guard);
        auto hs=gpu::allocate<float>(device,source.size(),memory::upload);
        auto hg=gpu::allocate<float>(device,seed.size(),memory::upload);
        auto ds=gpu::allocate<float>(device,source.size(),memory::device);
        auto dd=gpu::allocate<float>(device,seed.size(),memory::device);
        auto rs=gpu::allocate<float>(device,source.size(),memory::readback);
        auto rd=gpu::allocate<float>(device,seed.size(),memory::readback);
        const auto in=gpu::field(ds.view(start,a.span_size()),a);
        const auto out=gpu::field(dd.view(start,b.span_size()),b);
        hg.write(seed);
        for (auto boundary:modes) for (unsigned repetition=0;repetition<2;++repetition) {
            for (std::size_t z=0;z<nz;++z)
                for (std::size_t y=0;y<ny;++y)
                    for (std::size_t x=0;x<nx;++x)
                        source[start+index(a,x,y,z)]=repetition?2.f:
                            float(int((13*x+7*y+19*z)%31)-15)*.125f;
            const auto sample=[&](std::array<std::ptrdiff_t,3> q) -> double {
                for (unsigned d=0;d<3;++d) {
                    const auto n=static_cast<std::ptrdiff_t>(shape[d]);
                    if (q[d]<0 || q[d]>=n) {
                        if (boundary[d]==zero) return 0.0;
                        q[d]=(q[d]+n)%n;
                    }
                }
                return source[start+index(a,q[0],q[1],q[2])];
            };
            auto expected=seed;
            for (std::size_t z=0;z<nz;++z)
                for (std::size_t y=0;y<ny;++y)
                    for (std::size_t x=0;x<nx;++x) {
                        const std::array<std::ptrdiff_t,3> q{static_cast<std::ptrdiff_t>(x),
                            static_cast<std::ptrdiff_t>(y),static_cast<std::ptrdiff_t>(z)};
                        double v=0.0;
                        for (unsigned d=0;d<3;++d) {
                            auto lo=q,hi=q; --lo[d]; ++hi[d];
                            v+=weights[d]*(2*sample(q)-sample(lo)-sample(hi));
                        }
                        expected[start+index(b,x,y,z)]=static_cast<float>(v);
                    }
            hs.write(source);
            device.begin();
            gpu::copy(device,hs.view(),ds.view()); gpu::copy(device,hg.view(),dd.view());
            gpu::negative_laplacian(device,lap,in,out,weights,boundary);
            gpu::copy(device,dd.view(),rd.view()); gpu::copy(device,ds.view(),rs.view());
            device.submit();
            auto observed=seed,retained=source;
            rd.read(observed); rs.read(retained);
            // Dyadic operands and weights make this reference exactly representable.
            if (observed!=expected || retained!=source)
                throw std::runtime_error("field Laplacian or storage guard mismatch");
        }
    }
    std::cout << "Field Laplacian: pitched extents, boundaries, singleton axes, reuse and guards passed\n";
    qualify_discrete_poisson(device,shaders);
}

}

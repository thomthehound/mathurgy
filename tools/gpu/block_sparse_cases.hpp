#pragma once
#include <mathurgy/gpu/block_csr.hpp>
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <array>
#include <filesystem>
#include <iostream>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void qualify_block_sparse(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    auto block=device.create_pipeline(gpu::kernel::block_spmm,shaders);
    auto scalar=device.create_pipeline(gpu::kernel::csr_spmm,shaders);
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto dense=gpu::make_gemm_pipelines(device,shaders,fill);
    constexpr float guard=-12345.f;
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/4);
    const auto upload=[&](const auto& values) {
        using T=typename std::decay_t<decltype(values)>::value_type;
        auto h=gpu::allocate<T>(device,values.size(),memory::upload);
        auto d=gpu::allocate<T>(device,values.size(),memory::device);
        if (!values.empty()) {
            h.write(values);
            device.begin(); gpu::copy(device,h.view(),d.view()); device.submit();
        }
        return d;
    };
    constexpr unsigned block_rows=4,block_cols=5;
    const std::vector<std::uint32_t> offsets{0,3,3,4,7},indices{3,0,3,4,2,1,0};
    gpu::validate_csr(block_rows,block_cols,offsets,indices);
    auto off=upload(offsets),idx=upload(indices);
    auto empty_off=upload(std::vector<std::uint32_t>(block_rows+1));
    for (auto shape:{std::array{1u,1u,1u},std::array{4u,8u,35u},
                    std::array{7u,3u,67u},std::array{16u,16u,129u}}) {
        const auto [height,width,n]=shape;
        const unsigned m=block_rows*height,k=block_cols*width;
        const row_major_layout al{m,k,k+3},bl{k,n,n+5},cl{m,n,n+7};
        const gpu::block_csr_topology topology(block_cols,height,width,off.view(),idx.view());
        const gpu::block_csr_topology empty(block_cols,height,width,empty_off.view(),idx.view(0,0));
        std::vector<float> rhs(start+bl.span_size()+3,guard),seed(start+cl.span_size()+5,guard);
        for (unsigned i=0;i<k;++i) for (unsigned j=0;j<n;++j)
            rhs[start+i*bl.row_stride+j]=float(int((5*i+3*j)%17)-8)*.125f;
        auto b=upload(rhs),c=upload(seed);
        auto hc=gpu::allocate<float>(device,seed.size(),memory::upload);
        auto rc=gpu::allocate<float>(device,seed.size(),memory::readback);
        hc.write(seed);
        const auto bview=b.matrix(bl,start),cview=c.matrix(cl,start);
        std::vector<float> values(start+topology.coefficient_count()+3,guard);
        auto hv=gpu::allocate<float>(device,values.size(),memory::upload);
        auto dv=gpu::allocate<float>(device,values.size(),memory::device);
        const auto verify=[&](const auto& expected,auto record) {
            device.begin();
            gpu::copy(device,hc.view(),c.view());
            record();
            gpu::copy(device,c.view(),rc.view()); device.submit();
            auto observed=seed; rc.read(observed);
            if (observed!=expected) throw std::runtime_error("block sparse contraction or guard mismatch");
        };
        for (unsigned repetition=0;repetition<2;++repetition) {
            std::vector<float> a(start+al.span_size()+3,guard);
            for (unsigned i=0;i<m;++i)
                std::fill_n(a.begin()+start+i*al.row_stride,k,0.f);
            for (unsigned r=0;r<block_rows;++r)
                for (unsigned q=offsets[r];q<offsets[r+1];++q)
                    for (unsigned i=0;i<height;++i)
                        for (unsigned j=0;j<width;++j) {
                            const float v=float(int((13*q+5*i+7*j+3*repetition)%19)-9)*.125f;
                            values[start+(q*height+i)*width+j]=v;
                            a[start+(r*height+i)*al.row_stride+indices[q]*width+j]+=v;
                        }
            hv.write(values);
            device.begin(); gpu::copy(device,hv.view(),dv.view()); device.submit();
            auto expected=seed;
            std::vector<std::uint32_t> scalar_offsets{0},scalar_indices;
            std::vector<float> scalar_values;
            for (unsigned i=0;i<m;++i) {
                for (unsigned p=0;p<k;++p) {
                    const float v=a[start+i*al.row_stride+p];
                    if (v!=0) { scalar_indices.push_back(p); scalar_values.push_back(v); }
                }
                scalar_offsets.push_back(static_cast<std::uint32_t>(scalar_indices.size()));
                for (unsigned j=0;j<n;++j) {
                    double sum=0.;
                    for (unsigned p=0;p<k;++p)
                        sum+=double(a[start+i*al.row_stride+p])*rhs[start+p*bl.row_stride+j];
                    expected[start+i*cl.row_stride+j]=float(sum);
                }
            }
            gpu::validate_csr(m,k,scalar_offsets,scalar_indices);
            auto da=upload(a),sv=upload(scalar_values);
            auto so=upload(scalar_offsets),si=upload(scalar_indices);
            const gpu::csr_view csr(k,so.view(),si.view(),sv.view());
            verify(expected,[&] {
                gpu::block_spmm(device,block,fill,topology,dv.view(start,topology.coefficient_count()),bview,cview);
            });
            verify(expected,[&] { gpu::gemm(device,dense,da.matrix(al,start),bview,cview); });
            verify(expected,[&] { gpu::spmm(device,scalar,fill,csr,bview,cview); });
        }
        auto expected=seed;
        for (unsigned i=0;i<m;++i) std::fill_n(expected.begin()+start+i*cl.row_stride,n,0.f);
        verify(expected,[&] { gpu::block_spmm(device,block,fill,empty,dv.view(0,0),bview,cview); });
    }
    std::cout << "Block sparse SpMM: rectangular blocks, repeated topology refresh, duplicate blocks, empty rows, dense/CSR agreement and guards passed\n";
}

}

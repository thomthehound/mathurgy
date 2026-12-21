#pragma once
#include <mathurgy/gpu/attention.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void qualify_attention(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    constexpr float guard=-12345.f;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto softmax=device.create_pipeline(gpu::kernel::masked_softmax_fp32,shaders);
    auto tiled=device.create_pipeline(gpu::kernel::attention_tiled,shaders);
    auto evaluate=device.create_pipeline(gpu::kernel::attention_partials,shaders);
    auto merge=device.create_pipeline(gpu::kernel::attention_merge,shaders);
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    const auto start=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    const auto upload=[&](const auto& data) {
        using T=typename std::decay_t<decltype(data)>::value_type;
        auto host=gpu::allocate<T>(device,data.size(),memory::upload);
        auto resident=gpu::allocate<T>(device,data.size(),memory::device);
        host.write(data);
        device.begin(); gpu::copy(device,host.view(),resident.view()); device.submit();
        return resident;
    };
    for (auto [rows,cols,width,channels]:{std::array{0u,7u,3u,5u},std::array{7u,0u,3u,5u},
          std::array{1u,1u,1u,1u},std::array{17u,31u,7u,13u},
          std::array{33u,129u,33u,17u},std::array{65u,257u,64u,65u},
          std::array{10u,513u,33u,131u}}) {
        const row_major_layout ql{rows,width,width+3},kl{cols,width,width+5},
            vl{cols,channels,channels+7},pl{rows,cols,cols+3},ol{rows,channels,channels+5};
        const auto seed=[&](row_major_layout l) {
            return std::vector<float>(start+l.span_size()+3,guard);
        };
        auto q=seed(ql),k=seed(kl),v=seed(vl),p=seed(pl),o=seed(ol);
        std::vector<std::uint32_t> mask(start+2*rows+3,UINT32_MAX);
        for (unsigned i=0;i<rows;++i) {
            for (unsigned j=0;j<width;++j)
                q[start+i*ql.row_stride+j]=j==0?(i%2?32.f:-32.f):float(int((i*7+j*3)%17)-8)/8.f;
            unsigned first=0,last=cols;
            if (rows>1) switch (i%5) {
                case 0: first=last=cols/2; break;
                case 1: last=std::min(cols,i+1); break;
                case 2: first=cols/3; last=std::min(cols,first+7); break;
                case 3: first=cols?cols-1:0; break;
                default: break;
            }
            mask[start+2*i]=first; mask[start+2*i+1]=last;
        }
        for (unsigned i=0;i<cols;++i) {
            for (unsigned j=0;j<width;++j)
                k[start+i*kl.row_stride+j]=j==0?32.f+float(i%7)/32.f+(cols==513 && i>=480?16.f:0.f):
                    float(int((i*11+j*5)%19)-9)/8.f;
            for (unsigned j=0;j<channels;++j)
                v[start+i*vl.row_stride+j]=float(int((i*13+j*7)%29)-14)/8.f;
        }
        const float scale=width==64?0.125f:1.f;
        std::vector<double> reference_p(std::size_t(rows)*cols),reference_o(std::size_t(rows)*channels);
        for (unsigned i=0;i<rows;++i) {
            const unsigned first=mask[start+2*i],last=mask[start+2*i+1];
            if (first==last) continue;
            double maximum=-std::numeric_limits<double>::infinity();
            for (unsigned j=first;j<last;++j) {
                double score=0.;
                for (unsigned c=0;c<width;++c)
                    score+=double(q[start+i*ql.row_stride+c])*k[start+j*kl.row_stride+c];
                auto& x=reference_p[std::size_t(i)*cols+j];
                x=score*scale; maximum=std::max(maximum,x);
            }
            double sum=0.;
            for (unsigned j=first;j<last;++j) {
                auto& x=reference_p[std::size_t(i)*cols+j];
                x=std::exp(x-maximum); sum+=x;
            }
            for (unsigned j=first;j<last;++j) {
                auto& x=reference_p[std::size_t(i)*cols+j]; x/=sum;
                for (unsigned c=0;c<channels;++c)
                    reference_o[std::size_t(i)*channels+c]+=x*v[start+j*vl.row_stride+c];
            }
        }
        auto dq=upload(q),dk=upload(k),dv=upload(v),dp=upload(p),dout=upload(o);
        auto dm=upload(mask);
        auto rp=gpu::allocate<float>(device,p.size(),memory::readback);
        auto ro=gpu::allocate<float>(device,o.size(),memory::readback);
        device.begin();
        gpu::attention_materialized(device,gemm,softmax,scale,dq.matrix(ql,start),dk.matrix(kl,start),
            dv.matrix(vl,start),dm.view(start,2*rows),dp.matrix(pl,start),dout.matrix(ol,start));
        gpu::copy(device,dp.view(),rp.view()); gpu::copy(device,dout.view(),ro.view());
        device.submit();
        std::vector<float> actual_p(p.size()),actual_o(o.size());
        rp.read(actual_p); ro.read(actual_o);
        const auto verify=[&](const auto& actual,auto expected_guard,row_major_layout l,const auto& ref,
                              double bound) {
            double error=0.;
            for (unsigned i=0;i<l.rows;++i) for (unsigned j=0;j<l.cols;++j) {
                const auto index=start+i*l.row_stride+j;
                const double expected=ref[std::size_t(i)*l.cols+j];
                const double delta=std::abs(double(actual[index])-expected);
                if (!(delta<=bound)) throw std::runtime_error("attention reference mismatch");
                error=std::max(error,delta); expected_guard[index]=actual[index];
            }
            if (actual!=expected_guard) throw std::runtime_error("attention guard mismatch");
            return error;
        };
        const double pe=verify(actual_p,p,pl,reference_p,2e-5);
        const double oe=verify(actual_o,o,ol,reference_o,3e-5);
        for (unsigned i=0;i<rows;++i) {
            const unsigned first=mask[start+2*i],last=mask[start+2*i+1];
            double sum=0.;
            for (unsigned j=0;j<cols;++j) {
                const float x=actual_p[start+i*pl.row_stride+j];
                if (!(x>=0.f) || ((j<first || j>=last) && x!=0.f))
                    throw std::runtime_error("attention probability mask mismatch");
                sum+=x;
            }
            if (first==last) {
                for (unsigned c=0;c<channels;++c)
                    if (actual_o[start+i*ol.row_stride+c]!=0.f)
                        throw std::runtime_error("attention empty row mismatch");
            } else if (std::abs(sum-1.)>2e-6) throw std::runtime_error("attention normalization mismatch");
        }
        std::cout << "Materialized attention: " << rows << " queries, " << cols << " keys, width "
                  << width << ", values " << channels << ", probability error " << pe
                  << ", output error " << oe << '\n';

        auto tiled_output=upload(o);
        device.begin();
        gpu::attention_tiled(device,tiled,fill,scale,dq.matrix(ql,start),dk.matrix(kl,start),
            dv.matrix(vl,start),dm.view(start,2*rows),tiled_output.matrix(ol,start));
        gpu::copy(device,tiled_output.view(),ro.view());
        device.submit();
        ro.read(actual_o);
        const double te=verify(actual_o,o,ol,reference_o,3e-5);
        for (unsigned i=0;i<rows;++i)
            if (mask[start+2*i]==mask[start+2*i+1])
                for (unsigned c=0;c<channels;++c)
                    if (actual_o[start+i*ol.row_stride+c]!=0.f)
                        throw std::runtime_error("tiled attention empty row mismatch");
        std::cout << "Tiled attention: " << rows << " queries, " << cols << " keys, width "
                  << width << ", values " << channels << ", output error " << te << '\n';

        const auto compact=gpu::attention_partial_layout(rows,cols,channels);
        const row_major_layout partial_layout{compact.rows,compact.cols,compact.cols+5};
        const auto partial_seed=seed(partial_layout);
        auto partials=upload(partial_seed);
        auto partial_read=gpu::allocate<float>(device,partial_seed.size(),memory::readback);
        auto split_output=upload(o);
        device.begin();
        gpu::attention_split(device,evaluate,merge,fill,scale,dq.matrix(ql,start),dk.matrix(kl,start),
            dv.matrix(vl,start),dm.view(start,2*rows),partials.matrix(partial_layout,start),
            split_output.matrix(ol,start));
        gpu::copy(device,split_output.view(),ro.view());
        gpu::copy(device,partials.view(),partial_read.view());
        device.submit();
        ro.read(actual_o);
        const double se=verify(actual_o,o,ol,reference_o,3e-5);
        std::vector<float> observed(partial_seed.size()); partial_read.read(observed);
        auto expected_guard=partial_seed;
        const unsigned partitions=(cols+255)/256;
        for (unsigned i=0;i<rows;++i) {
            const unsigned count=(mask[start+2*i+1]-mask[start+2*i]+255)/256;
            if (!count)
                for (unsigned c=0;c<channels;++c)
                    if (actual_o[start+i*ol.row_stride+c]!=0.f)
                        throw std::runtime_error("split attention empty row mismatch");
            for (unsigned j=0;j<count;++j) {
                const auto base=start+(i*partitions+j)*partial_layout.row_stride;
                if (!(std::isfinite(observed[base+channels]) &&
                      observed[base+channels+1]>=1.f && observed[base+channels+1]<=256.0001f))
                    throw std::runtime_error("split attention normalization state mismatch");
                for (unsigned c=0;c<partial_layout.cols;++c) expected_guard[base+c]=observed[base+c];
            }
        }
        if (observed!=expected_guard) throw std::runtime_error("split attention partial guard mismatch");
        std::cout << "Split attention: " << rows << " queries, " << cols << " keys, width "
                  << width << ", values " << channels << ", output error " << se << '\n';
    }
}

}

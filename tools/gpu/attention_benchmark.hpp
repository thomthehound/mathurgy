#pragma once
#include <mathurgy/gpu/attention.hpp>

namespace mathurgy::qualification {

enum class attention_study { full, single, frontier };

template<class Device>
void benchmark_attention(Device& device,const std::filesystem::path& shaders,attention_study study) {
    const bool single_only=study!=attention_study::full, frontier=study==attention_study::frontier;
    using gpu::memory;
    constexpr float guard=-12345.f;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto softmax=device.create_pipeline(gpu::kernel::masked_softmax_fp32,shaders);
    auto tiled=device.create_pipeline(gpu::kernel::attention_tiled,shaders);
    auto evaluate=device.create_pipeline(gpu::kernel::attention_partials,shaders);
    auto merge=device.create_pipeline(gpu::kernel::attention_merge,shaders);
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    for (auto [rows,cols,width,channels]:{
            std::array{1u,4096u,64u,64u},std::array{64u,1024u,64u,64u},
            std::array{256u,1024u,64u,64u},std::array{512u,512u,64u,64u},
            std::array{1024u,1024u,64u,64u},std::array{257u,513u,33u,131u}}) {
        if (single_only && rows!=1) continue;
        const row_major_layout ql{rows,width},kl{cols,width},vl{cols,channels},
            pl{rows,cols},ol{rows,channels};
        const float scale=1.f/std::sqrt(float(width));
        const auto fixture=[](std::size_t count,unsigned salt) {
            std::vector<float> data(count);
            for (std::size_t i=0;i<count;++i) {
                std::uint32_t bits=static_cast<std::uint32_t>(i)*0x9e3779b9u+salt;
                bits^=bits>>16;
                bits*=0x85ebca6bu;
                bits^=bits>>13;
                data[i]=float(int(bits%257)-128)/64.f;
            }
            return data;
        };
        const auto q=fixture(ql.span_size(),11),k=fixture(kl.span_size(),23),
            v=fixture(vl.span_size(),47);
        auto dq=foundation_upload(device,q),dk=foundation_upload(device,k),
            dv=foundation_upload(device,v);
        auto output=gpu::allocate<float>(device,ol.span_size()+3,memory::device);
        auto read=gpu::allocate<float>(device,output.size(),memory::readback);
        std::vector<float> actual(output.size());
        for (unsigned mask=0;mask<3;++mask) {
            std::vector<std::uint32_t> intervals(2*rows);
            std::vector<double> expected(ol.span_size()), scores(cols);
            for (unsigned row=0;row<rows;++row) {
                const unsigned last=mask==0?cols:cols-rows+row+1;
                const unsigned first=mask==2 && last>64?last-64:0;
                intervals[2*row]=first; intervals[2*row+1]=last;
                double peak=-std::numeric_limits<double>::infinity();
                for (unsigned key=first;key<last;++key) {
                    double dot=0.;
                    for (unsigned i=0;i<width;++i)
                        dot+=double(q[row*width+i])*k[key*width+i];
                    scores[key]=dot*scale;
                    peak=std::max(peak,scores[key]);
                }
                double total=0.;
                for (unsigned key=first;key<last;++key) {
                    scores[key]=std::exp(scores[key]-peak); total+=scores[key];
                }
                for (unsigned key=first;key<last;++key) {
                    const double weight=scores[key]/total;
                    for (unsigned c=0;c<channels;++c)
                        expected[row*channels+c]+=weight*v[key*channels+c];
                }
            }
            auto dm=foundation_upload(device,intervals);
            const auto partial_layout=gpu::attention_partial_layout(rows,cols,channels);
            const auto verify_output=[&] {
                for (std::size_t i=0;i<expected.size();++i)
                    if (!(std::abs(double(actual[i])-expected[i])<=3e-5))
                        throw std::runtime_error("attention benchmark reference mismatch");
                for (std::size_t i=expected.size();i<actual.size();++i)
                    if (actual[i]!=guard) throw std::runtime_error("attention benchmark guard mismatch");
            };
            if (!frontier) for (unsigned schedule=0;schedule<3;++schedule) {
                auto probabilities=gpu::allocate<float>(device,schedule==0?pl.span_size():0,memory::device);
                auto partials=gpu::allocate<float>(device,schedule==2?partial_layout.span_size():0,memory::device);
                foundation_samples(device,schedule==0?"attention_materialized":schedule==1?"attention_tiled":"attention_split",
                    rows,cols,width,4*channels+mask,[&] {
                        device.begin();
                        gpu::fill32(device,fill,output.view(),guard);
                        device.submit();
                    },[&] {
                        if (schedule==0)
                            gpu::attention_materialized(device,gemm,softmax,scale,dq.matrix(ql),dk.matrix(kl),
                                dv.matrix(vl),dm.view(),probabilities.matrix(pl),output.matrix(ol));
                        else if (schedule==1)
                            gpu::attention_tiled(device,tiled,fill,scale,dq.matrix(ql),dk.matrix(kl),
                                dv.matrix(vl),dm.view(),output.matrix(ol));
                        else gpu::attention_split(device,evaluate,merge,fill,scale,dq.matrix(ql),dk.matrix(kl),
                                dv.matrix(vl),dm.view(),partials.matrix(partial_layout),output.matrix(ol));
                    },[&] {
                        device.begin(); gpu::copy(device,output.view(),read.view()); device.submit();
                        read.read(actual);
                        verify_output();
                        return 0u;
                    });
            }
            if (single_only) {
                constexpr unsigned jobs=8;
                std::vector<decltype(output)> outputs,workspaces,readbacks;
                for (unsigned i=0;i<jobs;++i) {
                    outputs.push_back(gpu::allocate<float>(device,output.size(),memory::device));
                    workspaces.push_back(gpu::allocate<float>(device,partial_layout.span_size(),memory::device));
                    readbacks.push_back(gpu::allocate<float>(device,output.size(),memory::readback));
                }
                const auto prepare=[&] {
                    device.begin();
                    for (unsigned i=0;i<jobs;++i) {
                        gpu::fill32(device,fill,outputs[i].view(),guard);
                        gpu::fill32(device,fill,workspaces[i].view(),guard);
                    }
                    device.submit();
                };
                const auto verify=[&] {
                    device.begin();
                    for (unsigned i=0;i<jobs;++i) gpu::copy(device,outputs[i].view(),readbacks[i].view());
                    device.submit();
                    for (unsigned i=0;i<jobs;++i) {
                        readbacks[i].read(actual);
                        verify_output();
                    }
                    return 0u;
                };
                if (frontier) {
                    using Buffer=std::remove_pointer_t<decltype(&output.native())>;
                    std::vector<gpu::attention_split_job<Buffer>> chains;
                    std::array<Buffer*,jobs> reads;
                    for (unsigned i=0;i<jobs;++i) {
                        chains.emplace_back(scale,dq.matrix(ql),dk.matrix(kl),dv.matrix(vl),
                            dm.view(),workspaces[i].matrix(partial_layout),outputs[i].matrix(ol));
                        reads[i]=&workspaces[i].native();
                    }
                    for (unsigned order=0;order<3;++order)
                        foundation_samples(device,order==0?"attention_frontier_interleaved":
                            order==1?"attention_frontier_grouped":"attention_frontier_batched",
                            rows,cols,jobs,4*channels+mask,prepare,[&] {
                                if (!order) for (const auto& chain:chains) {
                                    chain.record_partials(device,evaluate);
                                    chain.record_merge(device,merge,fill);
                                } else {
                                    for (const auto& chain:chains) chain.record_partials(device,evaluate);
                                    if (order==2) device.prepare_reads(reads);
                                    for (const auto& chain:chains) chain.record_merge(device,merge,fill);
                                }
                            },verify);
                } else foundation_samples(device,"attention_split_batch",rows,cols,jobs,4*channels+mask,
                    prepare,[&] {
                        for (unsigned i=0;i<jobs;++i)
                            gpu::attention_split(device,evaluate,merge,fill,scale,dq.matrix(ql),dk.matrix(kl),
                                dv.matrix(vl),dm.view(),workspaces[i].matrix(partial_layout),outputs[i].matrix(ol));
                    },verify);
            }
        }
    }
}

}

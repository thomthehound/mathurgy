#pragma once
#include <mathurgy/gpu/overlap_add.hpp>
#include <mathurgy/gpu/fill.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

namespace mathurgy::qualification {

template<class Device,class Pipeline>
void qualify_overlap_add(Device& device,const std::filesystem::path& shaders,Pipeline& fill) {
    using gpu::memory;
    constexpr float guard=-12345.f;
    const auto alignment=std::max<std::size_t>(1,device.storage_alignment()/sizeof(float));
    const auto aligned=[&](std::size_t n) { return (n+alignment-1)/alignment*alignment; };
    auto add=device.create_pipeline(gpu::kernel::overlap_add,shaders);
    auto retire=device.create_pipeline(gpu::kernel::overlap_retire,shaders);
    const auto upload=[&](const std::vector<float>& data) {
        auto host=gpu::allocate<float>(device,data.size(),memory::upload);
        auto resident=gpu::allocate<float>(device,data.size(),memory::device);
        host.write(data);
        device.begin(); gpu::copy(device,host.view(),resident.view()); device.submit();
        return resident;
    };
    for (auto [length,hop,frames]:{std::array{1u,1u,17u},std::array{17u,5u,129u},
                                   std::array{31u,31u,17u},std::array{257u,64u,129u}}) {
        const unsigned tail=length-hop, first_tail=std::min(tail,hop);
        const unsigned last_tail=tail-first_tail;
        const unsigned total=(frames-1)*hop+length;
        const auto stride=aligned(length), block=aligned(3*std::max(hop,tail));
        const row_major_layout sl{length,2,4};
        const std::vector<float> state_seed(alignment+sl.span_size()+3,guard);
        const std::vector<float> output_seed(alignment+(frames+2)*block+3,guard);
        std::array states{upload(state_seed),upload(state_seed)};
        std::array outputs{upload(output_seed),upload(output_seed)};
        std::vector<float> samples(2*frames*stride,guard),weights(samples.size(),guard);
        std::array<std::vector<double>,2> numerators,coverages;
        for (unsigned stream=0;stream<2;++stream) {
            numerators[stream].resize(total); coverages[stream].resize(total);
            for (unsigned f=0;f<frames;++f) for (unsigned i=0;i<length;++i) {
                const auto index=(stream*frames+f)*stride+i;
                const unsigned time=f*hop+i;
                const float x=float(int((i*13+f*7+stream*11)%41)-20)/8.f;
                const float w=time%11==0?0.f:float((i*3+f+stream*5)%9)/8.f;
                samples[index]=x; weights[index]=w;
                numerators[stream][time]+=double(x)*w; coverages[stream][time]+=w;
            }
        }
        auto x=upload(samples),win=upload(weights);
        auto state_read=gpu::allocate<float>(device,state_seed.size(),memory::readback);
        auto output_read=gpu::allocate<float>(device,output_seed.size(),memory::readback);
        device.begin();
        for (auto& state:states) gpu::fill32(device,fill,state.matrix(sl,alignment),0.f);
        device.submit();
        std::array<unsigned,2> heads{};
        for (unsigned f=0;f<frames;) {
            device.begin();
            const unsigned end=std::min(frames,f+16);
            for (;f<end;++f) for (unsigned stream=0;stream<2;++stream) {
                const auto index=(stream*frames+f)*stride;
                gpu::overlap_add(device,add,x.view(index,length),win.view(index,length),
                    states[stream].matrix(sl,alignment),heads[stream],
                    outputs[stream].matrix({hop,2,3},alignment+f*block));
                heads[stream]=(heads[stream]+hop)%length;
            }
            device.submit();
        }
        device.begin();
        for (unsigned stream=0;stream<2;++stream) {
            if (first_tail) {
                gpu::overlap_retire(device,retire,states[stream].matrix(sl,alignment),heads[stream],
                    outputs[stream].matrix({first_tail,2,3},alignment+frames*block));
                heads[stream]=(heads[stream]+first_tail)%length;
            }
            if (last_tail) gpu::overlap_retire(device,retire,states[stream].matrix(sl,alignment),heads[stream],
                outputs[stream].matrix({last_tail,2,3},alignment+(frames+1)*block));
        }
        device.submit();
        double max_error=0.;
        unsigned uncovered=0;
        for (unsigned stream=0;stream<2;++stream) {
            device.begin();
            gpu::copy(device,states[stream].view(),state_read.view());
            gpu::copy(device,outputs[stream].view(),output_read.view());
            device.submit();
            std::vector<float> observed(output_seed.size()),remaining(state_seed.size());
            output_read.read(observed); state_read.read(remaining);
            auto expected_state=state_seed;
            for (unsigned i=0;i<length;++i)
                expected_state[alignment+i*sl.row_stride]=expected_state[alignment+i*sl.row_stride+1]=0.f;
            if (remaining!=expected_state) throw std::runtime_error("overlap-add state retirement or guard mismatch");
            auto expected_output=output_seed;
            unsigned time=0;
            for (unsigned f=0;f<frames+2;++f) {
                const unsigned count=f<frames?hop:f==frames?first_tail:last_tail;
                for (unsigned i=0;i<count;++i,++time) {
                    const auto index=alignment+f*block+3*i;
                    const auto weight=coverages[stream][time];
                    const double expected=weight?numerators[stream][time]/weight:0.;
                    const double error=std::abs(double(observed[index])-expected);
                    if (!(error<=2e-6) || observed[index+1]!=static_cast<float>(weight))
                        throw std::runtime_error("overlap-add normalization or coverage mismatch");
                    max_error=std::max(max_error,error);
                    if (!weight) ++uncovered;
                    expected_output[index]=observed[index];
                    expected_output[index+1]=observed[index+1];
                }
            }
            if (time!=total || observed!=expected_output)
                throw std::runtime_error("overlap-add output extent or guard mismatch");
        }
        if (!uncovered) throw std::runtime_error("overlap-add fixture lacks uncovered samples");
        std::cout << "Weighted overlap-add: length " << length << ", hop " << hop << ", "
                  << frames << " frames per stream, " << uncovered << " uncovered samples, "
                  << "maximum error " << max_error << ", independent state and tail retirement passed\n";
    }
}

}

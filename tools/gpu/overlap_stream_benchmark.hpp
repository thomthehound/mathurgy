#pragma once
#include <mathurgy/gpu/overlap_add.hpp>
#include <mathurgy/gpu/fill.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <array>
#include <chrono>
#include <cstring>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void benchmark_overlap_stream(Device& device,const std::filesystem::path& shaders) {
    using gpu::memory;
    using clock=std::chrono::steady_clock;
    using Buffer=decltype(device.allocate(std::size_t{},memory::device));
    constexpr unsigned streams=2,frames=128,jobs=streams*(frames+3);
    const auto ms=[](auto d) { return std::chrono::duration<double,std::milli>(d).count(); };
    auto add=device.create_pipeline(gpu::kernel::overlap_add,shaders);
    auto retire=device.create_pipeline(gpu::kernel::overlap_retire,shaders);
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "operation,rows,cols,inner,variant,sample,device_bytes,host_result_bytes,copy_bytes,host_result_placement,record_ms,submit_ms,wait_ms,wall_ms,host_read_ms\n";
    for (unsigned length:{256u,4096u,65536u}) {
        const unsigned hop=length/4, total=(frames+3)*hop;
        const std::size_t bytes=std::size_t(length)*sizeof(float), result_bytes=std::size_t(hop)*2*sizeof(float);
        const row_major_layout sl{length,2}, ol{hop,2};
        std::array states{device.allocate(2*bytes,memory::device),device.allocate(2*bytes,memory::device)};
        auto final_state=gpu::allocate<float>(device,2*length,memory::readback);
        std::vector<float> remaining(2*length);
        for (bool direct:{false,true}) for (unsigned capacity:{1u,2u,4u}) {
            struct slot {
                Buffer upload_x,upload_w,x,w,output;
                std::optional<Buffer> readback;
                std::uint64_t completion=0;
            };
            std::vector<slot> slots; slots.reserve(capacity);
            for (unsigned i=0;i<capacity;++i) {
                slots.push_back({device.allocate(bytes,memory::upload),device.allocate(bytes,memory::upload),
                    device.allocate(bytes,memory::device),device.allocate(bytes,memory::device),
                    device.allocate(result_bytes,direct?memory::host_visible:memory::device),{}});
                if (!direct) slots.back().readback.emplace(device.allocate(result_bytes,memory::readback));
            }
            auto& host=direct?slots.front().output:*slots.front().readback;
            const auto placement=[&] {
                if constexpr (requires { host.memory_type_index(); })
                    return std::string("vk:")+std::to_string(host.memory_type_index());
                else return std::string(direct?"d3d12:write_back":"d3d12:readback");
            }();
            for (unsigned sample=0;sample<4;++sample) {
                std::vector<float> xs(std::size_t(streams)*frames*length),ws(xs.size());
                std::array<std::vector<double>,streams> numerator,coverage;
                std::array<std::vector<float>,streams> sink;
                for (unsigned s=0;s<streams;++s) {
                    numerator[s].resize(total); coverage[s].resize(total); sink[s].resize(2*total);
                    for (unsigned f=0;f<frames;++f) for (unsigned i=0;i<length;++i) {
                        const auto index=(std::size_t(s)*frames+f)*length+i;
                        const auto time=f*hop+i;
                        const float x=float(int((13*i+7*f+11*s+3*sample)%41)-20)/8.f;
                        const float w=time%11==0?0.f:float((3*i+f+5*s+sample)%9)/8.f;
                        xs[index]=x; ws[index]=w;
                        numerator[s][time]+=double(x)*w; coverage[s][time]+=w;
                    }
                }
                device.begin();
                for (auto& state:states)
                    gpu::fill32(device,fill,gpu::matrix<float>(state,sl),0.f);
                device.submit();
                clock::duration recording{},submitting{},waiting{},reading{};
                const auto consume=[&](unsigned j) {
                    auto& slot=slots[j%capacity];
                    auto phase=clock::now();
                    device.wait(slot.completion);
                    waiting+=clock::now()-phase;
                    const unsigned s=j%streams,f=j/streams;
                    auto target=std::span(sink[s]).subspan(std::size_t(f)*hop*2,hop*2);
                    phase=clock::now();
                    if (direct) {
                        auto mapping=slot.output.template map<gpu::host_access::read>(0,result_bytes);
                        std::memcpy(target.data(),mapping.bytes().data(),result_bytes);
                    } else slot.readback->read(std::as_writable_bytes(target));
                    reading+=clock::now()-phase;
                };
                const auto start=clock::now();
                for (unsigned j=0;j<jobs;++j) {
                    if (j>=capacity) consume(j-capacity);
                    auto& slot=slots[j%capacity];
                    const unsigned s=j%streams,f=j/streams,head=(f*hop)%length;
                    if (f<frames) {
                        const auto first=(std::size_t(s)*frames+f)*length;
                        slot.upload_x.write(std::as_bytes(std::span(xs).subspan(first,length)));
                        slot.upload_w.write(std::as_bytes(std::span(ws).subspan(first,length)));
                    }
                    const auto phase=clock::now();
                    device.begin();
                    if (f<frames) {
                        device.copy(slot.upload_x,slot.x); device.copy(slot.upload_w,slot.w);
                        gpu::overlap_add(device,add,gpu::view<float>(slot.x,0,length),
                            gpu::view<float>(slot.w,0,length),gpu::matrix<float>(states[s],sl),head,
                            gpu::matrix<float>(slot.output,ol));
                    } else gpu::overlap_retire(device,retire,gpu::matrix<float>(states[s],sl),head,
                        gpu::matrix<float>(slot.output,ol));
                    if (direct) device.publish_host(slot.output);
                    else device.copy(slot.output,*slot.readback);
                    const auto recorded=clock::now();
                    slot.completion=device.submit_async();
                    const auto submitted=clock::now();
                    recording+=recorded-phase; submitting+=submitted-recorded;
                }
                for (unsigned j=jobs-capacity;j<jobs;++j) consume(j);
                const auto completed=clock::now();
                for (unsigned s=0;s<streams;++s) {
                    for (unsigned i=0;i<total;++i) {
                        const double w=coverage[s][i], expected=w?numerator[s][i]/w:0.;
                        if (!(std::abs(double(sink[s][2*i])-expected)<=2e-6) ||
                            sink[s][2*i+1]!=static_cast<float>(w))
                            throw std::runtime_error("overlap stream delivery mismatch");
                    }
                    device.begin(); device.copy(states[s],final_state.native()); device.submit();
                    final_state.read(remaining);
                    for (float x:remaining) if (x!=0.f)
                        throw std::runtime_error("overlap stream retirement mismatch");
                }
                if (sample)
                    std::cout << (direct?"overlap_stream_direct":"overlap_stream")
                              << ',' << length << ',' << hop << ',' << frames << ',' << capacity << ',' << sample-1
                              << ',' << streams*2*bytes+capacity*(2*bytes+(direct?0:result_bytes))
                              << ',' << capacity*result_bytes
                              << ',' << streams*frames*2*bytes+(direct?0:jobs*result_bytes)
                              << ',' << placement << ',' << ms(recording) << ',' << ms(submitting)
                              << ',' << ms(waiting) << ',' << ms(completed-start) << ',' << ms(reading) << '\n';
            }
        }
    }
}

}

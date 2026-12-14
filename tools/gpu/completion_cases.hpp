#pragma once
#include "gemm_cases.hpp"
#include "foundation_benchmark.hpp"
#include <cstdint>
#include <vector>

namespace mathurgy::qualification {

template<class Device, class Pipeline>
void qualify_completion(Device& device, Pipeline& probe) {
    using gpu::memory;
    constexpr std::uint32_t guard = 0xdeadbeefu;
    for (unsigned n : {1u,257u,65535u,1048579u}) {
        const unsigned groups=(n+255)/256;
        std::vector<std::uint32_t> initial(groups+3,guard);
        initial[0]=0;
        auto seed=device.allocate(initial.size()*4,memory::upload);
        seed.write(std::as_bytes(std::span(initial)));
        auto scratch=device.allocate(seed.size(),memory::device);
        auto input=device.allocate(std::size_t(n)*4,memory::device);
        using Buffer=decltype(input);
        struct fixture {
            std::vector<std::uint32_t> expected;
            Buffer upload, readback;
        };
        std::vector<fixture> cases;
        // Repeated batches reuse the same counter and partial slots without clearing.
        for (unsigned round=0;round<8;++round) {
            std::vector<std::uint32_t> values(n);
            auto expected=initial;
            expected[1]=0;
            for (unsigned g=0;g<groups;++g) expected[2+g]=0;
            for (unsigned i=0;i<n;++i) {
                values[i]=round%3==0 ? 0 : (i*0x9e3779b9u)^(round*0xf1234567u);
                expected[2+i/256]+=values[i];
                expected[1]+=values[i];
            }
            auto upload=device.allocate(input.size(),memory::upload);
            upload.write(std::as_bytes(std::span(values)));
            cases.push_back({std::move(expected),std::move(upload),device.allocate(scratch.size(),memory::readback)});
        }
        for (unsigned parallel : {0u,1u}) {
            device.begin();
            if (!parallel) device.copy(seed,scratch);
            for (auto& c:cases) {
                device.copy(c.upload,input);
                Buffer* reads[]{&input}; Buffer* writes[]{&scratch};
                device.dispatch(probe,{groups},reads,writes,{n,groups,parallel,0});
                device.copy(scratch,c.readback);
            }
            device.submit();
            std::vector<std::uint32_t> actual(initial.size());
            for (auto& c:cases) {
                c.readback.read(std::as_writable_bytes(std::span(actual)));
                if (actual!=c.expected)
                    throw std::runtime_error("cross-workgroup completion mismatch at extent "+std::to_string(n)+
                                             ", gather "+std::to_string(parallel));
            }
            std::cout<<n<<" values, "<<groups<<" workgroups, "<<(parallel?"parallel":"serial")
                     <<" gather: eight exact reductions, counter reuse and guard passed\n";
        }
    }
}
template<class Device, class Pipeline>
void benchmark_completion(Device& device, Pipeline& probe, const std::filesystem::path& shaders) {
    using gpu::memory;
    auto reduce=device.create_pipeline(gpu::kernel::reduce_uint,shaders);
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "operation,rows,cols,inner,variant,sample,gpu_ms,record_ms,submit_wait_ms,wall_ms,iterations\n";
    for (unsigned n : {1u,257u,1024u,65535u,1048579u,8388608u}) {
        const unsigned groups=(n+255)/256;
        constexpr std::uint32_t guard=0xdeadbeefu;
        std::vector<std::uint32_t> values(n),expected(groups+3,guard);
        expected[0]=expected[1]=0;
        std::fill_n(expected.begin()+2,groups,0u);
        for (unsigned i=0;i<n;++i) {
            values[i]=(i*0x9e3779b9u)^0xf1234567u;
            expected[2+i/256]+=values[i];
            expected[1]+=values[i];
        }
        auto input=foundation_upload(device,values);
        std::vector<std::uint32_t> initial(groups+3,guard);
        initial[0]=0;
        auto scratch=foundation_upload(device,initial);
        auto total=gpu::allocate<std::uint32_t>(device,1,memory::device);
        auto result=gpu::allocate<std::uint32_t>(device,1,memory::readback);
        auto readback=gpu::allocate<std::uint32_t>(device,initial.size(),memory::readback);
        gpu::sum32 hierarchy(device,n);
        std::vector<std::uint32_t> actual(initial.size());
        for (unsigned variant : {0u,1u,2u}) {
            foundation_samples(device,"completion_sum",n,groups,0,variant,[] {},[&] {
                if (variant==0)
                    hierarchy.record(reduce,fill,input.view(),total.view());
                else {
                    auto* source=&input.native();
                    auto* destination=&scratch.native();
                    decltype(source) reads[]{source}, writes[]{destination};
                    device.dispatch(probe,{groups},reads,writes,{n,groups,variant-1,0});
                }
            },[&] {
                if (variant==0) {
                    device.begin(); gpu::copy(device,total.view(),result.view()); device.submit();
                    std::array<std::uint32_t,1> observed{}; result.read(observed);
                    if (observed[0]!=expected[1]) throw std::runtime_error("hierarchical sum mismatch");
                } else {
                    device.begin(); gpu::copy(device,scratch.view(),readback.view()); device.submit();
                    readback.read(actual);
                    if (actual!=expected) throw std::runtime_error("completion sum mismatch");
                }
                return 0u;
            });
        }
    }
}

}

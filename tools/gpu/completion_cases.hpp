#pragma once
#include "gemm_cases.hpp"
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
}

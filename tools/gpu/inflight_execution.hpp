#pragma once
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/vector.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <mathurgy/gpu/workspace_pool.hpp>
#include <array>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace mathurgy::qualification {

enum class inflight_study { execution, placement, fusion };

// One ordered queue, eight recording contexts, two submissions per job.
// A workspace survives both submissions and is retired at the final consumer.
template<class Device>
void benchmark_inflight(Device& device, const std::filesystem::path& shaders, inflight_study study) {
    using gpu::memory;
    using clock=std::chrono::steady_clock;
    using Buffer=decltype(device.allocate(std::size_t{},memory::device));
    const auto ms=[](auto duration) {return std::chrono::duration<double,std::milli>(duration).count();};
    constexpr unsigned jobs=8;
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto combine=device.create_pipeline(gpu::kernel::vector_combine_fp32,shaders);
    std::optional<decltype(combine)> fused;
    if (study==inflight_study::fusion)
        fused.emplace(device.create_pipeline(gpu::kernel::vector_combine_add_fp32,shaders));
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "operation,rows,cols,inner,variant,sample,device_bytes,host_result_bytes,copy_bytes,host_result_placement,record_ms,submit_ms,wait_ms,wall_ms,host_read_ms\n";

    for (bool matrix : {false,true}) for (unsigned rows : matrix ? std::array{128u,512u,1024u} :
                                                                  std::array{65536u,1048576u,8388608u}) {
        if (matrix && study==inflight_study::fusion) continue;
        const unsigned cols=matrix?rows:1u;
        const std::size_t n=std::size_t(rows)*cols, bytes=n*sizeof(float);
        const row_major_layout layout{rows,cols};
        std::array<std::vector<float>,3> inputs;
        for (auto& input : inputs) input.resize(n);
        for (std::size_t i=0;i<n;++i) {
            inputs[0][i]=float(int(i%7)-3);
            inputs[1][i]=matrix?0.f:float(int(i%5)-2);
            inputs[2][i]=float(int((i/11)%5)-2);
        }
        if (matrix) for (unsigned r=0;r<rows;++r)
            inputs[1][std::size_t(r)*cols+(r+1)%cols]=1.f;
        const std::array input_sizes{bytes,bytes,bytes};
        auto resident=device.allocate_group(input_sizes);
        {
            auto upload=device.allocate(bytes,memory::upload);
            for (unsigned i=0;i<3;++i) {
                upload.write(std::as_bytes(std::span(inputs[i])));
                device.begin(); device.copy(upload,resident[i]); device.submit();
            }
        }
        const auto view=[&](Buffer& storage) {return gpu::view<float>(storage,0,n);};
        const auto mat=[&](Buffer& storage) {return gpu::matrix<float>(storage,layout);};
        std::vector<float> actual(n);
        const unsigned first=study==inflight_study::fusion?1u:0u;
        const unsigned end=study==inflight_study::execution?1u:study==inflight_study::placement?2u:3u;
        for (unsigned schedule=first;schedule<end;++schedule) {
            const bool direct=schedule!=0, fuse=schedule==2;
            std::vector<Buffer> results;
            results.reserve(jobs);
            for (unsigned j=0;j<jobs;++j)
                results.push_back(device.allocate(bytes,direct?memory::host_visible:memory::readback));
            const auto native_placement = [&] {
                if constexpr (requires { results.front().memory_type_index(); })
                    return std::string("vk:") + std::to_string(results.front().memory_type_index());
                else return std::string(direct ? "d3d12:write_back" : "d3d12:readback");
            }();
            for (unsigned capacity : {1u,2u,4u}) {
                const std::array scratch_sizes{bytes,bytes};
                gpu::workspace_pool pool(device,capacity,[&] {
                    return device.allocate_group(std::span(scratch_sizes).first(fuse?1u:2u));
                });
                for (unsigned sample=0;sample<4;++sample) {
                    std::array<std::uint64_t,jobs> completions{};
                    clock::duration recording{}, submitting{}, waiting{};
                    const auto wait=[&](std::uint64_t completion) {
                        const auto start=clock::now();
                        device.wait(completion);
                        waiting+=clock::now()-start;
                    };
                    const auto start=clock::now();
                    for (unsigned j=0;j<jobs;++j) {
                        // Explicit admission boundary. At most capacity jobs may
                        // remain outstanding; the oldest final use frees both
                        // the workspace and its two recording contexts.
                        if (j>=capacity) wait(completions[j-capacity]);
                        auto* workspace=pool.try_acquire();
                        if (!workspace) throw std::runtime_error("completed workspace unavailable");
                        auto& s0=(*workspace)[0];
                        const float beta=float(1+sample*jobs+j);
                        auto phase=clock::now();
                        device.begin();
                        if (fuse) {
                            gpu::axpby_add(device,*fused,1.f,view(resident[0]),beta,view(resident[1]),
                                           view(resident[2]),view(s0));
                        } else {
                            auto& s1=(*workspace)[1];
                            if (matrix) {
                                gpu::gemm(device,gemm,mat(resident[0]),mat(resident[1]),mat(s0));
                                gpu::axpby(device,combine,1.f,view(s0),beta,view(resident[2]),view(s1));
                            } else {
                                gpu::axpby(device,combine,1.f,view(resident[0]),beta,view(resident[1]),view(s0));
                                gpu::axpby(device,combine,1.f,view(s0),1.f,view(resident[2]),view(s1));
                            }
                        }
                        auto recorded=clock::now();
                        device.submit_async();
                        auto submitted=clock::now();
                        recording+=recorded-phase;
                        submitting+=submitted-recorded;

                        phase=clock::now();
                        device.begin();
                        if (fuse) {
                            gpu::axpby_add(device,*fused,1.f,view(s0),1.f,view(resident[1]),
                                           view(resident[2]),view(results[j]));
                            device.publish_host(results[j]);
                        } else {
                            auto& s1=(*workspace)[1];
                            if (matrix) gpu::gemm(device,gemm,mat(s1),mat(resident[1]),mat(s0));
                            else gpu::axpby(device,combine,1.f,view(s1),1.f,view(resident[1]),view(s0));
                            auto& output=direct?results[j]:s1;
                            gpu::axpby(device,combine,1.f,view(s0),1.f,view(resident[2]),view(output));
                            if (direct) device.publish_host(output);
                            else device.copy(output,results[j]);
                        }
                        recorded=clock::now();
                        completions[j]=device.submit_async();
                        submitted=clock::now();
                        recording+=recorded-phase;
                        submitting+=submitted-recorded;
                        pool.retire(*workspace,completions[j]);
                    }
                    wait(completions.back());
                    const auto completed=clock::now();
                    // Distinct job/sample results detect stale publication and
                    // reuse before the final consumer. Time CPU consumption apart
                    // from reference verification, after the final completion.
                    clock::duration host_read{};
                    for (unsigned j=0;j<jobs;++j) {
                        const auto read_start=clock::now();
                        if (direct) {
                            auto mapping=results[j].template map<gpu::host_access::read>(0,bytes);
                            std::memcpy(actual.data(),mapping.bytes().data(),bytes);
                        } else results[j].read(std::as_writable_bytes(std::span(actual)));
                        host_read+=clock::now()-read_start;
                        const float beta=float(1+sample*jobs+j);
                        for (std::size_t i=0;i<n;++i) {
                            float expected;
                            if (matrix) {
                                const auto base=i/cols*cols, col=i%cols;
                                expected=inputs[0][base+(col+cols-2)%cols]+
                                         beta*inputs[2][base+(col+cols-1)%cols]+inputs[2][i];
                            } else expected=inputs[0][i]+(beta+1.f)*inputs[1][i]+2.f*inputs[2][i];
                            if (actual[i]!=expected) throw std::runtime_error("in-flight composition mismatch");
                        }
                    }
                    if (sample)
                        std::cout << (matrix?"matrix_chain":"vector_chain") << (fuse?"_fused_direct":direct?"_direct":"")
                                  << ',' << rows << ',' << cols << ',' << jobs << ',' << capacity << ',' << sample-1
                                  << ',' << (3+(fuse?1u:2u)*capacity)*bytes << ',' << jobs*bytes << ',' << (direct?0:jobs*bytes)
                                  << ',' << native_placement
                                  << ',' << ms(recording) << ',' << ms(submitting) << ',' << ms(waiting)
                                  << ',' << ms(completed-start) << ',' << ms(host_read) << '\n';
                }
            }
        }
    }
}

}

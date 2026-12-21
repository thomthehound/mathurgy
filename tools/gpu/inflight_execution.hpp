#pragma once
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/vector.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <mathurgy/gpu/workspace_pool.hpp>
#include <algorithm>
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
template<class Device,class Placement>
void benchmark_inflight(Device& device, const std::filesystem::path& shaders, inflight_study study, Placement host_placement) {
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
            const auto native_placement=host_placement(results.front(),direct);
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


template<class Device,class Placement>
void benchmark_sustained_gemm(Device& device,const std::filesystem::path& shaders,Placement host_placement,bool compare_preparation=false) {
    using gpu::memory;
    using clock=std::chrono::steady_clock;
    using Buffer=decltype(device.allocate(std::size_t{},memory::device));
    constexpr unsigned jobs=128;
    const auto ms=[](auto duration) { return std::chrono::duration<double,std::milli>(duration).count(); };
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "operation,rows,cols,inner,variant,sample,device_bytes,host_result_bytes,copy_bytes,host_result_placement,record_ms,submit_ms,wait_ms,wall_ms,host_read_ms,readback_ms,first_retirement_ms,drained_submissions,ready_probe_ms,submit_call_ms"
              << (compare_preparation?",prepare_ms\n":"\n");

    for (unsigned side:{128u,512u}) {
        const row_major_layout layout{side,side};
        const std::size_t n=layout.span_size(),bytes=n*sizeof(float);
        std::vector<float> a(n),b(n),expected(n),actual(n);
        for (unsigned r=0;r<side;++r) for (unsigned c=0;c<side;++c) {
            a[r*side+c]=float(int(r%5)-2);
            b[r*side+c]=float(int(c%7)-3);
            expected[r*side+c]=side*a[r*side+c]*b[r*side+c];
        }
        auto da=device.allocate(bytes,memory::device),db=device.allocate(bytes,memory::device);
        std::optional<Buffer> poison;
        {
            auto upload=device.allocate(bytes,memory::upload);
            for (unsigned i=0;i<2;++i) {
                upload.write(std::as_bytes(std::span(i?b:a)));
                device.begin(); device.copy(upload,i?db:da); device.submit();
            }
            if (compare_preparation) {
                poison.emplace(device.allocate(bytes,memory::device));
                std::fill(actual.begin(),actual.end(),-12345.f);
                upload.write(std::as_bytes(std::span(actual)));
                device.begin(); device.copy(upload,*poison); device.submit();
            }
        }
        std::vector<Buffer> outputs,readbacks;
        outputs.reserve(jobs); readbacks.reserve(jobs);
        for (unsigned j=0;j<jobs;++j) {
            outputs.push_back(device.allocate(bytes,memory::device));
            readbacks.push_back(device.allocate(bytes,memory::readback));
        }
        const auto placement=host_placement(readbacks.front(),false);
        const auto mat=[&](Buffer& storage) { return gpu::matrix<float>(storage,layout); };
        for (unsigned batch:{1u,4u,16u,128u}) for (unsigned capacity:{1u,2u,4u,8u}) for (bool transfer:{false,true}) {
            const unsigned submissions=jobs/batch;
            if (capacity>submissions || (transfer && !compare_preparation)) continue;
            if (compare_preparation && !((capacity==4 && (batch==1 || batch==16)) || (batch==128 && capacity==1))) continue;
            for (unsigned sample=0;sample<4;++sample) {
                const auto prepare_start=clock::now();
                device.begin();
                for (auto& output:outputs) {
                    if (transfer) device.copy(*poison,output);
                    else gpu::fill32(device,fill,gpu::view<float>(output,0,n),-12345.f);
                }
                device.submit();
                const auto prepare_ms=ms(clock::now()-prepare_start);

                std::array<std::uint64_t,jobs> completions{};
                clock::duration recording{},submitting{},waiting{},first_retirement{},probing{};
                unsigned drained=0;
                const auto start=clock::now();
                const auto wait=[&](unsigned submission) {
                    const auto phase=clock::now();
                    device.wait(completions[submission]);
                    const auto complete=clock::now();
                    waiting+=complete-phase;
                    if (!submission) first_retirement=complete-start;
                };
                for (unsigned s=0;s<submissions;++s) {
                    if (s>=capacity) wait(s-capacity);
                    const auto phase=clock::now();
                    device.begin();
                    for (unsigned j=s*batch;j<(s+1)*batch;++j)
                        gpu::gemm(device,gemm,mat(da),mat(db),mat(outputs[j]));
                    const auto recorded=clock::now();
                    // A signaled previous submission at this boundary means
                    // no previously submitted work remains on this queue.
                    if (s) {
                        if (device.ready(completions[s-1])) ++drained;
                        probing+=clock::now()-recorded;
                    }
                    completions[s]=device.submit_async();
                    const auto submitted=clock::now();
                    recording+=recorded-phase;
                    submitting+=submitted-recorded;
                }
                if (submissions==capacity) wait(0);
                if (submissions>1) wait(submissions-1);
                const auto completed=clock::now();
                // Readback is a separate consumer of all resident outputs.
                device.begin();
                for (unsigned j=0;j<jobs;++j) device.copy(outputs[j],readbacks[j]);
                device.submit();
                const auto copied=clock::now();
                clock::duration host_read{};
                for (auto& readback:readbacks) {
                    const auto phase=clock::now();
                    readback.read(std::as_writable_bytes(std::span(actual)));
                    host_read+=clock::now()-phase;
                    if (actual!=expected) throw std::runtime_error("sustained GEMM mismatch");
                }
                if (sample) {
                    std::cout << (transfer?"sustained_gemm_transfer,":"sustained_gemm,") << side << ',' << side << ',' << batch << ',' << capacity << ',' << sample-1
                              << ',' << (2+jobs+unsigned(compare_preparation))*bytes << ',' << jobs*bytes << ',' << jobs*bytes << ',' << placement
                              << ',' << ms(recording) << ',' << ms(submitting) << ',' << ms(waiting)
                              << ',' << ms(completed-start) << ',' << ms(host_read)
                              << ',' << ms(copied-completed) << ',' << ms(first_retirement) << ',' << drained
                              << ',' << ms(probing) << ',' << ms(submitting-probing);
                    if (compare_preparation) std::cout << ',' << prepare_ms;
                    std::cout << '\n';
                }
            }
        }
    }
}

}

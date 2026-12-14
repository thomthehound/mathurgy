#pragma once
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/vector.hpp>
#include <mathurgy/gpu/storage.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace mathurgy::qualification {

template<class Device>
void benchmark_provisioned(Device& device, const std::filesystem::path& shaders) {
    using gpu::memory;
    using Buffer=decltype(device.allocate(std::size_t{},memory::device));
    using clock=std::chrono::steady_clock;
    const auto ms=[](auto duration) {return std::chrono::duration<double,std::milli>(duration).count();};
    auto fill=device.create_pipeline(gpu::kernel::fill32,shaders);
    auto combine=device.create_pipeline(gpu::kernel::vector_combine_fp32,shaders);
    auto gemm=gpu::make_gemm_pipelines(device,shaders,fill);
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "operation,rows,cols,inner,variant,sample,device_bytes,upload_bytes,readback_bytes,live_bytes,device_alloc_ms,host_alloc_ms,staging_write_ms,placement_ms,gpu_ms,record_ms,submit_wait_ms,wall_ms\n";

    for (bool matrix : {false,true}) for (unsigned rows : matrix ? std::array{128u,512u,1024u} :
                                                                  std::array{65536u,1048576u,8388608u}) {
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
        // A known cyclic column permutation gives an independent O(n)
        // reference for each dense contraction without changing its execution.
        if (matrix) for (unsigned r=0;r<rows;++r)
            inputs[1][std::size_t(r)*cols+(r+1)%cols]=1.f;
        std::vector<float> expected(n),actual(n),next(matrix?n:0);
        for (unsigned batches : {1u,8u,32u}) {
            if (matrix) {
                expected=inputs[0];
                for (unsigned step=0;step<2*batches;++step) {
                    for (unsigned r=0;r<rows;++r) for (unsigned c=0;c<cols;++c) {
                        const auto base=std::size_t(r)*cols;
                        next[base+c]=expected[base+(c+cols-1)%cols]+inputs[2][base+c];
                    }
                    expected.swap(next);
                }
            } else for (std::size_t i=0;i<n;++i)
                expected[i]=inputs[0][i]+float(2*batches)*(inputs[1][i]+inputs[2][i]);

            for (unsigned variant : {0u,1u,2u}) for (unsigned sample=0;sample<4;++sample) {
                // The two-slot plan reuses values only after their last recorded
                // consumer. A, B and C retain independent persistent storage.
                const unsigned slots=variant==2?5u:7u;
                std::vector<std::size_t> sizes(slots,bytes);
                std::vector<Buffer> resident;
                resident.reserve(slots);
                const auto start=clock::now();
                if (variant==0)
                    for (auto size : sizes) resident.push_back(device.allocate(size,memory::device));
                else resident=device.allocate_group(sizes);
                const auto allocated=clock::now();
                std::array<Buffer,3> upload{device.allocate(bytes,memory::upload),
                                          device.allocate(bytes,memory::upload),
                                          device.allocate(bytes,memory::upload)};
                auto readback=device.allocate(bytes,memory::readback);
                const auto host_allocated=clock::now();
                for (unsigned i=0;i<3;++i) upload[i].write(std::as_bytes(std::span(inputs[i])));
                const auto written=clock::now();
                device.begin();
                for (unsigned i=0;i<3;++i) device.copy(upload[i],resident[i]);
                device.submit();
                const auto placed=clock::now();
                const auto view=[&](unsigned slot) {return gpu::view<float>(resident[slot],0,n);};
                const auto mat=[&](unsigned slot) {return gpu::matrix<float>(resident[slot],layout);};
                const unsigned t0=3,t1=4,t2=variant==2?3:5,out=variant==2?4:6;
                const auto record=[&](unsigned source) {
                    for (unsigned step=0;step<batches;++step) {
                        if (matrix) {
                            gpu::gemm(device,gemm,mat(source),mat(1),mat(t0));
                            gpu::axpby(device,combine,1.f,view(t0),1.f,view(2),view(t1));
                            gpu::gemm(device,gemm,mat(t1),mat(1),mat(t2));
                            gpu::axpby(device,combine,1.f,view(t2),1.f,view(2),view(out));
                        } else {
                            gpu::axpby(device,combine,1.f,view(source),1.f,view(1),view(t0));
                            gpu::axpby(device,combine,1.f,view(t0),1.f,view(2),view(t1));
                            gpu::axpby(device,combine,1.f,view(t1),1.f,view(1),view(t2));
                            gpu::axpby(device,combine,1.f,view(t2),1.f,view(2),view(out));
                        }
                        source=out;
                    }
                };
                // Warm storage and timestamps with a different starting value.
                // The timed result must not match a stale warmup output.
                device.begin(true); record(2); device.submit();
                const auto execute=clock::now();
                device.begin(true); record(0);
                const auto recorded=clock::now();
                device.submit();
                const auto completed=clock::now();
                const auto gpu_ms=device.elapsed_ms();
                if (!(gpu_ms>0) || !std::isfinite(gpu_ms))
                    throw std::runtime_error("invalid provisioned execution timestamp");
                device.begin(); device.copy(resident[out],readback); device.submit();
                readback.read(std::as_writable_bytes(std::span(actual)));
                if (actual!=expected) throw std::runtime_error("provisioned composition mismatch");
                if (sample)
                    std::cout << (matrix?"matrix_chain":"vector_chain") << ',' << rows << ',' << cols
                              << ',' << batches << ',' << variant << ',' << sample-1
                              << ',' << slots*bytes << ',' << 3*bytes << ',' << bytes << ',' << 5*bytes
                              << ',' << ms(allocated-start) << ',' << ms(host_allocated-allocated)
                              << ',' << ms(written-host_allocated) << ',' << ms(placed-written)
                              << ',' << gpu_ms << ',' << ms(recorded-execute)
                              << ',' << ms(completed-recorded) << ',' << ms(completed-execute) << '\n';
            }
        }
    }
}

}
